"""PyTorch LSTM sequence forecaster supporting both CPU and NVIDIA CUDA."""

from __future__ import annotations

import copy
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src.gpu_utils import cuda_sync, set_global_seed


def build_sequences(
    X: np.ndarray,
    y: np.ndarray,
    seq_length: int,
    context_X: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Create sliding windows of shape (N, seq_length, num_features).

    When `context_X` (the last `seq_length - 1` rows of the preceding chronological
    split) is provided, every row of `X` / `y` gets an aligned prediction window
    with zero future leakage — enabling exact apples-to-apples evaluation against
    tabular models (Random Forest & XGBoost) on the same test timestamps.
    """
    X_arr = np.asarray(X, dtype=np.float32)
    y_arr = np.asarray(y, dtype=np.float32)
    if seq_length < 1:
        raise ValueError("seq_length must be >= 1.")

    if context_X is not None:
        ctx = np.asarray(context_X, dtype=np.float32)
        if len(ctx) < seq_length - 1:
            raise ValueError(
                f"context_X needs at least {seq_length - 1} rows; got {len(ctx)}"
            )
        X_full = np.concatenate([ctx[-(seq_length - 1) :], X_arr], axis=0) if seq_length > 1 else X_arr
        n = len(X_arr)
        windows = np.lib.stride_tricks.sliding_window_view(X_full, seq_length, axis=0)
        # sliding_window_view shape: (n, features, seq_length) -> transpose to (n, seq_length, features)
        X_seq = np.transpose(windows, (0, 2, 1)).copy()
        return X_seq[:n], y_arr[:n]

    if len(X_arr) < seq_length:
        raise ValueError(f"X length ({len(X_arr)}) must be >= seq_length ({seq_length}).")
    windows = np.lib.stride_tricks.sliding_window_view(X_arr, seq_length, axis=0)
    X_seq = np.transpose(windows, (0, 2, 1)).copy()
    y_seq = y_arr[seq_length - 1 :]
    return X_seq, y_seq


class LSTMNet(nn.Module):
    """Stacked LSTM network with LayerNorm and linear regression head."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last_hidden = self.norm(out[:, -1, :])
        return self.head(last_hidden).squeeze(-1)


class LSTMForecaster:
    """High-level trainer and inference wrapper for LSTMNet with early stopping."""

    def __init__(
        self,
        input_size: int,
        seq_length: int = 48,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        batch_size: int = 128,
        learning_rate: float = 1e-3,
        epochs: int = 25,
        early_stopping_patience: int = 6,
        device: Optional[str] = None,
        random_state: int = 42,
    ):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested for LSTMForecaster, but torch.cuda.is_available() is False.")

        self.input_size = input_size
        self.seq_length = seq_length
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.early_stopping_patience = early_stopping_patience
        self.device_name = device
        self.device = torch.device(device)
        self.random_state = random_state

        self.net = LSTMNet(input_size, hidden_size, num_layers, dropout).to(self.device)
        self.scaler_X: Optional[StandardScaler] = None
        self.scaler_y: Optional[StandardScaler] = None
        self.feature_names_: List[str] = []
        self.history_: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}
        self.train_time_s: float = 0.0
        self.best_epoch_: int = 0

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        scaler_X: StandardScaler,
        scaler_y: StandardScaler,
        feature_names: Optional[List[str]] = None,
    ) -> "LSTMForecaster":
        set_global_seed(self.random_state)
        self.scaler_X = scaler_X
        self.scaler_y = scaler_y
        self.feature_names_ = list(feature_names) if feature_names else []

        X_tr_s = scaler_X.transform(np.asarray(X_train, dtype=np.float32))
        y_tr_s = scaler_y.transform(np.asarray(y_train, dtype=np.float32).reshape(-1, 1)).ravel()
        X_va_s = scaler_X.transform(np.asarray(X_val, dtype=np.float32))
        y_va_s = scaler_y.transform(np.asarray(y_val, dtype=np.float32).reshape(-1, 1)).ravel()

        X_tr_seq, y_tr_seq = build_sequences(X_tr_s, y_tr_s, self.seq_length)
        ctx_val = X_tr_s[-(self.seq_length - 1) :] if self.seq_length > 1 else None
        X_va_seq, y_va_seq = build_sequences(X_va_s, y_va_s, self.seq_length, context_X=ctx_val)

        train_ds = TensorDataset(torch.from_numpy(X_tr_seq), torch.from_numpy(y_tr_seq))
        val_ds = TensorDataset(torch.from_numpy(X_va_seq), torch.from_numpy(y_va_seq))
        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True, drop_last=False)
        val_loader = DataLoader(val_ds, batch_size=self.batch_size * 2, shuffle=False)

        optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.learning_rate, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=2
        )
        criterion = nn.MSELoss()

        best_val = float("inf")
        best_weights = copy.deepcopy(self.net.state_dict())
        patience_left = self.early_stopping_patience
        self.history_ = {"train_loss": [], "val_loss": []}

        use_cuda = self.device_name == "cuda"
        if use_cuda:
            cuda_sync()
        t0 = time.perf_counter()

        for epoch in range(1, self.epochs + 1):
            self.net.train()
            train_loss_sum = 0.0
            train_count = 0
            for xb, yb in train_loader:
                xb = xb.to(self.device, non_blocking=use_cuda)
                yb = yb.to(self.device, non_blocking=use_cuda)
                optimizer.zero_grad(set_to_none=True)
                preds = self.net(xb)
                loss = criterion(preds, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=1.0)
                optimizer.step()
                train_loss_sum += float(loss.item()) * len(xb)
                train_count += len(xb)

            train_mse = train_loss_sum / max(1, train_count)

            self.net.eval()
            val_loss_sum = 0.0
            val_count = 0
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb = xb.to(self.device, non_blocking=use_cuda)
                    yb = yb.to(self.device, non_blocking=use_cuda)
                    preds = self.net(xb)
                    loss = criterion(preds, yb)
                    val_loss_sum += float(loss.item()) * len(xb)
                    val_count += len(xb)

            val_mse = val_loss_sum / max(1, val_count)
            scheduler.step(val_mse)
            self.history_["train_loss"].append(round(train_mse, 6))
            self.history_["val_loss"].append(round(val_mse, 6))

            if val_mse < best_val - 1e-5:
                best_val = val_mse
                best_weights = copy.deepcopy(self.net.state_dict())
                self.best_epoch_ = epoch
                patience_left = self.early_stopping_patience
            else:
                patience_left -= 1
                if patience_left <= 0:
                    break

        if use_cuda:
            cuda_sync()
        self.train_time_s = time.perf_counter() - t0
        self.net.load_state_dict(best_weights)
        return self

    def predict(
        self,
        X: np.ndarray,
        context_X: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Predict in original target scale (kW), optionally aligned using `context_X`."""
        if self.scaler_X is None or self.scaler_y is None:
            raise RuntimeError("LSTMForecaster must be fitted before calling predict().")

        X_s = self.scaler_X.transform(np.asarray(X, dtype=np.float32))
        ctx_s = (
            self.scaler_X.transform(np.asarray(context_X, dtype=np.float32))
            if context_X is not None
            else None
        )
        dummy_y = np.zeros(len(X_s), dtype=np.float32)
        X_seq, _ = build_sequences(X_s, dummy_y, self.seq_length, context_X=ctx_s)

        self.net.eval()
        preds_scaled: List[np.ndarray] = []
        use_cuda = self.device_name == "cuda"
        batch_sz = self.batch_size * 4
        with torch.no_grad():
            for start in range(0, len(X_seq), batch_sz):
                xb = torch.from_numpy(X_seq[start : start + batch_sz]).to(self.device)
                out = self.net(xb).cpu().numpy()
                preds_scaled.append(out)
        if use_cuda:
            cuda_sync()

        preds_flat = np.concatenate(preds_scaled, axis=0).reshape(-1, 1)
        preds_orig = self.scaler_y.inverse_transform(preds_flat).ravel()
        return preds_orig.astype(np.float32)

    def save(self, path: str) -> None:
        payload = {
            "state_dict": {k: v.cpu() for k, v in self.net.state_dict().items()},
            "config": {
                "input_size": self.input_size,
                "seq_length": self.seq_length,
                "hidden_size": self.hidden_size,
                "num_layers": self.num_layers,
                "dropout": self.dropout,
                "batch_size": self.batch_size,
                "learning_rate": self.learning_rate,
                "epochs": self.epochs,
                "early_stopping_patience": self.early_stopping_patience,
                "device_trained": self.device_name,
                "random_state": self.random_state,
            },
            "scaler_X": self.scaler_X,
            "scaler_y": self.scaler_y,
            "feature_names": self.feature_names_,
            "history": self.history_,
            "train_time_s": self.train_time_s,
            "best_epoch": self.best_epoch_,
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str, device: Optional[str] = None) -> "LSTMForecaster":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        cfg = payload["config"]
        target_dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        obj = cls(
            input_size=cfg["input_size"],
            seq_length=cfg["seq_length"],
            hidden_size=cfg["hidden_size"],
            num_layers=cfg["num_layers"],
            dropout=cfg["dropout"],
            batch_size=cfg["batch_size"],
            learning_rate=cfg["learning_rate"],
            epochs=cfg["epochs"],
            early_stopping_patience=cfg["early_stopping_patience"],
            device=target_dev,
            random_state=cfg["random_state"],
        )
        obj.net.load_state_dict(payload["state_dict"])
        obj.net.to(obj.device)
        obj.scaler_X = payload["scaler_X"]
        obj.scaler_y = payload["scaler_y"]
        obj.feature_names_ = payload["feature_names"]
        obj.history_ = payload["history"]
        obj.train_time_s = payload["train_time_s"]
        obj.best_epoch_ = payload["best_epoch"]
        return obj
