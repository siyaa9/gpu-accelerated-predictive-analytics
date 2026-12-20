"""XGBoost regressor supporting both CPU (`device='cpu'`) and NVIDIA CUDA (`device='cuda'`)."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb


class XGBoostForecaster:
    """Gradient-boosted tree forecaster with explicit CPU/GPU device selection."""

    def __init__(
        self,
        device: str = "cpu",
        n_estimators: int = 500,
        learning_rate: float = 0.05,
        max_depth: int = 6,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_alpha: float = 0.1,
        reg_lambda: float = 1.0,
        early_stopping_rounds: int = 30,
        random_state: int = 42,
    ):
        self.device = device
        self.early_stopping_rounds = early_stopping_rounds
        self.params: Dict[str, Any] = {
            "n_estimators": n_estimators,
            "learning_rate": learning_rate,
            "max_depth": max_depth,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "reg_alpha": reg_alpha,
            "reg_lambda": reg_lambda,
            "tree_method": "hist",
            "device": device,
            "objective": "reg:squarederror",
            "eval_metric": "rmse",
            "random_state": random_state,
            "early_stopping_rounds": early_stopping_rounds,
        }
        self.model = xgb.XGBRegressor(**self.params)
        self.feature_names_: List[str] = []
        self.train_time_s: float = 0.0
        self.best_iteration_: Optional[int] = None

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        verbose: bool = False,
    ) -> "XGBoostForecaster":
        self.feature_names_ = list(X_train.columns)
        X_tr = X_train.to_numpy(dtype=np.float32)
        y_tr = y_train.to_numpy(dtype=np.float32)

        fit_kwargs: Dict[str, Any] = {"verbose": verbose}
        if X_val is not None and y_val is not None:
            fit_kwargs["eval_set"] = [
                (X_val.to_numpy(dtype=np.float32), y_val.to_numpy(dtype=np.float32))
            ]
        else:
            self.model.set_params(early_stopping_rounds=None)

        t0 = time.perf_counter()
        self.model.fit(X_tr, y_tr, **fit_kwargs)
        self.train_time_s = time.perf_counter() - t0
        self.best_iteration_ = getattr(self.model, "best_iteration", None)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X.to_numpy(dtype=np.float32)).astype(np.float32)

    def feature_importance(self) -> Dict[str, float]:
        if not self.feature_names_:
            return {}
        imp = self.model.feature_importances_
        pairs = sorted(zip(self.feature_names_, imp), key=lambda kv: kv[1], reverse=True)
        return {name: round(float(val), 6) for name, val in pairs}

    def save(self, path: str) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str) -> "XGBoostForecaster":
        return joblib.load(path)
