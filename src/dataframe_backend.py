"""Unified CPU/GPU DataFrame & Rolling Feature Backend.

Supports three execution paths:
1. `pandas`     — Standard CPU Pandas / NumPy execution (always available).
2. `cudf`       — NVIDIA RAPIDS cuDF GPU DataFrame execution (Linux / WSL2 / Google Colab).
3. `torch_cuda` — PyTorch CUDA tensor kernel execution for rolling stats & lags
                  (enables native GPU-accelerated time-series feature engineering on Windows!).
"""

from __future__ import annotations

from typing import Dict, List, Literal, Optional, Sequence

import numpy as np
import pandas as pd

try:
    import cudf  # type: ignore

    CUDF_AVAILABLE = True
except Exception:
    cudf = None  # type: ignore
    CUDF_AVAILABLE = False

try:
    import torch

    TORCH_CUDA_AVAILABLE = torch.cuda.is_available()
except Exception:
    torch = None  # type: ignore
    TORCH_CUDA_AVAILABLE = False

BackendName = Literal["pandas", "cudf", "torch_cuda"]


def get_available_backends() -> List[BackendName]:
    """Return ordered list of data processing backends usable on this host."""
    backends: List[BackendName] = ["pandas"]
    if CUDF_AVAILABLE:
        backends.append("cudf")
    if TORCH_CUDA_AVAILABLE:
        backends.append("torch_cuda")
    return backends


def get_preferred_dataframe_backend() -> BackendName:
    """Return the fastest available DataFrame backend ('cudf' > 'pandas')."""
    return "cudf" if CUDF_AVAILABLE else "pandas"


def compute_rolling_features_pandas(
    values: np.ndarray,
    windows: Sequence[int] = (6, 24, 168),
    lags: Sequence[int] = (1, 2, 3, 6, 12, 24, 48, 168),
) -> Dict[str, np.ndarray]:
    """Compute strictly causal rolling statistics and lags using Pandas on CPU."""
    s = pd.Series(values, dtype=np.float32)
    shifted = s.shift(1)
    features: Dict[str, np.ndarray] = {}

    for lag in lags:
        features[f"lag_{lag}"] = s.shift(lag).to_numpy(dtype=np.float32)

    for w in windows:
        roll = shifted.rolling(window=w, min_periods=w)
        features[f"roll_mean_{w}"] = roll.mean().to_numpy(dtype=np.float32)
        features[f"roll_std_{w}"] = roll.std().to_numpy(dtype=np.float32)
        features[f"roll_min_{w}"] = roll.min().to_numpy(dtype=np.float32)
        features[f"roll_max_{w}"] = roll.max().to_numpy(dtype=np.float32)

    return features


def compute_rolling_features_cudf(
    values: np.ndarray,
    windows: Sequence[int] = (6, 24, 168),
    lags: Sequence[int] = (1, 2, 3, 6, 12, 24, 48, 168),
) -> Dict[str, np.ndarray]:
    """Compute strictly causal rolling statistics and lags using RAPIDS cuDF on GPU."""
    if not CUDF_AVAILABLE:
        raise RuntimeError(
            "RAPIDS cuDF is not installed in this environment. "
            "Use Google Colab or Linux/WSL2 with cudf-cu12."
        )
    s = cudf.Series(values, dtype="float32")
    shifted = s.shift(1)
    features: Dict[str, np.ndarray] = {}

    for lag in lags:
        features[f"lag_{lag}"] = s.shift(lag).fillna(np.nan).to_numpy()

    for w in windows:
        roll = shifted.rolling(window=w, min_periods=w)
        features[f"roll_mean_{w}"] = roll.mean().to_numpy()
        features[f"roll_std_{w}"] = roll.std().to_numpy()
        features[f"roll_min_{w}"] = roll.min().to_numpy()
        features[f"roll_max_{w}"] = roll.max().to_numpy()

    return features


def compute_rolling_features_torch_cuda(
    values: np.ndarray,
    windows: Sequence[int] = (6, 24, 168),
    lags: Sequence[int] = (1, 2, 3, 6, 12, 24, 48, 168),
    return_to_cpu: bool = True,
) -> Dict[str, np.ndarray]:
    """Compute strictly causal lags & rolling stats using vectorized PyTorch CUDA kernels.

    Uses prefix-sum (cumsum) O(N) GPU kernels for rolling mean/std and strided
    1D max/min pooling (`F.max_pool1d`) to avoid Python loops and achieve massive
    throughput on NVIDIA GPUs (including Windows systems where cuDF isn't native).
    """
    if not TORCH_CUDA_AVAILABLE:
        raise RuntimeError("PyTorch CUDA is not available on this machine.")

    import torch.nn.functional as F

    device = torch.device("cuda")
    x = torch.as_tensor(values, dtype=torch.float32, device=device)
    n = x.shape[0]
    features_gpu: Dict[str, "torch.Tensor"] = {}

    # Shifted causal vector: shifted[i] = x[i-1], shifted[0] = NaN
    nan_1 = torch.tensor([float("nan")], dtype=torch.float32, device=device)
    shifted = torch.cat([nan_1, x[:-1]], dim=0)
    shifted_clean = torch.cat([torch.zeros(1, dtype=torch.float32, device=device), x[:-1]], dim=0)

    # Strictly causal lags
    for lag in lags:
        if lag < n:
            pad = torch.full((lag,), float("nan"), dtype=torch.float32, device=device)
            features_gpu[f"lag_{lag}"] = torch.cat([pad, x[:-lag]], dim=0)
        else:
            features_gpu[f"lag_{lag}"] = torch.full((n,), float("nan"), dtype=torch.float32, device=device)

    # Prefix sums in float64 on GPU prevent catastrophic cancellation for variance
    x64 = shifted_clean.to(torch.float64)
    csum = torch.zeros(n + 1, dtype=torch.float64, device=device)
    csum[1:] = torch.cumsum(x64, dim=0)
    csum2 = torch.zeros(n + 1, dtype=torch.float64, device=device)
    csum2[1:] = torch.cumsum(x64 * x64, dim=0)

    x_1d = shifted_clean.view(1, 1, n)

    for w in windows:
        mean = torch.full((n,), float("nan"), dtype=torch.float32, device=device)
        std = torch.full((n,), float("nan"), dtype=torch.float32, device=device)
        rmax = torch.full((n,), float("nan"), dtype=torch.float32, device=device)
        rmin = torch.full((n,), float("nan"), dtype=torch.float32, device=device)

        if w < n:
            # Valid causal positions: i >= w (because shifted[0] is dummy)
            win_sum = csum[w + 1 :] - csum[1 : n - w + 1]
            win_sum2 = csum2[w + 1 :] - csum2[1 : n - w + 1]
            m = win_sum / w
            # Sample variance (ddof=1) matching pandas.rolling().std()
            var = torch.clamp((win_sum2 - (win_sum * win_sum) / w) / max(1, w - 1), min=0.0)
            mean[w:] = m.to(torch.float32)
            std[w:] = torch.sqrt(var).to(torch.float32)

            # Fast GPU max/min pooling over valid shifted slice [1:]
            rmax[w:] = F.max_pool1d(x_1d[:, :, 1:], kernel_size=w, stride=1).view(-1)
            rmin[w:] = -F.max_pool1d(-x_1d[:, :, 1:], kernel_size=w, stride=1).view(-1)

        features_gpu[f"roll_mean_{w}"] = mean
        features_gpu[f"roll_std_{w}"] = std
        features_gpu[f"roll_min_{w}"] = rmin
        features_gpu[f"roll_max_{w}"] = rmax

    torch.cuda.synchronize()

    if return_to_cpu:
        return {k: v.cpu().numpy() for k, v in features_gpu.items()}
    return {k: v for k, v in features_gpu.items()}  # type: ignore[return-value]


def compute_rolling_features(
    values: np.ndarray,
    backend: Optional[BackendName] = None,
    windows: Sequence[int] = (6, 24, 168),
    lags: Sequence[int] = (1, 2, 3, 6, 12, 24, 48, 168),
) -> Dict[str, np.ndarray]:
    """Dispatch rolling feature computation to the requested or best backend."""
    chosen = backend or get_preferred_dataframe_backend()
    if chosen == "pandas":
        return compute_rolling_features_pandas(values, windows=windows, lags=lags)
    if chosen == "cudf":
        return compute_rolling_features_cudf(values, windows=windows, lags=lags)
    if chosen == "torch_cuda":
        return compute_rolling_features_torch_cuda(values, windows=windows, lags=lags)
    raise ValueError(f"Unsupported backend: {chosen}")
