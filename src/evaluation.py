"""Forecasting evaluation metrics and residual diagnostics."""

from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    eps: float = 1e-4,
) -> Dict[str, float]:
    """Compute MAE, RMSE, R2, MAPE (%), and Max Error."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}")
    if len(yt) == 0:
        raise ValueError("Cannot evaluate empty prediction arrays.")

    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    r2 = float(r2_score(yt, yp))
    denom = np.maximum(np.abs(yt), eps)
    mape = float(np.mean(np.abs((yt - yp) / denom)) * 100.0)
    max_err = float(np.max(np.abs(yt - yp)))

    return {
        "mae": round(mae, 5),
        "rmse": round(rmse, 5),
        "r2": round(r2, 5),
        "mape_pct": round(mape, 3),
        "max_error": round(max_err, 5),
    }


def compute_residual_summary(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute summary statistics of prediction residuals (y_true - y_pred)."""
    residuals = np.asarray(y_true, dtype=np.float64).ravel() - np.asarray(y_pred, dtype=np.float64).ravel()
    return {
        "mean": round(float(np.mean(residuals)), 5),
        "std": round(float(np.std(residuals)), 5),
        "p05": round(float(np.percentile(residuals, 5)), 5),
        "p50": round(float(np.percentile(residuals, 50)), 5),
        "p95": round(float(np.percentile(residuals, 95)), 5),
        "iqr": round(float(np.percentile(residuals, 75) - np.percentile(residuals, 25)), 5),
    }


def compute_speedup(cpu_seconds: float, gpu_seconds: float) -> float:
    """Compute safe speedup ratio T_cpu / T_gpu."""
    if gpu_seconds <= 0:
        raise ValueError(f"gpu_seconds must be positive; got {gpu_seconds}")
    return round(float(cpu_seconds) / float(gpu_seconds), 3)
