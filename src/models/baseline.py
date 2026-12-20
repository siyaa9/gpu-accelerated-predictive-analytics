"""Seasonal naive persistence baseline (y_hat[t] = y[t - seasonal_period])."""

from __future__ import annotations

import time
from typing import Any, Dict

import numpy as np
import pandas as pd


class SeasonalNaiveForecaster:
    """Predicts each timestep using the value observed `seasonal_period` steps earlier."""

    def __init__(self, seasonal_period: int = 24):
        if seasonal_period < 1:
            raise ValueError("seasonal_period must be >= 1.")
        self.seasonal_period = seasonal_period
        self.train_time_s: float = 0.0
        self.last_fallback_: float = 0.0

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "SeasonalNaiveForecaster":
        t0 = time.perf_counter()
        self.last_fallback_ = float(y_train.mean())
        self.train_time_s = time.perf_counter() - t0
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        col = f"target_lag_{self.seasonal_period}"
        if col in X.columns:
            return X[col].to_numpy(dtype=np.float32)
        if "target_lag_1" in X.columns:
            return X["target_lag_1"].to_numpy(dtype=np.float32)
        return np.full(len(X), self.last_fallback_, dtype=np.float32)

    def get_params(self) -> Dict[str, Any]:
        return {"seasonal_period": self.seasonal_period}
