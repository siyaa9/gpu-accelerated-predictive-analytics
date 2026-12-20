"""Scikit-learn Random Forest time-series regressor."""

from __future__ import annotations

import time
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor


class RandomForestForecaster:
    """Wrapper around RandomForestRegressor with timing and feature importance."""

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int = 16,
        min_samples_leaf: int = 4,
        n_jobs: int = -1,
        random_state: int = 42,
    ):
        self.params = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "min_samples_leaf": min_samples_leaf,
            "n_jobs": n_jobs,
            "random_state": random_state,
        }
        self.model = RandomForestRegressor(**self.params)
        self.feature_names_: List[str] = []
        self.train_time_s: float = 0.0

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "RandomForestForecaster":
        self.feature_names_ = list(X_train.columns)
        t0 = time.perf_counter()
        self.model.fit(
            X_train.to_numpy(dtype=np.float32),
            y_train.to_numpy(dtype=np.float32),
        )
        self.train_time_s = time.perf_counter() - t0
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
        joblib.dump(self, path, compress=3)

    @classmethod
    def load(cls, path: str) -> "RandomForestForecaster":
        return joblib.load(path)
