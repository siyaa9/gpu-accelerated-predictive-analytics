"""Unit tests for regression metrics and speedup helpers."""

import numpy as np
import pytest

from src.evaluation import compute_regression_metrics, compute_residual_summary, compute_speedup


def test_perfect_predictions():
    y = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    m = compute_regression_metrics(y, y)
    assert m["mae"] == 0.0
    assert m["rmse"] == 0.0
    assert m["r2"] == 1.0
    assert m["mape_pct"] == 0.0


def test_residual_summary():
    yt = np.array([1.0, 2.0, 3.0, 4.0])
    yp = np.array([1.5, 1.5, 3.0, 3.5])
    rs = compute_residual_summary(yt, yp)
    assert abs(rs["mean"] - 0.125) < 1e-4


def test_speedup():
    assert compute_speedup(10.0, 2.5) == 4.0
    with pytest.raises(ValueError):
        compute_speedup(10.0, 0.0)
