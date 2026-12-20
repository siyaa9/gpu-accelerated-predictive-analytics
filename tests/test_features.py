"""Unit tests verifying causal feature engineering and zero data leakage."""

import numpy as np
import pandas as pd
import pytest

from src.dataframe_backend import (
    TORCH_CUDA_AVAILABLE,
    compute_rolling_features_pandas,
    compute_rolling_features_torch_cuda,
)
from src.features import build_supervised_features, chronological_split


def _make_hourly(n: int = 400) -> pd.DataFrame:
    idx = pd.date_range("2020-01-01", periods=n, freq="h")
    rng = np.random.default_rng(7)
    return pd.DataFrame(
        {
            "Global_active_power": (1.5 + np.sin(np.arange(n) * 2 * np.pi / 24) + rng.normal(0, 0.1, n)).astype(np.float32),
            "Global_reactive_power": rng.uniform(0.05, 0.3, n).astype(np.float32),
            "Voltage": rng.normal(240.0, 2.0, n).astype(np.float32),
            "Global_intensity": rng.uniform(2.0, 10.0, n).astype(np.float32),
            "Sub_metering_1": rng.uniform(0.0, 10.0, n).astype(np.float32),
            "Sub_metering_2": rng.uniform(0.0, 10.0, n).astype(np.float32),
            "Sub_metering_3": rng.uniform(0.0, 15.0, n).astype(np.float32),
        },
        index=idx,
    )


def test_zero_future_leakage():
    """Perturbing y[t] and future values MUST NOT alter features X[t]."""
    df1 = _make_hourly(400)
    df2 = df1.copy()
    cutoff = 250
    df2.iloc[cutoff:, df2.columns.get_loc("Global_active_power")] += 999.0
    df2.iloc[cutoff:, df2.columns.get_loc("Voltage")] -= 50.0

    X1, _ = build_supervised_features(df1, drop_na=False)
    X2, _ = build_supervised_features(df2, drop_na=False)

    # Row at `cutoff` must be bit-identical because every lag/rolling uses shift >= 1
    pd.testing.assert_series_equal(X1.iloc[cutoff], X2.iloc[cutoff])


def test_rejects_zero_lag():
    df = _make_hourly(250)
    with pytest.raises(ValueError, match="Lag must be >= 1"):
        build_supervised_features(df, lags=(0, 1, 24))


def test_chronological_split_ordering():
    df = _make_hourly(400)
    X, y = build_supervised_features(df)
    bundle = chronological_split(X, y, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)
    assert bundle.X_train.index.max() < bundle.X_val.index.min()
    assert bundle.X_val.index.max() < bundle.X_test.index.min()
    assert len(bundle.X_train) + len(bundle.X_val) + len(bundle.X_test) == len(X)


@pytest.mark.skipif(not TORCH_CUDA_AVAILABLE, reason="PyTorch CUDA GPU not available")
def test_torch_cuda_rolling_matches_pandas():
    """Verify GPU prefix-sum & pooling kernels match CPU Pandas numerically."""
    rng = np.random.default_rng(123)
    vals = rng.uniform(0.1, 10.0, size=5000).astype(np.float32)
    cpu_f = compute_rolling_features_pandas(vals, windows=(6, 24, 168), lags=(1, 2, 24, 168))
    gpu_f = compute_rolling_features_torch_cuda(vals, windows=(6, 24, 168), lags=(1, 2, 24, 168))

    for k in cpu_f:
        np.testing.assert_allclose(gpu_f[k], cpu_f[k], rtol=1e-3, atol=1e-3, equal_nan=True)
