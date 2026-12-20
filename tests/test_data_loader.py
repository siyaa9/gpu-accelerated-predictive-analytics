"""Unit tests for data validation and resampling."""

import numpy as np
import pandas as pd
import pytest

from src.data_loader import NUMERIC_COLUMNS, resample_hourly, validate_power_dataframe


def _make_sample_df(n: int = 120) -> pd.DataFrame:
    idx = pd.date_range("2020-01-01", periods=n, freq="min")
    rng = np.random.default_rng(0)
    data = {
        "Global_active_power": rng.uniform(0.3, 4.0, size=n).astype(np.float32),
        "Global_reactive_power": rng.uniform(0.0, 0.5, size=n).astype(np.float32),
        "Voltage": rng.uniform(235.0, 245.0, size=n).astype(np.float32),
        "Global_intensity": rng.uniform(1.0, 18.0, size=n).astype(np.float32),
        "Sub_metering_1": rng.uniform(0.0, 20.0, size=n).astype(np.float32),
        "Sub_metering_2": rng.uniform(0.0, 20.0, size=n).astype(np.float32),
        "Sub_metering_3": rng.uniform(0.0, 20.0, size=n).astype(np.float32),
        "Sub_metering_other": rng.uniform(0.0, 10.0, size=n).astype(np.float32),
    }
    return pd.DataFrame(data, index=idx)


def test_validate_passes_valid_df():
    df = _make_sample_df()
    validate_power_dataframe(df)


def test_validate_rejects_missing_column():
    df = _make_sample_df().drop(columns=[NUMERIC_COLUMNS[0]])
    with pytest.raises(ValueError, match="missing required columns"):
        validate_power_dataframe(df)


def test_validate_rejects_negative_power():
    df = _make_sample_df()
    df.iloc[5, df.columns.get_loc("Global_active_power")] = -1.5
    with pytest.raises(ValueError, match="negative values"):
        validate_power_dataframe(df)


def test_resample_hourly_shapes_and_means():
    df = _make_sample_df(n=180)
    hourly = resample_hourly(df, freq="h")
    assert len(hourly) == 3
    np.testing.assert_allclose(
        hourly["Global_active_power"].iloc[0],
        df["Global_active_power"].iloc[:60].mean(),
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        hourly["Sub_metering_1"].iloc[0],
        df["Sub_metering_1"].iloc[:60].sum(),
        rtol=1e-5,
    )
