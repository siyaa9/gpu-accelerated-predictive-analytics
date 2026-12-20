"""Zero-leakage time-series feature engineering and chronological splitting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


@dataclass
class SplitBundle:
    """Strict chronological train / validation / test split with fit-on-train scaler."""

    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    feature_names: List[str]
    target_col: str
    scaler_X: StandardScaler
    scaler_y: StandardScaler


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add cyclical calendar encodings and weekend indicator."""
    out = pd.DataFrame(index=df.index)
    idx = df.index
    hour = idx.hour.to_numpy(dtype=np.float32)
    dow = idx.dayofweek.to_numpy(dtype=np.float32)
    doy = idx.dayofyear.to_numpy(dtype=np.float32)
    month = idx.month.to_numpy(dtype=np.float32)

    out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    out["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    out["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)
    out["month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
    out["month_cos"] = np.cos(2.0 * np.pi * month / 12.0)
    out["is_weekend"] = (dow >= 5).astype(np.float32)
    return out


def build_supervised_features(
    df: pd.DataFrame,
    target_col: str = "Global_active_power",
    lags: Sequence[int] = (1, 2, 3, 6, 12, 24, 48, 168),
    rolling_windows: Sequence[int] = (6, 24, 168),
    exog_cols: Sequence[str] = (
        "Global_reactive_power",
        "Voltage",
        "Global_intensity",
        "Sub_metering_1",
        "Sub_metering_2",
        "Sub_metering_3",
    ),
    exog_lags: Sequence[int] = (1, 24),
    drop_na: bool = True,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Build strictly causal tabular features for forecasting y[t] from history <= t-1.

    Every rolling statistic is computed on `series.shift(1)`, ensuring zero target
    leakage from the current or future timesteps.
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame.")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("DataFrame must have a DatetimeIndex.")

    parts: List[pd.DataFrame] = [add_calendar_features(df)]
    target = df[target_col].astype(np.float32)
    shifted_target = target.shift(1)

    lag_dict: Dict[str, pd.Series] = {}
    for lag in lags:
        if lag < 1:
            raise ValueError(f"Lag must be >= 1 to prevent leakage; got {lag}.")
        lag_dict[f"target_lag_{lag}"] = target.shift(lag)

    # Momentum / difference features (strictly causal)
    if 1 in lags and 24 in lags:
        lag_dict["target_diff_1_24"] = lag_dict["target_lag_1"] - lag_dict["target_lag_24"]
    if 1 in lags and 2 in lags:
        lag_dict["target_diff_1_2"] = lag_dict["target_lag_1"] - lag_dict["target_lag_2"]

    for w in rolling_windows:
        if w < 2:
            raise ValueError(f"Rolling window must be >= 2; got {w}.")
        roll = shifted_target.rolling(window=w, min_periods=w)
        lag_dict[f"target_roll_mean_{w}"] = roll.mean()
        lag_dict[f"target_roll_std_{w}"] = roll.std()
        lag_dict[f"target_roll_min_{w}"] = roll.min()
        lag_dict[f"target_roll_max_{w}"] = roll.max()

    for col in exog_cols:
        if col in df.columns:
            s_ex = df[col].astype(np.float32)
            for lag in exog_lags:
                if lag < 1:
                    raise ValueError(f"Exogenous lag must be >= 1; got {lag}.")
                lag_dict[f"{col}_lag_{lag}"] = s_ex.shift(lag)

    parts.append(pd.DataFrame(lag_dict, index=df.index))
    X = pd.concat(parts, axis=1).astype(np.float32)
    y = target.copy()

    if drop_na:
        valid_mask = X.notna().all(axis=1) & y.notna()
        X = X.loc[valid_mask]
        y = y.loc[valid_mask]

    return X, y


def build_features_from_config(
    df: pd.DataFrame, cfg: Dict[str, Any]
) -> Tuple[pd.DataFrame, pd.Series]:
    """Convenience wrapper using YAML config parameters."""
    fcfg = cfg["features"]
    return build_supervised_features(
        df=df,
        target_col=cfg["data"]["target_col"],
        lags=fcfg["lags"],
        rolling_windows=fcfg["rolling_windows"],
        exog_cols=fcfg.get("exog_cols", []),
        exog_lags=fcfg.get("exog_lags", [1, 24]),
    )


def chronological_split(
    X: pd.DataFrame,
    y: pd.Series,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    target_col: str = "Global_active_power",
) -> SplitBundle:
    """Split time-series strictly chronologically and fit scalers on train split only."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0.")
    if len(X) != len(y):
        raise ValueError("X and y must have identical lengths.")
    if len(X) < 100:
        raise ValueError("Dataset too small for train/val/test chronological split.")

    n = len(X)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    X_train, y_train = X.iloc[:train_end].copy(), y.iloc[:train_end].copy()
    X_val, y_val = X.iloc[train_end:val_end].copy(), y.iloc[train_end:val_end].copy()
    X_test, y_test = X.iloc[val_end:].copy(), y.iloc[val_end:].copy()

    scaler_X = StandardScaler().fit(X_train.to_numpy(dtype=np.float32))
    scaler_y = StandardScaler().fit(y_train.to_numpy(dtype=np.float32).reshape(-1, 1))

    return SplitBundle(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        feature_names=list(X.columns),
        target_col=target_col,
        scaler_X=scaler_X,
        scaler_y=scaler_y,
    )
