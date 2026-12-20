"""Smoke tests for all forecasting model wrappers."""

import numpy as np
import pandas as pd

from src.features import build_supervised_features, chronological_split
from src.models import (
    LSTMForecaster,
    RandomForestForecaster,
    SeasonalNaiveForecaster,
    XGBoostForecaster,
    build_sequences,
)


def _toy_bundle():
    idx = pd.date_range("2020-01-01", periods=500, freq="h")
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {
            "Global_active_power": (2.0 + np.sin(np.arange(500) * 2 * np.pi / 24) + rng.normal(0, 0.15, 500)).astype(np.float32),
            "Voltage": rng.normal(240.0, 1.5, 500).astype(np.float32),
        },
        index=idx,
    )
    X, y = build_supervised_features(
        df,
        lags=(1, 2, 24),
        rolling_windows=(6, 24),
        exog_cols=("Voltage",),
        exog_lags=(1,),
    )
    return chronological_split(X, y)


def test_naive_rf_xgb_smoke():
    b = _toy_bundle()
    naive = SeasonalNaiveForecaster(24).fit(b.X_train, b.y_train)
    assert len(naive.predict(b.X_test)) == len(b.y_test)

    rf = RandomForestForecaster(n_estimators=15, max_depth=6, n_jobs=1).fit(b.X_train, b.y_train)
    assert len(rf.predict(b.X_test)) == len(b.y_test)
    assert len(rf.feature_importance()) == len(b.feature_names)

    xgb_m = XGBoostForecaster(device="cpu", n_estimators=20, max_depth=3, early_stopping_rounds=5)
    xgb_m.fit(b.X_train, b.y_train, b.X_val, b.y_val)
    assert len(xgb_m.predict(b.X_test)) == len(b.y_test)


def test_lstm_sequence_alignment_and_smoke():
    X = np.arange(20, dtype=np.float32).reshape(10, 2)
    y = np.arange(10, dtype=np.float32)
    ctx = np.zeros((3, 2), dtype=np.float32)
    X_seq, y_seq = build_sequences(X, y, seq_length=4, context_X=ctx)
    assert X_seq.shape == (10, 4, 2)
    assert y_seq.shape == (10,)

    b = _toy_bundle()
    lstm = LSTMForecaster(
        input_size=len(b.feature_names),
        seq_length=12,
        hidden_size=16,
        num_layers=1,
        dropout=0.0,
        batch_size=32,
        epochs=2,
        device="cpu",
    )
    lstm.fit(
        b.X_train.to_numpy(dtype=np.float32),
        b.y_train.to_numpy(dtype=np.float32),
        b.X_val.to_numpy(dtype=np.float32),
        b.y_val.to_numpy(dtype=np.float32),
        scaler_X=b.scaler_X,
        scaler_y=b.scaler_y,
        feature_names=b.feature_names,
    )
    ctx_test = b.X_val.iloc[-11:].to_numpy(dtype=np.float32)
    preds = lstm.predict(b.X_test.to_numpy(dtype=np.float32), context_X=ctx_test)
    assert len(preds) == len(b.y_test)
    assert np.isfinite(preds).all()
