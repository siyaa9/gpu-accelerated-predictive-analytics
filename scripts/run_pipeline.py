"""End-to-end training & evaluation pipeline for all forecasting models.

Steps:
1. Download & preprocess UCI electricity demand dataset (2.07M 1-min -> hourly).
2. Engineer strictly causal lag, shifted rolling, and cyclical features.
3. Split strictly chronologically (70% / 15% / 15%), fitting scalers on train only.
4. Train Baseline, Random Forest, XGBoost (CPU & CUDA), and PyTorch LSTM (CPU & CUDA).
5. Evaluate MAE, RMSE, R², MAPE, inference latency, and residual summaries.
6. Persist trained models, test predictions Parquet, and JSON/CSV metrics.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ensure_project_dirs, load_config
from src.data_loader import load_hourly_data, prepare_datasets
from src.evaluation import compute_regression_metrics, compute_residual_summary
from src.features import build_features_from_config, chronological_split
from src.gpu_utils import cuda_sync, get_hardware_info, set_global_seed
from src.models import (
    LSTMForecaster,
    RandomForestForecaster,
    SeasonalNaiveForecaster,
    XGBoostForecaster,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("pipeline")


def _time_predict(fn, use_cuda: bool = False) -> tuple[np.ndarray, float]:
    if use_cuda:
        cuda_sync()
    t0 = time.perf_counter()
    preds = fn()
    if use_cuda:
        cuda_sync()
    return preds, time.perf_counter() - t0


def run_pipeline() -> Dict[str, Any]:
    cfg = load_config()
    set_global_seed(cfg["project"]["random_seed"])
    dirs = ensure_project_dirs(cfg)

    logger.info("Inspecting hardware capabilities...")
    hw = get_hardware_info(probe_xgb_cuda=True)
    logger.info(
        "Host: %s | CPUs=%d | RAM=%.1f GB | GPU=%s | Torch CUDA=%s | XGB CUDA=%s | cuDF=%s",
        hw.os_name,
        hw.cpu_count_logical,
        hw.ram_total_gb,
        hw.gpu_name,
        hw.cuda_available,
        hw.xgboost_cuda_available,
        hw.cudf_available,
    )

    logger.info("Step 1/4: Preparing dataset...")
    ds_info = prepare_datasets(cfg)
    df_hourly = load_hourly_data(cfg)
    logger.info("Hourly dataset loaded: %d rows (%s to %s)", len(df_hourly), df_hourly.index.min(), df_hourly.index.max())

    logger.info("Step 2/4: Building strictly causal features...")
    X, y = build_features_from_config(df_hourly, cfg)
    split_cfg = cfg["split"]
    bundle = chronological_split(
        X,
        y,
        train_ratio=split_cfg["train_ratio"],
        val_ratio=split_cfg["val_ratio"],
        test_ratio=split_cfg["test_ratio"],
        target_col=cfg["data"]["target_col"],
    )
    logger.info(
        "Split sizes — Train: %d | Val: %d | Test: %d | Features: %d",
        len(bundle.X_train),
        len(bundle.X_val),
        len(bundle.X_test),
        len(bundle.feature_names),
    )

    y_test_np = bundle.y_test.to_numpy(dtype=np.float32)
    preds_df = pd.DataFrame({"actual": y_test_np}, index=bundle.y_test.index)
    records: List[Dict[str, Any]] = []
    residuals_map: Dict[str, Dict[str, float]] = {}
    feature_importances: Dict[str, Dict[str, float]] = {}
    lstm_histories: Dict[str, Dict[str, List[float]]] = {}

    mcfg = cfg["models"]

    # 1. Seasonal Naive Baseline
    logger.info("Step 3/4: Training Seasonal Naive (24h) baseline...")
    naive = SeasonalNaiveForecaster(**mcfg["baseline"]).fit(bundle.X_train, bundle.y_train)
    p_naive, inf_s = _time_predict(lambda: naive.predict(bundle.X_test))
    name = "Seasonal Naive (24h)"
    preds_df[name] = p_naive
    metrics = compute_regression_metrics(y_test_np, p_naive)
    records.append({
        "model": name,
        "device": "CPU",
        "train_time_s": round(naive.train_time_s, 4),
        "infer_ms_per_1k": round((inf_s / len(y_test_np)) * 1e6, 3),
        **metrics,
    })
    residuals_map[name] = compute_residual_summary(y_test_np, p_naive)

    # 2. Random Forest
    logger.info("Training Random Forest (CPU, n_jobs=%s)...", mcfg["random_forest"]["n_jobs"])
    rf = RandomForestForecaster(**mcfg["random_forest"], random_state=cfg["project"]["random_seed"])
    rf.fit(bundle.X_train, bundle.y_train)
    p_rf, inf_s = _time_predict(lambda: rf.predict(bundle.X_test))
    name = "Random Forest"
    preds_df[name] = p_rf
    metrics = compute_regression_metrics(y_test_np, p_rf)
    records.append({
        "model": name,
        "device": "CPU",
        "train_time_s": round(rf.train_time_s, 4),
        "infer_ms_per_1k": round((inf_s / len(y_test_np)) * 1e6, 3),
        **metrics,
    })
    residuals_map[name] = compute_residual_summary(y_test_np, p_rf)
    feature_importances[name] = rf.feature_importance()
    rf.save(str(dirs["models_dir"] / "random_forest.joblib"))

    # 3. XGBoost (CPU)
    logger.info("Training XGBoost (CPU hist)...")
    xgb_cpu = XGBoostForecaster(device="cpu", **mcfg["xgboost"], random_state=cfg["project"]["random_seed"])
    xgb_cpu.fit(bundle.X_train, bundle.y_train, bundle.X_val, bundle.y_val)
    p_xcpu, inf_s = _time_predict(lambda: xgb_cpu.predict(bundle.X_test))
    name = "XGBoost (CPU)"
    preds_df[name] = p_xcpu
    metrics = compute_regression_metrics(y_test_np, p_xcpu)
    records.append({
        "model": name,
        "device": "CPU",
        "train_time_s": round(xgb_cpu.train_time_s, 4),
        "infer_ms_per_1k": round((inf_s / len(y_test_np)) * 1e6, 3),
        "best_iteration": xgb_cpu.best_iteration_,
        **metrics,
    })
    residuals_map[name] = compute_residual_summary(y_test_np, p_xcpu)
    feature_importances[name] = xgb_cpu.feature_importance()
    xgb_cpu.save(str(dirs["models_dir"] / "xgboost_cpu.joblib"))

    # 4. XGBoost (CUDA GPU if available)
    if hw.xgboost_cuda_available:
        logger.info("Training XGBoost (CUDA hist on %s)...", hw.gpu_name)
        xgb_gpu = XGBoostForecaster(device="cuda", **mcfg["xgboost"], random_state=cfg["project"]["random_seed"])
        xgb_gpu.fit(bundle.X_train, bundle.y_train, bundle.X_val, bundle.y_val)
        p_xgpu, inf_s = _time_predict(lambda: xgb_gpu.predict(bundle.X_test), use_cuda=True)
        name = "XGBoost (CUDA)"
        preds_df[name] = p_xgpu
        metrics = compute_regression_metrics(y_test_np, p_xgpu)
        records.append({
            "model": name,
            "device": f"CUDA ({hw.gpu_name})",
            "train_time_s": round(xgb_gpu.train_time_s, 4),
            "infer_ms_per_1k": round((inf_s / len(y_test_np)) * 1e6, 3),
            "best_iteration": xgb_gpu.best_iteration_,
            **metrics,
        })
        residuals_map[name] = compute_residual_summary(y_test_np, p_xgpu)
        feature_importances[name] = xgb_gpu.feature_importance()
        xgb_gpu.save(str(dirs["models_dir"] / "xgboost_cuda.joblib"))

    # 5. PyTorch LSTM (CUDA if available, otherwise CPU)
    lcfg = mcfg["lstm"]
    seq_len = lcfg["seq_length"]
    ctx_test = bundle.X_val.iloc[-(seq_len - 1) :].to_numpy(dtype=np.float32) if seq_len > 1 else None

    if hw.cuda_available:
        logger.info("Training PyTorch LSTM (CUDA on %s)...", hw.gpu_name)
        lstm_gpu = LSTMForecaster(
            input_size=len(bundle.feature_names),
            device="cuda",
            random_state=cfg["project"]["random_seed"],
            **lcfg,
        )
        lstm_gpu.fit(
            bundle.X_train.to_numpy(dtype=np.float32),
            bundle.y_train.to_numpy(dtype=np.float32),
            bundle.X_val.to_numpy(dtype=np.float32),
            bundle.y_val.to_numpy(dtype=np.float32),
            scaler_X=bundle.scaler_X,
            scaler_y=bundle.scaler_y,
            feature_names=bundle.feature_names,
        )
        p_lgpu, inf_s = _time_predict(
            lambda: lstm_gpu.predict(bundle.X_test.to_numpy(dtype=np.float32), context_X=ctx_test),
            use_cuda=True,
        )
        name = "PyTorch LSTM (CUDA)"
        preds_df[name] = p_lgpu
        metrics = compute_regression_metrics(y_test_np, p_lgpu)
        records.append({
            "model": name,
            "device": f"CUDA ({hw.gpu_name})",
            "train_time_s": round(lstm_gpu.train_time_s, 4),
            "infer_ms_per_1k": round((inf_s / len(y_test_np)) * 1e6, 3),
            "best_epoch": lstm_gpu.best_epoch_,
            **metrics,
        })
        residuals_map[name] = compute_residual_summary(y_test_np, p_lgpu)
        lstm_histories[name] = lstm_gpu.history_
        lstm_gpu.save(str(dirs["models_dir"] / "lstm_model.pt"))
    else:
        logger.info("Training PyTorch LSTM (CPU)...")
        lstm_cpu = LSTMForecaster(
            input_size=len(bundle.feature_names),
            device="cpu",
            random_state=cfg["project"]["random_seed"],
            **lcfg,
        )
        lstm_cpu.fit(
            bundle.X_train.to_numpy(dtype=np.float32),
            bundle.y_train.to_numpy(dtype=np.float32),
            bundle.X_val.to_numpy(dtype=np.float32),
            bundle.y_val.to_numpy(dtype=np.float32),
            scaler_X=bundle.scaler_X,
            scaler_y=bundle.scaler_y,
            feature_names=bundle.feature_names,
        )
        p_lcpu, inf_s = _time_predict(
            lambda: lstm_cpu.predict(bundle.X_test.to_numpy(dtype=np.float32), context_X=ctx_test)
        )
        name = "PyTorch LSTM (CPU)"
        preds_df[name] = p_lcpu
        metrics = compute_regression_metrics(y_test_np, p_lcpu)
        records.append({
            "model": name,
            "device": "CPU",
            "train_time_s": round(lstm_cpu.train_time_s, 4),
            "infer_ms_per_1k": round((inf_s / len(y_test_np)) * 1e6, 3),
            "best_epoch": lstm_cpu.best_epoch_,
            **metrics,
        })
        residuals_map[name] = compute_residual_summary(y_test_np, p_lcpu)
        lstm_histories[name] = lstm_cpu.history_
        lstm_cpu.save(str(dirs["models_dir"] / "lstm_model.pt"))

    # Persist evaluation artifacts
    logger.info("Step 4/4: Saving metrics, predictions, and metadata...")
    metrics_df = pd.DataFrame(records).sort_values("rmse", ascending=True)
    metrics_df.to_csv(dirs["metrics_dir"] / "model_comparison.csv", index=False)
    preds_df.to_parquet(dirs["metrics_dir"] / "test_predictions.parquet", compression="snappy")

    best_row = metrics_df.iloc[0].to_dict()
    summary = {
        "hardware": hw.to_dict(),
        "dataset_audit": ds_info["audit"],
        "split_info": {
            "train_rows": int(len(bundle.X_train)),
            "val_rows": int(len(bundle.X_val)),
            "test_rows": int(len(bundle.X_test)),
            "train_range": [str(bundle.X_train.index.min()), str(bundle.X_train.index.max())],
            "val_range": [str(bundle.X_val.index.min()), str(bundle.X_val.index.max())],
            "test_range": [str(bundle.X_test.index.min()), str(bundle.X_test.index.max())],
            "num_features": len(bundle.feature_names),
            "feature_names": bundle.feature_names,
        },
        "best_model": best_row,
        "models": metrics_df.to_dict(orient="records"),
        "residuals": residuals_map,
        "feature_importances": feature_importances,
        "lstm_histories": lstm_histories,
    }
    with (dirs["metrics_dir"] / "experiment_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== MODEL COMPARISON (CHRONOLOGICAL TEST SET) ===")
    print(metrics_df[["model", "device", "mae", "rmse", "r2", "mape_pct", "train_time_s"]].to_string(index=False))
    print(f"\nBest model by RMSE: {best_row['model']} (RMSE={best_row['rmse']:.4f} kW, R²={best_row['r2']:.4f})")
    return summary


if __name__ == "__main__":
    run_pipeline()
