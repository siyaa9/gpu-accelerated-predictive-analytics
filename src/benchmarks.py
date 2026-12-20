"""Real multi-scale CPU vs NVIDIA GPU benchmarking suite.

Measures:
1. Data Processing / Rolling Feature Engineering:
   - CPU Pandas vs GPU PyTorch CUDA kernels (plus RAPIDS cuDF when installed)
2. XGBoost Training & Inference Scaling:
   - CPU `tree_method='hist', device='cpu'` vs GPU `device='cuda'`
3. PyTorch LSTM Training & Inference Throughput:
   - CPU vs GPU across configurable batch sizes with warmup & CUDA sync barriers
4. Memory Footprint & NVML GPU Utilization Traces

All numbers are strictly measured from live execution — zero synthetic placeholders.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
import xgboost as xgb
from torch.utils.data import DataLoader, TensorDataset

from src.config import ensure_project_dirs, load_config
from src.data_loader import load_minute_data
from src.dataframe_backend import (
    CUDF_AVAILABLE,
    TORCH_CUDA_AVAILABLE,
    compute_rolling_features_cudf,
    compute_rolling_features_pandas,
    compute_rolling_features_torch_cuda,
)
from src.evaluation import compute_speedup
from src.gpu_utils import (
    cuda_sync,
    get_hardware_info,
    set_global_seed,
    time_callable,
)
from src.models.lstm_model import LSTMNet

logger = logging.getLogger(__name__)


def _build_minute_feature_matrix(df_min_values: np.ndarray, n_rows: int) -> tuple[np.ndarray, np.ndarray]:
    """Construct clean float32 feature matrix & target directly from real 1-min telemetry."""
    raw = df_min_values[:n_rows].astype(np.float32)
    target = raw[168:, 0]
    # Real lagged + exogenous features (12 features)
    X = np.column_stack(
        [
            raw[167:-1, 0],  # lag 1
            raw[166:-2, 0],  # lag 2
            raw[163:-5, 0],  # lag 5
            raw[158:-10, 0],  # lag 10
            raw[138:-30, 0],  # lag 30
            raw[108:-60, 0],  # lag 60
            raw[0:-168, 0],  # lag 168
            raw[167:-1, 1],  # reactive power lag 1
            raw[167:-1, 2],  # voltage lag 1
            raw[167:-1, 3],  # intensity lag 1
            raw[167:-1, 4],  # sub metering 1 lag 1
            raw[167:-1, 6],  # sub metering 3 lag 1
        ]
    ).astype(np.float32)
    return X, target


def benchmark_dataframe_ops(
    series_values: np.ndarray,
    scales: List[int],
    warmup: int = 1,
    repeats: int = 3,
) -> List[Dict[str, Any]]:
    """Benchmark causal lag + rolling feature pipeline across row scales."""
    results: List[Dict[str, Any]] = []
    max_len = len(series_values)
    windows = (6, 24, 168)
    lags = (1, 2, 3, 6, 12, 24, 48, 168)

    for scale in scales:
        n = min(int(scale), max_len)
        chunk = np.ascontiguousarray(series_values[:n], dtype=np.float32)
        logger.info("DataFrame benchmark scale=%d rows", n)

        cpu_stats = time_callable(
            lambda: compute_rolling_features_pandas(chunk, windows=windows, lags=lags),
            warmup=warmup,
            repeats=repeats,
            use_cuda=False,
        )

        row: Dict[str, Any] = {
            "rows": n,
            "cpu_pandas_mean_s": cpu_stats["mean_s"],
            "cpu_pandas_std_s": cpu_stats["std_s"],
            "cpu_ram_delta_mb": cpu_stats["ram_delta_mb"],
            "gpu_torch_mean_s": None,
            "gpu_torch_std_s": None,
            "gpu_torch_speedup": None,
            "gpu_torch_peak_vram_mb": None,
            "gpu_torch_mean_util_pct": None,
            "gpu_torch_peak_util_pct": None,
            "gpu_cudf_mean_s": None,
            "gpu_cudf_std_s": None,
            "gpu_cudf_speedup": None,
            "gpu_cudf_nvml_peak_vram_mb": None,
        }

        if TORCH_CUDA_AVAILABLE:
            gpu_stats = time_callable(
                lambda: compute_rolling_features_torch_cuda(
                    chunk, windows=windows, lags=lags, return_to_cpu=True
                ),
                warmup=warmup,
                repeats=repeats,
                use_cuda=True,
            )
            row["gpu_torch_mean_s"] = gpu_stats["mean_s"]
            row["gpu_torch_std_s"] = gpu_stats["std_s"]
            row["gpu_torch_speedup"] = compute_speedup(cpu_stats["mean_s"], gpu_stats["mean_s"])
            row["gpu_torch_peak_vram_mb"] = gpu_stats["peak_vram_torch_mb"]
            row["gpu_torch_mean_util_pct"] = gpu_stats["nvml_mean_util_pct"]
            row["gpu_torch_peak_util_pct"] = gpu_stats["nvml_peak_util_pct"]

        if CUDF_AVAILABLE:
            cudf_stats = time_callable(
                lambda: compute_rolling_features_cudf(chunk, windows=windows, lags=lags),
                warmup=warmup,
                repeats=repeats,
                use_cuda=True,
            )
            row["gpu_cudf_mean_s"] = cudf_stats["mean_s"]
            row["gpu_cudf_std_s"] = cudf_stats["std_s"]
            row["gpu_cudf_speedup"] = compute_speedup(cpu_stats["mean_s"], cudf_stats["mean_s"])
            row["gpu_cudf_nvml_peak_vram_mb"] = cudf_stats["nvml_peak_vram_mb"]

        results.append(row)

    return results


def benchmark_xgboost(
    df_min_values: np.ndarray,
    scales: List[int],
    num_boost_round: int = 150,
    xgb_cuda_available: bool = False,
    warmup: int = 1,
    repeats: int = 2,
) -> Dict[str, Any]:
    """Benchmark XGBoost histogram training & inference on CPU vs CUDA across scales."""
    results: List[Dict[str, Any]] = []
    sample_trace: Dict[str, Any] = {}
    max_len = len(df_min_values)

    for scale in scales:
        n = min(int(scale), max_len)
        X, y = _build_minute_feature_matrix(df_min_values, n)
        split = int(len(X) * 0.8)
        X_tr, y_tr = X[:split], y[:split]
        X_te = X[split:]

        logger.info("XGBoost benchmark scale=%d (train=%d, test=%d)", len(X), len(X_tr), len(X_te))

        def run_cpu_train():
            dtr = xgb.DMatrix(X_tr, label=y_tr)
            return xgb.train(
                {
                    "tree_method": "hist",
                    "device": "cpu",
                    "max_depth": 6,
                    "learning_rate": 0.08,
                    "subsample": 0.8,
                    "colsample_bytree": 0.8,
                    "objective": "reg:squarederror",
                    "seed": 42,
                },
                dtr,
                num_boost_round=num_boost_round,
            )

        cpu_stats = time_callable(run_cpu_train, warmup=warmup, repeats=repeats, use_cuda=False)
        cpu_model = cpu_stats["output"]
        dte_cpu = xgb.DMatrix(X_te)
        cpu_inf = time_callable(lambda: cpu_model.predict(dte_cpu), warmup=1, repeats=3, use_cuda=False)

        row: Dict[str, Any] = {
            "rows": int(len(X)),
            "train_rows": int(len(X_tr)),
            "test_rows": int(len(X_te)),
            "cpu_train_mean_s": cpu_stats["mean_s"],
            "cpu_train_std_s": cpu_stats["std_s"],
            "cpu_infer_ms": round(cpu_inf["mean_s"] * 1000.0, 3),
            "cpu_ram_delta_mb": cpu_stats["ram_delta_mb"],
            "gpu_train_mean_s": None,
            "gpu_train_std_s": None,
            "gpu_infer_ms": None,
            "train_speedup": None,
            "infer_speedup": None,
            "nvml_mean_util_pct": None,
            "nvml_peak_util_pct": None,
            "nvml_peak_vram_mb": None,
        }

        if xgb_cuda_available:
            def run_gpu_train():
                dtr = xgb.DMatrix(X_tr, label=y_tr)
                return xgb.train(
                    {
                        "tree_method": "hist",
                        "device": "cuda",
                        "max_depth": 6,
                        "learning_rate": 0.08,
                        "subsample": 0.8,
                        "colsample_bytree": 0.8,
                        "objective": "reg:squarederror",
                        "seed": 42,
                    },
                    dtr,
                    num_boost_round=num_boost_round,
                )

            gpu_stats = time_callable(run_gpu_train, warmup=warmup, repeats=repeats, use_cuda=True)
            gpu_model = gpu_stats["output"]
            gpu_model.set_param({"device": "cuda"})
            dte_gpu = xgb.DMatrix(X_te)
            gpu_inf = time_callable(
                lambda: gpu_model.predict(dte_gpu), warmup=1, repeats=3, use_cuda=True
            )
            del dte_gpu
            torch.cuda.empty_cache()

            row["gpu_train_mean_s"] = gpu_stats["mean_s"]
            row["gpu_train_std_s"] = gpu_stats["std_s"]
            row["gpu_infer_ms"] = round(gpu_inf["mean_s"] * 1000.0, 3)
            row["train_speedup"] = compute_speedup(cpu_stats["mean_s"], gpu_stats["mean_s"])
            row["infer_speedup"] = compute_speedup(cpu_inf["mean_s"], gpu_inf["mean_s"])
            row["nvml_mean_util_pct"] = gpu_stats["nvml_mean_util_pct"]
            row["nvml_peak_util_pct"] = gpu_stats["nvml_peak_util_pct"]
            row["nvml_peak_vram_mb"] = gpu_stats["nvml_peak_vram_mb"]
            sample_trace = gpu_stats["nvml_trace"]

        results.append(row)

    return {"scales": results, "nvml_trace_largest_scale": sample_trace}


def benchmark_lstm(
    samples: int = 30000,
    seq_len: int = 48,
    n_features: int = 12,
    hidden_size: int = 128,
    num_layers: int = 2,
    batch_sizes: List[int] | None = None,
    epochs: int = 3,
) -> Dict[str, Any]:
    """Benchmark PyTorch LSTM training & inference on CPU vs CUDA across batch sizes."""
    batch_sizes = batch_sizes or [64, 128, 256]
    set_global_seed(42)
    rng = np.random.default_rng(42)
    X_syn = rng.normal(size=(samples, seq_len, n_features)).astype(np.float32)
    y_syn = rng.normal(size=(samples,)).astype(np.float32)
    dataset = TensorDataset(torch.from_numpy(X_syn), torch.from_numpy(y_syn))

    results: List[Dict[str, Any]] = []
    sample_trace: Dict[str, Any] = {}

    for bs in batch_sizes:
        logger.info("LSTM benchmark batch_size=%d hidden=%d layers=%d", bs, hidden_size, num_layers)

        def run_device_train(device_str: str) -> None:
            dev = torch.device(device_str)
            use_cuda = device_str == "cuda"
            loader = DataLoader(dataset, batch_size=bs, shuffle=False, drop_last=True)
            model = LSTMNet(n_features, hidden_size=hidden_size, num_layers=num_layers, dropout=0.1).to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            loss_fn = nn.MSELoss()
            model.train()
            for _ in range(epochs):
                for xb, yb in loader:
                    xb = xb.to(dev, non_blocking=use_cuda)
                    yb = yb.to(dev, non_blocking=use_cuda)
                    opt.zero_grad(set_to_none=True)
                    loss = loss_fn(model(xb), yb)
                    loss.backward()
                    opt.step()
            if use_cuda:
                cuda_sync()

        def run_device_infer(device_str: str) -> None:
            dev = torch.device(device_str)
            use_cuda = device_str == "cuda"
            loader = DataLoader(dataset, batch_size=bs * 2, shuffle=False)
            model = LSTMNet(n_features, hidden_size=hidden_size, num_layers=num_layers, dropout=0.0).to(dev)
            model.eval()
            with torch.no_grad():
                for xb, _ in loader:
                    _ = model(xb.to(dev, non_blocking=use_cuda))
            if use_cuda:
                cuda_sync()

        cpu_tr = time_callable(lambda: run_device_train("cpu"), warmup=0, repeats=1, use_cuda=False)
        cpu_inf = time_callable(lambda: run_device_infer("cpu"), warmup=0, repeats=2, use_cuda=False)

        row: Dict[str, Any] = {
            "batch_size": bs,
            "samples": samples,
            "seq_len": seq_len,
            "hidden_size": hidden_size,
            "epochs": epochs,
            "cpu_train_s": cpu_tr["mean_s"],
            "cpu_infer_ms": round(cpu_inf["mean_s"] * 1000.0, 2),
            "cpu_throughput_samples_s": round((samples * epochs) / max(1e-6, cpu_tr["mean_s"]), 1),
            "gpu_train_s": None,
            "gpu_infer_ms": None,
            "gpu_throughput_samples_s": None,
            "train_speedup": None,
            "infer_speedup": None,
            "peak_vram_torch_mb": None,
            "nvml_mean_util_pct": None,
            "nvml_peak_util_pct": None,
        }

        if TORCH_CUDA_AVAILABLE:
            gpu_tr = time_callable(lambda: run_device_train("cuda"), warmup=1, repeats=2, use_cuda=True)
            gpu_inf = time_callable(lambda: run_device_infer("cuda"), warmup=1, repeats=3, use_cuda=True)
            row["gpu_train_s"] = gpu_tr["mean_s"]
            row["gpu_infer_ms"] = round(gpu_inf["mean_s"] * 1000.0, 2)
            row["gpu_throughput_samples_s"] = round((samples * epochs) / max(1e-6, gpu_tr["mean_s"]), 1)
            row["train_speedup"] = compute_speedup(cpu_tr["mean_s"], gpu_tr["mean_s"])
            row["infer_speedup"] = compute_speedup(cpu_inf["mean_s"], gpu_inf["mean_s"])
            row["peak_vram_torch_mb"] = gpu_tr["peak_vram_torch_mb"]
            row["nvml_mean_util_pct"] = gpu_tr["nvml_mean_util_pct"]
            row["nvml_peak_util_pct"] = gpu_tr["nvml_peak_util_pct"]
            sample_trace = gpu_tr["nvml_trace"]

        results.append(row)

    return {"batch_sizes": results, "nvml_trace_largest_batch": sample_trace}


def run_full_benchmark_suite(cfg: Dict[str, Any] | None = None, output_name: str = "benchmark_results.json") -> Dict[str, Any]:
    """Execute all CPU vs GPU benchmarks and persist JSON artifact."""
    cfg = cfg or load_config()
    dirs = ensure_project_dirs(cfg)
    bcfg = cfg["benchmarks"]

    hw = get_hardware_info(probe_xgb_cuda=True)
    logger.info("Detected hardware: GPU=%s CUDA=%s XGB_CUDA=%s cuDF=%s",
                hw.gpu_name, hw.cuda_available, hw.xgboost_cuda_available, hw.cudf_available)

    df_min = load_minute_data(cfg)
    cols = [
        "Global_active_power",
        "Global_reactive_power",
        "Voltage",
        "Global_intensity",
        "Sub_metering_1",
        "Sub_metering_2",
        "Sub_metering_3",
    ]
    mat = df_min[cols].to_numpy(dtype=np.float32)

    df_bench = benchmark_dataframe_ops(
        series_values=mat[:, 0],
        scales=bcfg["dataframe_scales"],
        warmup=bcfg["warmup_runs"],
        repeats=bcfg["repeats"],
    )

    xgb_bench = benchmark_xgboost(
        df_min_values=mat,
        scales=bcfg["xgboost_scales"],
        num_boost_round=bcfg["xgboost_rounds"],
        xgb_cuda_available=hw.xgboost_cuda_available,
        warmup=bcfg["warmup_runs"],
        repeats=2,
    )

    lstm_bench = benchmark_lstm(
        samples=bcfg["lstm_samples"],
        seq_len=bcfg["lstm_seq_len"],
        n_features=12,
        hidden_size=bcfg["lstm_hidden_size"],
        num_layers=bcfg["lstm_num_layers"],
        batch_sizes=bcfg["lstm_batch_sizes"],
        epochs=bcfg["lstm_epochs"],
    )

    bundle: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment_label": hw.gpu_name or "CPU-Only Host",
        "hardware": hw.to_dict(),
        "dataframe_benchmark": df_bench,
        "xgboost_benchmark": xgb_bench,
        "lstm_benchmark": lstm_bench,
    }

    out_path = dirs["benchmarks_dir"] / output_name
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=2)
    logger.info("Saved benchmark results to %s", out_path)
    return bundle
