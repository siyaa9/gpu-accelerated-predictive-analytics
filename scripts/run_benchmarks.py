"""Standalone runner for the real CPU vs GPU multi-scale benchmark suite."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.benchmarks import run_full_benchmark_suite

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")


def main() -> None:
    bundle = run_full_benchmark_suite()
    print("\n=== HARDWARE ===")
    hw = bundle["hardware"]
    print(f"GPU: {hw['gpu_name']} | VRAM: {hw['gpu_vram_total_mb']} MiB | CUDA: {hw['cuda_version']}")
    print(f"XGBoost CUDA: {hw['xgboost_cuda_available']} | RAPIDS cuDF: {hw['cudf_available']}")

    print("\n=== DATAFRAME / ROLLING FEATURES ===")
    for r in bundle["dataframe_benchmark"]:
        print(
            f"  {r['rows']:>9,} rows | Pandas: {r['cpu_pandas_mean_s']:.4f}s | "
            f"Torch CUDA: {r['gpu_torch_mean_s']}s ({r['gpu_torch_speedup']}x) | "
            f"cuDF: {r['gpu_cudf_mean_s']}s ({r['gpu_cudf_speedup']}x)"
        )

    print("\n=== XGBOOST HISTOGRAM TRAINING ===")
    for r in bundle["xgboost_benchmark"]["scales"]:
        print(
            f"  {r['rows']:>9,} rows | CPU: {r['cpu_train_mean_s']:.4f}s | "
            f"CUDA: {r['gpu_train_mean_s']}s ({r['train_speedup']}x) | "
            f"Infer CPU/GPU: {r['cpu_infer_ms']}ms / {r['gpu_infer_ms']}ms ({r['infer_speedup']}x)"
        )

    print("\n=== PYTORCH LSTM TRAINING ===")
    for r in bundle["lstm_benchmark"]["batch_sizes"]:
        print(
            f"  bs={r['batch_size']:<3} | CPU: {r['cpu_train_s']:.3f}s | "
            f"CUDA: {r['gpu_train_s']}s ({r['train_speedup']}x) | "
            f"VRAM: {r['peak_vram_torch_mb']} MiB"
        )


if __name__ == "__main__":
    main()
