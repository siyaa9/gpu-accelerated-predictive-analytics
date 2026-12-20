"""Export high-resolution Matplotlib PNG figures for README documentation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ensure_project_dirs, load_config

NV_GREEN = "#76B900"
CYAN = "#00D4FF"
AMBER = "#FFB020"
CORAL = "#FF5C77"
BG = "#0B0F14"
CARD = "#121821"
TEXT = "#E6EDF3"
MUTED = "#94A3B8"
GRID = "#1F2A38"


def style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(CARD)
    ax.tick_params(colors=MUTED, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.grid(color=GRID, linestyle="--", linewidth=0.6, alpha=0.8)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.title.set_color(TEXT)


def main() -> None:
    cfg = load_config()
    dirs = ensure_project_dirs(cfg)
    fig_dir = dirs["figures_dir"]

    plt.rcParams.update({"figure.facecolor": BG, "savefig.facecolor": BG, "font.family": "DejaVu Sans"})

    # 1. Model comparison chart
    metrics_csv = dirs["metrics_dir"] / "model_comparison.csv"
    preds_pq = dirs["metrics_dir"] / "test_predictions.parquet"
    if metrics_csv.exists():
        mdf = pd.read_csv(metrics_csv).sort_values("rmse", ascending=True)
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=180)
        for ax, col, label, color in zip(
            axes,
            ["rmse", "mae", "r2"],
            ["RMSE (kW) — Lower Better", "MAE (kW) — Lower Better", "R² Score — Higher Better"],
            [NV_GREEN, CYAN, AMBER],
        ):
            style_ax(ax)
            y = np.arange(len(mdf))
            vals = mdf[col].values
            bars = ax.barh(y, vals, color=color, alpha=0.9, height=0.6)
            ax.set_yticks(y)
            ax.set_yticklabels(mdf["model"].values, color=TEXT, fontsize=8.5)
            ax.invert_yaxis()
            ax.set_title(label, fontsize=10.5, fontweight="bold", pad=10)
            vmax = float(max(vals))
            vmin = float(min(vals))
            ax.set_xlim(min(0.0, vmin * 1.25), vmax * 1.22)
            for bar, v in zip(bars, vals):
                offset = vmax * 0.02
                x_pos = v + offset if v >= 0 else offset
                ax.text(x_pos, bar.get_y() + bar.get_height() / 2, f"{v:.4f}",
                        va="center", color=TEXT, fontsize=8)
        fig.suptitle("Forecasting Model Comparison (Chronological Test Set)", color=TEXT, fontsize=13, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        fig.savefig(fig_dir / "model_comparison.png", dpi=180)
        plt.close(fig)

    # 2. Forecast overlay chart (1 week window)
    if preds_pq.exists():
        pdf = pd.read_parquet(preds_pq)
        win = pdf.iloc[:168]
        fig, ax = plt.subplots(figsize=(12.5, 4.4), dpi=180)
        style_ax(ax)
        ax.plot(win.index, win["actual"], color="#F8FAFC", lw=1.9, label="Actual Demand")
        for col, color in [
            ("XGBoost (CUDA)", NV_GREEN),
            ("XGBoost (CPU)", CYAN),
            ("PyTorch LSTM (CUDA)", "#A78BFA"),
            ("PyTorch LSTM (CPU)", "#A78BFA"),
            ("Random Forest", AMBER),
        ]:
            if col in win.columns:
                ax.plot(win.index, win[col], lw=1.35, alpha=0.9, color=color, label=col)
        ax.set_title("7-Day Electricity Demand Forecast vs Actual (Test Split)", fontsize=12, fontweight="bold", pad=10)
        ax.set_ylabel("Global Active Power (kW)")
        ax.legend(facecolor=CARD, edgecolor=GRID, labelcolor=TEXT, ncol=4, fontsize=8.5)
        fig.tight_layout()
        fig.savefig(fig_dir / "forecast_overlay.png", dpi=180)
        plt.close(fig)

    # 3. CPU vs GPU benchmark figure
    bench_json = dirs["benchmarks_dir"] / "benchmark_results.json"
    if bench_json.exists():
        with bench_json.open("r", encoding="utf-8") as f:
            b = json.load(f)
        hw_name = b["hardware"].get("gpu_name") or "GPU"
        fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.4), dpi=180)

        # Panel A: DataFrame / Rolling Ops
        ax = axes[0]
        style_ax(ax)
        df_rows = [r["rows"] / 1e6 for r in b["dataframe_benchmark"]]
        ax.plot(df_rows, [r["cpu_pandas_mean_s"] for r in b["dataframe_benchmark"]], "o-", color=CYAN, lw=2, label="CPU Pandas")
        if any(r["gpu_torch_mean_s"] is not None for r in b["dataframe_benchmark"]):
            ax.plot(df_rows, [r["gpu_torch_mean_s"] for r in b["dataframe_benchmark"]], "o-", color=NV_GREEN, lw=2.2, label="GPU CUDA Kernels")
        ax.set_title("Rolling Feature Ops (CPU vs GPU)", fontsize=10.5, fontweight="bold", pad=10)
        ax.set_xlabel("Rows (Millions)")
        ax.set_ylabel("Time (s)")
        ax.legend(facecolor=CARD, edgecolor=GRID, labelcolor=TEXT, fontsize=8)

        # Panel B: XGBoost scaling
        ax = axes[1]
        style_ax(ax)
        xs = [r["rows"] / 1e6 for r in b["xgboost_benchmark"]["scales"]]
        ax.plot(xs, [r["cpu_train_mean_s"] for r in b["xgboost_benchmark"]["scales"]], "o-", color=CYAN, lw=2, label="XGBoost CPU")
        if any(r["gpu_train_mean_s"] is not None for r in b["xgboost_benchmark"]["scales"]):
            ax.plot(xs, [r["gpu_train_mean_s"] for r in b["xgboost_benchmark"]["scales"]], "o-", color=NV_GREEN, lw=2.2, label="XGBoost CUDA")
        ax.set_title("XGBoost Histogram Training", fontsize=10.5, fontweight="bold", pad=10)
        ax.set_xlabel("Rows (Millions)")
        ax.set_ylabel("Train Time (s)")
        ax.legend(facecolor=CARD, edgecolor=GRID, labelcolor=TEXT, fontsize=8)

        # Panel C: LSTM batch size speedup
        ax = axes[2]
        style_ax(ax)
        bs_rows = b["lstm_benchmark"]["batch_sizes"]
        epochs_used = bs_rows[0].get("epochs", 2) if bs_rows else 2
        bs_labels = [f"bs={r['batch_size']}" for r in bs_rows]
        x_pos = np.arange(len(bs_labels))
        w = 0.36
        cpu_vals = [r["cpu_train_s"] for r in bs_rows]
        gpu_vals = [r["gpu_train_s"] for r in bs_rows if r.get("gpu_train_s") is not None]
        ax.bar(x_pos - w / 2, cpu_vals, width=w, color=CYAN, label="CPU")
        if len(gpu_vals) == len(bs_rows):
            ax.bar(x_pos + w / 2, gpu_vals, width=w, color=NV_GREEN, label="CUDA")
        max_bar = max(cpu_vals + gpu_vals) if (cpu_vals or gpu_vals) else 1.0
        ax.set_ylim(0, max_bar * 1.24)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(bs_labels, color=TEXT)
        ax.set_title(f"PyTorch LSTM Training ({epochs_used} Epochs)", fontsize=10.5, fontweight="bold", pad=10)
        ax.set_ylabel("Train Time (s)")
        ax.legend(facecolor=CARD, edgecolor=GRID, labelcolor=TEXT, fontsize=8, loc="upper left", ncol=2)

        fig.suptitle(f"CPU vs NVIDIA GPU Benchmark Suite — {hw_name}", color=TEXT, fontsize=13, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.92])
        fig.savefig(fig_dir / "cpu_vs_gpu_benchmarks.png", dpi=180)
        plt.close(fig)

    print(f"Exported figures to {fig_dir}")


if __name__ == "__main__":
    main()
