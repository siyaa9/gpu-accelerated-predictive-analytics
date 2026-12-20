"""GPU-Accelerated Predictive Analytics & Forecasting Engine — Streamlit Dashboard."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, resolve_path
from src.data_loader import load_hourly_data
from src.features import build_features_from_config
from src.gpu_utils import get_hardware_info
from src.models import LSTMForecaster
from src.ui_theme import inject_custom_css, render_hero, render_kpi
from src.visualizations import (
    plot_actual_vs_predicted,
    plot_feature_importance,
    plot_hour_weekday_heatmap,
    plot_interactive_forecast,
    plot_lstm_loss_curve,
    plot_model_metric_comparison,
    plot_nvml_trace,
    plot_residuals,
    plot_scaling_comparison,
    plot_speedup_bars,
    plot_submetering_breakdown,
    plot_time_series_overview,
)

st.set_page_config(
    page_title="GPU Forecast Engine | NVIDIA Portfolio",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_custom_css()


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def cached_config() -> Dict[str, Any]:
    return load_config()


@st.cache_data(show_spinner=False)
def cached_hardware() -> Dict[str, Any]:
    # Skip live XGBoost CUDA micro-probe on dashboard rerun for snappy load
    hw = get_hardware_info(probe_xgb_cuda=False)
    return hw.to_dict()


@st.cache_data(show_spinner=False)
def cached_json(path_str: str) -> Optional[Dict[str, Any]]:
    p = Path(path_str)
    if not p.exists():
        return None
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def cached_hourly_data() -> Optional[pd.DataFrame]:
    try:
        return load_hourly_data(cached_config())
    except FileNotFoundError:
        return None


@st.cache_data(show_spinner=False)
def cached_predictions(path_str: str) -> Optional[pd.DataFrame]:
    p = Path(path_str)
    if not p.exists():
        return None
    df = pd.read_parquet(p)
    df.index = pd.to_datetime(df.index)
    return df


@st.cache_resource(show_spinner=False)
def cached_model(model_key: str, models_dir_str: str) -> Any:
    mdir = Path(models_dir_str)
    if model_key == "XGBoost (CUDA)" and (mdir / "xgboost_cuda.joblib").exists():
        m = joblib.load(mdir / "xgboost_cuda.joblib")
        try:
            # Avoid device-mismatch warning & support CPU-only cloud inference cleanly
            m.model.set_params(device="cpu")
        except Exception:
            pass
        return m
    if model_key in ("XGBoost (CPU)", "XGBoost (CUDA)") and (mdir / "xgboost_cpu.joblib").exists():
        return joblib.load(mdir / "xgboost_cpu.joblib")
    if model_key == "Random Forest" and (mdir / "random_forest.joblib").exists():
        return joblib.load(mdir / "random_forest.joblib")
    if "LSTM" in model_key and (mdir / "lstm_model.pt").exists():
        return LSTMForecaster.load(str(mdir / "lstm_model.pt"), device="cpu")
    return None


def _fmt_num(val: Any, suffix: str = "", digits: int = 3) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "N/A"
    return f"{float(val):.{digits}f}{suffix}"


def _build_live_iterative_forecast(
    df_hourly: pd.DataFrame,
    cfg: Dict[str, Any],
    model_key: str,
    model_obj: Any,
    start_ts: pd.Timestamp,
    horizon_h: int,
    load_multiplier: float = 1.0,
    voltage_shift: float = 0.0,
    reactive_shift: float = 0.0,
) -> tuple[pd.DatetimeIndex, np.ndarray, pd.DatetimeIndex, np.ndarray]:
    """Generate real step-by-step autoregressive forecast with what-if adjustments."""
    ctx_hours = 24 * 12  # 288h ensures 168h lags & rolling windows stay fully populated
    hist_slice = df_hourly.loc[:start_ts].iloc[-ctx_hours:].copy()
    if len(hist_slice) < 200:
        raise ValueError("Not enough historical context before the selected timestamp (need >= 200 hours).")

    target_col = cfg["data"]["target_col"]
    hist_display_idx = hist_slice.index[-72:]
    hist_display_vals = hist_slice[target_col].iloc[-72:].to_numpy(dtype=np.float32)

    work = hist_slice.copy()
    # Apply subtle scenario adjustments to recent exogenous readings
    if voltage_shift != 0.0:
        work["Voltage"] = (work["Voltage"] + voltage_shift).clip(lower=180.0, upper=260.0)
    if reactive_shift != 0.0:
        work["Global_reactive_power"] = (work["Global_reactive_power"] + reactive_shift).clip(lower=0.0)

    fc_timestamps: List[pd.Timestamp] = []
    fc_preds: List[float] = []

    is_lstm = "LSTM" in model_key
    seq_len = getattr(model_obj, "seq_length", 48) if is_lstm else 1

    # Seasonal exogenous persistence (copy same hour from 24h earlier)
    for step in range(1, horizon_h + 1):
        next_ts = work.index[-1] + pd.Timedelta(hours=1)
        ref_row = work.iloc[-24].copy()
        new_row = ref_row.copy()
        # Placeholder target value for the future step — never read by causal (shift >= 1) features
        new_row[target_col] = 0.0
        work.loc[next_ts] = new_row

        X_all, _ = build_features_from_config(work, cfg)
        if is_lstm:
            X_tail = X_all.iloc[-seq_len:].to_numpy(dtype=np.float32)
            pred_val = float(model_obj.predict(X_tail)[0])
        else:
            X_row = X_all.iloc[[-1]]
            pred_val = float(model_obj.predict(X_row)[0])

        pred_val = max(0.05, pred_val * load_multiplier)
        work.loc[next_ts, target_col] = pred_val
        fc_timestamps.append(next_ts)
        fc_preds.append(pred_val)

    return (
        hist_display_idx,
        hist_display_vals,
        pd.DatetimeIndex(fc_timestamps),
        np.asarray(fc_preds, dtype=np.float32),
    )


# ---------------------------------------------------------------------------
# Load artifacts
# ---------------------------------------------------------------------------
cfg = cached_config()
metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
bench_dir = resolve_path(cfg["paths"]["benchmarks_dir"])
models_dir = resolve_path(cfg["paths"]["models_dir"])

exp_summary = cached_json(str(metrics_dir / "experiment_summary.json"))
local_bench = cached_json(str(bench_dir / "benchmark_results.json"))
df_hourly = cached_hourly_data()
preds_df = cached_predictions(str(metrics_dir / "test_predictions.parquet"))
hw_live = (exp_summary or {}).get("hardware") or cached_hardware()

# ---------------------------------------------------------------------------
# Sidebar navigation & live hardware status
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div style="padding: 0.4rem 0 0.8rem 0; border-bottom: 1px solid #1E293B; margin-bottom: 0.9rem;">
            <div style="font-family: 'JetBrains Mono', monospace; color: #76B900; font-size: 0.72rem; letter-spacing: 0.08em;">
                NVIDIA INTERNSHIP PORTFOLIO
            </div>
            <div style="font-size: 1.15rem; font-weight: 700; color: #F8FAFC; margin-top: 0.15rem;">
                ⚡ GPU Forecast Engine
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Navigation",
        [
            "Overview & Architecture",
            "Dataset Explorer",
            "Forecasting & Models",
            "CPU vs GPU Benchmarks",
            "Interactive Forecasting",
            "GPU Guide & Interview Notes",
        ],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("##### Hardware Telemetry")
    gpu_name = hw_live.get("gpu_name") or "No GPU Detected"
    cuda_pill = "pill-green" if hw_live.get("cuda_available") else "pill-amber"
    cuda_txt = f"CUDA {hw_live.get('cuda_version')}" if hw_live.get("cuda_available") else "CPU Mode"
    xgb_pill = "pill-green" if hw_live.get("xgboost_cuda_available") else "pill-amber"
    xgb_txt = "XGB CUDA ✓" if hw_live.get("xgboost_cuda_available") else "XGB CPU"
    cudf_pill = "pill-green" if hw_live.get("cudf_available") else "pill-cyan"
    cudf_txt = "cuDF ✓" if hw_live.get("cudf_available") else "cuDF (Colab)"

    st.markdown(
        f"""
        <div style="font-size: 0.80rem; color: #CBD5E1; margin-bottom: 0.45rem;">
            <b>GPU:</b> {gpu_name}<br/>
            <b>VRAM:</b> {hw_live.get('gpu_vram_total_mb') or 'N/A'} MiB<br/>
            <b>CPU Cores:</b> {hw_live.get('cpu_count_logical')} logical · {hw_live.get('ram_total_gb')} GB RAM
        </div>
        <span class="status-pill {cuda_pill}">{cuda_txt}</span>
        <span class="status-pill {xgb_pill}">{xgb_txt}</span>
        <span class="status-pill {cudf_pill}">{cudf_txt}</span>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.caption(
        "Dataset: UCI Electric Power Consumption (CC BY 4.0) · "
        "2.07M raw 1-min rows → hourly forecasting & multi-scale GPU benchmarks."
    )


# ---------------------------------------------------------------------------
# Guard if pipeline hasn't been executed
# ---------------------------------------------------------------------------
if exp_summary is None and page not in ("GPU Guide & Interview Notes", "CPU vs GPU Benchmarks"):
    render_hero(
        "Setup Required",
        "GPU-Accelerated Predictive Analytics & Forecasting Engine",
        "No trained experiment artifacts were found yet. Run the pipeline to download the dataset, train all models, and populate metrics.",
    )
    st.code("python scripts/run_pipeline.py\npython scripts/run_benchmarks.py", language="bash")
    st.stop()


# ---------------------------------------------------------------------------
# PAGE 1: Overview & Architecture
# ---------------------------------------------------------------------------
if page == "Overview & Architecture":
    render_hero(
        "CUDA · XGBoost · PyTorch · RAPIDS cuDF",
        "GPU-Accelerated Predictive Analytics & Forecasting Engine",
        "End-to-end electricity demand forecasting system combining zero-leakage feature engineering, "
        "multi-model benchmarking (Random Forest, XGBoost, PyTorch LSTM), and real CPU vs NVIDIA GPU "
        "scaling analysis with NVML telemetry.",
    )

    audit = exp_summary["dataset_audit"]
    best = exp_summary["best_model"]
    max_xgb_sp = None
    max_lstm_sp = None
    if local_bench:
        xs = [r["train_speedup"] for r in local_bench["xgboost_benchmark"]["scales"] if r.get("train_speedup")]
        ls = [r["train_speedup"] for r in local_bench["lstm_benchmark"]["batch_sizes"] if r.get("train_speedup")]
        max_xgb_sp = max(xs) if xs else None
        max_lstm_sp = max(ls) if ls else None

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi("Raw Records", f"{audit['clean_rows_1min']:,}", f"{audit['hourly_rows']:,} hourly steps", "cyan", muted_delta=True)
    with c2:
        render_kpi("Best Test RMSE", f"{best['rmse']:.4f} kW", f"{best['model']} · R² = {best['r2']:.4f}", "accent")
    with c3:
        sp_str = f"{max_lstm_sp:.2f}×" if max_lstm_sp else "Run Bench"
        render_kpi("Peak LSTM Speed-up", sp_str, f"Local GPU: {hw_live.get('gpu_name') or 'CPU'}", "accent")
    with c4:
        xgb_str = f"{max_xgb_sp:.2f}×" if max_xgb_sp else "Run Bench"
        render_kpi("Peak XGBoost Speed-up", xgb_str, "CUDA hist vs CPU hist", "cyan")

    st.markdown("### System Architecture")
    a1, a2, a3, a4, a5 = st.columns(5)
    arch_steps = [
        ("1. Ingestion", "UCI 1-min electricity telemetry (2.07M rows, CC BY 4.0) cached in Snappy Parquet.", "cpu"),
        ("2. Feature Engine", "Strictly causal lags, shifted rolling stats & cyclical encodings. Pandas / cuDF / CUDA.", ""),
        ("3. Split & Scale", "Chronological 70/15/15 split. Zero future leakage. Scalers fit strictly on train.", "cpu"),
        ("4. Model Suite", "Naive Baseline, Random Forest, XGBoost (CPU/CUDA), PyTorch LSTM (CPU/CUDA).", ""),
        ("5. Telemetry & UI", "NVML utilization polling, VRAM tracking, Colab T4 bundle, Streamlit Studio.", ""),
    ]
    for col, (t, d, cls) in zip((a1, a2, a3, a4, a5), arch_steps):
        with col:
            st.markdown(
                f'<div class="arch-step {cls}"><div class="arch-step-title">{t}</div><div class="arch-step-desc">{d}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("")
    left, right = st.columns([1.35, 1.0])
    with left:
        st.markdown("#### Test-Set Model Leaderboard")
        mdf = pd.DataFrame(exp_summary["models"])
        show_cols = [c for c in ["model", "device", "mae", "rmse", "r2", "mape_pct", "train_time_s"] if c in mdf.columns]
        st.dataframe(
            mdf[show_cols].rename(
                columns={
                    "model": "Model",
                    "device": "Device",
                    "mae": "MAE (kW)",
                    "rmse": "RMSE (kW)",
                    "r2": "R²",
                    "mape_pct": "MAPE (%)",
                    "train_time_s": "Train (s)",
                }
            ),
            width="stretch",
            hide_index=True,
        )
        if preds_df is not None:
            model_cols = [c for c in preds_df.columns if c != "actual"]
            st.plotly_chart(
                plot_actual_vs_predicted(preds_df, model_cols[:2], start_idx=0, window_hours=120),
                width="stretch",
            )

    with right:
        st.markdown("#### Engineering Highlights")
        st.markdown(
            """
            <div class="info-card">
                <h4>⚡ Real Hardware Acceleration</h4>
                <p>No fabricated metrics. Every benchmark runs live with warm-up iterations,
                <code>torch.cuda.synchronize()</code> timing barriers, RAM/VRAM tracking, and
                background <b>NVML GPU utilization polling</b>.</p>
            </div>
            <div class="info-card">
                <h4>🛡️ Zero-Leakage Validation</h4>
                <p>All rolling features are shifted by <code>t - 1</code> prior to aggregation.
                Chronological splits align LSTM sequence windows with exact tabular test timestamps
                for apples-to-apples RMSE / MAE / R² evaluation.</p>
            </div>
            <div class="info-card">
                <h4>☁️ Portable RAPIDS cuDF Design</h4>
                <p>A unified backend in <code>src/dataframe_backend.py</code> dispatches to
                <b>RAPIDS cuDF</b> on Linux/Colab T4, <b>PyTorch CUDA kernels</b> on Windows GPUs,
                and <b>Pandas</b> on CPU-only deployments.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# PAGE 2: Dataset Explorer
# ---------------------------------------------------------------------------
elif page == "Dataset Explorer":
    render_hero(
        "Real-World Telemetry",
        "Dataset Exploration & Data Quality Audit",
        "UCI Individual Household Electric Power Consumption — 1-minute smart-meter measurements "
        "aggregated to physically consistent hourly demand series (Dec 2006 – Nov 2010).",
    )
    audit = exp_summary["dataset_audit"]
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi("1-Min Observations", f"{audit['clean_rows_1min']:,}", f"Parquet: {audit.get('minute_parquet_mb', 0):.1f} MB", "cyan", muted_delta=True)
    with k2:
        render_kpi("Hourly Steps", f"{audit['hourly_rows']:,}", f"Mean: {audit['target_summary']['mean_kw']:.3f} kW", "accent", muted_delta=True)
    with k3:
        render_kpi("Missing Values Fixed", f"{audit['total_missing_before']:,}", "Causal ffill → 0 remaining", "cyan", muted_delta=True)
    with k4:
        render_kpi("License", audit.get("license", "CC BY 4.0"), "UCI ML Repository", muted_delta=True)

    if df_hourly is not None:
        metric_choice = st.selectbox(
            "Select Telemetry Signal",
            ["Global_active_power", "Global_reactive_power", "Voltage", "Global_intensity", "Sub_metering_3"],
        )
        st.plotly_chart(plot_time_series_overview(df_hourly, col=metric_choice), width="stretch")

        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(plot_hour_weekday_heatmap(df_hourly, col=metric_choice), width="stretch")
        with c2:
            st.plotly_chart(plot_submetering_breakdown(df_hourly), width="stretch")

        st.markdown("#### Descriptive Statistics (Hourly Dataset)")
        st.dataframe(df_hourly.describe().T.round(4), width="stretch")

        with st.expander("View Missing-Value Audit (Before Imputation)"):
            miss_df = pd.DataFrame(
                list(audit["missing_before_imputation"].items()), columns=["Column", "Missing Count (1-min raw)"]
            )
            st.dataframe(miss_df, width="stretch", hide_index=True)
    else:
        st.warning("Processed hourly Parquet dataset not found locally (this is normal on minimal cloud deployments). Showing audit summary above.")


# ---------------------------------------------------------------------------
# PAGE 3: Forecasting & Models
# ---------------------------------------------------------------------------
elif page == "Forecasting & Models":
    render_hero(
        "Chronological Evaluation",
        "Forecasting Results & Model Comparison",
        "Strict 70% / 15% / 15% time-based split comparing Seasonal Naive baseline, Random Forest, "
        "XGBoost (CPU & CUDA), and PyTorch LSTM on identical test timestamps.",
    )
    mdf = pd.DataFrame(exp_summary["models"])
    best = exp_summary["best_model"]
    split_info = exp_summary["split_info"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi("Winning Model", best["model"].replace("PyTorch ", ""), f"Lowest RMSE on {split_info['test_rows']:,} test hrs", "accent")
    with c2:
        render_kpi("Best RMSE", f"{best['rmse']:.4f} kW", f"MAE: {best['mae']:.4f} kW", "accent")
    with c3:
        render_kpi("Best R² Score", f"{best['r2']:.4f}", f"MAPE: {best['mape_pct']:.1f}%", "cyan")
    with c4:
        render_kpi("Features Engineered", f"{split_info['num_features']}", "100% causal (shift ≥ 1)", muted_delta=True)

    tab1, tab2, tab3, tab4 = st.tabs(["Metrics Comparison", "Actual vs Predicted", "Residuals & Diagnostics", "Importance & Convergence"])
    with tab1:
        m1, m2 = st.columns(2)
        with m1:
            st.plotly_chart(plot_model_metric_comparison(mdf, "rmse", "Test RMSE (kW) — Lower is Better", lower_better=True), width="stretch")
        with m2:
            st.plotly_chart(plot_model_metric_comparison(mdf, "r2", "Test R² Score — Higher is Better", lower_better=False), width="stretch")
        st.dataframe(mdf, width="stretch", hide_index=True)

        # Narrative explanation
        naive_row = mdf[mdf["model"].str.contains("Naive")]
        if not naive_row.empty:
            imp_pct = (1.0 - best["rmse"] / float(naive_row.iloc[0]["rmse"])) * 100.0
            st.info(
                f"**Why {best['model']} wins:** It reduces RMSE by **{imp_pct:.1f}%** versus the 24-hour "
                f"seasonal naive baseline, capturing nonlinear lag interactions and hourly/weekly cyclicality "
                f"while remaining well-regularized via early stopping on the chronological validation split."
            )

    with tab2:
        if preds_df is not None:
            available_models = [c for c in preds_df.columns if c != "actual"]
            picked = st.multiselect("Models to overlay", available_models, default=available_models[:3])
            w_hours = st.slider("Window length (hours)", min_value=48, max_value=720, value=168, step=24)
            max_start = max(0, len(preds_df) - w_hours)
            start_i = st.slider("Start offset (hours into test split)", min_value=0, max_value=max_start, value=0, step=24)
            st.plotly_chart(plot_actual_vs_predicted(preds_df, picked, start_idx=start_i, window_hours=w_hours), width="stretch")

    with tab3:
        if preds_df is not None:
            available_models = [c for c in preds_df.columns if c != "actual"]
            diag_model = st.selectbox("Select model for residual diagnostics", available_models, index=0)
            st.plotly_chart(
                plot_residuals(preds_df["actual"].to_numpy(), preds_df[diag_model].to_numpy(), diag_model),
                width="stretch",
            )
            res_stats = exp_summary.get("residuals", {}).get(diag_model)
            if res_stats:
                st.json(res_stats)

    with tab4:
        col_l, col_r = st.columns(2)
        with col_l:
            imps = exp_summary.get("feature_importances", {})
            if imps:
                imp_model = st.selectbox("Feature importance source", list(imps.keys()))
                st.plotly_chart(plot_feature_importance(imps[imp_model], top_n=15, title=f"Top 15 Features — {imp_model}"), width="stretch")
        with col_r:
            hist_map = exp_summary.get("lstm_histories", {})
            if hist_map:
                hk = list(hist_map.keys())[0]
                st.plotly_chart(plot_lstm_loss_curve(hist_map[hk], title=f"{hk} Training Curve"), width="stretch")


# ---------------------------------------------------------------------------
# PAGE 4: CPU vs GPU Benchmarks
# ---------------------------------------------------------------------------
elif page == "CPU vs GPU Benchmarks":
    render_hero(
        "Empirical Performance Analysis",
        "CPU vs NVIDIA GPU Benchmark Suite",
        "Measured wall-clock latency, throughput, speed-up crossover curves, VRAM footprint, "
        "and NVML GPU utilization traces. Upload a Google Colab T4/A100 JSON to compare side-by-side.",
    )

    uploaded = st.file_uploader(
        "Optional: Upload Google Colab T4/A100 benchmark JSON (`colab_t4_results.json`)",
        type=["json"],
    )
    bench_options: Dict[str, Dict[str, Any]] = {}
    if local_bench:
        bench_options[f"Local: {local_bench['environment_label']}"] = local_bench
    colab_path = bench_dir / "colab_t4_results.json"
    colab_data = cached_json(str(colab_path))
    if colab_data:
        bench_options[f"Colab: {colab_data['environment_label']}"] = colab_data
    if uploaded is not None:
        up_json = json.load(uploaded)
        bench_options[f"Uploaded: {up_json.get('environment_label', 'Custom GPU')}"] = up_json

    if not bench_options:
        st.warning("No benchmark JSON found. Run `python scripts/run_benchmarks.py` or upload a Colab result file.")
        st.stop()

    selected_label = st.selectbox("Active Benchmark Run", list(bench_options.keys()))
    bench = bench_options[selected_label]
    bhw = bench["hardware"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi("GPU Device", (bhw.get("gpu_name") or "CPU Only").replace("NVIDIA GeForce ", ""), f"Compute {bhw.get('gpu_compute_capability') or 'N/A'}", "accent")
    with c2:
        render_kpi("VRAM Total", f"{bhw.get('gpu_vram_total_mb') or 'N/A'} MiB", f"CUDA {bhw.get('cuda_version') or 'N/A'}", "cyan", muted_delta=True)
    with c3:
        xgb_sp = [r["train_speedup"] for r in bench["xgboost_benchmark"]["scales"] if r.get("train_speedup")]
        render_kpi("XGBoost Peak", f"{max(xgb_sp):.2f}×" if xgb_sp else "CPU Only", "CUDA hist vs CPU hist", "accent")
    with c4:
        lstm_sp = [r["train_speedup"] for r in bench["lstm_benchmark"]["batch_sizes"] if r.get("train_speedup")]
        render_kpi("LSTM Peak", f"{max(lstm_sp):.2f}×" if lstm_sp else "CPU Only", "CuDNN vs CPU threads", "accent")

    st.caption(
        f"Captured UTC: `{bench.get('generated_at_utc', 'N/A')}` · "
        f"XGBoost CUDA: `{bhw.get('xgboost_cuda_available')}` · RAPIDS cuDF: `{bhw.get('cudf_available')}` · "
        f"{bhw.get('platform_notes', '')}"
    )

    t1, t2, t3, t4 = st.tabs(["XGBoost Scaling", "PyTorch LSTM", "DataFrame / Rolling Ops", "NVML GPU Telemetry"])

    with t1:
        xgb_rows = bench["xgboost_benchmark"]["scales"]
        st.plotly_chart(
            plot_scaling_comparison(
                [r["rows"] for r in xgb_rows],
                [r["cpu_train_mean_s"] for r in xgb_rows],
                [r.get("gpu_train_mean_s") for r in xgb_rows],
                "XGBoost Histogram Training Time (CPU vs CUDA)",
                gpu_label=f"XGBoost CUDA ({bhw.get('gpu_name') or 'GPU'})",
            ),
            width="stretch",
        )
        valid_sp = [(f"{r['rows']/1000:.0f}K", r["train_speedup"]) for r in xgb_rows if r.get("train_speedup")]
        if valid_sp:
            st.plotly_chart(
                plot_speedup_bars([x for x, _ in valid_sp], [y for _, y in valid_sp], "XGBoost Training Speed-up by Dataset Scale"),
                width="stretch",
            )
        st.dataframe(pd.DataFrame(xgb_rows), width="stretch", hide_index=True)

    with t2:
        lstm_rows = bench["lstm_benchmark"]["batch_sizes"]
        labels = [f"bs={r['batch_size']}" for r in lstm_rows]
        sp_vals = [r["train_speedup"] for r in lstm_rows if r.get("train_speedup")]
        if sp_vals:
            c_l, c_r = st.columns(2)
            with c_l:
                st.plotly_chart(plot_speedup_bars(labels[: len(sp_vals)], sp_vals, "LSTM Training Speed-up by Batch Size"), width="stretch")
            with c_r:
                inf_sp = [r["infer_speedup"] for r in lstm_rows if r.get("infer_speedup")]
                st.plotly_chart(plot_speedup_bars(labels[: len(inf_sp)], inf_sp, "LSTM Inference Speed-up by Batch Size"), width="stretch")
        st.dataframe(pd.DataFrame(lstm_rows), width="stretch", hide_index=True)

    with t3:
        df_rows = bench["dataframe_benchmark"]
        gpu_col = "gpu_cudf_mean_s" if any(r.get("gpu_cudf_mean_s") is not None for r in df_rows) else "gpu_torch_mean_s"
        gpu_lbl = "RAPIDS cuDF (GPU)" if gpu_col == "gpu_cudf_mean_s" else "PyTorch CUDA Kernels (GPU)"
        st.plotly_chart(
            plot_scaling_comparison(
                [r["rows"] for r in df_rows],
                [r["cpu_pandas_mean_s"] for r in df_rows],
                [r.get(gpu_col) for r in df_rows],
                f"Causal Lag & Rolling Feature Pipeline — CPU Pandas vs {gpu_lbl}",
                gpu_label=gpu_lbl,
            ),
            width="stretch",
        )
        st.dataframe(pd.DataFrame(df_rows), width="stretch", hide_index=True)

    with t4:
        xgb_trace = bench["xgboost_benchmark"].get("nvml_trace_largest_scale", {})
        lstm_trace = bench["lstm_benchmark"].get("nvml_trace_largest_batch", {})
        has_any = False
        if xgb_trace and xgb_trace.get("timestamps_s"):
            st.plotly_chart(plot_nvml_trace(xgb_trace, "NVML Trace — XGBoost CUDA (Largest Scale)"), width="stretch")
            has_any = True
        if lstm_trace and lstm_trace.get("timestamps_s"):
            st.plotly_chart(plot_nvml_trace(lstm_trace, "NVML Trace — PyTorch LSTM CUDA (Largest Batch)"), width="stretch")
            has_any = True
        if not has_any:
            st.info("No NVML utilization time-series captured in this run. Run on a host with an NVIDIA GPU and `nvidia-ml-py` installed.")


# ---------------------------------------------------------------------------
# PAGE 5: Interactive Forecasting Studio
# ---------------------------------------------------------------------------
elif page == "Interactive Forecasting":
    render_hero(
        "Live Inference",
        "Interactive Forecasting Studio",
        "Select any trained model, forecast horizon (up to 7 days), and what-if telemetry scenario "
        "to generate real autoregressive predictions with empirical residual uncertainty bands.",
    )
    if df_hourly is None:
        st.warning("Hourly Parquet dataset is required for live interactive forecasting. Run `python scripts/run_pipeline.py` first.")
        st.stop()

    available_model_keys = []
    if (models_dir / "xgboost_cuda.joblib").exists():
        available_model_keys.append("XGBoost (CUDA)")
    if (models_dir / "xgboost_cpu.joblib").exists():
        available_model_keys.append("XGBoost (CPU)")
    if (models_dir / "random_forest.joblib").exists():
        available_model_keys.append("Random Forest")
    if (models_dir / "lstm_model.pt").exists():
        available_model_keys.append("PyTorch LSTM")

    if not available_model_keys:
        st.warning("No saved model artifacts found in `results/models/`.")
        st.stop()

    ctrl1, ctrl2, ctrl3 = st.columns([1.2, 1.0, 1.2])
    with ctrl1:
        chosen_model = st.selectbox("Forecasting Model", available_model_keys)
    with ctrl2:
        horizon_h = st.slider("Forecast Horizon (hours)", min_value=6, max_value=168, value=48, step=6)
    with ctrl3:
        test_start_ts = pd.Timestamp(exp_summary["split_info"]["test_range"][0])
        test_end_ts = pd.Timestamp(exp_summary["split_info"]["test_range"][1])
        valid_dates = pd.date_range(test_start_ts, test_end_ts - pd.Timedelta(hours=24), freq="D")
        chosen_date = st.selectbox("Forecast Origin Timestamp", valid_dates, index=min(10, len(valid_dates) - 1))

    s1, s2, s3 = st.columns(3)
    with s1:
        load_mult = st.slider("What-If Demand Multiplier", 0.70, 1.40, 1.00, 0.05)
    with s2:
        volt_shift = st.slider("Voltage Perturbation (V)", -10.0, 10.0, 0.0, 0.5)
    with s3:
        reac_shift = st.slider("Reactive Power Shift (kVAR)", -0.10, 0.20, 0.00, 0.02)

    if st.button("🚀 Generate Live Forecast", type="primary"):
        with st.spinner(f"Running {chosen_model} autoregressive inference for {horizon_h}h..."):
            model_obj = cached_model(chosen_model, str(models_dir))
            h_idx, h_vals, f_idx, f_vals = _build_live_iterative_forecast(
                df_hourly=df_hourly,
                cfg=cfg,
                model_key=chosen_model,
                model_obj=model_obj,
                start_ts=pd.Timestamp(chosen_date),
                horizon_h=horizon_h,
                load_multiplier=load_mult,
                voltage_shift=volt_shift,
                reactive_shift=reac_shift,
            )
            # Scale empirical uncertainty gradually with horizon sqrt(h)
            res_map = exp_summary.get("residuals", {})
            base_std = 0.55
            for k, v in res_map.items():
                if chosen_model.split()[0] in k:
                    base_std = float(v.get("std", 0.55))
                    break
            step_scale = np.sqrt(np.arange(1, len(f_vals) + 1) / 6.0)
            margin = np.clip(1.96 * base_std * (0.65 + 0.35 * step_scale), 0.25, 2.5)
            lower = np.maximum(0.05, f_vals - margin)
            upper = f_vals + margin

        st.plotly_chart(
            plot_interactive_forecast(h_idx, h_vals, f_idx, f_vals, lower, upper, chosen_model),
            width="stretch",
        )

        fc_df = pd.DataFrame(
            {
                "timestamp": f_idx,
                "forecast_kw": np.round(f_vals, 4),
                "lower_95_kw": np.round(lower, 4),
                "upper_95_kw": np.round(upper, 4),
            }
        )
        m1, m2, m3 = st.columns(3)
        with m1:
            render_kpi("Mean Forecast", f"{f_vals.mean():.3f} kW", f"Next {horizon_h} hours", "accent", muted_delta=True)
        with m2:
            render_kpi("Peak Forecast", f"{f_vals.max():.3f} kW", f"At {f_idx[int(np.argmax(f_vals))].strftime('%b %d %H:00')}", "cyan", muted_delta=True)
        with m3:
            render_kpi("Total Energy", f"{f_vals.sum():.1f} kWh", "Integrated demand", muted_delta=True)

        st.download_button(
            "Download Forecast CSV",
            data=fc_df.to_csv(index=False).encode("utf-8"),
            file_name=f"forecast_{chosen_model.lower().replace(' ', '_')}_{horizon_h}h.csv",
            mime="text/csv",
        )
        st.dataframe(fc_df, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 6: GPU Guide & Interview Notes
# ---------------------------------------------------------------------------
elif page == "GPU Guide & Interview Notes":
    render_hero(
        "Technical Deep Dive",
        "GPU Computing Architecture & Interview Notes",
        "How CUDA, XGBoost histogram binning, cuDNN LSTM kernels, and RAPIDS cuDF accelerate "
        "time-series forecasting — plus reproducible Google Colab T4/A100 instructions.",
    )
    st.markdown(
        """
        <div class="info-card">
            <h4>1. Why GPU Acceleration Has a Crossover Point</h4>
            <p>On small hourly datasets (~35K rows), CPU execution can rival or beat GPU execution because
            <b>PCIe host-to-device transfer</b> and <b>CUDA kernel launch latency</b> dominate compute time.
            Scaling the benchmark to <b>50K → 1.5M+ rows</b> (real 1-minute telemetry) exposes the exact crossover
            point where thousands of GPU cores amortize transfer overhead and pull ahead.</p>
        </div>
        <div class="info-card">
            <h4>2. How Each Library Uses the NVIDIA GPU</h4>
            <ul>
                <li><b>PyTorch CUDA (`LSTMNet`):</b> Dispatches fused <b>cuDNN LSTM kernels</b> and batched GEMMs.
                Larger batch sizes boost SM occupancy and throughput while staying within VRAM budget.</li>
                <li><b>XGBoost (`tree_method="hist", device="cuda"`):</b> Quantizes continuous features into
                histogram bins and computes gradient/hessian sums in parallel using GPU shared memory.</li>
                <li><b>PyTorch CUDA Rolling Feature Kernels:</b> Uses O(N) prefix sums (<code>torch.cumsum</code>)
                in <code>float64</code> for numerically stable variance + <code>F.max_pool1d</code> for rolling min/max.</li>
                <li><b>RAPIDS cuDF (Linux / Colab T4):</b> Zero-copy Apache Arrow GPU columnar DataFrames eliminating
                Python GIL overhead and CPU↔GPU serialization when chained with XGBoost/PyTorch via DLPack.</li>
            </ul>
        </div>
        <div class="info-card">
            <h4>3. Benchmarking Rigor (Great Interview Talking Point!)</h4>
            <ul>
                <li><b>Warm-up iterations</b> exclude CUDA JIT/cuDNN kernel initialization from measured latency.</li>
                <li><b><code>torch.cuda.synchronize()</code></b> brackets every GPU timer because CUDA kernel launches are asynchronous.</li>
                <li><b>NVML polling thread</b> samples real GPU compute utilization (%) and VRAM usage (MiB) without distorting compute.</li>
            </ul>
        </div>
        <div class="info-card">
            <h4>4. Run on Google Colab T4 / L4 / A100 (With RAPIDS cuDF)</h4>
            <ol>
                <li>Upload <code>notebooks/GPU_Benchmark_Colab.ipynb</code> to Google Colab.</li>
                <li>Select <b>Runtime → Change runtime type → T4 GPU</b> (or L4/A100).</li>
                <li>Run all cells to benchmark Pandas vs <b>RAPIDS cuDF</b>, XGBoost CPU vs CUDA, and PyTorch LSTM on 2M+ rows.</li>
                <li>Download <code>colab_t4_results.json</code> and upload it in the <b>CPU vs GPU Benchmarks</b> tab to compare side-by-side!</li>
            </ol>
        </div>
        """,
        unsafe_allow_html=True,
    )
