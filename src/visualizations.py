"""Reusable Plotly chart builders styled for the dark technical portfolio UI."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Design palette inspired by NVIDIA developer telemetry dashboards
NV_GREEN = "#76B900"
NV_GREEN_SOFT = "rgba(118, 185, 0, 0.18)"
CYAN = "#00D4FF"
CYAN_SOFT = "rgba(0, 212, 255, 0.16)"
AMBER = "#FFB020"
CORAL = "#FF5C77"
PURPLE = "#A78BFA"
SLATE_GRID = "rgba(148, 163, 184, 0.12)"
TEXT_MUTED = "#94A3B8"
TEXT_PRIMARY = "#E6EDF3"
BG_CARD = "#121821"
BG_TRANSPARENT = "rgba(0,0,0,0)"

MODEL_COLORS = {
    "Seasonal Naive (24h)": "#64748B",
    "Random Forest": AMBER,
    "XGBoost (CPU)": CYAN,
    "XGBoost (CUDA)": NV_GREEN,
    "PyTorch LSTM (CPU)": PURPLE,
    "PyTorch LSTM (CUDA)": "#38BDF8",
}


def apply_base_layout(fig: go.Figure, title: str = "", height: int = 380) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=TEXT_PRIMARY, family="Inter, sans-serif"), x=0.01),
        paper_bgcolor=BG_TRANSPARENT,
        plot_bgcolor=BG_TRANSPARENT,
        height=height,
        margin=dict(l=48, r=24, t=48, b=42),
        font=dict(family="Inter, sans-serif", color=TEXT_MUTED, size=12),
        legend=dict(
            bgcolor="rgba(18, 24, 33, 0.72)",
            bordercolor="rgba(148, 163, 184, 0.18)",
            borderwidth=1,
            font=dict(color=TEXT_PRIMARY, size=11),
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
        ),
        hovermode="x unified",
        xaxis=dict(gridcolor=SLATE_GRID, zerolinecolor=SLATE_GRID, linecolor=SLATE_GRID),
        yaxis=dict(gridcolor=SLATE_GRID, zerolinecolor=SLATE_GRID, linecolor=SLATE_GRID),
    )
    return fig


def plot_time_series_overview(df: pd.DataFrame, col: str = "Global_active_power") -> go.Figure:
    """Interactive time-series explorer with range slider."""
    daily = df[col].resample("D").mean()
    rolling_30 = daily.rolling(30, min_periods=7).mean()
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=daily.index,
            y=daily.values,
            name="Daily Mean (kW)",
            line=dict(color=CYAN, width=1.2),
            opacity=0.65,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=rolling_30.index,
            y=rolling_30.values,
            name="30-Day Trend (kW)",
            line=dict(color=NV_GREEN, width=2.4),
        )
    )
    fig.update_layout(
        xaxis=dict(
            rangeslider=dict(visible=True, bgcolor="rgba(18,24,33,0.6)"),
            type="date",
        ),
        yaxis_title="Active Power (kW)",
    )
    return apply_base_layout(fig, "Daily Electricity Demand & 30-Day Moving Trend", height=420)


def plot_hour_weekday_heatmap(df: pd.DataFrame, col: str = "Global_active_power") -> go.Figure:
    """Heatmap of average power consumption by hour of day and day of week."""
    tmp = df[[col]].copy()
    tmp["hour"] = tmp.index.hour
    tmp["dow"] = tmp.index.dayofweek
    pivot = tmp.pivot_table(index="dow", columns="hour", values=col, aggfunc="mean")
    day_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    fig = go.Figure(
        data=go.Heatmap(
            z=pivot.values,
            x=[f"{h:02d}:00" for h in pivot.columns],
            y=[day_labels[i] for i in pivot.index],
            colorscale=[
                [0.0, "#0F172A"],
                [0.35, "#0E7490"],
                [0.7, "#76B900"],
                [1.0, "#FACC15"],
            ],
            colorbar=dict(title="kW", tickfont=dict(color=TEXT_MUTED)),
            hovertemplate="Day: %{y}<br>Hour: %{x}<br>Mean Load: %{z:.2f} kW<extra></extra>",
        )
    )
    fig.update_layout(hovermode="closest")
    return apply_base_layout(fig, "Average Demand Profile (Day of Week × Hour)", height=340)


def plot_submetering_breakdown(df: pd.DataFrame) -> go.Figure:
    """Stacked monthly energy distribution across sub-meters."""
    cols = ["Sub_metering_1", "Sub_metering_2", "Sub_metering_3", "Sub_metering_other"]
    labels = ["Kitchen (SM1)", "Laundry (SM2)", "HVAC / Water (SM3)", "Other Unmetered"]
    colors = [AMBER, CORAL, NV_GREEN, "#475569"]
    monthly = df[cols].resample("ME").sum() / 1000.0  # kWh
    fig = go.Figure()
    for col, label, color in zip(cols, labels, colors):
        if col in monthly.columns:
            fig.add_trace(
                go.Bar(
                    x=monthly.index,
                    y=monthly[col].values,
                    name=label,
                    marker_color=color,
                )
            )
    fig.update_layout(barmode="stack", yaxis_title="Energy (kWh / month)")
    return apply_base_layout(fig, "Monthly Energy Consumption by Circuit (kWh)", height=360)


def plot_model_metric_comparison(metrics_df: pd.DataFrame, metric: str, title: str, lower_better: bool = True) -> go.Figure:
    """Horizontal/vertical bar comparison across forecasting models."""
    ordered = metrics_df.sort_values(metric, ascending=not lower_better)
    colors = [MODEL_COLORS.get(m, CYAN) for m in ordered["model"]]
    fig = go.Figure(
        go.Bar(
            x=ordered[metric],
            y=ordered["model"],
            orientation="h",
            marker=dict(color=colors, line=dict(color="rgba(255,255,255,0.12)", width=1)),
            text=[f"{v:.4f}" if metric != "mape_pct" else f"{v:.1f}%" for v in ordered[metric]],
            textposition="outside",
            textfont=dict(color=TEXT_PRIMARY, size=11),
        )
    )
    fig.update_layout(hovermode="y unified", showlegend=False)
    fig.update_xaxes(title_text=title)
    return apply_base_layout(fig, title, height=320)


def plot_actual_vs_predicted(
    preds_df: pd.DataFrame,
    selected_models: List[str],
    start_idx: int = 0,
    window_hours: int = 168,
) -> go.Figure:
    """Zoomed interactive forecast vs ground-truth overlay."""
    sliced = preds_df.iloc[start_idx : start_idx + window_hours]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=sliced.index,
            y=sliced["actual"].values,
            name="Actual Demand",
            line=dict(color="#F8FAFC", width=2.2),
        )
    )
    for m in selected_models:
        if m in sliced.columns:
            fig.add_trace(
                go.Scatter(
                    x=sliced.index,
                    y=sliced[m].values,
                    name=m,
                    line=dict(color=MODEL_COLORS.get(m, CYAN), width=1.7, dash="dot" if "Naive" in m else "solid"),
                    opacity=0.92,
                )
            )
    fig.update_layout(yaxis_title="Global Active Power (kW)")
    return apply_base_layout(fig, f"Actual vs Predicted Demand ({window_hours}h Test Window)", height=410)


def plot_residuals(actual: np.ndarray, predicted: np.ndarray, model_name: str) -> go.Figure:
    """Two-panel residual histogram + scatter diagnostic."""
    residuals = actual - predicted
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Residual Distribution (kW)", "Predicted vs Actual (kW)"),
        horizontal_spacing=0.1,
    )
    fig.add_trace(
        go.Histogram(x=residuals, nbinsx=60, marker_color=NV_GREEN, opacity=0.82, name="Residuals"),
        row=1,
        col=1,
    )
    sample_n = min(1500, len(actual))
    rng = np.random.default_rng(42)
    idx = rng.choice(len(actual), size=sample_n, replace=False)
    fig.add_trace(
        go.Scatter(
            x=actual[idx],
            y=predicted[idx],
            mode="markers",
            marker=dict(color=CYAN, size=4, opacity=0.45),
            name="Predictions",
        ),
        row=1,
        col=2,
    )
    lo = float(min(actual.min(), predicted.min()))
    hi = float(max(actual.max(), predicted.max()))
    fig.add_trace(
        go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color=AMBER, dash="dash", width=1.5), name="Ideal Fit"),
        row=1,
        col=2,
    )
    fig.update_layout(showlegend=False, hovermode="closest")
    return apply_base_layout(fig, f"Error Diagnostics — {model_name}", height=360)


def plot_feature_importance(importance_dict: Dict[str, float], top_n: int = 15, title: str = "Top Feature Importances") -> go.Figure:
    """Horizontal bar chart of top-N model features."""
    items = list(importance_dict.items())[:top_n][::-1]
    names = [k for k, _ in items]
    vals = [v for _, v in items]
    fig = go.Figure(
        go.Bar(
            x=vals,
            y=names,
            orientation="h",
            marker=dict(color=NV_GREEN, opacity=0.88),
        )
    )
    fig.update_layout(showlegend=False, xaxis_title="Relative Importance")
    return apply_base_layout(fig, title, height=390)


def plot_lstm_loss_curve(history: Dict[str, List[float]], title: str = "PyTorch LSTM Convergence Curve") -> go.Figure:
    epochs = list(range(1, len(history.get("train_loss", [])) + 1))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=epochs, y=history.get("train_loss", []), name="Train MSE", line=dict(color=CYAN, width=2.2)))
    fig.add_trace(go.Scatter(x=epochs, y=history.get("val_loss", []), name="Validation MSE", line=dict(color=NV_GREEN, width=2.2)))
    fig.update_layout(xaxis_title="Epoch", yaxis_title="Scaled MSE Loss")
    return apply_base_layout(fig, title, height=330)


def plot_scaling_comparison(
    rows: List[int],
    cpu_times: List[float],
    gpu_times: List[Optional[float]],
    title: str,
    gpu_label: str = "NVIDIA GPU (CUDA)",
    y_label: str = "Execution Time (s)",
) -> go.Figure:
    """CPU vs GPU scaling curve highlighting performance crossover."""
    fig = go.Figure()
    labels = [f"{r/1000:.0f}K" if r < 1_000_000 else f"{r/1_000_000:.2f}M" for r in rows]
    fig.add_trace(
        go.Scatter(
            x=labels,
            y=cpu_times,
            name="CPU",
            mode="lines+markers",
            line=dict(color=CYAN, width=2.5),
            marker=dict(size=8),
        )
    )
    valid_gpu = [(l, g) for l, g in zip(labels, gpu_times) if g is not None]
    if valid_gpu:
        fig.add_trace(
            go.Scatter(
                x=[x for x, _ in valid_gpu],
                y=[y for _, y in valid_gpu],
                name=gpu_label,
                mode="lines+markers",
                line=dict(color=NV_GREEN, width=2.8),
                marker=dict(size=9),
            )
        )
    fig.update_layout(xaxis_title="Dataset Scale (Rows)", yaxis_title=y_label)
    return apply_base_layout(fig, title, height=370)


def plot_speedup_bars(categories: List[str], speedups: List[float], title: str) -> go.Figure:
    """Bar chart of speedup ratio (T_cpu / T_gpu) with 1.0x parity reference line."""
    colors = [NV_GREEN if s >= 1.0 else AMBER for s in speedups]
    fig = go.Figure(
        go.Bar(
            x=categories,
            y=speedups,
            marker_color=colors,
            text=[f"{s:.2f}×" for s in speedups],
            textposition="outside",
            textfont=dict(color=TEXT_PRIMARY, size=12),
        )
    )
    fig.add_hline(
        y=1.0,
        line_dash="dash",
        line_color=CORAL,
        annotation_text="1.0× Parity",
        annotation_font_color=CORAL,
    )
    fig.update_layout(showlegend=False, yaxis_title="Speed-up (T_CPU / T_GPU)")
    return apply_base_layout(fig, title, height=330)


def plot_nvml_trace(trace: Dict[str, Any], title: str = "NVML GPU Utilization & VRAM Telemetry") -> go.Figure:
    """Dual-axis NVML GPU utilization (%) and VRAM (MiB) trace."""
    ts = trace.get("timestamps_s", [])
    util = trace.get("gpu_util_pct", [])
    vram = trace.get("vram_used_mb", [])
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(
            x=ts,
            y=util,
            name="GPU Compute Util (%)",
            line=dict(color=NV_GREEN, width=2.0),
            fill="tozeroy",
            fillcolor=NV_GREEN_SOFT,
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=ts,
            y=vram,
            name="VRAM Used (MiB)",
            line=dict(color=CYAN, width=2.0, dash="dot"),
        ),
        secondary_y=True,
    )
    fig.update_xaxes(title_text="Elapsed Time (s)")
    fig.update_yaxes(title_text="GPU Utilization (%)", range=[0, 105], secondary_y=False)
    fig.update_yaxes(title_text="VRAM (MiB)", secondary_y=True)
    return apply_base_layout(fig, title, height=340)


def plot_interactive_forecast(
    hist_index: pd.DatetimeIndex,
    hist_values: np.ndarray,
    fc_index: pd.DatetimeIndex,
    fc_values: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    model_name: str,
) -> go.Figure:
    """Plot recent context history, multi-step forecast, and 95% residual band."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hist_index,
            y=hist_values,
            name="Historical Context",
            line=dict(color=CYAN, width=2.0),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=list(fc_index) + list(fc_index[::-1]),
            y=list(upper) + list(lower[::-1]),
            fill="toself",
            fillcolor=NV_GREEN_SOFT,
            line=dict(color="rgba(0,0,0,0)"),
            hoverinfo="skip",
            name="Uncertainty Band (~95%)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fc_index,
            y=fc_values,
            name=f"Forecast ({model_name})",
            line=dict(color=NV_GREEN, width=2.6),
        )
    )
    fig.update_layout(yaxis_title="Global Active Power (kW)")
    return apply_base_layout(fig, f"Live Multi-Step Forecast — {model_name}", height=410)
