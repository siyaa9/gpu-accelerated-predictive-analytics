"""Custom CSS design system and reusable HTML card components for Streamlit."""

from __future__ import annotations

import streamlit as st


def inject_custom_css() -> None:
    """Apply dark NVIDIA-inspired technical portfolio styling."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }
        code, pre, .mono {
            font-family: 'JetBrains Mono', monospace;
        }

        /* Tighten top padding for modern dashboard density */
        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2.5rem;
            max-width: 1380px;
        }

        /* Subtle sidebar surface */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0D1219 0%, #0A0E13 100%);
            border-right: 1px solid #1E293B;
        }

        /* Hero banner */
        .hero-box {
            background: radial-gradient(circle at 88% 15%, rgba(118,185,0,0.16), transparent 46%),
                        linear-gradient(135deg, #101722 0%, #0D131C 100%);
            border: 1px solid #223044;
            border-left: 4px solid #76B900;
            border-radius: 14px;
            padding: 1.45rem 1.8rem;
            margin-bottom: 1.35rem;
        }
        .hero-tag {
            display: inline-block;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #76B900;
            background: rgba(118, 185, 0, 0.12);
            border: 1px solid rgba(118, 185, 0, 0.35);
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            margin-bottom: 0.55rem;
        }
        .hero-title {
            font-size: 1.85rem;
            font-weight: 700;
            color: #F8FAFC;
            margin: 0.1rem 0 0.35rem 0;
            line-height: 1.2;
        }
        .hero-sub {
            color: #94A3B8;
            font-size: 0.96rem;
            margin: 0;
            max-width: 820px;
        }

        /* KPI cards */
        .kpi-card {
            background: linear-gradient(180deg, #141B26 0%, #10161F 100%);
            border: 1px solid #223044;
            border-radius: 12px;
            padding: 1.05rem 1.2rem;
            height: 100%;
            transition: border-color 0.2s ease, transform 0.2s ease;
        }
        .kpi-card:hover {
            border-color: rgba(118, 185, 0, 0.55);
            transform: translateY(-1px);
        }
        .kpi-label {
            color: #94A3B8;
            font-size: 0.76rem;
            font-weight: 600;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            margin-bottom: 0.42rem;
        }
        .kpi-value {
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.55rem;
            font-weight: 600;
            color: #F8FAFC;
            line-height: 1.15;
        }
        .kpi-value.accent {
            color: #76B900;
        }
        .kpi-value.cyan {
            color: #00D4FF;
        }
        .kpi-delta {
            font-size: 0.80rem;
            color: #76B900;
            margin-top: 0.35rem;
        }
        .kpi-delta.muted {
            color: #94A3B8;
        }

        /* Section cards */
        .info-card {
            background: #121821;
            border: 1px solid #1F2A38;
            border-radius: 12px;
            padding: 1.15rem 1.35rem;
            margin-bottom: 1rem;
        }
        .info-card h4 {
            margin: 0 0 0.45rem 0;
            color: #F1F5F9;
            font-size: 1.0rem;
            font-weight: 600;
        }
        .info-card p, .info-card li {
            color: #94A3B8;
            font-size: 0.90rem;
            line-height: 1.55;
        }

        /* Status pills */
        .status-pill {
            display: inline-block;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            font-weight: 600;
            padding: 0.22rem 0.58rem;
            border-radius: 6px;
            margin-right: 0.35rem;
            margin-bottom: 0.35rem;
        }
        .pill-green {
            color: #A3E635;
            background: rgba(118, 185, 0, 0.14);
            border: 1px solid rgba(118, 185, 0, 0.38);
        }
        .pill-cyan {
            color: #38BDF8;
            background: rgba(0, 212, 255, 0.12);
            border: 1px solid rgba(0, 212, 255, 0.35);
        }
        .pill-amber {
            color: #FBBF24;
            background: rgba(255, 176, 32, 0.12);
            border: 1px solid rgba(255, 176, 32, 0.35);
        }

        /* Architecture flow blocks */
        .arch-step {
            background: #101722;
            border: 1px solid #243347;
            border-top: 3px solid #76B900;
            border-radius: 10px;
            padding: 0.9rem 1rem;
            text-align: center;
            height: 100%;
        }
        .arch-step.cpu {
            border-top-color: #00D4FF;
        }
        .arch-step-title {
            font-weight: 600;
            color: #F1F5F9;
            font-size: 0.88rem;
            margin-bottom: 0.25rem;
        }
        .arch-step-desc {
            color: #94A3B8;
            font-size: 0.78rem;
            line-height: 1.4;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero(tag: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="hero-box">
            <div class="hero-tag">{tag}</div>
            <div class="hero-title">{title}</div>
            <p class="hero-sub">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi(label: str, value: str, delta: str = "", value_class: str = "", muted_delta: bool = False) -> None:
    val_cls = f"kpi-value {value_class}".strip()
    del_cls = "kpi-delta muted" if muted_delta else "kpi-delta"
    delta_html = f'<div class="{del_cls}">{delta}</div>' if delta else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="{val_cls}">{value}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )
