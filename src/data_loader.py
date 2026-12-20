"""Dataset download, validation, cleaning, and resampling pipeline.

Dataset: UCI Individual Household Electric Power Consumption
Source : https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption
Direct : https://archive.ics.uci.edu/ml/machine-learning-databases/00235/household_power_consumption.zip
License: Creative Commons Attribution 4.0 International (CC BY 4.0)
Size   : 2,075,259 1-minute measurements (Dec 2006 - Nov 2010), ~20 MB zipped / ~127 MB raw.
"""

from __future__ import annotations

import logging
import zipfile
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import requests

from src.config import ensure_project_dirs, load_config, resolve_path

logger = logging.getLogger(__name__)

NUMERIC_COLUMNS = [
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
]


def download_dataset(
    url: str,
    dest_zip: Path,
    timeout: int = 120,
    force: bool = False,
) -> Path:
    """Download the raw ZIP archive with streaming and basic integrity validation."""
    dest_zip.parent.mkdir(parents=True, exist_ok=True)
    if dest_zip.exists() and not force and dest_zip.stat().st_size > 1_000_000:
        logger.info("Using cached dataset archive: %s (%.1f MB)", dest_zip, dest_zip.stat().st_size / 1e6)
        return dest_zip

    logger.info("Downloading dataset from %s ...", url)
    tmp_path = dest_zip.with_suffix(".zip.part")
    with requests.get(url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        with tmp_path.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)

    if tmp_path.stat().st_size < 1_000_000:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError("Downloaded file is unexpectedly small — download may have failed.")

    tmp_path.replace(dest_zip)
    logger.info("Saved archive to %s (%.1f MB)", dest_zip, dest_zip.stat().st_size / 1e6)
    return dest_zip


def extract_dataset(zip_path: Path, expected_txt: Path, force: bool = False) -> Path:
    """Extract household_power_consumption.txt from the downloaded archive."""
    if expected_txt.exists() and not force and expected_txt.stat().st_size > 10_000_000:
        return expected_txt

    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.namelist()
        txt_members = [m for m in members if m.endswith(".txt")]
        if not txt_members:
            raise ValueError(f"No .txt file found inside {zip_path}: {members}")
        zf.extract(txt_members[0], path=expected_txt.parent)
        extracted = expected_txt.parent / txt_members[0]
        if extracted != expected_txt:
            extracted.replace(expected_txt)

    return expected_txt


def validate_power_dataframe(df: pd.DataFrame) -> None:
    """Validate schema, datetime index monotonicity, and physical ranges."""
    missing_cols = [c for c in NUMERIC_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("DataFrame index must be a pandas DatetimeIndex.")
    if not df.index.is_monotonic_increasing:
        raise ValueError("DatetimeIndex must be monotonically increasing.")
    if df.empty:
        raise ValueError("Processed DataFrame is empty.")
    if (df["Global_active_power"].dropna() < 0).any():
        raise ValueError("Global_active_power contains invalid negative values.")


def load_raw_power_data(txt_path: Path) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Parse raw semicolon-delimited UCI file into a clean 1-minute DatetimeIndex DataFrame."""
    df = pd.read_csv(
        txt_path,
        sep=";",
        na_values=["?", ""],
        low_memory=False,
        dtype={col: "float32" for col in NUMERIC_COLUMNS},
    )

    raw_rows = int(len(df))
    missing_before = {col: int(df[col].isna().sum()) for col in NUMERIC_COLUMNS}

    dt_str = df["Date"].astype(str) + " " + df["Time"].astype(str)
    df["timestamp"] = pd.to_datetime(dt_str, format="%d/%m/%Y %H:%M:%S", errors="coerce")
    df = df.dropna(subset=["timestamp"]).drop(columns=["Date", "Time"])
    df = df.set_index("timestamp").sort_index()

    # Drop any exact duplicate timestamps
    dup_count = int(df.index.duplicated().sum())
    if dup_count > 0:
        df = df[~df.index.duplicated(keep="first")]

    # Causal-safe gap handling: forward fill short gaps, then back-fill leading NaNs only
    df[NUMERIC_COLUMNS] = df[NUMERIC_COLUMNS].ffill().bfill()

    # Physical derived feature: unmetered active energy (Wh per min approx)
    df["Sub_metering_other"] = (
        (df["Global_active_power"] * 1000.0 / 60.0)
        - (df["Sub_metering_1"] + df["Sub_metering_2"] + df["Sub_metering_3"])
    ).clip(lower=0.0).astype("float32")

    validate_power_dataframe(df)

    audit = {
        "raw_rows": raw_rows,
        "clean_rows_1min": int(len(df)),
        "duplicate_timestamps_removed": dup_count,
        "missing_before_imputation": missing_before,
        "total_missing_before": int(sum(missing_before.values())),
        "total_missing_after": int(df[NUMERIC_COLUMNS].isna().sum().sum()),
        "start_timestamp": str(df.index.min()),
        "end_timestamp": str(df.index.max()),
        "columns": list(df.columns),
    }
    return df, audit


def resample_hourly(df_min: pd.DataFrame, freq: str = "h") -> pd.DataFrame:
    """Aggregate 1-minute telemetry to hourly resolution using physically consistent rules."""
    agg_rules = {
        "Global_active_power": "mean",
        "Global_reactive_power": "mean",
        "Voltage": "mean",
        "Global_intensity": "mean",
        "Sub_metering_1": "sum",
        "Sub_metering_2": "sum",
        "Sub_metering_3": "sum",
        "Sub_metering_other": "sum",
    }
    hourly = df_min.resample(freq).agg(agg_rules)
    hourly = hourly.ffill().bfill().astype("float32")
    validate_power_dataframe(hourly)
    return hourly


def prepare_datasets(
    cfg: Dict[str, Any] | None = None,
    force_download: bool = False,
    force_reprocess: bool = False,
) -> Dict[str, Any]:
    """Ensure raw archive is downloaded and both 1-min and hourly Parquet files exist."""
    cfg = cfg or load_config()
    dirs = ensure_project_dirs(cfg)
    data_cfg = cfg["data"]

    raw_zip = dirs["raw_data_dir"] / data_cfg["raw_zip_name"]
    raw_txt = dirs["raw_data_dir"] / data_cfg["raw_txt_name"]
    minute_parquet = dirs["processed_data_dir"] / data_cfg["minute_parquet"]
    hourly_parquet = dirs["processed_data_dir"] / data_cfg["hourly_parquet"]
    audit_json = dirs["metrics_dir"] / "dataset_audit.json"

    import json

    if (
        minute_parquet.exists()
        and hourly_parquet.exists()
        and audit_json.exists()
        and not force_download
        and not force_reprocess
    ):
        with audit_json.open("r", encoding="utf-8") as f:
            audit = json.load(f)
        return {
            "minute_path": minute_parquet,
            "hourly_path": hourly_parquet,
            "audit": audit,
        }

    download_dataset(data_cfg["source_url"], raw_zip, force=force_download)
    extract_dataset(raw_zip, raw_txt, force=force_download)
    df_min, audit = load_raw_power_data(raw_txt)
    df_hourly = resample_hourly(df_min, freq=data_cfg.get("resample_freq", "h"))

    df_min.to_parquet(minute_parquet, compression="snappy")
    df_hourly.to_parquet(hourly_parquet, compression="snappy")

    audit.update(
        {
            "dataset_name": data_cfg["dataset_name"],
            "source_url": data_cfg["source_url"],
            "license": data_cfg["license"],
            "hourly_rows": int(len(df_hourly)),
            "minute_parquet_mb": round(minute_parquet.stat().st_size / (1024 ** 2), 2),
            "hourly_parquet_mb": round(hourly_parquet.stat().st_size / (1024 ** 2), 2),
            "target_summary": {
                "mean_kw": round(float(df_hourly["Global_active_power"].mean()), 4),
                "std_kw": round(float(df_hourly["Global_active_power"].std()), 4),
                "min_kw": round(float(df_hourly["Global_active_power"].min()), 4),
                "max_kw": round(float(df_hourly["Global_active_power"].max()), 4),
                "median_kw": round(float(df_hourly["Global_active_power"].median()), 4),
            },
        }
    )

    with audit_json.open("w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    return {
        "minute_path": minute_parquet,
        "hourly_path": hourly_parquet,
        "audit": audit,
    }


def load_hourly_data(cfg: Dict[str, Any] | None = None) -> pd.DataFrame:
    """Load preprocessed hourly Parquet dataset."""
    cfg = cfg or load_config()
    path = resolve_path(cfg["paths"]["processed_data_dir"]) / cfg["data"]["hourly_parquet"]
    if not path.exists():
        raise FileNotFoundError(
            f"Hourly processed dataset not found at {path}. Run `python scripts/run_pipeline.py` first."
        )
    df = pd.read_parquet(path)
    df.index = pd.to_datetime(df.index)
    return df


def load_minute_data(cfg: Dict[str, Any] | None = None, max_rows: int | None = None) -> pd.DataFrame:
    """Load preprocessed 1-minute Parquet dataset (optionally capped to max_rows)."""
    cfg = cfg or load_config()
    path = resolve_path(cfg["paths"]["processed_data_dir"]) / cfg["data"]["minute_parquet"]
    if not path.exists():
        raise FileNotFoundError(
            f"1-minute processed dataset not found at {path}. Run `python scripts/run_pipeline.py` first."
        )
    df = pd.read_parquet(path)
    df.index = pd.to_datetime(df.index)
    if max_rows is not None:
        df = df.iloc[:max_rows]
    return df
