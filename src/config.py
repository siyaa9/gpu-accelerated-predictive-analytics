"""Configuration loader and typed helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def load_config(config_path: str | Path | None = None) -> Dict[str, Any]:
    """Load YAML experiment configuration and return as dictionary."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid YAML configuration format in {path}")
    return cfg


def resolve_path(relative_path: str | Path) -> Path:
    """Resolve a path relative to the project root."""
    p = Path(relative_path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def ensure_project_dirs(cfg: Dict[str, Any]) -> Dict[str, Path]:
    """Ensure all configured project output directories exist."""
    dirs: Dict[str, Path] = {}
    for key, rel_path in cfg.get("paths", {}).items():
        path = resolve_path(rel_path)
        path.mkdir(parents=True, exist_ok=True)
        dirs[key] = path
    return dirs
