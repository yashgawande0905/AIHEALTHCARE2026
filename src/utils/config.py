"""Configuration loading. All paths come from configs/*.yaml."""
from __future__ import annotations

from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"


def load_config(name: str = "paths") -> dict:
    with open(CONFIG_DIR / f"{name}.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def nacc_dirs() -> dict[str, Path]:
    """Standard NACC working directories (created on demand)."""
    root = Path(load_config()["data"]["nacc"])
    names = ["raw_archives", "extracted_t1", "metadata_derived", "manifests", "validated",
             "preprocessing", "qc", "review", "logs"]
    out = {n: root / n for n in names}
    for p in out.values():
        p.mkdir(parents=True, exist_ok=True)
    return out
