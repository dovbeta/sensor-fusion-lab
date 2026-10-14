"""Small Streamlit helpers shared by pages."""

from __future__ import annotations

from pathlib import Path

import streamlit as st
import yaml

from sensor_fusion_lab.experiments.store import ExperimentStore

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PRESET_DIR = PROJECT_ROOT / "configs" / "scenarios"
SENSOR_PRESET_DIR = PROJECT_ROOT / "configs" / "sensors"


def store() -> ExperimentStore:
    return ExperimentStore()


def presets(directory: Path = PRESET_DIR) -> dict[str, dict]:
    """Preset files, name -> parsed YAML (scenarios by default)."""
    result = {}
    for path in sorted(directory.glob("*.yaml")):
        with path.open(encoding="utf-8") as handle:
            result[path.stem] = yaml.safe_load(handle)
    return result


def to_yaml(data: dict) -> str:
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True)


def fmt_metric(value, unit: str = "", digits: int = 1) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:,.{digits}f}{unit}"
    return f"{value}{unit}"


def sensor_presets() -> dict[str, dict]:
    return presets(SENSOR_PRESET_DIR)
