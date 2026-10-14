"""Sensor configuration validation and dict/YAML round trips."""

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from sensor_fusion_lab.experiments.record import config_hash
from sensor_fusion_lab.sensors import SensorConfig, SensorSuiteConfig, suite_from_dict, suite_to_dict
from sensor_fusion_lab.simulation import ConfigError

PRESETS = sorted((Path(__file__).parent.parent / "configs" / "sensors").glob("*.yaml"))


def problems(suite: SensorSuiteConfig) -> str:
    with pytest.raises(ConfigError) as info:
        suite.validate()
    return "\n".join(info.value.problems)


@pytest.mark.parametrize(
    "changes, fragment",
    [
        ({"rate_hz": 0.0}, "rate_hz"),
        ({"rate_hz": 1000.0}, "rate_hz"),
        ({"time_offset_s": -1.0}, "time_offset_s"),
        ({"noise_std": (-1.0, 1.0)}, "noise_std"),
        ({"noise_std": (0.0, 0.0)}, "reported_std must be two numbers > 0"),
        ({"reported_std": (0.0, 1.0)}, "reported_std"),
        ({"detection_probability": 1.5}, "detection_probability"),
        ({"latency_s": -0.1}, "latency_s"),
        ({"latency_jitter_s": float("nan")}, "latency_jitter_s"),
        ({"false_alarms_per_scan": -1.0}, "false_alarms_per_scan"),
        ({"field_of_view": (10.0, 0.0, 0.0, 10.0)}, "field_of_view"),
    ],
)
def test_invalid_sensor(changes, fragment):
    assert fragment in problems(SensorSuiteConfig(1, (replace(SensorConfig("s"), **changes),)))


def test_suite_level_problems():
    text = problems(SensorSuiteConfig(-1, (SensorConfig("x"), SensorConfig("x"), SensorConfig(""))))
    assert "seed" in text and "duplicate id" in text and "id must be a non-empty" in text
    assert "at least one sensor" in problems(SensorSuiteConfig(1, ()))


def test_zero_noise_allowed_with_explicit_reported_std():
    SensorSuiteConfig(1, (SensorConfig("s", noise_std=(0.0, 0.0), reported_std=(0.5, 0.5)),)).validate()


def test_round_trip_and_hash_ignore_int_vs_float():
    as_ints = SensorSuiteConfig(3, (SensorConfig("s", rate_hz=5, noise_std=(8, 8), field_of_view=(0, 1, 0, 1)),))
    data = suite_to_dict(as_ints)
    parsed = suite_from_dict(yaml.safe_load(yaml.safe_dump(data)))
    assert parsed == as_ints
    assert config_hash(suite_to_dict(parsed)) == config_hash(data)


def test_from_dict_errors():
    with pytest.raises(ConfigError, match="unknown field"):
        suite_from_dict({"seed": 1, "sensors": [{"id": "s", "noise": 3}]})
    with pytest.raises(ConfigError, match="noise_std"):
        suite_from_dict({"seed": 1, "sensors": [{"id": "s", "noise_std": [1]}]})


@pytest.mark.parametrize("path", PRESETS, ids=lambda p: p.stem)
def test_sensor_presets_are_valid(path):
    suite_from_dict({"seed": 0, **yaml.safe_load(path.read_text(encoding="utf-8"))})


def test_sensor_presets_exist():
    assert len(PRESETS) >= 3
