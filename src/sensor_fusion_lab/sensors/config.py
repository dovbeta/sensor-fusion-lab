"""Configuration of synthetic sensors.

Each sensor scans the world periodically. At every scan, for every object
inside its field of view, it independently

1. *detects* the object with probability ``detection_probability``
   (otherwise: a missed detection - no report at all);
2. if detected, reports the true position plus Gaussian noise:
   ``z = p_true + v``, ``v ~ N(0, diag(noise_std^2))``;
3. reports alongside it a covariance ``R = diag(reported_std^2)`` - the
   sensor's *claim* about its own accuracy;
4. delivers the report ``latency_s + U(0, latency_jitter_s)`` seconds after
   the measurement.

In addition, each scan produces a Poisson-distributed number of false alarms
(mean ``false_alarms_per_scan``) uniformly inside the field of view.

``noise_std`` vs ``reported_std``
---------------------------------
``noise_std`` is how noisy the sensor *really* is (used by the simulator).
``reported_std`` is how noisy the sensor *says* it is (passed to algorithms
through the covariance). They are equal for an honest, well-calibrated
sensor (the default). Making them differ models an over-confident sensor
(reported < real) or a conservative one (reported > real) - a common
real-world problem that fusion must survive.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

from sensor_fusion_lab.rng import MAX_SEED
from sensor_fusion_lab.simulation.config import ConfigError

MAX_SENSORS = 8
MAX_RATE_HZ = 100.0
MAX_FALSE_ALARMS_PER_SCAN = 50.0

FieldOfView = tuple[float, float, float, float]  # x_min, x_max, y_min, y_max


@dataclass(frozen=True, slots=True)
class SensorConfig:
    """One synthetic position sensor. Units: s, Hz, m."""

    sensor_id: str
    rate_hz: float = 1.0
    time_offset_s: float = 0.0
    noise_std: tuple[float, float] = (5.0, 5.0)
    reported_std: tuple[float, float] | None = None  # None = same as noise_std
    detection_probability: float = 0.9
    latency_s: float = 0.0
    latency_jitter_s: float = 0.0
    false_alarms_per_scan: float = 0.0
    field_of_view: FieldOfView | None = None  # None = whole scenario area (auto)
    reports_track_ids: bool = False

    @property
    def period_s(self) -> float:
        return 1.0 / self.rate_hz

    @property
    def effective_reported_std(self) -> tuple[float, float]:
        return self.reported_std if self.reported_std is not None else self.noise_std


@dataclass(frozen=True, slots=True)
class SensorSuiteConfig:
    """All sensors of one experiment plus the seed for their randomness.

    Each sensor draws from its own random stream derived from ``seed`` and its
    ID, so adding or changing one sensor never changes another's output.
    """

    seed: int
    sensors: tuple[SensorConfig, ...]

    def validate(self) -> "SensorSuiteConfig":
        problems = _suite_problems(self)
        if problems:
            raise ConfigError(problems)
        return self


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _sensor_problems(sensor: SensorConfig) -> list[str]:
    p: list[str] = []
    label = f"sensor {sensor.sensor_id!r}"
    if not _finite(sensor.rate_hz) or not 0 < sensor.rate_hz <= MAX_RATE_HZ:
        p.append(f"{label}: rate_hz must be in (0, {MAX_RATE_HZ:g}], got {sensor.rate_hz!r}")
    if not _finite(sensor.time_offset_s) or sensor.time_offset_s < 0:
        p.append(f"{label}: time_offset_s must be >= 0, got {sensor.time_offset_s!r}")
    if not (len(sensor.noise_std) == 2 and all(_finite(s) and s >= 0 for s in sensor.noise_std)):
        p.append(f"{label}: noise_std must be two numbers >= 0, got {sensor.noise_std!r}")
    reported = sensor.effective_reported_std
    if not (len(reported) == 2 and all(_finite(s) and s > 0 for s in reported)):
        p.append(
            f"{label}: reported_std must be two numbers > 0 (a covariance of zero would claim perfect "
            f"certainty); got {reported!r}. Set reported_std when noise_std is 0."
        )
    if not _finite(sensor.detection_probability) or not 0 <= sensor.detection_probability <= 1:
        p.append(f"{label}: detection_probability must be in [0, 1], got {sensor.detection_probability!r}")
    for name in ("latency_s", "latency_jitter_s"):
        value = getattr(sensor, name)
        if not _finite(value) or value < 0:
            p.append(f"{label}: {name} must be >= 0, got {value!r}")
    if not _finite(sensor.false_alarms_per_scan) or not 0 <= sensor.false_alarms_per_scan <= MAX_FALSE_ALARMS_PER_SCAN:
        p.append(
            f"{label}: false_alarms_per_scan must be in [0, {MAX_FALSE_ALARMS_PER_SCAN:g}], "
            f"got {sensor.false_alarms_per_scan!r}"
        )
    fov = sensor.field_of_view
    if fov is not None:
        if not (len(fov) == 4 and all(_finite(v) for v in fov) and fov[0] < fov[1] and fov[2] < fov[3]):
            p.append(f"{label}: field_of_view must be [x_min, x_max, y_min, y_max] with min < max, got {fov!r}")
    return p


def _suite_problems(suite: SensorSuiteConfig) -> list[str]:
    problems: list[str] = []
    if not isinstance(suite.seed, int) or isinstance(suite.seed, bool) or not 0 <= suite.seed <= MAX_SEED:
        problems.append(f"seed must be an integer in [0, {MAX_SEED}], got {suite.seed!r}")
    if not suite.sensors:
        problems.append("configure at least one sensor")
    if len(suite.sensors) > MAX_SENSORS:
        problems.append(f"at most {MAX_SENSORS} sensors are supported, got {len(suite.sensors)}")
    seen: set[str] = set()
    for index, sensor in enumerate(suite.sensors):
        if not isinstance(sensor.sensor_id, str) or not sensor.sensor_id.strip():
            problems.append(f"sensor #{index + 1}: id must be a non-empty string")
        elif sensor.sensor_id in seen:
            problems.append(f"sensor {sensor.sensor_id!r}: duplicate id")
        seen.add(sensor.sensor_id)
        problems.extend(_sensor_problems(sensor))
    return problems


# --------------------------------------------------------------------------- #
# Dictionary / YAML
# --------------------------------------------------------------------------- #

_FIELDS = (
    "rate_hz", "time_offset_s", "noise_std", "reported_std", "detection_probability", "latency_s",
    "latency_jitter_s", "false_alarms_per_scan", "field_of_view", "reports_track_ids",
)


def _tuple(value: Any, length: int, what: str, problems: list[str]):
    if value is None:
        return None
    if isinstance(value, (list, tuple)) and len(value) == length:
        try:
            return tuple(float(v) for v in value)
        except (TypeError, ValueError):
            pass
    problems.append(f"{what} must be a list of {length} numbers, got {value!r}")
    return None


def sensor_from_dict(data: Mapping[str, Any], where: str, problems: list[str]) -> SensorConfig:
    unknown = sorted(set(data) - set(_FIELDS) - {"id"})
    if unknown:
        problems.append(f"{where}: unknown field(s) {', '.join(unknown)}")
    values: dict[str, Any] = {}
    for name in ("rate_hz", "time_offset_s", "detection_probability", "latency_s", "latency_jitter_s",
                 "false_alarms_per_scan"):
        if name in data:
            raw = data[name]
            if _finite(raw):
                values[name] = float(raw)
            else:
                problems.append(f"{where}.{name} must be a number, got {raw!r}")
    if "noise_std" in data:
        values["noise_std"] = _tuple(data["noise_std"], 2, f"{where}.noise_std", problems) or (math.nan, math.nan)
    if data.get("reported_std") is not None:
        values["reported_std"] = _tuple(data["reported_std"], 2, f"{where}.reported_std", problems)
    if data.get("field_of_view") is not None:
        values["field_of_view"] = _tuple(data["field_of_view"], 4, f"{where}.field_of_view", problems)
    if "reports_track_ids" in data:
        if isinstance(data["reports_track_ids"], bool):
            values["reports_track_ids"] = data["reports_track_ids"]
        else:
            problems.append(f"{where}.reports_track_ids must be true or false")
    return SensorConfig(sensor_id=str(data.get("id", "")).strip(), **values)


def suite_from_dict(data: Mapping[str, Any]) -> SensorSuiteConfig:
    """Parse ``{"seed": ..., "sensors": [...]}`` and validate."""
    problems: list[str] = []
    sensors = tuple(sensor_from_dict(s, f"sensors[{i}]", problems) for i, s in enumerate(data.get("sensors") or []))
    if problems:
        raise ConfigError(problems)
    return SensorSuiteConfig(seed=data.get("seed", 0), sensors=sensors).validate()


def _floats(values) -> list[float] | None:
    return [float(v) for v in values] if values is not None else None


def sensor_to_dict(sensor: SensorConfig) -> dict[str, Any]:
    """Canonical form: numbers as floats, so the config hash does not depend
    on whether someone typed ``5`` or ``5.0``."""
    return {
        "id": sensor.sensor_id,
        "rate_hz": float(sensor.rate_hz),
        "time_offset_s": float(sensor.time_offset_s),
        "noise_std": _floats(sensor.noise_std),
        "reported_std": _floats(sensor.reported_std),
        "detection_probability": float(sensor.detection_probability),
        "latency_s": float(sensor.latency_s),
        "latency_jitter_s": float(sensor.latency_jitter_s),
        "false_alarms_per_scan": float(sensor.false_alarms_per_scan),
        "field_of_view": _floats(sensor.field_of_view),
        "reports_track_ids": bool(sensor.reports_track_ids),
    }


def suite_to_dict(suite: SensorSuiteConfig) -> dict[str, Any]:
    return {"seed": suite.seed, "sensors": [sensor_to_dict(s) for s in suite.sensors]}
