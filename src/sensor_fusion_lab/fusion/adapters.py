"""Sensor-specific processing, kept OUTSIDE the common fusion engine.

Every sensor type has quirks: its own coordinate frame, units, clock,
known biases, an over- or under-stated accuracy. An *adapter* turns one
sensor's raw output into the common observation model, so the fusion engine
never needs to know which kind of sensor a measurement came from.

Our synthetic sensors already report Cartesian (x, y) in the shared frame, so
the adapter here does only what can still be needed:

* ``enabled``           - include the sensor or not;
* ``covariance_scale``  - multiply the reported covariance R. Use it when a
  sensor is known to be over-confident (scale > 1) - for example after
  checking its NEES in Phase 2. It changes what the engine *believes*, not
  the measurements.

Later adapters (a camera in Phase 7, an external dataset in Phase 8) will do
the heavy lifting here: pixel -> world transformation, unit conversion,
clock correction - still outside the engine.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True, slots=True)
class SensorAdapterConfig:
    sensor_id: str
    enabled: bool = True
    covariance_scale: float = 1.0

    def problems(self) -> list[str]:
        if not (isinstance(self.covariance_scale, (int, float)) and math.isfinite(self.covariance_scale)
                and self.covariance_scale > 0):
            return [f"sensor {self.sensor_id!r}: covariance_scale must be > 0, got {self.covariance_scale!r}"]
        return []

    def to_dict(self) -> dict:
        return {"sensor_id": self.sensor_id, "enabled": bool(self.enabled),
                "covariance_scale": float(self.covariance_scale)}


def apply_adapters(observations: pd.DataFrame, adapters: list[SensorAdapterConfig]) -> pd.DataFrame:
    """Observations of the enabled sensors, with their covariances scaled."""
    by_id = {a.sensor_id: a for a in adapters}
    unknown = sorted(set(observations["sensor_id"]) - set(by_id))
    if unknown:
        raise ValueError(f"no adapter configured for sensor(s) {unknown}")
    enabled = [a.sensor_id for a in adapters if a.enabled]
    out = observations[observations["sensor_id"].isin(enabled)].copy()
    scale = out["sensor_id"].map({a.sensor_id: float(a.covariance_scale) for a in adapters})
    for column in ("cov_xx", "cov_xy", "cov_yy"):
        out[column] = out[column] * scale
    return out.reset_index(drop=True)


def correlated_copy(observations: pd.DataFrame, sensor_id: str, copy_id: str) -> pd.DataFrame:
    """A second "sensor" that reports exactly the same measurements as
    ``sensor_id`` - perfectly correlated errors.

    This is an experiment, not a real sensor: it shows what happens when two
    inputs share their errors (a relay of the same radar feed, two sensors
    with a common calibration bias) but the engine treats them as
    independent. The fused estimate becomes *more confident* but not more
    accurate.
    """
    source = observations[observations["sensor_id"] == sensor_id]
    if source.empty:
        raise ValueError(f"sensor {sensor_id!r} has no observations to copy")
    copy = source.copy()
    copy["sensor_id"] = copy_id
    copy["observation_id"] = copy_id + "-" + source["observation_id"].str.rsplit("-", n=1).str[-1]
    copy["sensor_track_id"] = None
    return copy
