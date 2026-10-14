"""Centralized observation-level fusion engine.

Observation-level ("measurement-level", "central") fusion: the observations
of all sensors go into ONE tracker. Each track is updated by whichever sensor
saw the object, every update weighted by that observation's covariance R. A
precise sensor pulls the estimate strongly, a noisy one gently - that is the
whole fusion rule, and it is the Kalman update you already know.

Pipeline (sensor-specific -> common):

    raw observations
      -> adapters (per sensor: enable, covariance scale)     fusion/adapters.py
      -> time handling (order, buffer, drop late)            fusion/timing.py
      -> common tracker: predict / associate / update        tracking/
      -> fused tracks

The engine never asks which kind of sensor produced an observation.

Assumption that matters: the Kalman update treats measurement errors as
independent - between sensors and over time. If two inputs share their
errors (see ``adapters.correlated_copy``), the fused covariance becomes too
small: the engine is more confident than it should be.

Track-level fusion (not implemented here) is the alternative: each sensor
runs its own tracker and only tracks are combined. It needs less bandwidth
and works with sensors that only output tracks, but the track estimates are
correlated (they share the object's motion and, over time, their own
history), so combining them as if independent double-counts information;
methods such as covariance intersection exist for that.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from sensor_fusion_lab.fusion.adapters import SensorAdapterConfig, apply_adapters, correlated_copy
from sensor_fusion_lab.fusion.timing import Stream, TimeHandling, order_stream
from sensor_fusion_lab.tracking.tracker import TrackerConfig, TrackingResult, run_tracker

CORRELATED_COPY_ID = "copy-of-{}"


@dataclass(frozen=True, slots=True)
class FusionConfig:
    adapters: tuple[SensorAdapterConfig, ...]
    timing: TimeHandling
    tracker: TrackerConfig
    correlated_copy_of: str | None = None

    @property
    def sensor_ids(self) -> list[str]:
        ids = [a.sensor_id for a in self.adapters if a.enabled]
        if self.correlated_copy_of:
            ids.append(CORRELATED_COPY_ID.format(self.correlated_copy_of))
        return ids


@dataclass(frozen=True, slots=True)
class FusionResult:
    config: FusionConfig
    tracking: TrackingResult
    stream: Stream


def run_fusion(observations: pd.DataFrame, config: FusionConfig) -> FusionResult:
    """Fuse observations (algorithm-facing data only) into tracks."""
    adapted = apply_adapters(observations, list(config.adapters))
    if config.correlated_copy_of:
        if config.correlated_copy_of not in set(adapted["sensor_id"]):
            raise ValueError(f"correlated copy source {config.correlated_copy_of!r} is not an enabled sensor")
        copy = correlated_copy(adapted, config.correlated_copy_of, CORRELATED_COPY_ID.format(config.correlated_copy_of))
        adapted = pd.concat([adapted, copy], ignore_index=True)
    stream = order_stream(adapted, config.timing)
    tracker_input = stream.processed.drop(columns=["processed_at"])
    tracking = run_tracker(tracker_input, config.tracker, presorted=True)
    return FusionResult(config=config, tracking=tracking, stream=stream)
