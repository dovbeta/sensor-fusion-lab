"""The observation model: what a sensor reports, and all an algorithm may see.

Tracking, association and fusion code consumes observations and nothing
else. This module deliberately depends on nothing in ``simulation`` or
``sensors``, so algorithms can import it without any path to ground truth.

One observation = one row with these columns:

=================  ==========================================================
observation_id     unique within an experiment, e.g. ``sensor-a-000042``
sensor_id          which sensor produced it
measured_at        when the measurement was taken [s since scenario start];
                   the instant the reported position refers to
delivered_at       when it reaches the processing system [s]; measured_at
                   plus latency. An algorithm can only *act* at delivered_at
                   but must *reason* about measured_at.
x, y               measured position [m], in the shared world frame
cov_xx, cov_xy,    the sensor's reported measurement covariance R [m^2]:
cov_yy               R = [[cov_xx, cov_xy], [cov_xy, cov_yy]]
class_label        optional object class reported by the sensor (empty for
                   now: the synthetic objects have no classes yet)
sensor_track_id    optional track ID assigned *by the sensor itself*. Only
                   meaningful within one sensor: equal IDs from two sensors
                   say nothing about the objects being the same.
=================  ==========================================================

What is *not* here: which object produced the observation, or whether it is
a false alarm. Working that out is the job of data association; the
simulator keeps that answer key separately for evaluation.

Simulation assumption (not a property of real sensors): all synthetic
sensors measure Cartesian ``(x, y)`` directly in one shared world frame.
Real radars measure range/bearing in their own frame, cameras measure
pixels; they need conversion (and its uncertainty) before fusion.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

OBSERVATION_COLUMNS: tuple[str, ...] = (
    "observation_id",
    "sensor_id",
    "measured_at",
    "delivered_at",
    "x",
    "y",
    "cov_xx",
    "cov_xy",
    "cov_yy",
    "class_label",
    "sensor_track_id",
)
STRING_COLUMNS: tuple[str, ...] = ("observation_id", "sensor_id", "class_label", "sensor_track_id")


def covariance_matrices(observations: pd.DataFrame) -> np.ndarray:
    """Reported covariance R of each observation, shape ``(n, 2, 2)``."""
    xx, xy, yy = (observations[c].to_numpy(float) for c in ("cov_xx", "cov_xy", "cov_yy"))
    return np.stack([np.stack([xx, xy], axis=-1), np.stack([xy, yy], axis=-1)], axis=-2)


def in_delivery_order(observations: pd.DataFrame) -> pd.DataFrame:
    """Observations in the order a processing system would receive them."""
    return observations.sort_values(["delivered_at", "observation_id"], kind="stable").reset_index(drop=True)


def validate_observations(observations: pd.DataFrame) -> list[str]:
    """Structural checks; returns a list of problems (empty if valid)."""
    problems = []
    missing = [c for c in OBSERVATION_COLUMNS if c not in observations.columns]
    if missing:
        return [f"missing columns: {', '.join(missing)}"]
    if observations["observation_id"].duplicated().any():
        problems.append("observation_id values are not unique")
    if (observations["delivered_at"] < observations["measured_at"]).any():
        problems.append("some observations are delivered before they are measured")
    if len(observations):
        cov = covariance_matrices(observations)
        det = cov[:, 0, 0] * cov[:, 1, 1] - cov[:, 0, 1] ** 2
        if (cov[:, 0, 0] <= 0).any() or (det <= 0).any():
            problems.append("some covariance matrices are not positive definite")
    return problems
