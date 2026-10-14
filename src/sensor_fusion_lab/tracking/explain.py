"""Recompute one predict + update step of a stored track, exposing every
intermediate matrix. Used by the UI's step-by-step view.

The tracker stores each track's posterior mean and full covariance at every
scan, so any update can be replayed exactly from the previous row - the
result must equal the stored next row (tested).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from sensor_fusion_lab.observations import covariance_matrices
from sensor_fusion_lab.tracking import kalman
from sensor_fusion_lab.tracking.tracker import covariance_from_row


@dataclass(frozen=True, slots=True)
class StepExplanation:
    track_id: str
    t_prev: float
    t: float
    dt: float
    x_prev: np.ndarray
    P_prev: np.ndarray
    F: np.ndarray
    Q: np.ndarray
    x_pred: np.ndarray
    P_pred: np.ndarray
    observation_id: str
    z: np.ndarray
    R: np.ndarray
    update: kalman.UpdateResult


def update_times(states: pd.DataFrame, track_id: str) -> list[float]:
    """Times at which ``track_id`` was updated with a measurement (excluding
    its creation, which has no previous state to predict from)."""
    track = states[states["track_id"] == track_id].sort_values("t")
    return track["t"].iloc[1:][track["updated"].iloc[1:].to_numpy(bool)].tolist()


def explain_update(states: pd.DataFrame, observations: pd.DataFrame, track_id: str, t: float,
                   process_noise_q: float) -> StepExplanation:
    track = states[states["track_id"] == track_id].sort_values("t").reset_index(drop=True)
    k = int(np.flatnonzero(np.isclose(track["t"].to_numpy(float), t))[0])
    if k == 0 or not bool(track.loc[k, "updated"]):
        raise ValueError(f"{track_id} has no measurement update at t = {t} to explain")
    prev, row = track.loc[k - 1], track.loc[k]
    x_prev = prev[["x", "y", "vx", "vy"]].to_numpy(float)
    P_prev = covariance_from_row(prev)
    dt = float(row["t"] - prev["t"])
    x_pred, P_pred = kalman.predict(x_prev, P_prev, dt, process_noise_q)
    observation = observations[observations["observation_id"] == row["observation_id"]]
    z = observation[["x", "y"]].to_numpy(float)[0]
    R = covariance_matrices(observation)[0]
    return StepExplanation(
        track_id=track_id, t_prev=float(prev["t"]), t=float(row["t"]), dt=dt, x_prev=x_prev, P_prev=P_prev,
        F=kalman.transition_matrix(dt), Q=kalman.process_noise(dt, process_noise_q), x_pred=x_pred, P_pred=P_pred,
        observation_id=str(row["observation_id"]), z=z, R=R, update=kalman.update(x_pred, P_pred, z, R),
    )
