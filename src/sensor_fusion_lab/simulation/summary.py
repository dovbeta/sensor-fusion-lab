"""Descriptive statistics of a ground-truth scenario.

These are not accuracy metrics - there is nothing to be accurate *about* yet.
They describe the scenario so you can judge how hard it will be for later
phases: how fast objects move, how much they maneuver, and how close they
come to each other (close objects are where data association gets hard).

All values are computed on the sampled grid. The closest approach between two
objects can fall between samples, so ``min_separation_m`` is an upper bound on
the true continuous-time minimum; a smaller ``dt`` tightens it.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd

from sensor_fusion_lab.simulation.ground_truth import GroundTruth


def object_summary(gt: GroundTruth) -> pd.DataFrame:
    """One row per object: start/end, path length and speed statistics."""
    rows = []
    for obj in gt.config.objects:
        track = gt.for_object(obj.object_id)
        xy = track[["x", "y"]].to_numpy()
        speed = np.hypot(track["vx"].to_numpy(), track["vy"].to_numpy())
        rows.append(
            {
                "object_id": obj.object_id,
                "motion_model": obj.motion_model,
                "maneuvers": len(obj.maneuvers),
                "start_x": xy[0, 0],
                "start_y": xy[0, 1],
                "end_x": xy[-1, 0],
                "end_y": xy[-1, 1],
                "path_length_m": float(np.sum(np.hypot(*np.diff(xy, axis=0).T))),
                "speed_min": float(speed.min()),
                "speed_mean": float(speed.mean()),
                "speed_max": float(speed.max()),
            }
        )
    return pd.DataFrame(rows)


def pairwise_separation(gt: GroundTruth) -> pd.DataFrame:
    """Closest sampled approach for every pair of objects."""
    positions = {
        object_id: gt.for_object(object_id)[["x", "y"]].to_numpy() for object_id in gt.object_ids
    }
    times = gt.times
    rows = []
    for a, b in combinations(gt.object_ids, 2):
        distance = np.hypot(*(positions[a] - positions[b]).T)
        k = int(np.argmin(distance))
        rows.append({"object_a": a, "object_b": b, "min_separation_m": float(distance[k]), "at_t": float(times[k])})
    return pd.DataFrame(rows, columns=["object_a", "object_b", "min_separation_m", "at_t"])


def scenario_metrics(gt: GroundTruth) -> dict[str, Any]:
    """Headline numbers stored with the experiment record."""
    states = gt.states
    pairs = pairwise_separation(gt)
    metrics: dict[str, Any] = {
        "n_objects": len(gt.object_ids),
        "n_steps": gt.config.n_steps,
        "n_samples": len(states),
        "duration_s": gt.config.duration_s,
        "dt_s": gt.config.dt_s,
        "n_maneuvers": sum(len(obj.maneuvers) for obj in gt.config.objects),
        "x_extent_m": [float(states["x"].min()), float(states["x"].max())],
        "y_extent_m": [float(states["y"].min()), float(states["y"].max())],
        "max_speed_mps": float(np.hypot(states["vx"], states["vy"]).max()),
        "min_separation_m": None,
        "min_separation_pair": None,
        "min_separation_t": None,
    }
    if not pairs.empty:
        closest = pairs.loc[pairs["min_separation_m"].idxmin()]
        metrics["min_separation_m"] = float(closest["min_separation_m"])
        metrics["min_separation_pair"] = [closest["object_a"], closest["object_b"]]
        metrics["min_separation_t"] = float(closest["at_t"])
    return metrics
