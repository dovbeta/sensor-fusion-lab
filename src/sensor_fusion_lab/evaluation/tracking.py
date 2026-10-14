"""Basic evaluation of tracker output against ground truth (Phase 3).

The evaluator is allowed to read ground truth; the tracker is not. Ground-
truth object IDs are used here only to *score* the result.

Matching
--------
At every time the tracker produced estimates, confirmed tracks are matched
to the true objects inside the sensor's field of view by an optimal
one-to-one assignment (Hungarian algorithm, ``scipy.optimize.
linear_sum_assignment``) minimising total position distance. Pairs farther
apart than ``match_distance_m`` are not matched. Tentative tracks are not
considered output and are ignored.

Metrics (deliberately simple; Phase 6 adds standard multi-target metrics)
----------------------------------------------------------------------
* ``position_rmse_m`` / ``velocity_rmse_mps`` - error of matched estimates.
* ``measurement_rmse_m`` - error of the raw measurements of the same sensor,
  for comparison: is the filtered estimate better than the input?
* ``mean_position_nees`` - e^T P_pos^-1 e for matched estimates. About 2 if
  the filter's own uncertainty is realistic; much larger = over-confident
  filter (too small P, often too small q); much smaller = too cautious.
* ``coverage`` - share of (object, time) pairs with a matched confirmed track.
* ``false_tracks`` - confirmed tracks matched less than half of the time.
* ``fragmentation`` - extra tracks per object (1 object followed by 3
  tracks over time = 2).
* ``id_switches`` - times the track matched to an object changes.

Limitation: estimates exist only at the sensor's scans that produced at least
one observation; scans with no reports at all are not evaluated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from sensor_fusion_lab.simulation.ground_truth import GroundTruth
from sensor_fusion_lab.simulation.motion import evaluate
from sensor_fusion_lab.tracking.tracker import CONFIRMED

MATCH_COLUMNS = ["t", "track_id", "object_id", "distance_m", "error_x", "error_y", "error_vx", "error_vy",
                 "position_nees"]


@dataclass(frozen=True, slots=True)
class TrackingEvaluation:
    matches: pd.DataFrame  # matched (t, track, object) with errors
    per_object: pd.DataFrame
    per_track: pd.DataFrame
    metrics: dict[str, Any]


def _truth_at(gt: GroundTruth, times: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    return {obj.object_id: evaluate(obj, times)[:2] for obj in gt.config.objects}


def _inside(points: np.ndarray, fov) -> np.ndarray:
    """``fov``: None (everywhere), one rectangle, or a list of rectangles (union -
    an object seen by any of several sensors should be tracked)."""
    if fov is None:
        return np.ones(len(points), bool)
    rectangles = fov if isinstance(fov[0], (list, tuple)) else [fov]
    inside = np.zeros(len(points), bool)
    for x0, x1, y0, y1 in rectangles:
        inside |= (points[:, 0] >= x0) & (points[:, 0] <= x1) & (points[:, 1] >= y0) & (points[:, 1] <= y1)
    return inside


def evaluate_tracking(
    states: pd.DataFrame,
    gt: GroundTruth,
    *,
    match_distance_m: float,
    field_of_view=None,
    measurement_errors: pd.DataFrame | None = None,
) -> TrackingEvaluation:
    """Score tracker ``states`` against ``gt``.

    ``measurement_errors`` (optional): the sensor's answer-key rows with
    ``error_x``/``error_y`` for true detections, used for the raw baseline.
    """
    if match_distance_m <= 0:
        raise ValueError("match_distance_m must be > 0")
    times = np.unique(states["t"].to_numpy(float))
    truth = _truth_at(gt, times)
    object_ids = gt.object_ids
    confirmed = states[states["status"] == CONFIRMED]
    by_time = {t: group for t, group in confirmed.groupby("t", sort=True)}

    rows = []
    truth_present = 0
    for k, t in enumerate(times):
        positions = np.array([truth[o][0][k] for o in object_ids])
        visible = np.flatnonzero(_inside(positions, field_of_view))
        truth_present += len(visible)
        group = by_time.get(t)
        if group is None or len(visible) == 0:
            continue
        estimates = group[["x", "y"]].to_numpy(float)
        cost = np.linalg.norm(estimates[:, None, :] - positions[visible][None, :, :], axis=2)
        # Forbid pairs beyond the threshold by making them prohibitively expensive.
        big = match_distance_m * 1e6 + 1.0
        track_index, object_index = linear_sum_assignment(np.where(cost <= match_distance_m, cost, big))
        for ti, oi in zip(track_index, object_index):
            if cost[ti, oi] > match_distance_m:
                continue
            state = group.iloc[ti]
            object_id = object_ids[visible[oi]]
            true_p, true_v = truth[object_id][0][k], truth[object_id][1][k]
            e = np.array([state["x"] - true_p[0], state["y"] - true_p[1]])
            P_pos = np.array([[state["p00"], state["p01"]], [state["p01"], state["p11"]]])
            rows.append(
                {
                    "t": t, "track_id": state["track_id"], "object_id": object_id, "distance_m": cost[ti, oi],
                    "error_x": e[0], "error_y": e[1],
                    "error_vx": state["vx"] - true_v[0], "error_vy": state["vy"] - true_v[1],
                    "position_nees": float(e @ np.linalg.solve(P_pos, e)),
                }
            )
    matches = pd.DataFrame(rows, columns=MATCH_COLUMNS)

    per_object = []
    for object_id in object_ids:
        m = matches[matches["object_id"] == object_id].sort_values("t")
        sequence = m["track_id"].tolist()
        switches = sum(1 for a, b in zip(sequence, sequence[1:]) if a != b)
        positions = np.array([truth[object_id][0][k] for k in range(len(times))]).reshape(-1, 2)
        present = int(_inside(positions, field_of_view).sum())
        per_object.append(
            {
                "object_id": object_id,
                "times_in_view": present,
                "times_tracked": len(m),
                "coverage": len(m) / present if present else np.nan,
                "tracks": m["track_id"].nunique(),
                "id_switches": switches,
                "position_rmse_m": float(np.sqrt(np.mean(m["error_x"] ** 2 + m["error_y"] ** 2))) if len(m) else np.nan,
            }
        )
    per_object = pd.DataFrame(per_object)

    per_track = []
    for track_id, group in confirmed.groupby("track_id", sort=False):
        m = matches[matches["track_id"] == track_id]
        majority = m["object_id"].mode().iloc[0] if len(m) else None
        fraction = len(m) / len(group)
        per_track.append(
            {"track_id": track_id, "confirmed_states": len(group), "matched_fraction": fraction,
             "main_object": majority, "is_false_track": fraction < 0.5}
        )
    per_track = pd.DataFrame(per_track, columns=["track_id", "confirmed_states", "matched_fraction", "main_object",
                                                 "is_false_track"])

    raw_rmse = None
    if measurement_errors is not None and len(measurement_errors):
        raw_rmse = float(np.sqrt(np.mean(measurement_errors["error_x"] ** 2 + measurement_errors["error_y"] ** 2)))

    def _mean(series: pd.Series):
        return float(series.mean()) if len(series) else None

    metrics = {
        "match_distance_m": float(match_distance_m),
        "evaluated_times": int(len(times)),
        "tracks_total": int(states["track_id"].nunique()),
        "tracks_confirmed": int(confirmed["track_id"].nunique()),
        "false_tracks": int(per_track["is_false_track"].sum()) if len(per_track) else 0,
        "coverage": len(matches) / truth_present if truth_present else None,
        "fragmentation": int(np.clip(per_object["tracks"] - 1, 0, None).sum()),
        "id_switches": int(per_object["id_switches"].sum()),
        "position_rmse_m": float(np.sqrt(np.mean(matches["error_x"] ** 2 + matches["error_y"] ** 2))) if len(matches) else None,
        "velocity_rmse_mps": float(np.sqrt(np.mean(matches["error_vx"] ** 2 + matches["error_vy"] ** 2))) if len(matches) else None,
        "measurement_rmse_m": raw_rmse,
        "mean_position_nees": _mean(matches["position_nees"]),
        "mean_nis": _mean(states["nis"].dropna()),
    }
    return TrackingEvaluation(matches=matches, per_object=per_object, per_track=per_track, metrics=metrics)
