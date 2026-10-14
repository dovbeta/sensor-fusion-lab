"""Established multi-target tracking metrics (Phase 6).

All metrics compare, at each evaluation time t, the true objects inside the
sensors' field of view with the *confirmed* track estimates. Ground truth is
used here only for scoring.

GOSPA - Generalised Optimal Sub-Pattern Assignment (Rahmathullah, Garcia-
Fernandez & Svensson, 2017), with p = 2, alpha = 2 and cut-off c::

    GOSPA(t) = ( min over assignments  sum d(x, y)^2  +  c^2/2 * (#missed + #false) )^(1/2)

where only pairs closer than c count as assigned. One number in metres that
combines *localisation error*, *missed objects* and *false tracks*, and can be
split into these three parts (reported as their contributions to GOSPA^2).
c says how bad a miss or a false track is: c^2/2 each, like an error of
c/sqrt(2) metres. Limitations: no notion of track identity (an ID swap
between two well-placed tracks costs nothing); depends on the choice of c.

CLEAR MOT (Bernardin & Stiefelhagen, 2008), with match threshold T:
    matches persist from one time to the next while still within T, the rest
    is assigned optimally. Counts per time: misses (FN), false positives (FP),
    identity switches (IDSW). Then

    MOTA = 1 - (FN + FP + IDSW) / (number of true object presences)   (higher is better, can be < 0)
    MOTP = mean distance of matched pairs [m]                         (lower is better)

    Limitations: MOTA mixes very different errors in one count and is
    dominated by detection (FN/FP) rather than identity; MOTP ignores
    everything that is not matched.

IDF1 (Ristani et al., 2016): match each track to at most one object for the
*whole* run (the pairing that maximises the time they are within T of each
other), then

    IDF1 = 2 IDTP / (2 IDTP + IDFP + IDFN)

How much of the time each object is followed by "its" track: the
identity-focused complement of MOTA.

Also derived from the CLEAR matching: mostly tracked / partially tracked /
mostly lost objects (>= 80 % / 20-80 % / < 20 % of their visible time),
fragmentations (a matched object becomes unmatched and is later matched
again), and duplicate tracks (an unmatched confirmed track within T of an
object that is already matched by another track).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from sensor_fusion_lab.evaluation.tracking import _inside
from sensor_fusion_lab.simulation.ground_truth import GroundTruth
from sensor_fusion_lab.simulation.motion import evaluate
from sensor_fusion_lab.tracking.tracker import CONFIRMED

PER_TIME_COLUMNS = ["t", "n_truth", "n_tracks", "gospa", "gospa2_localisation", "gospa2_missed", "gospa2_false",
                    "matches", "matched_distance_sum", "misses", "false_positives", "id_switches", "duplicates"]


@dataclass(frozen=True, slots=True)
class MOTEvaluation:
    per_time: pd.DataFrame
    per_object: pd.DataFrame
    metrics: dict[str, Any]


def gospa(distances: np.ndarray, cutoff: float, p: float = 2.0) -> tuple[float, float, float, float]:
    """GOSPA (alpha = 2) for one time step from the (truths, tracks) distance
    matrix. Returns (gospa, localisation, missed, false) where the last three
    are the contributions to GOSPA^p."""
    n_truth, n_tracks = distances.shape
    localisation, k = 0.0, 0
    if n_truth and n_tracks:
        cost = np.minimum(distances, cutoff) ** p
        rows, cols = linear_sum_assignment(cost)
        assigned = distances[rows, cols] < cutoff
        localisation = float(np.sum(distances[rows, cols][assigned] ** p))
        k = int(assigned.sum())
    missed = cutoff**p / 2.0 * (n_truth - k)
    false = cutoff**p / 2.0 * (n_tracks - k)
    return (localisation + missed + false) ** (1.0 / p), localisation, missed, false


def evaluate_mot(states: pd.DataFrame, gt: GroundTruth, times: np.ndarray, *, match_distance_m: float,
                 gospa_cutoff_m: float, field_of_view=None) -> MOTEvaluation:
    """Score confirmed tracks in ``states`` (one row per track per time, e.g.
    from ``resample_states``) at every time in ``times``."""
    times = np.asarray(times, float)
    object_ids = gt.object_ids
    truth = {o.object_id: evaluate(o, times)[0] for o in gt.config.objects}
    confirmed = states[states["status"] == CONFIRMED]
    by_time = {float(t): g for t, g in confirmed.groupby("t")}

    last_match: dict[str, str] = {}  # object -> track it was last matched to
    previous: dict[str, str] = {}  # matches at the previous time step
    matched_before: dict[str, bool] = defaultdict(bool)
    was_matched: dict[str, bool] = defaultdict(bool)
    visible_count: dict[str, int] = defaultdict(int)
    matched_count: dict[str, int] = defaultdict(int)
    fragmentations: dict[str, int] = defaultdict(int)
    co_occurrence: dict[tuple[str, str], int] = defaultdict(int)
    track_presences = truth_presences = 0
    duplicate_tracks: set[str] = set()
    rows = []

    for k, t in enumerate(times):
        positions = np.array([truth[o][k] for o in object_ids]).reshape(-1, 2)
        visible = np.flatnonzero(_inside(positions, field_of_view))
        vis_ids = [object_ids[i] for i in visible]
        truth_xy = positions[visible]
        group = by_time.get(float(t))
        track_ids = group["track_id"].tolist() if group is not None else []
        track_xy = group[["x", "y"]].to_numpy(float) if group is not None else np.empty((0, 2))
        D = np.linalg.norm(truth_xy[:, None, :] - track_xy[None, :, :], axis=2) if len(vis_ids) and len(track_ids) \
            else np.empty((len(vis_ids), len(track_ids)))
        g, loc, miss_part, false_part = gospa(D, gospa_cutoff_m)

        # CLEAR MOT matching: keep still-valid previous matches, assign the rest optimally.
        matches: dict[int, int] = {}
        for i, oid in enumerate(vis_ids):
            tid = previous.get(oid)
            if tid in track_ids:
                j = track_ids.index(tid)
                if D[i, j] <= match_distance_m:
                    matches[i] = j
        free_i = [i for i in range(len(vis_ids)) if i not in matches]
        free_j = [j for j in range(len(track_ids)) if j not in matches.values()]
        if free_i and free_j:
            sub = D[np.ix_(free_i, free_j)]
            r, c = linear_sum_assignment(np.where(sub <= match_distance_m, sub, 1e9))
            for a, b in zip(r, c):
                if sub[a, b] <= match_distance_m:
                    matches[free_i[a]] = free_j[b]

        switches = 0
        current: dict[str, str] = {}
        for i, j in matches.items():
            oid, tid = vis_ids[i], track_ids[j]
            current[oid] = tid
            if oid in last_match and last_match[oid] != tid:
                switches += 1
            last_match[oid] = tid
        for i, oid in enumerate(vis_ids):
            visible_count[oid] += 1
            is_matched = i in matches
            if is_matched:
                matched_count[oid] += 1
                if matched_before[oid] and not was_matched[oid]:
                    fragmentations[oid] += 1
                matched_before[oid] = True
            was_matched[oid] = is_matched
        for oid in object_ids:
            if oid not in vis_ids:
                was_matched[oid] = False
        previous = current

        matched_tracks = set(matches.values())
        duplicates = 0
        for j in range(len(track_ids)):
            if j in matched_tracks:
                continue
            near_matched = [i for i in matches if D[i, j] <= match_distance_m]
            if near_matched:
                duplicates += 1
                duplicate_tracks.add(track_ids[j])

        for i, oid in enumerate(vis_ids):
            for j, tid in enumerate(track_ids):
                if D[i, j] <= match_distance_m:
                    co_occurrence[(tid, oid)] += 1
        track_presences += len(track_ids)
        truth_presences += len(vis_ids)
        rows.append({
            "t": float(t), "n_truth": len(vis_ids), "n_tracks": len(track_ids), "gospa": g,
            "gospa2_localisation": loc, "gospa2_missed": miss_part, "gospa2_false": false_part,
            "matches": len(matches), "matched_distance_sum": float(sum(D[i, j] for i, j in matches.items())),
            "misses": len(vis_ids) - len(matches),
            "false_positives": len(track_ids) - len(matches), "id_switches": switches, "duplicates": duplicates,
        })
    per_time = pd.DataFrame(rows, columns=PER_TIME_COLUMNS)

    # IDF1: one global track <-> object pairing.
    tracks = sorted({tid for tid, _ in co_occurrence})
    idtp = 0
    if tracks:
        matrix = np.array([[co_occurrence.get((tid, oid), 0) for oid in object_ids] for tid in tracks], float)
        r, c = linear_sum_assignment(-matrix)
        idtp = int(matrix[r, c].sum())
    idfp, idfn = track_presences - idtp, truth_presences - idtp
    idf1 = 2 * idtp / (2 * idtp + idfp + idfn) if (2 * idtp + idfp + idfn) else None

    per_object = []
    for oid in object_ids:
        n = visible_count[oid]
        ratio = matched_count[oid] / n if n else np.nan
        per_object.append({"object_id": oid, "visible_steps": n, "tracked_steps": matched_count[oid],
                           "tracked_ratio": ratio, "fragmentations": fragmentations[oid],
                           "class": "" if not n else ("mostly tracked" if ratio >= 0.8 else
                                                      "mostly lost" if ratio < 0.2 else "partially tracked")})
    per_object = pd.DataFrame(per_object)
    totals = per_time[["misses", "false_positives", "id_switches", "matches"]].sum()
    gt_count = int(per_time["n_truth"].sum())
    metrics: dict[str, Any] = {
        "gospa_mean_m": float(per_time["gospa"].mean()) if len(per_time) else None,
        "gospa2_localisation": float(per_time["gospa2_localisation"].mean()) if len(per_time) else None,
        "gospa2_missed": float(per_time["gospa2_missed"].mean()) if len(per_time) else None,
        "gospa2_false": float(per_time["gospa2_false"].mean()) if len(per_time) else None,
        "mota": 1.0 - (totals["misses"] + totals["false_positives"] + totals["id_switches"]) / gt_count
        if gt_count else None,
        "motp_m": float(per_time["matched_distance_sum"].sum() / totals["matches"]) if totals["matches"] else None,
        "idf1": idf1,
        "clear_id_switches": int(totals["id_switches"]),
        "misses": int(totals["misses"]),
        "false_positives": int(totals["false_positives"]),
        "fragmentations": int(sum(fragmentations.values())),
        "duplicate_track_steps": int(per_time["duplicates"].sum()),
        "duplicate_tracks": len(duplicate_tracks),
        "mostly_tracked": int((per_object["class"] == "mostly tracked").sum()),
        "partially_tracked": int((per_object["class"] == "partially tracked").sum()),
        "mostly_lost": int((per_object["class"] == "mostly lost").sum()),
    }
    return MOTEvaluation(per_time=per_time, per_object=per_object, metrics=metrics)
