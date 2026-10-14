"""Evaluation of association decisions against the simulator's answer key.

Each track gets a *label*: the true object that produced most of the
observations it absorbed (false alarms count as their own "object"). Every
decision is then judged:

``correct``                     update with an observation of the track's object
``wrong object``                update with another object's observation
``false alarm used``            update with a false alarm
``new track``                   a track started from a real object's observation
                                while no live track was labelled with that object
``duplicate track started``     a new track although a live track of the same
                                object existed and was not updated in this scan -
                                the association failed to connect them
``false alarm -> new track``    a (tentative) track started from a false alarm;
                                expected, the lifecycle must clean it up

Also reported: how often the *correct* pair was rejected by the gate or lost
in the assignment, and the d2 values of correct assignments (for checking that
the statistical gate is calibrated: they should follow chi-square, 2 dof).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

FALSE_ALARM = "<false alarm>"
DECISION_EVAL_COLUMNS = ["observation_id", "t", "action", "track_id", "source", "track_label", "verdict"]


@dataclass(frozen=True, slots=True)
class AssociationEvaluation:
    decisions: pd.DataFrame  # every decision with its verdict
    per_scan: pd.DataFrame  # t, n_ambiguous_observations, n_wrong, ...
    correct_pair_d2: np.ndarray  # d2 of correctly assigned pairs
    metrics: dict[str, Any]


def track_labels(decisions: pd.DataFrame, sources: pd.Series) -> dict[str, str]:
    """Majority true source per track (ties: alphabetical, deterministic)."""
    joined = decisions.assign(source=decisions["observation_id"].map(sources))
    labels = {}
    for track_id, group in joined.groupby("track_id", sort=False):
        counts = group["source"].value_counts()
        best = counts[counts == counts.max()].index
        labels[track_id] = sorted(best)[0]
    return labels


def evaluate_association(decisions: pd.DataFrame, candidates: pd.DataFrame, events: pd.DataFrame,
                         truth_links: pd.DataFrame) -> AssociationEvaluation:
    links = truth_links.set_index("observation_id")
    sources = links["object_id"].astype(object).where(~links["is_false_alarm"].astype(bool), FALSE_ALARM)
    labels = track_labels(decisions, sources)
    created = dict(zip(events["track_id"], events["created_at"]))
    ended = dict(zip(events["track_id"], events["ended_at"].fillna(np.inf)))
    updated_at = decisions[decisions["action"] == "update"].groupby("t")["track_id"].apply(set).to_dict()

    rows = []
    for d in decisions.itertuples(index=False):
        source = sources.get(d.observation_id, FALSE_ALARM)
        label = labels[d.track_id]
        if d.action == "update":
            verdict = "false alarm used" if source == FALSE_ALARM else ("correct" if source == label else "wrong object")
        elif source == FALSE_ALARM:
            verdict = "false alarm -> new track"
        else:
            alive_same = [
                tid for tid, lab in labels.items()
                if lab == source and tid != d.track_id and created[tid] < d.t < ended[tid]
                and tid not in updated_at.get(d.t, set())
            ]
            verdict = "duplicate track started" if alive_same else "new track"
        rows.append({"observation_id": d.observation_id, "t": d.t, "action": d.action, "track_id": d.track_id,
                     "source": source, "track_label": label, "verdict": verdict})
    judged = pd.DataFrame(rows, columns=DECISION_EVAL_COLUMNS)

    # Candidate pairs where track and observation truly belong together.
    cand = candidates.assign(source=candidates["observation_id"].map(sources),
                             track_label=candidates["track_id"].map(labels))
    true_pairs = cand[(cand["source"] == cand["track_label"]) & (cand["source"] != FALSE_ALARM)]
    correct_d2 = true_pairs[true_pairs["assigned"].astype(bool)]["d2"].to_numpy(float)

    in_gate = cand[cand["in_gate"].astype(bool)]
    per_obs = in_gate.groupby(["t", "observation_id"]).size()
    per_track = in_gate.groupby(["t", "track_id"]).size()
    times = np.unique(np.concatenate([judged["t"].to_numpy(float), cand["t"].to_numpy(float)]))
    per_scan = pd.DataFrame({"t": times})
    per_scan["ambiguous_observations"] = per_scan["t"].map((per_obs > 1).groupby(level=0).sum()).fillna(0).astype(int)
    per_scan["ambiguous_tracks"] = per_scan["t"].map((per_track > 1).groupby(level=0).sum()).fillna(0).astype(int)
    bad = judged[judged["verdict"].isin(["wrong object", "false alarm used", "duplicate track started"])]
    per_scan["errors"] = per_scan["t"].map(bad.groupby("t").size()).fillna(0).astype(int)

    counts = judged["verdict"].value_counts()
    updates = int((judged["action"] == "update").sum())
    get = lambda key: int(counts.get(key, 0))  # noqa: E731
    metrics = {
        "updates": updates,
        "correct_updates": get("correct"),
        "wrong_object_updates": get("wrong object"),
        "false_alarm_updates": get("false alarm used"),
        "association_accuracy": get("correct") / updates if updates else None,
        "new_tracks": get("new track"),
        "duplicate_tracks_started": get("duplicate track started"),
        "false_alarm_tracks_started": get("false alarm -> new track"),
        "correct_pair_outside_gate": int((true_pairs["outcome"] == "outside gate").sum()),
        "correct_pair_lost_in_assignment": int((true_pairs["outcome"] == "in gate, not chosen").sum()),
        "ambiguous_observations": int(per_scan["ambiguous_observations"].sum()),
        "mean_correct_d2": float(correct_d2.mean()) if len(correct_d2) else None,
    }
    return AssociationEvaluation(decisions=judged, per_scan=per_scan, correct_pair_d2=correct_d2, metrics=metrics)
