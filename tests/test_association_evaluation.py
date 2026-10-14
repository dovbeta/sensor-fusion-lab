"""Judging association decisions with the answer key."""

import numpy as np
import pandas as pd

from sensor_fusion_lab.evaluation.association import FALSE_ALARM, evaluate_association, track_labels
from sensor_fusion_lab.tracking.tracker import CANDIDATE_COLUMNS, DECISION_COLUMNS, EVENT_COLUMNS


def links(mapping: dict[str, str | None]) -> pd.DataFrame:
    return pd.DataFrame({
        "observation_id": list(mapping), "sensor_id": "s",
        "object_id": [v for v in mapping.values()], "is_false_alarm": [v is None for v in mapping.values()],
        "true_x": 0.0, "true_y": 0.0, "error_x": 0.0, "error_y": 0.0,
    })


def decisions(rows) -> pd.DataFrame:
    return pd.DataFrame([{"observation_id": o, "t": t, "action": a, "track_id": k, "distance_m": 1.0}
                         for o, t, a, k in rows], columns=DECISION_COLUMNS)


def events(rows) -> pd.DataFrame:
    return pd.DataFrame([{"track_id": k, "created_at": c, "confirmed_at": np.nan, "last_update_at": e,
                          "ended_at": e, "end_reason": "x", "n_updates": 1} for k, c, e in rows],
                        columns=EVENT_COLUMNS)


EMPTY_CANDIDATES = pd.DataFrame(columns=CANDIDATE_COLUMNS)


def test_verdicts():
    truth = links({"o1": "a", "o2": "a", "o3": "a", "o4": "b", "o5": None, "o6": None, "o7": "a"})
    dec = decisions([
        ("o1", 0.0, "new track", "T1"), ("o2", 1.0, "update", "T1"), ("o3", 2.0, "update", "T1"),
        ("o4", 3.0, "update", "T1"),  # another object's observation
        ("o5", 4.0, "update", "T1"),  # a false alarm
        ("o6", 4.0, "new track", "T2"),  # false alarm starts a track
        ("o7", 5.0, "new track", "T3"),  # T1 (object a) alive and not updated at t=5: duplicate
    ])
    ev = evaluate_association(dec, EMPTY_CANDIDATES, events([("T1", 0.0, np.nan), ("T2", 4.0, 6.0),
                                                              ("T3", 5.0, np.nan)]), truth)
    verdicts = dict(zip(ev.decisions["observation_id"], ev.decisions["verdict"]))
    assert verdicts == {"o1": "new track", "o2": "correct", "o3": "correct", "o4": "wrong object",
                        "o5": "false alarm used", "o6": "false alarm -> new track",
                        "o7": "duplicate track started"}
    m = ev.metrics
    assert m["updates"] == 4 and m["correct_updates"] == 2 and m["association_accuracy"] == 0.5
    assert m["duplicate_tracks_started"] == 1 and m["false_alarm_tracks_started"] == 1


def test_track_label_is_majority_source():
    truth = links({"o1": "b", "o2": "a", "o3": "a"})
    sources = truth.set_index("observation_id")["object_id"]
    labels = track_labels(decisions([("o1", 0, "new track", "T1"), ("o2", 1, "update", "T1"),
                                     ("o3", 2, "update", "T1")]), sources)
    assert labels == {"T1": "a"}


def test_candidate_statistics():
    truth = links({"o1": "a", "o2": "a", "o3": "b"})
    dec = decisions([("o1", 0.0, "new track", "T1"), ("o2", 1.0, "update", "T1"), ("o3", 1.0, "new track", "T2")])
    cand = pd.DataFrame([
        {"t": 1.0, "track_id": "T1", "track_status": "tentative", "observation_id": "o2", "distance_m": 1.0,
         "d2": 1.5, "in_gate": True, "assigned": True, "outcome": "assigned"},
        {"t": 1.0, "track_id": "T1", "track_status": "tentative", "observation_id": "o3", "distance_m": 2.0,
         "d2": 3.0, "in_gate": True, "assigned": False, "outcome": "in gate, not chosen"},
    ], columns=CANDIDATE_COLUMNS)
    ev = evaluate_association(dec, cand, events([("T1", 0.0, np.nan), ("T2", 1.0, np.nan)]), truth)
    np.testing.assert_allclose(ev.correct_pair_d2, [1.5])
    assert ev.per_scan.set_index("t").loc[1.0, "ambiguous_tracks"] == 1
    assert FALSE_ALARM.startswith("<")
