"""Evaluator: matching tracks to truth and the basic metrics."""

import numpy as np
import pandas as pd
import pytest

from sensor_fusion_lab.evaluation import evaluate_tracking
from sensor_fusion_lab.simulation import simulate_ground_truth
from sensor_fusion_lab.tracking.tracker import COV_COLUMNS, STATE_COLUMNS
from tests.conftest import cv, make_config


@pytest.fixture
def gt():
    # a: along y = 0 eastwards; b: along y = 100 eastwards. 0..10 s.
    return simulate_ground_truth(make_config(cv("a", (0, 0), (10, 0)), cv("b", (0, 100), (10, 0)),
                                             duration_s=10.0, dt_s=1.0))


def states_from(rows) -> pd.DataFrame:
    """rows: (track_id, t, x, y, vx, vy, status)."""
    out = []
    for track_id, t, x, y, vx, vy, status in rows:
        row = {"track_id": track_id, "t": float(t), "status": status, "updated": True, "observation_id": None,
               "hits": 5, "x": x, "y": y, "vx": vx, "vy": vy, "nis": 2.0}
        row.update({c: 0.0 for c in COV_COLUMNS})
        row.update({"p00": 1.0, "p11": 1.0, "p22": 1.0, "p33": 1.0})
        out.append(row)
    return pd.DataFrame(out, columns=STATE_COLUMNS)


def perfect(track_for_a="T1", track_for_b="T2", times=range(11), dx=0.0):
    return [(track_for_a, t, 10 * t + dx, 0.0, 10, 0, "confirmed") for t in times] + \
           [(track_for_b, t, 10 * t, 100.0, 10, 0, "confirmed") for t in times]


def test_perfect_tracks(gt):
    ev = evaluate_tracking(states_from(perfect()), gt, match_distance_m=10.0)
    m = ev.metrics
    assert m["position_rmse_m"] == 0.0 and m["velocity_rmse_mps"] == 0.0
    assert m["coverage"] == 1.0 and m["id_switches"] == 0 and m["fragmentation"] == 0 and m["false_tracks"] == 0
    assert ev.per_track.set_index("track_id").loc["T1", "main_object"] == "a"


def test_position_error_and_nees(gt):
    ev = evaluate_tracking(states_from(perfect(dx=3.0)), gt, match_distance_m=10.0)
    assert ev.metrics["position_rmse_m"] == pytest.approx(3.0 / np.sqrt(2))  # a off by 3 m, b exact
    assert ev.matches[ev.matches["object_id"] == "a"]["position_nees"].iloc[0] == pytest.approx(9.0)


def test_far_track_is_false_and_object_uncovered(gt):
    rows = [("T1", t, 10 * t, 0.0, 10, 0, "confirmed") for t in range(11)] + \
           [("T9", t, 500.0, 500.0, 0, 0, "confirmed") for t in range(11)]
    ev = evaluate_tracking(states_from(rows), gt, match_distance_m=10.0)
    assert ev.metrics["false_tracks"] == 1
    assert ev.metrics["coverage"] == pytest.approx(0.5)
    assert ev.per_object.set_index("object_id").loc["b", "times_tracked"] == 0


def test_id_switch_and_fragmentation(gt):
    rows = [("T1", t, 10 * t, 0.0, 10, 0, "confirmed") for t in range(5)] + \
           [("T3", t, 10 * t, 0.0, 10, 0, "confirmed") for t in range(5, 11)] + \
           [("T2", t, 10 * t, 100.0, 10, 0, "confirmed") for t in range(11)]
    ev = evaluate_tracking(states_from(rows), gt, match_distance_m=10.0)
    assert ev.metrics["id_switches"] == 1 and ev.metrics["fragmentation"] == 1


def test_tentative_tracks_are_not_scored(gt):
    rows = perfect() + [("T7", t, 500.0, 500.0, 0, 0, "tentative") for t in range(3)]
    ev = evaluate_tracking(states_from(rows), gt, match_distance_m=10.0)
    assert ev.metrics["false_tracks"] == 0 and ev.metrics["tracks_confirmed"] == 2 and ev.metrics["tracks_total"] == 3


def test_optimal_matching_beats_greedy(gt):
    # Two tracks between the objects: greedy would give T1 to the nearest object
    # and leave T2 unmatched; optimal assignment matches both.
    rows = [("T1", 0, 0.0, 45.0, 0, 0, "confirmed"), ("T2", 0, 0.0, 95.0, 0, 0, "confirmed")]
    ev = evaluate_tracking(states_from(rows), gt, match_distance_m=50.0)
    assert len(ev.matches) == 2


def test_field_of_view_limits_what_should_be_tracked(gt):
    rows = [("T1", t, 10 * t, 0.0, 10, 0, "confirmed") for t in range(11)]
    ev = evaluate_tracking(states_from(rows), gt, match_distance_m=10.0, field_of_view=(-10, 200, -10, 10))
    assert ev.metrics["coverage"] == 1.0  # b is never in view, so it is not counted as missed


def test_measurement_baseline(gt):
    errors = pd.DataFrame({"error_x": [3.0, -3.0], "error_y": [4.0, 4.0]})
    ev = evaluate_tracking(states_from(perfect()), gt, match_distance_m=10.0, measurement_errors=errors)
    assert ev.metrics["measurement_rmse_m"] == pytest.approx(5.0)


def test_invalid_match_distance(gt):
    with pytest.raises(ValueError):
        evaluate_tracking(states_from(perfect()), gt, match_distance_m=0.0)


def test_union_of_fields_of_view(gt):
    rows = perfect()
    ev = evaluate_tracking(states_from(rows), gt, match_distance_m=10.0,
                           field_of_view=[(-10, 200, -10, 10), (-10, 200, 90, 110)])
    assert ev.metrics["coverage"] == 1.0 and ev.per_object["times_in_view"].tolist() == [11, 11]
