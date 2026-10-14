"""GOSPA, CLEAR MOT, IDF1 and friends on hand-built cases with known answers."""

import math

import numpy as np
import pytest

from sensor_fusion_lab.evaluation.mot import evaluate_mot, gospa
from sensor_fusion_lab.simulation import simulate_ground_truth
from tests.conftest import cv, make_config
from tests.test_tracking_evaluation import states_from

C = 10.0  # GOSPA cut-off
T = 5.0  # match threshold


@pytest.fixture
def gt():
    # a along y = 0, b along y = 100, both eastwards at 10 m/s, t = 0..10 s.
    return simulate_ground_truth(make_config(cv("a", (0, 0), (10, 0)), cv("b", (0, 100), (10, 0)),
                                             duration_s=10.0, dt_s=1.0))


TIMES = np.arange(11.0)


def follow(track, y, times=range(11), dy=0.0, status="confirmed"):
    return [(track, t, 10.0 * t, y + dy, 10, 0, status) for t in times]


def mot(rows, gt, fov=None):
    return evaluate_mot(states_from(rows), gt, TIMES, match_distance_m=T, gospa_cutoff_m=C, field_of_view=fov)


# --- GOSPA ------------------------------------------------------------------


def test_gospa_basic_cases():
    assert gospa(np.zeros((0, 0)), C)[0] == 0.0
    assert gospa(np.array([[3.0]]), C)[0] == pytest.approx(3.0)
    one_missed = gospa(np.zeros((1, 0)), C)
    assert one_missed[0] == pytest.approx(C / math.sqrt(2)) and one_missed[2] == pytest.approx(C**2 / 2)
    one_false = gospa(np.zeros((0, 1)), C)
    assert one_false[0] == pytest.approx(C / math.sqrt(2)) and one_false[3] == pytest.approx(C**2 / 2)
    # A track 50 m away is not an assignment: one miss + one false track.
    far = gospa(np.array([[50.0]]), C)
    assert far[0] == pytest.approx(C) and far[1] == 0.0


def test_gospa_components_add_up():
    D = np.array([[1.0, 40.0], [40.0, 2.0], [40.0, 40.0]])
    g, loc, missed, false = gospa(D, C)
    assert g**2 == pytest.approx(loc + missed + false)
    assert loc == pytest.approx(5.0) and missed == pytest.approx(C**2 / 2) and false == 0.0


# --- whole runs -----------------------------------------------------------------


def test_perfect_tracking(gt):
    m = mot(follow("T1", 0) + follow("T2", 100), gt).metrics
    assert m["gospa_mean_m"] == 0.0 and m["mota"] == 1.0 and m["idf1"] == 1.0 and m["motp_m"] == 0.0
    assert m["clear_id_switches"] == 0 and m["mostly_tracked"] == 2 and m["mostly_lost"] == 0


def test_offset_tracks_are_localisation_error(gt):
    m = mot(follow("T1", 0, dy=3.0) + follow("T2", 100, dy=3.0), gt).metrics
    assert m["gospa_mean_m"] == pytest.approx(math.sqrt(18.0))
    assert m["motp_m"] == pytest.approx(3.0) and m["mota"] == 1.0


def test_missing_object(gt):
    m = mot(follow("T1", 0), gt).metrics
    assert m["mota"] == pytest.approx(0.5)  # 11 misses of 22 presences
    assert m["gospa2_missed"] == pytest.approx(C**2 / 2)
    assert m["mostly_lost"] == 1 and m["idf1"] == pytest.approx(2 * 11 / (2 * 11 + 0 + 11))


def test_identity_switch_costs_mota_and_idf1(gt):
    # Object a is followed by T1 for t <= 4 and by T3 afterwards.
    rows = follow("T1", 0, range(5)) + follow("T3", 0, range(5, 11)) + follow("T2", 100)
    m = mot(rows, gt).metrics
    assert m["clear_id_switches"] == 1
    assert m["mota"] == pytest.approx(1 - 1 / 22)
    assert m["idf1"] == pytest.approx(2 * 17 / (2 * 17 + 5 + 5))  # T1 or T3 is the "wrong" one
    assert m["gospa_mean_m"] == 0.0  # GOSPA does not see identity


def test_clear_matching_keeps_previous_match(gt):
    # T2 follows a perfectly; T1 sits 1 m closer at t >= 5 but a stays with T2 (persistence).
    rows = follow("T2", 0) + follow("T1", 0, range(5, 11), dy=0.5)
    per_time = mot(rows, gt).per_time
    assert per_time["id_switches"].sum() == 0
    assert per_time.set_index("t").loc[7.0, "duplicates"] == 1


def test_duplicates_and_fragmentation(gt):
    rows = follow("T1", 0, range(0, 4)) + follow("T1", 0, range(7, 11)) + follow("T2", 100) + \
        follow("T9", 100, range(3, 6), dy=1.0)
    m = mot(rows, gt).metrics
    assert m["fragmentations"] == 1
    assert m["duplicate_tracks"] == 1 and m["duplicate_track_steps"] == 3


def test_false_track_and_tentative_ignored(gt):
    rows = follow("T1", 0) + follow("T2", 100) + follow("T8", 500) + follow("T7", 900, status="tentative")
    m = mot(rows, gt).metrics
    assert m["false_positives"] == 11 and m["mota"] == pytest.approx(1 - 11 / 22)


def test_field_of_view(gt):
    m = mot(follow("T1", 0), gt, fov=(-10, 200, -10, 10)).metrics
    assert m["mota"] == 1.0 and m["gospa_mean_m"] == 0.0


def test_direction_notes_for_every_metric():
    from sensor_fusion_lab.evaluation.statistics import METRIC_DIRECTIONS
    from sensor_fusion_lab.visualization.evaluation_plots import direction_note

    notes = {m: direction_note(m) for m in METRIC_DIRECTIONS}
    assert notes["gospa_mean_m"] == "lower is better" and notes["mota"] == "higher is better"
    assert notes["mean_position_nees"] == "closer to 2 is better"
