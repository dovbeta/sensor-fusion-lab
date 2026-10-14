"""Tracker behaviour: lifecycle, association baseline, coasting, determinism.

Observations are built directly (no simulator) so each test controls exactly
what the tracker sees.
"""

import numpy as np
import pandas as pd
import pytest

from sensor_fusion_lab.observations import OBSERVATION_COLUMNS
from sensor_fusion_lab.tracking import CONFIRMED, TENTATIVE, TrackerConfig, TrackerConfigError, run_tracker
from sensor_fusion_lab.tracking.explain import explain_update, update_times
from sensor_fusion_lab.tracking.tracker import covariance_from_row, greedy_nearest_neighbour

CONFIG = TrackerConfig(process_noise_q=0.1, gate_distance_m=20.0, confirm_hits=3,
                       tentative_timeout_s=1.5, confirmed_timeout_s=3.5)


def observations(points: list[tuple[float, float, float]], sigma: float = 1.0, sensor="s") -> pd.DataFrame:
    """points: (t, x, y)."""
    rows = [
        {"observation_id": f"{sensor}-{k:06d}", "sensor_id": sensor, "measured_at": t, "delivered_at": t,
         "x": x, "y": y, "cov_xx": sigma**2, "cov_xy": 0.0, "cov_yy": sigma**2, "class_label": None,
         "sensor_track_id": None}
        for k, (t, x, y) in enumerate(points)
    ]
    return pd.DataFrame(rows, columns=list(OBSERVATION_COLUMNS))


def straight_line(n=20, v=(5.0, 0.0), start=(0.0, 0.0), skip=()):
    return [(float(t), start[0] + v[0] * t, start[1] + v[1] * t) for t in range(n) if t not in skip]


def test_config_validation():
    with pytest.raises(TrackerConfigError) as info:
        TrackerConfig(process_noise_q=0, gate_distance_m=-1, confirm_hits=0, tentative_timeout_s=float("nan")).validate()
    assert len(info.value.problems) == 4
    assert TrackerConfig.from_dict(CONFIG.to_dict()) == CONFIG
    with pytest.raises(TrackerConfigError, match="unknown"):
        TrackerConfig.from_dict({"q": 1})


def test_greedy_nearest_neighbour():
    predicted = np.array([[0.0, 0.0], [10.0, 0.0]])
    measured = np.array([[9.0, 0.0], [1.0, 0.0], [100.0, 0.0]])
    pairs = greedy_nearest_neighbour(predicted, measured, gate=5.0)
    assert [(i, j) for i, j, _ in pairs] == [(0, 1), (1, 0)]
    assert greedy_nearest_neighbour(predicted, measured, gate=0.5) == []
    assert greedy_nearest_neighbour(np.empty((0, 2)), measured, gate=5.0) == []


def test_greedy_is_not_optimal():
    # Documented limitation: greedy takes the single closest pair first.
    predicted = np.array([[0.0, 0.0], [3.0, 0.0]])
    measured = np.array([[2.0, 0.0], [5.5, 0.0]])
    pairs = {(i, j) for i, j, _ in greedy_nearest_neighbour(predicted, measured, gate=3.0)}
    assert pairs == {(1, 0)}  # track 0 is left without its measurement although (0,0),(1,1) fits both


def test_single_object_one_confirmed_track_and_velocity_estimate():
    result = run_tracker(observations(straight_line()), CONFIG)
    assert result.states["track_id"].unique().tolist() == ["T1"]
    event = result.events.iloc[0]
    assert event["created_at"] == 0.0 and event["confirmed_at"] == 2.0  # third update
    assert event["end_reason"] == "end of data" and event["n_updates"] == 20
    last = result.track("T1").iloc[-1]
    assert last["status"] == CONFIRMED
    assert (last["vx"], last["vy"]) == pytest.approx((5.0, 0.0), abs=0.05)
    assert result.decisions["action"].tolist() == ["new track"] + ["update"] * 19


def test_no_observations():
    result = run_tracker(observations([]), CONFIG)
    assert result.states.empty and result.events.empty and result.decisions.empty


def test_two_sensors_at_the_same_time_are_separate_scans():
    # Both sensors see the same object at the same instant: two scans, two updates.
    a = observations(straight_line(10), sensor="a")
    b = observations([(t, x + 0.5, y) for t, x, y in straight_line(10)], sensor="b")
    result = run_tracker(pd.concat([a, b]), CONFIG)
    assert result.events["track_id"].tolist() == ["T1"]
    assert result.events.iloc[0]["n_updates"] == 20


def test_presorted_order_is_respected_and_checked():
    obs = observations(straight_line(5))
    assert run_tracker(obs, CONFIG, presorted=True).states.equals(run_tracker(obs, CONFIG).states)
    with pytest.raises(ValueError, match="non-decreasing"):
        run_tracker(obs.iloc[::-1], CONFIG, presorted=True)


def test_false_alarm_stays_tentative_and_is_deleted():
    points = straight_line(10) + [(3.0, 500.0, 500.0)]
    result = run_tracker(observations(points), CONFIG)
    ghost = result.events[result.events["track_id"] == "T2"].iloc[0]
    assert np.isnan(ghost["confirmed_at"]) and ghost["end_reason"] == "timeout"
    assert ghost["ended_at"] == 5.0  # first scan with more than 1.5 s since its only update
    assert set(result.track("T2")["status"]) == {TENTATIVE}


def test_coasting_through_missed_detections():
    result = run_tracker(observations(straight_line(20, skip={8, 9})), CONFIG)
    track = result.track("T1")
    # Scans 8 and 9 produced no observations at all, so no states there;
    # the track survives the 3 s gap (timeout 3.5 s).
    assert result.states["track_id"].nunique() == 1
    assert track["updated"].all()
    assert 8.0 not in track["t"].to_numpy()


def test_coasting_rows_when_other_objects_are_seen():
    a = straight_line(20, skip={8, 9})
    b = straight_line(20, start=(0.0, 200.0))
    track = run_tracker(observations(a + b), CONFIG).track("T1").set_index("t")
    assert not track.loc[8.0, "updated"] and not track.loc[9.0, "updated"]
    assert track.loc[9.0, "p00"] > track.loc[7.0, "p00"]  # uncertainty grows while coasting
    assert track.loc[10.0, "p00"] < track.loc[9.0, "p00"]  # and shrinks after an update


def test_long_gap_deletes_track_and_starts_a_new_one():
    a = straight_line(20, skip={6, 7, 8, 9, 10})
    b = straight_line(20, start=(0.0, 200.0))
    result = run_tracker(observations(a + b), CONFIG)
    first = result.events[result.events["track_id"] == "T1"].iloc[0]
    assert first["end_reason"] == "timeout" and first["ended_at"] == 9.0
    assert result.events["track_id"].nunique() == 3  # T1 (lost), T2 (object b), T3 (object a again)


def test_two_separated_objects_two_tracks():
    a = straight_line(30, v=(5.0, 0.0))
    b = straight_line(30, v=(0.0, 5.0), start=(300.0, 0.0))
    result = run_tracker(observations(a + b), CONFIG)
    confirmed = result.states[result.states["status"] == CONFIRMED]
    assert confirmed["track_id"].nunique() == 2
    final = confirmed[confirmed["t"] == 29.0].set_index("track_id")
    assert set(final.index) == {"T1", "T2"}
    assert final.loc["T1", "x"] == pytest.approx(145.0, abs=1.0)
    assert final.loc["T2", "y"] == pytest.approx(145.0, abs=1.0)


def test_filtering_reduces_noise():
    rng = np.random.default_rng(1)
    truth = straight_line(200, v=(4.0, 3.0))
    noisy = [(t, x + rng.normal(0, 5.0), y + rng.normal(0, 5.0)) for t, x, y in truth]
    result = run_tracker(observations(noisy, sigma=5.0), TrackerConfig(process_noise_q=0.01, gate_distance_m=40.0))
    track = result.track("T1").iloc[20:]
    true = np.array([(x, y) for t, x, y in truth])[20:]
    est_rmse = np.sqrt(np.mean(np.sum((track[["x", "y"]].to_numpy() - true) ** 2, axis=1)))
    raw_rmse = np.sqrt(np.mean(np.sum((np.array([(x, y) for _, x, y in noisy])[20:] - true) ** 2, axis=1)))
    assert est_rmse < 0.5 * raw_rmse


def test_sensor_track_ids_are_ignored():
    plain = observations(straight_line(10) + straight_line(10, start=(0.0, 100.0)))
    labelled = plain.assign(sensor_track_id=["misleading"] * len(plain))
    pd.testing.assert_frame_equal(run_tracker(plain, CONFIG).states, run_tracker(labelled, CONFIG).states)


def test_input_order_does_not_matter_and_runs_are_deterministic():
    obs = observations(straight_line(15) + straight_line(15, start=(0.0, 100.0)) + [(4.0, 300.0, 300.0)])
    a = run_tracker(obs, CONFIG).states
    b = run_tracker(obs.sample(frac=1.0, random_state=3), CONFIG).states
    pd.testing.assert_frame_equal(a, b)


def test_confirm_hits_one_confirms_immediately():
    result = run_tracker(observations(straight_line(3)), TrackerConfig(confirm_hits=1))
    assert result.states["status"].eq(CONFIRMED).all()


def test_natural_track_ordering():
    points = [(0.0, 100.0 * k, 0.0) for k in range(12)]
    ids = run_tracker(observations(points), CONFIG).events["track_id"].tolist()
    assert ids == [f"T{k}" for k in range(1, 13)]


def test_covariance_round_trip_and_step_explanation():
    obs = observations(straight_line(12, skip={5}) + straight_line(12, start=(0.0, 100.0)), sigma=2.0)
    result = run_tracker(obs, CONFIG)
    states = result.states
    for t in update_times(states, "T1"):
        ex = explain_update(states, obs, "T1", t, CONFIG.process_noise_q)
        stored = states[(states["track_id"] == "T1") & (states["t"] == t)].iloc[0]
        np.testing.assert_allclose(ex.update.x, stored[["x", "y", "vx", "vy"]].to_numpy(float), atol=1e-9)
        np.testing.assert_allclose(ex.update.P, covariance_from_row(stored), atol=1e-9)
        assert ex.update.nis == pytest.approx(stored["nis"])
    with pytest.raises(ValueError):
        explain_update(states, obs, "T1", 0.0, CONFIG.process_noise_q)  # creation, nothing to explain
