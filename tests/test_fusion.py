"""Fusion engine: adapters, time handling, fused estimation, resampling."""

import numpy as np
import pandas as pd
import pytest

from sensor_fusion_lab.evaluation.resample import resample_states
from sensor_fusion_lab.fusion import (
    FusionConfig,
    SensorAdapterConfig,
    TimeHandling,
    apply_adapters,
    correlated_copy,
    order_stream,
    run_fusion,
)
from sensor_fusion_lab.tracking import TrackerConfig, kalman, run_tracker
from sensor_fusion_lab.tracking.tracker import covariance_from_row
from tests.test_tracker import observations, straight_line

TRACKER = TrackerConfig(process_noise_q=0.1, gate_distance_m=30.0, tentative_timeout_s=3.0, confirmed_timeout_s=6.0)


def sensor_obs(sensor, points, sigma=1.0, latency=0.0):
    obs = observations(points, sigma=sigma, sensor=sensor)
    obs["delivered_at"] = obs["measured_at"] + latency
    return obs


def fuse(obs, adapters, timing=TimeHandling(), copy=None, tracker=TRACKER):
    return run_fusion(obs, FusionConfig(tuple(adapters), timing, tracker, correlated_copy_of=copy))


# --- adapters ---------------------------------------------------------------


def test_adapters_select_and_scale():
    obs = pd.concat([sensor_obs("a", straight_line(3), sigma=2.0), sensor_obs("b", straight_line(3))])
    out = apply_adapters(obs, [SensorAdapterConfig("a", covariance_scale=4.0), SensorAdapterConfig("b", enabled=False)])
    assert set(out["sensor_id"]) == {"a"}
    assert (out["cov_xx"] == 16.0).all() and (out["cov_yy"] == 16.0).all()
    with pytest.raises(ValueError, match="no adapter"):
        apply_adapters(obs, [SensorAdapterConfig("a")])
    assert SensorAdapterConfig("a", covariance_scale=0.0).problems()


def test_correlated_copy_is_identical_data_under_a_new_id():
    obs = sensor_obs("a", straight_line(4))
    copy = correlated_copy(obs, "a", "copy-of-a")
    assert (copy["sensor_id"] == "copy-of-a").all()
    assert set(copy["observation_id"]).isdisjoint(obs["observation_id"])
    np.testing.assert_array_equal(copy[["x", "y", "measured_at"]].to_numpy(), obs[["x", "y", "measured_at"]].to_numpy())


# --- time handling ------------------------------------------------------------


def two_sensor_stream():
    fast = sensor_obs("fast", [(t / 2, 0.0, 0.0) for t in range(20)], latency=0.0)  # 2 Hz, no delay
    slow = sensor_obs("slow", [(float(t), 0.0, 0.0) for t in range(10)], latency=0.7)  # 1 Hz, 0.7 s late
    return pd.concat([fast, slow], ignore_index=True)


def test_offline_keeps_everything_in_measurement_order():
    stream = order_stream(two_sensor_stream(), TimeHandling("offline"))
    assert stream.dropped.empty and len(stream.processed) == 30
    assert stream.processed["measured_at"].is_monotonic_increasing


def test_buffer_zero_drops_late_data():
    stream = order_stream(two_sensor_stream(), TimeHandling("buffer", 0.0))
    assert set(stream.dropped["sensor_id"]) == {"slow"}
    assert len(stream.processed) + len(stream.dropped) == 30
    assert stream.processed["measured_at"].is_monotonic_increasing


def test_long_enough_buffer_drops_nothing_and_adds_delay():
    stream = order_stream(two_sensor_stream(), TimeHandling("buffer", 1.0))
    assert stream.dropped.empty
    assert stream.processed["measured_at"].is_monotonic_increasing
    delay = stream.processed["processed_at"] - stream.processed["measured_at"]
    assert (delay >= 0).all() and delay.mean() >= 0.5


def test_naive_uses_arrival_time():
    stream = order_stream(two_sensor_stream(), TimeHandling("naive"))
    slow = stream.processed[stream.processed["sensor_id"] == "slow"]
    np.testing.assert_allclose(slow["measured_at"], np.arange(10) + 0.7)
    assert stream.dropped.empty


def test_time_handling_validation():
    assert TimeHandling("later").problems() and TimeHandling("buffer", -1.0).problems()


# --- fused estimation -----------------------------------------------------------


def test_two_sensors_feed_one_track_and_reduce_uncertainty():
    a = sensor_obs("a", straight_line(20), sigma=3.0)
    b = sensor_obs("b", [(t + 0.5, x + 2.5, y) for t, x, y in straight_line(20)], sigma=3.0)
    both = fuse(pd.concat([a, b]), [SensorAdapterConfig("a"), SensorAdapterConfig("b")]).tracking
    alone = run_tracker(a, TRACKER)
    assert both.events["track_id"].tolist() == ["T1"] and both.events.iloc[0]["n_updates"] == 40
    assert both.states.iloc[-1]["p00"] < alone.states.iloc[-1]["p00"]


def test_precise_sensor_pulls_harder():
    # Same instant: noisy sensor says x = 0, precise sensor says x = 10.
    noisy = sensor_obs("noisy", [(0.0, 0.0, 0.0)], sigma=10.0)
    precise = sensor_obs("precise", [(0.0, 10.0, 0.0)], sigma=1.0)
    tracker = TrackerConfig(gate_distance_m=50.0, confirm_hits=1)
    result = fuse(pd.concat([noisy, precise]), [SensorAdapterConfig("noisy"), SensorAdapterConfig("precise")],
                  tracker=tracker).tracking
    final = result.states.iloc[-1]
    expected = (0.0 / 100 + 10.0 / 1) / (1 / 100 + 1 / 1)  # inverse-variance weighted mean
    assert final["x"] == pytest.approx(expected, rel=1e-6)


def test_correlated_copy_makes_the_engine_overconfident():
    a = sensor_obs("a", straight_line(15), sigma=3.0)
    plain = fuse(a, [SensorAdapterConfig("a")]).tracking.states.iloc[-1]
    doubled = fuse(a, [SensorAdapterConfig("a")], copy="a").tracking.states.iloc[-1]
    # Same evidence counted twice: covariance shrinks, estimate barely moves.
    assert doubled["p00"] < 0.75 * plain["p00"]
    assert doubled["x"] == pytest.approx(plain["x"], abs=0.5)


def test_naive_timing_lags_behind_a_moving_target():
    v, latency = 20.0, 0.5
    obs = sensor_obs("a", [(float(t), v * t, 0.0) for t in range(30)], sigma=0.5, latency=latency)
    proper = fuse(obs, [SensorAdapterConfig("a")]).tracking.states.iloc[-1]
    naive = fuse(obs, [SensorAdapterConfig("a")], timing=TimeHandling("naive")).tracking.states.iloc[-1]
    # Naive: the position measured at t is believed to be the position at t + latency.
    assert proper["x"] - v * proper["t"] == pytest.approx(0.0, abs=0.5)
    assert v * naive["t"] - naive["x"] == pytest.approx(v * latency, abs=1.0)


# --- resampling ------------------------------------------------------------------


def test_resample_predicts_latest_estimate_forward():
    result = run_tracker(sensor_obs("a", straight_line(10, v=(4.0, 0.0))), TRACKER)
    grid = np.array([0.5, 3.25, 8.9, 9.0])
    on_grid = resample_states(result.states, result.events, grid, TRACKER.process_noise_q)
    row = on_grid[on_grid["t"] == 3.25].iloc[0]
    source = result.states[result.states["t"] == 3.0].iloc[0]
    x, P = kalman.predict(source[["x", "y", "vx", "vy"]].to_numpy(float), covariance_from_row(source), 0.25,
                          TRACKER.process_noise_q)
    assert (row["x"], row["p00"]) == pytest.approx((x[0], P[0, 0]))
    assert set(on_grid["t"]) == {0.5, 3.25, 8.9, 9.0}


def test_resample_respects_track_lifetime():
    points = straight_line(10) + [(2.0, 500.0, 500.0)]  # a false alarm track: born 2.0, deleted later
    result = run_tracker(sensor_obs("a", points), TRACKER)
    on_grid = resample_states(result.states, result.events, np.arange(0, 10, 0.5), TRACKER.process_noise_q)
    ghost = on_grid[on_grid["track_id"] == "T2"]
    end = result.events.set_index("track_id").loc["T2", "ended_at"]
    assert ghost["t"].min() >= 2.0 and ghost["t"].max() < end
