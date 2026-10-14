"""Synthetic sensors: measurement model, detection, noise, latency, false
alarms, field of view, reproducibility and the observation/answer-key split."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from sensor_fusion_lab.observations import OBSERVATION_COLUMNS, in_delivery_order, validate_observations
from sensor_fusion_lab.sensors import SensorConfig, SensorSuiteConfig, scan_times, simulate_sensors
from sensor_fusion_lab.sensors.statistics import out_of_order_fraction, sensor_statistics
from sensor_fusion_lab.simulation import Maneuver, simulate_ground_truth
from tests.conftest import cv, make_config, maneuvering


@pytest.fixture
def gt_two():
    return simulate_ground_truth(
        make_config(cv("a", (0, 0), (10.0, 0.0)), cv("b", (0, 200), (0.0, -5.0)), duration_s=100.0, dt_s=1.0)
    )


def suite(*sensors, seed=7):
    return SensorSuiteConfig(seed=seed, sensors=tuple(sensors))


def ideal(sensor_id="s", **changes):
    """Perfect sensor: no noise (but a positive reported σ), always detects."""
    base = SensorConfig(sensor_id, rate_hz=1.0, noise_std=(0.0, 0.0), reported_std=(1.0, 1.0), detection_probability=1.0)
    return replace(base, **changes)


# --- timing -----------------------------------------------------------------


def test_scan_times_rate_and_offset():
    np.testing.assert_allclose(scan_times(SensorConfig("s", rate_hz=2.0, time_offset_s=0.3), 2.0), [0.3, 0.8, 1.3, 1.8])
    assert len(scan_times(SensorConfig("s", rate_hz=10.0), 60.0)) == 601  # both ends included
    assert len(scan_times(SensorConfig("s", rate_hz=1.0, time_offset_s=70.0), 60.0)) == 0


def test_different_update_rates(gt_two):
    sim = simulate_sensors(gt_two, suite(ideal("fast", rate_hz=5.0), ideal("slow", rate_hz=0.5, time_offset_s=0.2)))
    assert len(sim.for_sensor("fast")) == 2 * 501
    assert len(sim.for_sensor("slow")) == 2 * 50
    np.testing.assert_allclose(np.unique(sim.for_sensor("slow")["measured_at"]), 0.2 + 2.0 * np.arange(50))


# --- measurement model --------------------------------------------------------


def test_noise_free_sensor_reports_exact_truth_at_its_own_scan_times(gt_two):
    # Offset 0.37 s: positions must be exact, not interpolated from the 1 s grid.
    sim = simulate_sensors(gt_two, suite(ideal(time_offset_s=0.37)))
    merged = sim.observations.merge(sim.truth_links, on=["observation_id", "sensor_id"])
    assert (merged["object_id"] == "a").sum() == 100
    a = merged[merged["object_id"] == "a"]
    np.testing.assert_allclose(a["x"], 10.0 * a["measured_at"], atol=1e-9)
    np.testing.assert_allclose(a["y"], 0.0, atol=1e-12)


def test_exact_truth_on_maneuvering_object():
    gt = simulate_ground_truth(
        make_config(maneuvering("m", (0, 0), (1, 0), Maneuver(5.0, "set_acceleration", (0.0, 2.0))),
                    duration_s=10.0, dt_s=1.0)
    )
    obs = simulate_sensors(gt, suite(ideal(rate_hz=4.0, time_offset_s=0.1))).observations
    t = obs["measured_at"].to_numpy()
    expected_y = np.where(t > 5.0, (t - 5.0) ** 2, 0.0)  # 0.5 * a * tau^2 with a = 2
    np.testing.assert_allclose(obs["y"], expected_y, atol=1e-9)


def test_noise_statistics_match_configuration():
    gt = simulate_ground_truth(make_config(cv("a", (0, 0), (0, 0)), duration_s=2000.0, dt_s=1.0))
    sensor = SensorConfig("s", rate_hz=5.0, noise_std=(3.0, 1.0), detection_probability=1.0)
    links = simulate_sensors(gt, suite(sensor)).truth_links
    assert len(links) == 10_001
    # Means ~ 0 and standard deviations ~ sigma, within a few standard errors.
    assert abs(links["error_x"].mean()) < 4 * 3.0 / np.sqrt(10_001)
    assert links["error_x"].std() == pytest.approx(3.0, rel=0.03)
    assert links["error_y"].std() == pytest.approx(1.0, rel=0.03)
    assert abs(np.corrcoef(links["error_x"], links["error_y"])[0, 1]) < 0.05


def test_reported_covariance_defaults_to_real_noise_and_can_differ(gt_two):
    sim = simulate_sensors(gt_two, suite(SensorConfig("honest", noise_std=(4.0, 2.0)),
                                         SensorConfig("liar", noise_std=(4.0, 4.0), reported_std=(1.0, 1.0))))
    honest, liar = sim.for_sensor("honest"), sim.for_sensor("liar")
    assert (honest["cov_xx"] == 16.0).all() and (honest["cov_yy"] == 4.0).all() and (honest["cov_xy"] == 0).all()
    assert (liar["cov_xx"] == 1.0).all()


def test_nees_detects_overconfidence():
    gt = simulate_ground_truth(make_config(cv("a", (0, 0), (1, 0)), duration_s=1000.0, dt_s=1.0))
    sim = simulate_sensors(gt, suite(SensorConfig("honest", rate_hz=2.0, noise_std=(2.0, 2.0), detection_probability=1.0),
                                     SensorConfig("liar", rate_hz=2.0, noise_std=(2.0, 2.0), reported_std=(1.0, 1.0),
                                                  detection_probability=1.0)))
    stats = sensor_statistics(sim, 1000.0).set_index("sensor_id")
    assert stats.loc["honest", "mean_nees"] == pytest.approx(2.0, rel=0.1)
    assert stats.loc["liar", "mean_nees"] == pytest.approx(8.0, rel=0.1)  # (2/1)^2 * 2


# --- detection / misses -------------------------------------------------------


@pytest.mark.parametrize("pd_value", [0.0, 0.3, 0.9, 1.0])
def test_detection_probability(pd_value):
    gt = simulate_ground_truth(make_config(cv("a"), cv("b", (5, 5)), duration_s=1000.0, dt_s=1.0))
    sim = simulate_sensors(gt, suite(ideal(detection_probability=pd_value)))
    det = sim.detections
    assert len(det) == 2 * 1001 and det["in_fov"].all()
    rate = det["detected"].mean()
    if pd_value in (0.0, 1.0):
        assert rate == pd_value
    else:
        assert rate == pytest.approx(pd_value, abs=4 * np.sqrt(pd_value * (1 - pd_value) / len(det)))
    assert len(sim.observations) == det["detected"].sum()


def test_no_detections_gives_valid_empty_tables(gt_two):
    sim = simulate_sensors(gt_two, suite(ideal(detection_probability=0.0)))
    assert sim.observations.empty
    assert list(sim.observations.columns) == list(OBSERVATION_COLUMNS)
    assert not sim.detections["detected"].any()
    stats = sensor_statistics(sim, 100.0).iloc[0]
    assert stats["missed"] == stats["opportunities"] == 202
    assert np.isnan(stats["rmse_m"])


def test_detection_log_links_to_observations(gt_two):
    sim = simulate_sensors(gt_two, suite(SensorConfig("s", rate_hz=2.0, detection_probability=0.7)))
    detected = sim.detections[sim.detections["detected"]]
    assert detected["observation_id"].notna().all()
    assert sim.detections[~sim.detections["detected"]]["observation_id"].isna().all()
    links = sim.truth_links.set_index("observation_id")
    assert (links.loc[detected["observation_id"], "object_id"].to_numpy() == detected["object_id"].to_numpy()).all()


# --- field of view ------------------------------------------------------------


def test_objects_outside_field_of_view_are_not_observed(gt_two):
    # Object a moves from x=0 to x=1000 along y=0; FOV covers x in [200, 400] only.
    sim = simulate_sensors(gt_two, suite(ideal(field_of_view=(200.0, 400.0, -10.0, 10.0))))
    det = sim.detections[sim.detections["object_id"] == "a"]
    in_view = det[det["in_fov"]]
    assert in_view["scan_time"].min() == 20.0 and in_view["scan_time"].max() == 40.0
    assert (~sim.detections[sim.detections["object_id"] == "b"]["in_fov"]).sum() > 0
    assert sim.observations["x"].between(200.0, 400.0).all()


def test_auto_field_of_view_covers_scenario(gt_two):
    sim = simulate_sensors(gt_two, suite(ideal()))
    x0, x1, y0, y1 = sim.fields_of_view["s"]
    assert x0 < 0 and x1 > 1000 and y0 < -300 and y1 > 200
    assert sim.detections["in_fov"].all()


# --- false alarms ---------------------------------------------------------------


def test_false_alarms_poisson_rate_and_inside_fov():
    gt = simulate_ground_truth(make_config(cv("a"), duration_s=2000.0, dt_s=1.0))
    fov = (0.0, 100.0, 0.0, 50.0)
    sim = simulate_sensors(gt, suite(ideal(detection_probability=0.0, false_alarms_per_scan=2.5, field_of_view=fov)))
    n_scans = 2001
    assert sim.truth_links["is_false_alarm"].all()
    assert len(sim.observations) / n_scans == pytest.approx(2.5, abs=4 * np.sqrt(2.5 / n_scans))
    assert sim.observations["x"].between(0, 100).all() and sim.observations["y"].between(0, 50).all()
    assert sim.truth_links["object_id"].isna().all()


def test_report_order_within_a_scan_does_not_reveal_false_alarms():
    gt = simulate_ground_truth(make_config(cv("a"), cv("b", (9, 9)), duration_s=500.0, dt_s=1.0))
    sim = simulate_sensors(gt, suite(ideal(false_alarms_per_scan=1.0)))
    links = sim.truth_links
    position_in_scan = sim.observations.groupby("measured_at").cumcount()
    is_last = position_in_scan == sim.observations.groupby("measured_at")["observation_id"].transform("count") - 1
    # If false alarms were always appended, every last report would be one.
    share_fa_last = links.loc[is_last.to_numpy(), "is_false_alarm"].mean()
    assert 0.2 < share_fa_last < 0.8


# --- latency --------------------------------------------------------------------


def test_latency_and_jitter(gt_two):
    sim = simulate_sensors(gt_two, suite(ideal(latency_s=0.4, latency_jitter_s=0.2)))
    delay = sim.observations["delivered_at"] - sim.observations["measured_at"]
    assert delay.min() >= 0.4 and delay.max() <= 0.6
    assert delay.std() > 0.03


def test_out_of_order_arrivals_between_sensors(gt_two):
    sim = simulate_sensors(gt_two, suite(ideal("quick", rate_hz=1.0), ideal("late", rate_hz=1.0, time_offset_s=0.5,
                                                                              latency_s=2.0)))
    assert out_of_order_fraction(sim.observations) > 0.3
    ordered = in_delivery_order(sim.observations)
    assert ordered["delivered_at"].is_monotonic_increasing
    no_delay = simulate_sensors(gt_two, suite(ideal("only")))
    assert out_of_order_fraction(no_delay.observations) == 0.0


# --- track ids --------------------------------------------------------------------


def test_sensor_local_track_ids(gt_two):
    sim = simulate_sensors(gt_two, suite(ideal("s1", reports_track_ids=True), ideal("s2", reports_track_ids=True),
                                         ideal("s3")))
    merged = sim.observations.merge(sim.truth_links, on=["observation_id", "sensor_id"])
    s1 = merged[merged["sensor_id"] == "s1"]
    assert s1.groupby("object_id")["sensor_track_id"].nunique().eq(1).all()  # stable per object
    assert s1["sensor_track_id"].str.startswith("s1-").all()  # namespaced by sensor
    assert set(merged[merged["sensor_id"] == "s2"]["sensor_track_id"]).isdisjoint(set(s1["sensor_track_id"]))
    assert merged[merged["sensor_id"] == "s3"]["sensor_track_id"].isna().all()


# --- the observation / truth split ------------------------------------------------


def test_observations_carry_no_truth(gt_two):
    sim = simulate_sensors(gt_two, suite(SensorConfig("s", false_alarms_per_scan=0.5)))
    assert list(sim.observations.columns) == list(OBSERVATION_COLUMNS)
    for leaked in ("object_id", "is_false_alarm", "true_x", "error_x"):
        assert leaked not in sim.observations.columns
    assert validate_observations(sim.observations) == []
    assert sim.observations["observation_id"].tolist() == sim.truth_links["observation_id"].tolist()


def test_validate_observations_reports_problems():
    bad = pd.DataFrame([{**{c: None for c in OBSERVATION_COLUMNS}, "observation_id": "x", "measured_at": 2.0,
                         "delivered_at": 1.0, "cov_xx": 1.0, "cov_xy": 2.0, "cov_yy": 1.0}] * 2)
    problems = "\n".join(validate_observations(bad))
    assert "not unique" in problems and "before they are measured" in problems and "positive definite" in problems


# --- reproducibility ------------------------------------------------------------------


def test_same_seed_identical_output(gt_two):
    s = suite(SensorConfig("a", rate_hz=3.0, detection_probability=0.8, false_alarms_per_scan=0.5, latency_jitter_s=0.1))
    first, second = simulate_sensors(gt_two, s), simulate_sensors(gt_two, s)
    pd.testing.assert_frame_equal(first.observations, second.observations)
    pd.testing.assert_frame_equal(first.truth_links, second.truth_links)
    different = simulate_sensors(gt_two, replace(s, seed=8))
    assert not np.allclose(first.observations["x"].to_numpy()[:20], different.observations["x"].to_numpy()[:20])


def test_adding_a_sensor_does_not_change_existing_sensors(gt_two):
    a = SensorConfig("a", detection_probability=0.8, false_alarms_per_scan=0.3)
    alone = simulate_sensors(gt_two, suite(a)).for_sensor("a").reset_index(drop=True)
    together = simulate_sensors(gt_two, suite(SensorConfig("b", rate_hz=3.0), a)).for_sensor("a").reset_index(drop=True)
    pd.testing.assert_frame_equal(alone, together)


def test_common_random_numbers_noise_scales(gt_two):
    small = simulate_sensors(gt_two, suite(SensorConfig("a", noise_std=(1.0, 1.0), detection_probability=1.0)))
    large = simulate_sensors(gt_two, suite(SensorConfig("a", noise_std=(3.0, 3.0), detection_probability=1.0)))
    np.testing.assert_allclose(large.truth_links["error_x"], 3.0 * small.truth_links["error_x"])


def test_common_random_numbers_detection_and_clutter(gt_two):
    base = SensorConfig("a", detection_probability=0.6, false_alarms_per_scan=0.5)
    low = simulate_sensors(gt_two, suite(base))
    high = simulate_sensors(gt_two, suite(replace(base, detection_probability=0.9)))
    detected_low = set(map(tuple, low.detections[low.detections["detected"]][["scan_index", "object_id"]].to_numpy()))
    detected_high = set(map(tuple, high.detections[high.detections["detected"]][["scan_index", "object_id"]].to_numpy()))
    assert detected_low < detected_high  # raising P detect only adds detections
    # Same false alarms (as a set; their shuffled position within a scan may differ).
    def false_alarms(sim):
        table = sim.observations[sim.truth_links["is_false_alarm"].to_numpy()][["measured_at", "x", "y"]]
        return table.sort_values(["measured_at", "x"]).reset_index(drop=True)

    pd.testing.assert_frame_equal(false_alarms(low), false_alarms(high))
