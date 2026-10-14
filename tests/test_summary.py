"""Scenario statistics."""

import pytest

from sensor_fusion_lab.simulation import simulate_ground_truth
from sensor_fusion_lab.simulation.summary import object_summary, pairwise_separation, scenario_metrics
from tests.conftest import cv, make_config


def test_path_length_and_speed_for_constant_velocity():
    gt = simulate_ground_truth(make_config(cv("a", (0, 0), (3.0, 4.0)), duration_s=10.0, dt_s=0.5))
    row = object_summary(gt).iloc[0]
    assert row["path_length_m"] == pytest.approx(50.0)
    assert row["speed_mean"] == pytest.approx(5.0)
    assert (row["end_x"], row["end_y"]) == pytest.approx((30.0, 40.0))


def test_closest_approach_of_head_on_objects():
    # a moves east from x=0, b moves west from x=100; both on y=0 and y=6.
    # Separation in x: 100 - 10 t -> 0 at t = 10; closest distance = 6 m.
    gt = simulate_ground_truth(
        make_config(cv("a", (0, 0), (5.0, 0.0)), cv("b", (100, 6), (-5.0, 0.0)), duration_s=20.0, dt_s=1.0)
    )
    pair = pairwise_separation(gt).iloc[0]
    assert pair["min_separation_m"] == pytest.approx(6.0)
    assert pair["at_t"] == pytest.approx(10.0)
    metrics = scenario_metrics(gt)
    assert metrics["min_separation_pair"] == ["a", "b"]
    assert metrics["min_separation_m"] == pytest.approx(6.0)


def test_single_object_has_no_separation():
    gt = simulate_ground_truth(make_config(cv()))
    assert pairwise_separation(gt).empty
    metrics = scenario_metrics(gt)
    assert metrics["min_separation_m"] is None
    assert metrics["n_objects"] == 1
    assert metrics["n_samples"] == 11
