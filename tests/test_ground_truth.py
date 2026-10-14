"""Ground-truth sampling: timestamps, table layout, determinism."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from sensor_fusion_lab.simulation import ConfigError, simulate_ground_truth, time_grid
from sensor_fusion_lab.simulation.ground_truth import COLUMNS
from tests.conftest import cv, make_config


def test_time_grid_includes_both_ends():
    np.testing.assert_allclose(time_grid(10.0, 2.5), [0.0, 2.5, 5.0, 7.5, 10.0])


def test_time_grid_has_no_accumulated_drift():
    times = time_grid(1000.0, 0.1)
    assert len(times) == 10_001
    assert times[0] == 0.0
    assert times[-1] == pytest.approx(1000.0, abs=1e-9)
    # Each sample is exactly k * dt, not a running sum.
    np.testing.assert_array_equal(times, np.arange(10_001) * 0.1)


def test_table_layout_and_ordering(two_object_config):
    gt = simulate_ground_truth(two_object_config)
    assert list(gt.states.columns) == list(COLUMNS)
    assert len(gt.states) == 2 * 21
    assert list(gt.states["object_id"].unique()) == ["a", "b"]
    for object_id in ("a", "b"):
        track = gt.for_object(object_id)
        assert track["step"].tolist() == list(range(21))
        np.testing.assert_allclose(track["t"], np.arange(21) * 0.5)


def test_every_object_has_a_row_at_every_timestamp(two_object_config):
    gt = simulate_ground_truth(two_object_config)
    counts = gt.states.groupby("t").size()
    assert (counts == 2).all()
    assert len(gt.at_step(7)) == 2


def test_single_object_constant_velocity_values():
    gt = simulate_ground_truth(make_config(cv("only", (1.0, 2.0), (3.0, -1.0)), duration_s=4.0, dt_s=1.0))
    expected = pd.DataFrame({"x": [1.0, 4.0, 7.0, 10.0, 13.0], "y": [2.0, 1.0, 0.0, -1.0, -2.0]})
    pd.testing.assert_frame_equal(gt.states[["x", "y"]].reset_index(drop=True), expected)


def test_velocity_column_matches_finite_difference_for_constant_velocity():
    gt = simulate_ground_truth(make_config(cv("a", (0, 0), (7.0, 2.0)), duration_s=20.0, dt_s=0.25))
    track = gt.for_object("a")
    np.testing.assert_allclose(np.diff(track["x"]) / 0.25, 7.0)
    np.testing.assert_allclose(np.diff(track["y"]) / 0.25, 2.0)


def test_simulation_is_deterministic_and_ignores_seed_for_manual_scenarios(two_object_config):
    first = simulate_ground_truth(two_object_config).states
    second = simulate_ground_truth(two_object_config).states
    pd.testing.assert_frame_equal(first, second)
    other_seed = simulate_ground_truth(replace(two_object_config, seed=999)).states
    pd.testing.assert_frame_equal(first, other_seed)


def test_invalid_config_is_rejected_before_simulating():
    with pytest.raises(ConfigError):
        simulate_ground_truth(make_config(cv(), duration_s=10.0, dt_s=-1.0))
