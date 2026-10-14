"""Motion equations: constant velocity, velocity changes, constant acceleration."""

import numpy as np
import pytest

from sensor_fusion_lab.simulation import Maneuver
from sensor_fusion_lab.simulation.motion import evaluate
from tests.conftest import cv, maneuvering


def test_constant_velocity_follows_p_equals_p0_plus_v_t():
    obj = cv("a", position=(3.0, -2.0), velocity=(1.5, 0.5))
    t = np.array([0.0, 1.0, 2.5, 10.0])
    position, velocity, acceleration = evaluate(obj, t)
    np.testing.assert_allclose(position[:, 0], 3.0 + 1.5 * t)
    np.testing.assert_allclose(position[:, 1], -2.0 + 0.5 * t)
    np.testing.assert_allclose(velocity, np.tile([1.5, 0.5], (4, 1)))
    np.testing.assert_allclose(acceleration, 0.0)


def test_stationary_object_stays_put():
    position, _, _ = evaluate(cv("a", (5.0, 5.0), (0.0, 0.0)), np.linspace(0, 100, 11))
    np.testing.assert_allclose(position, 5.0)


def test_set_velocity_changes_direction_and_keeps_position_continuous():
    obj = maneuvering("a", (0.0, 0.0), (10.0, 0.0), Maneuver(5.0, "set_velocity", (0.0, 2.0)))
    position, velocity, _ = evaluate(obj, np.array([4.999999, 5.0, 8.0]))
    # Position is continuous at the turn: (50, 0).
    np.testing.assert_allclose(position[0], [49.99999, 0.0], atol=1e-5)
    np.testing.assert_allclose(position[1], [50.0, 0.0])
    # After the turn: 3 s at (0, 2) m/s.
    np.testing.assert_allclose(position[2], [50.0, 6.0])
    # Velocity is right-continuous: at exactly t = 5 the new velocity applies.
    np.testing.assert_allclose(velocity[0], [10.0, 0.0])
    np.testing.assert_allclose(velocity[1], [0.0, 2.0])


def test_set_acceleration_matches_closed_form():
    obj = maneuvering("a", (0.0, 0.0), (2.0, 1.0), Maneuver(2.0, "set_acceleration", (0.5, -0.25)))
    t = np.array([2.0, 4.0, 6.0])
    position, velocity, acceleration = evaluate(obj, t)
    tau = t - 2.0
    start = np.array([4.0, 2.0])  # position at t = 2 under constant velocity
    expected_p = start + np.outer(tau, [2.0, 1.0]) + 0.5 * np.outer(tau**2, [0.5, -0.25])
    expected_v = np.array([2.0, 1.0]) + np.outer(tau, [0.5, -0.25])
    np.testing.assert_allclose(position, expected_p)
    np.testing.assert_allclose(velocity, expected_v)
    np.testing.assert_allclose(acceleration, np.tile([0.5, -0.25], (3, 1)))


def test_closed_form_agrees_with_fine_numerical_integration():
    obj = maneuvering(
        "a", (10.0, -5.0), (3.0, 4.0),
        Maneuver(1.5, "set_acceleration", (-1.0, 0.3)),
        Maneuver(4.0, "set_velocity", (-2.0, 2.0)),
        Maneuver(6.0, "set_acceleration", (0.2, 0.2)),
        Maneuver(8.0, "set_acceleration", (0.0, 0.0)),
    )
    h = 1e-4
    times = np.arange(0, 100_001) * h  # 0 .. 10 s
    _, velocity, _ = evaluate(obj, times)
    # Integrate velocity with the trapezoid rule and compare final position.
    integrated = np.array([10.0, -5.0]) + np.trapezoid(velocity, times, axis=0)
    position, _, _ = evaluate(obj, np.array([10.0]))
    np.testing.assert_allclose(position[0], integrated, atol=1e-3)


def test_stop_accelerating_keeps_reached_velocity():
    obj = maneuvering(
        "a", (0.0, 0.0), (0.0, 0.0),
        Maneuver(1.0, "set_acceleration", (2.0, 0.0)),
        Maneuver(3.0, "set_acceleration", (0.0, 0.0)),
    )
    _, velocity, _ = evaluate(obj, np.array([3.0, 10.0]))
    np.testing.assert_allclose(velocity, [[4.0, 0.0], [4.0, 0.0]])


def test_set_velocity_also_stops_acceleration():
    obj = maneuvering(
        "a", (0.0, 0.0), (1.0, 0.0),
        Maneuver(1.0, "set_acceleration", (1.0, 1.0)),
        Maneuver(2.0, "set_velocity", (5.0, 0.0)),
    )
    _, velocity, acceleration = evaluate(obj, np.array([5.0]))
    np.testing.assert_allclose(velocity, [[5.0, 0.0]])
    np.testing.assert_allclose(acceleration, [[0.0, 0.0]])


def test_negative_time_rejected():
    with pytest.raises(ValueError):
        evaluate(cv(), np.array([-0.1]))
