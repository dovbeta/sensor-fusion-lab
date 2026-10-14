"""Kalman filter maths: prediction, update, consistency."""

import numpy as np
import pytest

from sensor_fusion_lab.tracking import kalman


def test_transition_moves_position_by_velocity():
    x, P = kalman.predict(np.array([1.0, 2.0, 3.0, -1.0]), np.zeros((4, 4)), dt=2.0, q=0.0)
    np.testing.assert_allclose(x, [7.0, 0.0, 3.0, -1.0])
    np.testing.assert_allclose(P, 0.0)


def test_velocity_uncertainty_becomes_position_uncertainty():
    P0 = np.diag([0.0, 0.0, 4.0, 1.0])
    _, P = kalman.predict(np.zeros(4), P0, dt=3.0, q=0.0)
    assert P[0, 0] == pytest.approx(4.0 * 9.0)  # var(px) = var(vx) dt^2
    assert P[1, 1] == pytest.approx(1.0 * 9.0)
    assert P[0, 2] == pytest.approx(4.0 * 3.0)  # position and velocity errors now correlated


def test_process_noise_structure():
    Q = kalman.process_noise(dt=2.0, q=3.0)
    np.testing.assert_allclose(Q, Q.T)
    assert np.all(np.linalg.eigvalsh(Q) >= -1e-12)
    assert Q[0, 0] == pytest.approx(3.0 * 8 / 3) and Q[0, 2] == pytest.approx(3.0 * 2) and Q[2, 2] == pytest.approx(6.0)
    assert Q[0, 1] == 0.0 and Q[0, 3] == 0.0  # axes independent
    np.testing.assert_allclose(kalman.process_noise(2.0, 6.0), 2 * Q)


def test_predict_in_two_steps_equals_one_step():
    # Exact discretisation: predicting 1 s twice == predicting 2 s once.
    x0, P0 = np.array([0.0, 0.0, 5.0, 1.0]), np.diag([4.0, 4.0, 9.0, 9.0])
    x_a, P_a = kalman.predict(*kalman.predict(x0, P0, 1.0, 2.5), 1.0, 2.5)
    x_b, P_b = kalman.predict(x0, P0, 2.0, 2.5)
    np.testing.assert_allclose(x_a, x_b)
    np.testing.assert_allclose(P_a, P_b)


def test_predict_backwards_rejected():
    with pytest.raises(ValueError):
        kalman.predict(np.zeros(4), np.eye(4), -0.1, 1.0)


def test_update_with_equal_uncertainty_lands_halfway():
    x = np.array([0.0, 0.0, 0.0, 0.0])
    P = np.diag([4.0, 4.0, 1.0, 1.0])
    result = kalman.update(x, P, np.array([2.0, -4.0]), np.diag([4.0, 4.0]))
    np.testing.assert_allclose(result.x[:2], [1.0, -2.0])
    assert result.P[0, 0] == pytest.approx(2.0)  # 1 / (1/4 + 1/4)
    assert result.K[0, 0] == pytest.approx(0.5)
    np.testing.assert_allclose(result.innovation, [2.0, -4.0])
    assert result.nis == pytest.approx((4 + 16) / 8)


def test_precise_sensor_dominates_and_noisy_sensor_is_ignored():
    x, P = np.zeros(4), np.diag([100.0, 100.0, 1.0, 1.0])
    z = np.array([10.0, 10.0])
    precise = kalman.update(x, P, z, np.eye(2) * 1e-6)
    noisy = kalman.update(x, P, z, np.eye(2) * 1e8)
    np.testing.assert_allclose(precise.x[:2], z, atol=1e-6)
    np.testing.assert_allclose(noisy.x[:2], 0.0, atol=1e-4)


def test_joseph_form_matches_standard_form_and_stays_symmetric():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(4, 4))
    P = A @ A.T + np.eye(4)
    R = np.array([[2.0, 0.3], [0.3, 1.0]])
    result = kalman.update(rng.normal(size=4), P, rng.normal(size=2), R)
    standard = (np.eye(4) - result.K @ kalman.H) @ P
    np.testing.assert_allclose(result.P, standard, atol=1e-10)
    np.testing.assert_array_equal(result.P, result.P.T)
    assert np.all(np.linalg.eigvalsh(result.P) > 0)


def test_velocity_is_learned_from_positions_only():
    true_v = np.array([7.0, -3.0])
    x, P = kalman.initial_state(np.zeros(2), np.eye(2), velocity_std=50.0)
    for k in range(1, 30):
        x, P = kalman.predict(x, P, 1.0, 0.01)
        result = kalman.update(x, P, true_v * k, np.eye(2))
        x, P = result.x, result.P
    np.testing.assert_allclose(x[2:], true_v, atol=0.05)


def test_filter_is_statistically_consistent():
    """Monte Carlo on a truly constant-velocity target: NEES and NIS average
    to their degrees of freedom (4 and 2) when the filter model is right."""
    rng = np.random.default_rng(42)
    sigma, dt, q = 3.0, 1.0, 1e-6
    R = np.eye(2) * sigma**2
    nees, nis = [], []
    for _ in range(200):
        truth = np.array([0.0, 0.0, 10.0, 5.0])
        z = truth[:2] + rng.normal(0, sigma, 2)
        x, P = kalman.initial_state(z, R, velocity_std=30.0)
        truth_v = truth[2:]
        for k in range(1, 40):
            position = truth[:2] + truth_v * k * dt
            x, P = kalman.predict(x, P, dt, q)
            result = kalman.update(x, P, position + rng.normal(0, sigma, 2), R)
            x, P = result.x, result.P
            if k >= 10:
                e = x - np.concatenate([position, truth_v])
                nees.append(e @ np.linalg.solve(P, e))
                nis.append(result.nis)
    assert np.mean(nees) == pytest.approx(4.0, rel=0.1)
    assert np.mean(nis) == pytest.approx(2.0, rel=0.1)


def test_initial_state():
    x, P = kalman.initial_state(np.array([3.0, 4.0]), np.diag([2.0, 5.0]), velocity_std=10.0)
    np.testing.assert_allclose(x, [3.0, 4.0, 0.0, 0.0])
    np.testing.assert_allclose(np.diag(P), [2.0, 5.0, 100.0, 100.0])
