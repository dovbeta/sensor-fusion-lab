"""Gating and assignment algorithms."""

from itertools import permutations

import numpy as np
import pytest

from sensor_fusion_lab.association import (
    AssociationConfig,
    associate_scan,
    chi2_gate,
    greedy_assignment,
    optimal_assignment,
)
from sensor_fusion_lab.association.gating import innovation_covariances, mahalanobis_squared


def test_chi2_gate_values():
    assert chi2_gate(0.99) == pytest.approx(9.2103, abs=1e-4)
    assert chi2_gate(0.95) == pytest.approx(5.9915, abs=1e-4)
    with pytest.raises(ValueError):
        chi2_gate(1.0)


def test_mahalanobis_reduces_to_scaled_euclidean():
    predicted = np.array([[0.0, 0.0]])
    measured = np.array([[3.0, 4.0]])
    S = innovation_covariances(np.array([[[1.0, 0.0], [0.0, 1.0]]]), np.array([[[3.0, 0.0], [0.0, 3.0]]]))
    assert mahalanobis_squared(predicted, measured, S)[0, 0] == pytest.approx(25.0 / 4.0)


def test_mahalanobis_respects_direction_of_uncertainty():
    # Uncertain along x, precise along y: same 10 m offset, very different d2.
    S = np.array([[[[100.0, 0.0], [0.0, 1.0]], [[100.0, 0.0], [0.0, 1.0]]]])
    d2 = mahalanobis_squared(np.zeros((1, 2)), np.array([[10.0, 0.0], [0.0, 10.0]]), S)
    assert d2[0, 0] == pytest.approx(1.0) and d2[0, 1] == pytest.approx(100.0)


def test_greedy_can_be_globally_bad_and_optimal_fixes_it():
    # Track 0 at 0, track 1 at 3; observations at 2 and 5.5; gate 3 m.
    cost = np.array([[2.0, 5.5], [1.0, 2.5]])
    allowed = cost <= 3.0
    assert greedy_assignment(cost, allowed) == [(1, 0)]  # takes the 1.0 pair, leaves track 0 without a partner
    assert optimal_assignment(cost, allowed) == [(0, 0), (1, 1)]  # both matched, total 4.5


def test_optimal_never_uses_pairs_outside_the_gate():
    cost = np.array([[1.0, 100.0], [100.0, 100.0]])
    allowed = np.array([[True, False], [False, False]])
    assert optimal_assignment(cost, allowed) == [(0, 0)]


def test_optimal_handles_rectangular_and_empty():
    assert optimal_assignment(np.zeros((0, 3)), np.zeros((0, 3), bool)) == []
    cost = np.array([[5.0, 1.0, 3.0]])
    assert optimal_assignment(cost, np.ones_like(cost, bool)) == [(0, 1)]
    assert optimal_assignment(cost.T, np.ones_like(cost.T, bool)) == [(1, 0)]


def brute_force(cost, allowed):
    """Max number of allowed pairs, then min total cost - by enumeration."""
    n_t, n_o = cost.shape
    best = (0, 0.0, [])
    obs_options = list(range(n_o)) + [None] * n_t
    for perm in set(permutations(obs_options, n_t)):
        pairs = [(i, j) for i, j in enumerate(perm) if j is not None and allowed[i, j]]
        if len({j for _, j in pairs}) != len(pairs):
            continue
        total = sum(cost[i, j] for i, j in pairs)
        if len(pairs) > best[0] or (len(pairs) == best[0] and total < best[1] - 1e-12):
            best = (len(pairs), total, pairs)
    return best


def test_optimal_matches_brute_force_on_random_problems():
    rng = np.random.default_rng(0)
    for _ in range(300):
        n_t, n_o = rng.integers(1, 5), rng.integers(1, 5)
        cost = rng.uniform(-3, 10, size=(n_t, n_o))  # negative costs occur with the likelihood cost
        allowed = rng.uniform(size=(n_t, n_o)) < 0.6
        pairs = optimal_assignment(cost, allowed)
        count, total, _ = brute_force(cost, allowed)
        assert len(pairs) == count
        assert sum(cost[i, j] for i, j in pairs) == pytest.approx(total)


def test_statistical_gate_grows_with_track_uncertainty():
    measured = np.array([[20.0, 0.0]])
    R = np.eye(2)[None] * 4.0
    precise = associate_scan(np.zeros((1, 2)), np.eye(2)[None] * 1.0, measured, R,
                             AssociationConfig(gating="mahalanobis"))
    vague = associate_scan(np.zeros((1, 2)), np.eye(2)[None] * 400.0, measured, R,
                           AssociationConfig(gating="mahalanobis"))
    assert not precise.in_gate[0, 0] and vague.in_gate[0, 0]
    euclid = associate_scan(np.zeros((1, 2)), np.eye(2)[None] * 400.0, measured, R,
                            AssociationConfig(gating="euclidean", gate_distance_m=15.0))
    assert not euclid.in_gate[0, 0]  # the fixed circle ignores uncertainty


def test_likelihood_cost_stops_vague_track_stealing():
    # Track 0: precise, observation 3 m away. Track 1: very vague, observation 6 m away.
    predicted = np.array([[3.0, 0.0], [-6.0, 0.0]])
    predicted_cov = np.array([np.eye(2) * 1.0, np.eye(2) * 400.0])
    measured = np.array([[0.0, 0.0]])
    R = np.eye(2)[None] * 1.0
    d2_cost = associate_scan(predicted, predicted_cov, measured, R,
                             AssociationConfig(gating="mahalanobis", assignment="optimal", cost="distance"))
    likelihood = associate_scan(predicted, predicted_cov, measured, R,
                                AssociationConfig(gating="mahalanobis", assignment="optimal", cost="likelihood"))
    assert d2_cost.pairs == [(1, 0)]  # d2 4.5 vs 0.09: the vague track wins
    assert likelihood.pairs == [(0, 0)]  # 4.5 + ln 4 = 5.9 vs 0.09 + ln 401^2 = 12.1


def test_confirmed_tracks_choose_first():
    predicted = np.array([[0.0, 0.0], [1.0, 0.0]])  # track 1 (tentative) is closer to the observation
    cov = np.array([np.eye(2), np.eye(2)])
    measured = np.array([[1.5, 0.0]])
    R = np.eye(2)[None]
    confirmed = np.array([True, False])
    flat = associate_scan(predicted, cov, measured, R, AssociationConfig(gate_distance_m=5.0), confirmed)
    prio = associate_scan(predicted, cov, measured, R, AssociationConfig(gate_distance_m=5.0, confirmed_first=True),
                          confirmed)
    assert flat.pairs == [(1, 0)] and prio.pairs == [(0, 0)]


def test_config_problems():
    assert AssociationConfig().problems() == []
    assert any("likelihood" in p for p in AssociationConfig(cost="likelihood").problems())
    assert len(AssociationConfig(gating="x", assignment="y", gate_probability=1.5).problems()) == 3


def test_empty_scan():
    result = associate_scan(np.empty((0, 2)), np.empty((0, 2, 2)), np.array([[1.0, 1.0]]), np.eye(2)[None],
                            AssociationConfig(gating="mahalanobis"))
    assert result.pairs == [] and result.in_gate.shape == (0, 1)
