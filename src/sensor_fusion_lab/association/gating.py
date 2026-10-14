"""Gating: which observation *could* belong to which track?

Before deciding who gets which observation, rule out impossible pairs.

Euclidean gate (Phase 3 baseline)
    Accept the pair if the observation is within ``gate_distance_m`` metres of
    the track's predicted position. Simple, but blind to uncertainty: a
    freshly started track (velocity unknown, prediction very uncertain) and a
    track followed for minutes get the same gate.

Mahalanobis (statistical) gate
    Measure the distance in units of the *expected* spread. For track i and
    observation j the innovation is ``y = z_j - H x_i'`` with covariance
    ``S_ij = H P_i' H^T + R_j`` (prediction uncertainty + sensor noise). The
    squared Mahalanobis distance is::

        d2 = y^T S^-1 y

    If the observation really comes from that track's object and the models
    are right, ``d2`` follows a chi-square distribution with 2 degrees of
    freedom. So we can choose a *probability* ``P_G`` (e.g. 0.99) and accept
    ``d2 <= chi2.ppf(P_G, 2)`` (9.21 for 0.99): the true observation falls
    inside the gate 99% of the time. The gate is an ellipse that is large for
    uncertain tracks and small for well-established ones, and stretched along
    the direction of greatest uncertainty.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import chi2

MEASUREMENT_DOF = 2


def chi2_gate(gate_probability: float, dof: int = MEASUREMENT_DOF) -> float:
    """d2 threshold that a correct pair stays below with ``gate_probability``."""
    if not 0 < gate_probability < 1:
        raise ValueError(f"gate_probability must be in (0, 1), got {gate_probability}")
    return float(chi2.ppf(gate_probability, dof))


def euclidean_distances(predicted: np.ndarray, measured: np.ndarray) -> np.ndarray:
    """(tracks, observations) matrix of distances in metres."""
    return np.linalg.norm(predicted[:, None, :] - measured[None, :, :], axis=2)


def innovation_covariances(predicted_cov: np.ndarray, measurement_cov: np.ndarray) -> np.ndarray:
    """S_ij = P_i (position block) + R_j, shape (tracks, observations, 2, 2)."""
    return predicted_cov[:, None, :, :] + measurement_cov[None, :, :, :]


def mahalanobis_squared(predicted: np.ndarray, measured: np.ndarray, S: np.ndarray) -> np.ndarray:
    """(tracks, observations) matrix of y^T S^-1 y."""
    y = measured[None, :, :] - predicted[:, None, :]
    solved = np.linalg.solve(S, y[..., None])[..., 0]
    return np.einsum("toi,toi->to", y, solved)


def log_det(S: np.ndarray) -> np.ndarray:
    """ln |S_ij| for every pair (used by the likelihood cost)."""
    sign, value = np.linalg.slogdet(S)
    return value
