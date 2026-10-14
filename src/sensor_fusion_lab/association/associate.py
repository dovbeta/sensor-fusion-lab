"""One association step: gate, cost, assign - with full diagnostics.

Costs
-----
``distance``    Euclidean gating: metres. Mahalanobis gating: ``d2``.
``likelihood``  ``d2 + ln|S|`` (Mahalanobis only). Pure ``d2`` divides by
                the spread, so a very uncertain track (large S) makes *every*
                observation look close and can "steal" observations from
                well-established tracks. Adding ``ln|S|`` - which comes from
                the Gaussian likelihood - penalises vague predictions and
                removes that bias.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from sensor_fusion_lab.association.assignment import greedy_assignment, optimal_assignment
from sensor_fusion_lab.association.gating import (
    chi2_gate,
    euclidean_distances,
    innovation_covariances,
    log_det,
    mahalanobis_squared,
)

GATINGS = ("euclidean", "mahalanobis")
ASSIGNMENTS = ("greedy", "optimal")
COSTS = ("distance", "likelihood")


@dataclass(frozen=True, slots=True)
class AssociationConfig:
    gating: str = "euclidean"
    gate_distance_m: float = 30.0  # euclidean gating
    gate_probability: float = 0.99  # mahalanobis gating
    assignment: str = "greedy"
    cost: str = "distance"
    confirmed_first: bool = False  # two-stage: confirmed tracks choose before tentative ones

    def problems(self) -> list[str]:
        p = []
        if self.gating not in GATINGS:
            p.append(f"gating must be one of {GATINGS}, got {self.gating!r}")
        if self.assignment not in ASSIGNMENTS:
            p.append(f"assignment must be one of {ASSIGNMENTS}, got {self.assignment!r}")
        if self.cost not in COSTS:
            p.append(f"cost must be one of {COSTS}, got {self.cost!r}")
        elif self.cost == "likelihood" and self.gating != "mahalanobis":
            p.append("cost 'likelihood' needs gating 'mahalanobis'")
        if not (isinstance(self.gate_distance_m, (int, float)) and math.isfinite(self.gate_distance_m)
                and self.gate_distance_m > 0):
            p.append(f"gate_distance_m must be a positive number, got {self.gate_distance_m!r}")
        if not (isinstance(self.gate_probability, (int, float)) and 0 < self.gate_probability < 1):
            p.append(f"gate_probability must be in (0, 1), got {self.gate_probability!r}")
        return p

    @property
    def gate_threshold_d2(self) -> float:
        return chi2_gate(self.gate_probability)


@dataclass(frozen=True, slots=True)
class Variant:
    """A named combination of association choices, compared in Phase 4."""

    name: str
    label: str
    gating: str
    assignment: str
    cost: str
    confirmed_first: bool
    description: str


VARIANTS: dict[str, Variant] = {
    v.name: v
    for v in (
        Variant("nearest_neighbour", "Nearest neighbour (Phase 3 baseline)", "euclidean", "greedy", "distance", False,
                "Euclidean gate in metres; greedy, closest pair first; all tracks compete equally."),
        Variant("gnn_euclidean", "GNN, Euclidean gate", "euclidean", "optimal", "distance", True,
                "Same gate as the baseline, but the whole scan is solved optimally (Hungarian) and confirmed "
                "tracks choose before tentative ones. Isolates the effect of the assignment."),
        Variant("gnn_mahalanobis", "GNN, Mahalanobis gate", "mahalanobis", "optimal", "distance", True,
                "Statistical gate from track and sensor covariances (chi-square, probability P_G); cost d²."),
        Variant("gnn_likelihood", "GNN, Mahalanobis gate, likelihood cost", "mahalanobis", "optimal", "likelihood",
                True, "As above with cost d² + ln|S|, so vague predictions cannot win just by being vague."),
    )
}


@dataclass(frozen=True, slots=True)
class ScanAssociation:
    pairs: list[tuple[int, int]]  # (track index, observation index)
    distance_m: np.ndarray  # (tracks, observations)
    d2: np.ndarray  # (tracks, observations) Mahalanobis squared
    in_gate: np.ndarray  # (tracks, observations) bool
    cost: np.ndarray  # (tracks, observations)


def associate_scan(predicted: np.ndarray, predicted_cov: np.ndarray, measured: np.ndarray,
                   measurement_cov: np.ndarray, config: AssociationConfig,
                   confirmed: np.ndarray | None = None) -> ScanAssociation:
    """Associate one scan. ``predicted``: (T, 2); ``predicted_cov``: (T, 2, 2)
    position block of P'; ``measured``: (O, 2); ``measurement_cov``: (O, 2, 2);
    ``confirmed``: (T,) bool, used when ``config.confirmed_first`` is set."""
    n_tracks, n_obs = len(predicted), len(measured)
    distance = euclidean_distances(predicted.reshape(-1, 2), measured.reshape(-1, 2))
    if n_tracks and n_obs:
        S = innovation_covariances(predicted_cov, measurement_cov)
        d2 = mahalanobis_squared(predicted, measured, S)
    else:
        S = np.empty((n_tracks, n_obs, 2, 2))
        d2 = np.empty((n_tracks, n_obs))

    if config.gating == "euclidean":
        in_gate = distance <= config.gate_distance_m
        cost = distance
    else:
        in_gate = d2 <= config.gate_threshold_d2
        cost = d2 + log_det(S) if config.cost == "likelihood" and n_tracks and n_obs else d2

    assign = optimal_assignment if config.assignment == "optimal" else greedy_assignment
    if not (n_tracks and n_obs):
        pairs = []
    elif config.confirmed_first and confirmed is not None and confirmed.any() and not confirmed.all():
        # Stage 1: established tracks pick first. Stage 2: tentative tracks share
        # what is left. A brand-new track has a huge, vague gate and would
        # otherwise compete for - and steal - observations of real tracks.
        first = assign(cost, in_gate & confirmed[:, None])
        taken = np.zeros(n_obs, bool)
        taken[[j for _, j in first]] = True
        second = assign(cost, in_gate & ~confirmed[:, None] & ~taken[None, :])
        pairs = sorted(first + second)
    else:
        pairs = assign(cost, in_gate)
    return ScanAssociation(pairs=pairs, distance_m=distance, d2=d2, in_gate=in_gate, cost=cost)
