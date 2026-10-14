"""Assignment: given gated candidate pairs and their costs, pick the pairs.

Each track takes at most one observation per scan and each observation goes
to at most one track (one sensor reports each object at most once per scan).

Greedy
    Repeatedly take the cheapest remaining pair. Fast and easy to follow, but
    a locally best choice can force a bad one later: with two tracks and two
    observations close together, the greedy pick can leave a track with
    nothing although a slightly worse pair would let both be matched.

Optimal (global nearest neighbour, GNN)
    Solve the whole scan at once with the Hungarian algorithm
    (``scipy.optimize.linear_sum_assignment``). Rule: first make as many
    in-gate assignments as possible, then minimise their total cost. This is
    done by giving each track a private "no observation" option whose cost is
    larger than any in-gate pair, and making out-of-gate pairs more expensive
    still.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

Pair = tuple[int, int]


def greedy_assignment(cost: np.ndarray, allowed: np.ndarray) -> list[Pair]:
    """Cheapest allowed pair first. Ties broken by track, then observation index."""
    rows, cols = np.nonzero(allowed)
    order = np.lexsort((cols, rows, cost[rows, cols]))
    used_tracks: set[int] = set()
    used_obs: set[int] = set()
    pairs = []
    for k in order:
        i, j = int(rows[k]), int(cols[k])
        if i not in used_tracks and j not in used_obs:
            used_tracks.add(i)
            used_obs.add(j)
            pairs.append((i, j))
    return pairs


def optimal_assignment(cost: np.ndarray, allowed: np.ndarray) -> list[Pair]:
    """Maximum number of allowed pairs, then minimum total cost."""
    n_tracks, n_obs = cost.shape
    if n_tracks == 0 or n_obs == 0 or not allowed.any():
        return []
    valid = cost[allowed]
    span = float(valid.max() - min(valid.min(), 0.0)) + 1.0
    no_assignment = span * (n_tracks + n_obs + 1)  # beats any sum of valid costs
    forbidden = 3.0 * no_assignment
    shifted = cost - min(valid.min(), 0.0)  # keep all valid costs >= 0
    matrix = np.full((n_tracks, n_obs + n_tracks), forbidden)
    matrix[:, :n_obs] = np.where(allowed, shifted, forbidden)
    matrix[np.arange(n_tracks), n_obs + np.arange(n_tracks)] = no_assignment
    rows, cols = linear_sum_assignment(matrix)
    return sorted((int(i), int(j)) for i, j in zip(rows, cols) if j < n_obs and allowed[i, j])
