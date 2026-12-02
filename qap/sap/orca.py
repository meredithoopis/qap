"""ORCA-style ordered coverage (Huey et al., 2025), the recursion of Proposition 6(i).

    C[t, j] = max(C[t-1, j], max_{t' <= t} C[t', j-1] * P[t, j]),   C[t, -1] = 1

P[t, j] in [0, 1] is the probability that trajectory time t matches demo step j. The
final score of step j is C[T-1, j]. There are no drop moves: if one step has no
counterpart (P <= eps everywhere), every later score is <= eps.
"""

from __future__ import annotations

import numpy as np


def coverage(P: np.ndarray) -> np.ndarray:
    """P [T, M] -> C [T, M]."""
    P = np.clip(np.asarray(P, dtype=np.float64), 0.0, 1.0)
    T, M = P.shape
    C = np.zeros((T, M))
    for j in range(M):
        prev = np.ones(T) if j == 0 else np.maximum.accumulate(C[:, j - 1])    # max_{t' <= t} C[t', j-1]
        for t in range(T):
            C[t, j] = max(C[t - 1, j] if t > 0 else 0.0, prev[t] * P[t, j])
    return C


def step_scores(P: np.ndarray) -> np.ndarray:
    return coverage(P)[-1]


def match_prob_from_cost(cost: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """exp(-cost / scale): with successor distances this is a discounted reach probability."""
    return np.exp(-np.maximum(np.asarray(cost, dtype=np.float64), 0.0) / scale)
