"""Calibrated drop price (proposal Sec. 4.3, Proposition 8).

For each planner-feasible calibration step record its cheapest realisation cost
min_a r_j(a); tau is the empirical quantile at level ceil((n+1)(1-alpha))/n. A feasible
exchangeable test step then costs more than tau (and is dropped) with probability <= alpha.
"""

from __future__ import annotations

import math
from typing import Dict, Sequence

import numpy as np


def conformal_tau(scores: Sequence[float], alpha: float) -> float:
    """Scores of feasible calibration steps. Infinite scores (the graph found no path) are kept:
    dropping them would break the guarantee; if more than ~alpha of them are infinite, tau is inf."""
    s = np.sort(np.asarray(scores, dtype=np.float64))
    s = s[~np.isnan(s)]
    n = len(s)
    if n == 0:
        return math.inf
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        return math.inf       # too few calibration steps for this alpha: never drop a feasible step
    return float(s[k - 1])


def coverage_report(tau: float, scores: Sequence[float], feasible: Sequence[bool]) -> Dict[str, float]:
    """False-abstention rate on feasible steps and true-abstention rate on infeasible ones."""
    s = np.asarray(scores, dtype=np.float64)
    f = np.asarray(feasible, dtype=bool)
    drop = ~(s <= tau)
    return dict(tau=float(tau),
                n_feasible=int(f.sum()), n_infeasible=int((~f).sum()),
                false_abstention=float(drop[f].mean()) if f.any() else float("nan"),
                true_abstention=float(drop[~f].mean()) if (~f).any() else float("nan"))
