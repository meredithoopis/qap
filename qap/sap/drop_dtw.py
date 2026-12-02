"""Drop-DTW (Dvornik et al., NeurIPS 2021), re-implemented from the paper (the released
code has no licence).

Monotonic alignment of X (length n) with Z (length m) where elements of either sequence may
be dropped at a price. Two tables:

    M[i, j]  best cost with x_i matched to z_j as the last move
    A[i, j]  best cost over all alignments of x_1..i and z_1..j

    M[i, j] = C[i, j] + min(A[i-1, j-1], M[i-1, j], M[i, j-1])
    A[i, j] = min(M[i, j], A[i-1, j] + dx[i], A[i, j-1] + dz[j])

M[i-1, j] lets several x match one z, M[i, j-1] lets one x match several z. Drop prices
follow the paper's percentile rule: dx = dz = the p-th percentile of C.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

INF = np.inf


def percentile_drop(C: np.ndarray, p: float) -> float:
    c = np.asarray(C, dtype=np.float64)
    c = c[np.isfinite(c)]
    return float(np.percentile(c, p)) if len(c) else INF


def drop_dtw(C: np.ndarray, dx, dz=None) -> Tuple[float, np.ndarray]:
    """Return (cost, match) where match[i] = index of a z matched to x_i, or -1 if x_i is dropped.

    dx, dz: scalars or per-element arrays; dz=None forbids dropping z (one-sided Drop-DTW).
    """
    C = np.asarray(C, dtype=np.float64)
    n, m = C.shape
    dx = np.broadcast_to(np.asarray(dx, dtype=np.float64), (n,))
    dz = np.full(m, INF) if dz is None else np.broadcast_to(np.asarray(dz, dtype=np.float64), (m,))
    M = np.full((n + 1, m + 1), INF)
    A = np.full((n + 1, m + 1), INF)
    pm = np.zeros((n + 1, m + 1), np.int8)     # M: 0 from A[i-1,j-1], 1 from M[i-1,j], 2 from M[i,j-1]
    pa = np.zeros((n + 1, m + 1), np.int8)     # A: 0 = M[i,j], 1 = drop x_i, 2 = drop z_j
    A[0, 0] = 0.0
    for i in range(1, n + 1):
        A[i, 0] = A[i - 1, 0] + dx[i - 1]
        pa[i, 0] = 1
    for j in range(1, m + 1):
        A[0, j] = A[0, j - 1] + dz[j - 1]
        pa[0, j] = 2
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cand = (A[i - 1, j - 1], M[i - 1, j], M[i, j - 1])
            k = int(np.argmin(cand))
            M[i, j] = C[i - 1, j - 1] + cand[k]
            pm[i, j] = k
            candA = (M[i, j], A[i - 1, j] + dx[i - 1], A[i, j - 1] + dz[j - 1])
            k = int(np.argmin(candA))
            A[i, j] = candA[k]
            pa[i, j] = k
    match = np.full(n, -1, dtype=np.int64)
    i, j, table = n, m, "A"
    while i > 0 or j > 0:
        if table == "A":
            k = pa[i, j]
            if k == 0:
                table = "M"
            elif k == 1:
                i -= 1
            else:
                j -= 1
        else:
            match[i - 1] = j - 1
            k = pm[i, j]
            if k == 0:
                i, j, table = i - 1, j - 1, "A"
            elif k == 1:
                i -= 1
            else:
                j -= 1
    return float(A[n, m]), match


def step_labels_from_match(match: np.ndarray, step_of_x: np.ndarray, n_steps: int, min_frac: float = 0.5,
                           step_of_z: Optional[np.ndarray] = None) -> np.ndarray:
    """A demo step is realised if at least min_frac of its frames are matched (to frames of the
    same step's robot scene when step_of_z is given)."""
    out = np.zeros(n_steps, dtype=bool)
    for j in range(n_steps):
        sel = step_of_x == j
        if not sel.any():
            continue
        ok = match[sel] >= 0
        if step_of_z is not None:
            ok &= np.where(match[sel] >= 0, step_of_z[np.maximum(match[sel], 0)] == j, False)
        out[j] = ok.mean() >= min_frac
    return out
