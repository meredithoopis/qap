"""Timing perturbations of a human clip (IG-Sub multi-step).

A clip of duration T seconds is cut at random points into `n_seg` segments; segment k is
played at speed factor f_k in {0.5, 1, 2} of its duration (2 = twice as long, i.e. slowed
down). Frames are then sampled uniformly in the perturbed timeline, so a slowed segment
contributes more frames. ``original_times`` maps those samples back to timestamps of the
real video.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

FACTORS = (0.5, 1.0, 2.0)


def make_perturbation(rng: np.random.Generator, n_seg: int = 3, perturb: bool = True) -> Dict:
    cuts = np.sort(rng.uniform(0.15, 0.85, n_seg - 1)).tolist()
    factors = [float(rng.choice(FACTORS)) for _ in range(n_seg)] if perturb else [1.0] * n_seg
    return dict(cuts=cuts, factors=factors)


def perturbed_duration(T: float, pert: Dict) -> float:
    b = np.concatenate([[0.0], np.asarray(pert["cuts"]) * T, [T]])
    return float(np.sum(np.diff(b) * np.asarray(pert["factors"])))


def original_times(T: float, pert: Dict, n: int = None, rate: float = None) -> List[float]:
    """n samples (or `rate` per perturbed second) uniform in perturbed time -> original timestamps."""
    b = np.concatenate([[0.0], np.asarray(pert["cuts"]) * T, [T]])
    f = np.asarray(pert["factors"], dtype=np.float64)
    seg_len = np.diff(b) * f
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    Tp = cum[-1]
    if n is None:
        n = max(2, int(round(Tp * (rate or 1.0))))
    u = (np.arange(n) + 0.5) / n * Tp
    k = np.clip(np.searchsorted(cum, u, side="right") - 1, 0, len(f) - 1)
    t = b[k] + (u - cum[k]) / f[k]
    return np.clip(t, 0.0, max(0.0, T - 1e-3)).tolist()


def is_perturbed(pert: Dict) -> bool:
    return any(x != 1.0 for x in pert["factors"])
