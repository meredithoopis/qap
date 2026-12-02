"""Test-time graph (proposal Sec. 4.3): kNN edges under the pessimistic d_theta, cut at D_max.

Nodes are object-centric robot states (play states, entry states W_a, goal states). Edge
prices are mean + kappa * std over the K ensemble members, divided by the checkpoint's
``step_cost`` so that every distance is in transitions (one transition = frame_skip control
steps; for TMD step_cost = -log(gamma), for QRL it is 1). Each node keeps edges to its k
nearest out-neighbours and from its k nearest in-neighbours, and an edge survives only if
it is shorter than D_max (Eysenbach et al., 2019: long edges are where d_theta is least
reliable, the "wormholes"). Shortest paths are computed with scipy's Dijkstra.

    mode "knn"     graph shortest paths (the method)
    mode "direct"  d_theta(u, v) itself, no graph (ablation)
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

MAXN = 16


def load_distance(ckpt: Path, device) -> Tuple[torch.nn.Module, float]:
    """Ensemble and its unit (cost of one transition in d_theta units)."""
    from qap.quasimetric.model import load_checkpoint

    ens = load_checkpoint(Path(ckpt), device)
    ex = getattr(ens, "extra", {}) or {}
    unit = float(ex.get("step_cost", -math.log(0.98) if ex.get("objective") == "tmd" else 1.0))
    return ens, unit


def to_torch_states(S: Dict[str, np.ndarray], idx: np.ndarray, device) -> Dict[str, torch.Tensor]:
    obj = torch.as_tensor(S["obj"][idx], dtype=torch.float32, device=device)
    cat = torch.as_tensor(S["cat"][idx], dtype=torch.long, device=device)
    return dict(robot=torch.as_tensor(S["robot"][idx], dtype=torch.float32, device=device), obj=obj, cat=cat,
                mask=(obj.abs().sum(-1) > 0) | (cat > 0),
                events=torch.as_tensor(S["events"][idx], dtype=torch.float32, device=device))


@torch.no_grad()
def pairwise(ens, S: Dict[str, np.ndarray], device, unit: float, kappa: float = 1.0,
             chunk: int = 32, batch: int = 512) -> Tuple[np.ndarray, np.ndarray]:
    """All-pairs distances [N, N] in transitions: (pessimistic, mean-only)."""
    N = S["robot"].shape[0]
    Z = [[] for _ in ens.members]
    for i in range(0, N, batch):
        zs = ens.embed(to_torch_states(S, np.arange(i, min(N, i + batch)), device))
        for k, z in enumerate(zs):
            Z[k].append(z)
    Z = [torch.cat(z, 0) for z in Z]
    pess = np.zeros((N, N), np.float32)
    mean = np.zeros((N, N), np.float32)
    for i in range(0, N, chunk):
        d = torch.stack([m.dist_z(z[i:i + chunk, None], z[None]) for m, z in zip(ens.members, Z)], 0)   # [K, c, N]
        mu = d.mean(0)
        p = mu + kappa * d.std(0) if d.shape[0] > 1 else mu
        pess[i:i + chunk] = (p / unit).clamp_min(0).cpu().numpy()
        mean[i:i + chunk] = (mu / unit).clamp_min(0).cpu().numpy()
    np.fill_diagonal(pess, 0.0)
    np.fill_diagonal(mean, 0.0)
    return pess, mean


def knn_graph(D: np.ndarray, k: int, d_max: float) -> csr_matrix:
    """Directed graph: i -> j kept if j is among i's k nearest out-neighbours or i among j's
    k nearest in-neighbours, and D[i, j] < d_max."""
    N = D.shape[0]
    Dm = D.copy()
    np.fill_diagonal(Dm, np.inf)
    kk = min(k, N - 1)
    out_nb = np.argpartition(Dm, kk - 1, axis=1)[:, :kk]                  # [N, k] out-neighbours of i
    in_nb = np.argpartition(Dm, kk - 1, axis=0)[:kk, :].T                 # [N, k] in-neighbours of j
    rows = np.concatenate([np.repeat(np.arange(N), kk), in_nb.reshape(-1)])
    cols = np.concatenate([out_nb.reshape(-1), np.repeat(np.arange(N), kk)])
    w = D[rows, cols]
    keep = (w < d_max) & (rows != cols)
    # csr_matrix sums duplicates; take each edge once
    pairs = np.unique(np.stack([rows[keep], cols[keep]], 1), axis=0)
    r, c = pairs[:, 0], pairs[:, 1]
    # zero-weight edges vanish in sparse form; keep them as a tiny positive cost
    return csr_matrix((np.maximum(D[r, c], 1e-6), (r, c)), shape=(N, N))


def shortest_paths(G: csr_matrix, sources: Sequence[int]) -> np.ndarray:
    return dijkstra(G, directed=True, indices=np.asarray(sources, dtype=np.int64))


def compact_matrix(D: np.ndarray, nodes: Sequence[int], mode: str, k: int = 10, d_max: float = np.inf) -> np.ndarray:
    """Distances among `nodes` only ([n, n]), either through the kNN graph on all of D or directly."""
    nodes = np.asarray(nodes, dtype=np.int64)
    if mode == "direct":
        return D[np.ix_(nodes, nodes)].astype(np.float64)
    if mode != "knn":
        raise ValueError(mode)
    sp = shortest_paths(knn_graph(D, k, d_max), nodes)          # [n, N]
    return sp[:, nodes]


def default_dmax(D: np.ndarray, q: float = 0.2) -> float:
    """D_max = q-quantile of finite off-diagonal distances (a scale-free default; tuned on calibration)."""
    off = D[~np.eye(D.shape[0], dtype=bool)]
    off = off[np.isfinite(off)]
    return float(np.quantile(off, q)) if len(off) else np.inf
