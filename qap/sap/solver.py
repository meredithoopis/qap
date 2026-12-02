"""SAP solver: layered product graph, hard minimum, soft forward-backward, margins.

Problem (proposal Def. 1). Nodes are integers indexing a distance matrix D[N, N]
(graph shortest paths or d_theta, in robot transitions; inf = unreachable). For every
demonstrated step j:

    realise with affordance a:  min_{w in W_a} D[start, w] + D[w, g]  for a goal g in G_j,
                                plus lam if cat(a) != kappa_j
    drop:                       tau_j

The start of step j is the goal node reached by the last realised step (or s0). A step can
carry a fixed start node instead (``Step.start``): this is a scene cut, used when the
steps of a composed demonstration live in different robot scenes (IG-Sub multi-step).
Affordances with a finite capacity u_a (consumables) can be used at most u_a times.

Search nodes are (j, v, U): j steps decided, robot at node v, U = uses of each consumable.
Every move goes from layer j to layer j+1, so the product graph is a layered DAG and
Dijkstra's algorithm reduces to one pass over the layers in order (``solve``). ``solve_dijkstra``
runs Dijkstra with a heap on the same graph and ``solve_bruteforce`` enumerates every
realisation; both exist to test ``solve``.

Labels: C (realised, cat(a) == kappa_j), S (realised, cat(a) != kappa_j), A (dropped).
"""

from __future__ import annotations

import heapq
import itertools
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.special import logsumexp

INF = math.inf
LABELS = ("C", "S", "A")


@dataclass
class Option:
    """An affordance usable for a step."""
    name: str                      # affordance id; capacities are counted per name
    category: str                  # cat(a)
    entry: np.ndarray              # node ids of the entry states W_a
    capacity: float = INF          # u_a (1 for a consumable)


@dataclass
class Step:
    kappa: str                     # category of the object the human used
    goals: np.ndarray              # node ids of G_j in the graph
    options: List[Option]
    tau: float                     # drop price
    start: Optional[int] = None    # fixed start node (scene cut); None = continue from the previous step


@dataclass
class Problem:
    D: np.ndarray                  # [N, N] distances
    s0: int
    steps: List[Step]
    lam: float = 0.0               # fidelity price
    use_capacity: bool = True

    def consumables(self) -> List[str]:
        if not self.use_capacity:
            return []
        caps: Dict[str, float] = {}
        for st in self.steps:
            for o in st.options:
                if math.isfinite(o.capacity):
                    caps[o.name] = min(caps.get(o.name, INF), o.capacity)
        return sorted(caps)

    def capacity_of(self, name: str) -> float:
        c = INF
        for st in self.steps:
            for o in st.options:
                if o.name == name:
                    c = min(c, o.capacity)
        return c


@dataclass
class Decision:
    label: str
    option: Optional[str] = None
    category: Optional[str] = None
    start: Optional[int] = None
    w: Optional[int] = None
    g: Optional[int] = None
    cost: float = 0.0              # cost paid for this step (distances + lam, or tau)


@dataclass
class Solution:
    cost: float
    decisions: List[Decision] = field(default_factory=list)

    @property
    def labels(self) -> List[str]:
        return [d.label for d in self.decisions]


def label_of(option: Optional[Option], kappa: str) -> str:
    if option is None:
        return "A"
    return "C" if option.category == kappa else "S"


# --------------------------------------------------------------------- reach costs
class _Reach:
    """Cached min_w D[s, w] + D[w, g] for every goal g of a step (and the argmin w)."""

    def __init__(self, prob: Problem):
        self.prob = prob
        self.cache: Dict[Tuple[int, int, int], Tuple[np.ndarray, np.ndarray]] = {}

    def __call__(self, j: int, k: int, s: int) -> Tuple[np.ndarray, np.ndarray]:
        key = (j, k, s)
        if key not in self.cache:
            st = self.prob.steps[j]
            o = st.options[k]
            W = np.asarray(o.entry, dtype=np.int64)
            G = np.asarray(st.goals, dtype=np.int64)
            if len(W) == 0 or len(G) == 0:
                self.cache[key] = (np.full(len(G), INF), np.full(len(G), -1, dtype=np.int64))
            else:
                tot = self.prob.D[s, W][:, None] + self.prob.D[np.ix_(W, G)]       # [|W|, |G|]
                arg = tot.argmin(0)
                self.cache[key] = (tot[arg, np.arange(len(G))], W[arg])
        return self.cache[key]

    def soft(self, j: int, k: int, s: int, eps: float) -> np.ndarray:
        st = self.prob.steps[j]
        o = st.options[k]
        W = np.asarray(o.entry, dtype=np.int64)
        G = np.asarray(st.goals, dtype=np.int64)
        if len(W) == 0 or len(G) == 0:
            return np.full(len(G), INF)
        tot = self.prob.D[s, W][:, None] + self.prob.D[np.ix_(W, G)]
        return -eps * logsumexp(-tot / eps, axis=0)


def _start(prob: Problem, j: int, v: int) -> int:
    s = prob.steps[j].start
    return v if s is None else int(s)


def _moves(prob: Problem, reach: _Reach, cons: List[str], caps: List[float], j: int, v: int,
           U: Tuple[int, ...], soft_eps: Optional[float] = None):
    """Yield (next_state, cost, Decision) for every move of step j from search node (v, U)."""
    st = prob.steps[j]
    s = _start(prob, j, v)
    yield (s, U), st.tau, Decision("A", start=s, cost=st.tau)
    for k, o in enumerate(st.options):
        U2 = U
        if o.name in cons:
            i = cons.index(o.name)
            if U[i] >= caps[i]:
                continue
            U2 = U[:i] + (U[i] + 1,) + U[i + 1:]
        fee = prob.lam if o.category != st.kappa else 0.0
        if not math.isfinite(fee):
            continue
        if soft_eps is None:
            c, warg = reach(j, k, s)
        else:
            c = reach.soft(j, k, s, soft_eps)
            warg = np.full(len(c), -1, dtype=np.int64)
        for gi, g in enumerate(np.asarray(st.goals, dtype=np.int64)):
            if math.isfinite(c[gi]):
                yield (int(g), U2), float(c[gi] + fee), Decision(label_of(o, st.kappa), o.name, o.category, s,
                                                                 int(warg[gi]) if warg[gi] >= 0 else None,
                                                                 int(g), float(c[gi] + fee))


# --------------------------------------------------------------------- hard solve
def solve(prob: Problem) -> Solution:
    """Exact minimum-cost realisation (one pass over the layered DAG)."""
    cons = prob.consumables()
    caps = [prob.capacity_of(n) for n in cons]
    reach = _Reach(prob)
    U0 = tuple(0 for _ in cons)
    layer: Dict[Tuple[int, Tuple[int, ...]], float] = {(int(prob.s0), U0): 0.0}
    back: List[Dict] = []
    for j in range(len(prob.steps)):
        nxt: Dict[Tuple[int, Tuple[int, ...]], float] = {}
        bp: Dict = {}
        for (v, U), c in layer.items():
            for key, mc, dec in _moves(prob, reach, cons, caps, j, v, U):
                tot = c + mc
                if tot < nxt.get(key, INF):
                    nxt[key] = tot
                    bp[key] = ((v, U), dec)
        back.append(bp)
        layer = nxt
    if not layer:
        return Solution(INF, [])
    key = min(layer, key=layer.get)
    best = layer[key]
    decs: List[Decision] = []
    for j in range(len(prob.steps) - 1, -1, -1):
        prev, dec = back[j][key]
        decs.append(dec)
        key = prev
    return Solution(float(best), decs[::-1])


def solve_dijkstra(prob: Problem) -> Solution:
    """Dijkstra with a heap on the product graph (reference implementation for tests)."""
    cons = prob.consumables()
    caps = [prob.capacity_of(n) for n in cons]
    reach = _Reach(prob)
    M = len(prob.steps)
    start = (0, int(prob.s0), tuple(0 for _ in cons))
    dist = {start: 0.0}
    parent: Dict = {}
    pq = [(0.0, next(_counter), start)]
    done = set()
    while pq:
        c, _, node = heapq.heappop(pq)
        if node in done:
            continue
        done.add(node)
        j, v, U = node
        if j == M:
            decs = []
            while node != start:
                node, dec = parent[node]
                decs.append(dec)
            return Solution(float(c), decs[::-1])
        for (v2, U2), mc, dec in _moves(prob, reach, cons, caps, j, v, U):
            nb = (j + 1, v2, U2)
            if c + mc < dist.get(nb, INF):
                dist[nb] = c + mc
                parent[nb] = (node, dec)
                heapq.heappush(pq, (c + mc, next(_counter), nb))
    return Solution(INF, [])


_counter = itertools.count()


def solve_bruteforce(prob: Problem) -> Solution:
    """Enumerate every realisation (drop, or option x entry x goal per step). Tests only."""
    cons = prob.consumables()
    caps = {n: prob.capacity_of(n) for n in cons}
    best = Solution(INF, [])

    def rec(j: int, v: int, used: Dict[str, int], cost: float, decs: List[Decision]):
        nonlocal best
        if cost >= best.cost:
            return
        if j == len(prob.steps):
            best = Solution(cost, list(decs))
            return
        st = prob.steps[j]
        s = _start(prob, j, v)
        rec(j + 1, s, used, cost + st.tau, decs + [Decision("A", start=s, cost=st.tau)])
        for o in st.options:
            if o.name in caps and used.get(o.name, 0) >= caps[o.name]:
                continue
            fee = prob.lam if o.category != st.kappa else 0.0
            if not math.isfinite(fee):
                continue
            for w in np.asarray(o.entry, dtype=np.int64):
                for g in np.asarray(st.goals, dtype=np.int64):
                    c = prob.D[s, w] + prob.D[w, g]
                    if not math.isfinite(c):
                        continue
                    u2 = dict(used)
                    if o.name in caps:
                        u2[o.name] = u2.get(o.name, 0) + 1
                    rec(j + 1, int(g), u2, cost + c + fee,
                        decs + [Decision(label_of(o, st.kappa), o.name, o.category, s, int(w), int(g), float(c + fee))])

    rec(0, int(prob.s0), {}, 0.0, [])
    return best


# --------------------------------------------------------------------- soft labels
def posteriors(prob: Problem, eps: float = 1.0) -> List[Dict[str, float]]:
    """p_j(C), p_j(S), p_j(A) by forward-backward with soft minima at temperature eps.

    Paths are weighted by exp(-cost / eps); each minimum (over entry states and over
    predecessors) becomes -eps * logsumexp(-x / eps). These are the match/delete state
    posteriors of a profile HMM on the layered graph.
    """
    cons = prob.consumables()
    caps = [prob.capacity_of(n) for n in cons]
    reach = _Reach(prob)
    M = len(prob.steps)
    U0 = tuple(0 for _ in cons)
    # forward: alpha[j][state] = soft cost of reaching state after j steps
    alpha: List[Dict] = [{(int(prob.s0), U0): 0.0}]
    edges: List[List[Tuple]] = []
    for j in range(M):
        acc: Dict = {}
        ej = []
        for st_key, a in alpha[j].items():
            v, U = st_key
            for key, mc, dec in _moves(prob, reach, cons, caps, j, v, U, soft_eps=eps):
                ej.append((st_key, key, mc, dec.label))
                acc.setdefault(key, []).append(-(a + mc) / eps)
        alpha.append({k: -eps * logsumexp(np.array(x)) for k, x in acc.items()})
        edges.append(ej)
    if not alpha[M]:
        return [dict(C=0.0, S=0.0, A=1.0) for _ in range(M)]
    total = -eps * logsumexp(np.array([-x / eps for x in alpha[M].values()]))
    # backward
    beta: List[Dict] = [dict() for _ in range(M + 1)]
    beta[M] = {k: 0.0 for k in alpha[M]}
    for j in range(M - 1, -1, -1):
        acc: Dict = {}
        for src, dst, mc, _ in edges[j]:
            if dst in beta[j + 1]:
                acc.setdefault(src, []).append(-(mc + beta[j + 1][dst]) / eps)
        beta[j] = {k: -eps * logsumexp(np.array(x)) for k, x in acc.items()}
    out = []
    for j in range(M):
        logp = {lab: [] for lab in LABELS}
        for src, dst, mc, lab in edges[j]:
            if src in alpha[j] and dst in beta[j + 1]:
                logp[lab].append(-(alpha[j][src] + mc + beta[j + 1][dst] - total) / eps)
        p = {lab: float(np.exp(logsumexp(np.array(x)))) if x else 0.0 for lab, x in logp.items()}
        z = sum(p.values()) or 1.0
        out.append({lab: p[lab] / z for lab in LABELS})
    return out


# --------------------------------------------------------------------- margins (Thm. 4)
def option_costs(prob: Problem, j: int, start: int) -> Dict[str, float]:
    """R^C_j, R^S_j (incl. lam), R^A_j = tau_j from a given start node, ignoring capacities."""
    st = prob.steps[j]
    reach = _Reach(prob)
    s = _start(prob, j, start)
    rc, rs = INF, INF
    for k, o in enumerate(st.options):
        c, _ = reach(j, k, s)
        m = float(c.min()) if len(c) else INF
        if o.category == st.kappa:
            rc = min(rc, m)
        else:
            rs = min(rs, m + prob.lam)
    return dict(C=rc, S=rs, A=float(st.tau))


def margins(prob: Problem, sol: Solution) -> List[Dict]:
    """Per-step candidate costs along the solution's start states, and the margin
    Delta_j = second cheapest - cheapest (Theorem 4: labels are safe when Delta_j > 4(2 delta + nu))."""
    out = []
    v = int(prob.s0)
    for j, dec in enumerate(sol.decisions):
        costs = option_costs(prob, j, v)
        order = sorted(costs.values())
        best = min(costs, key=costs.get)
        gap = order[1] - order[0] if len(order) > 1 and math.isfinite(order[1]) else INF
        out.append(dict(step=j, costs=costs, best=best, margin=gap, chosen=dec.label))
        v = dec.g if dec.g is not None else (dec.start if dec.start is not None else v)
    return out


def min_reach_cost(prob: Problem, j: int, start: Optional[int] = None) -> float:
    """Cheapest realisation cost of step j from `start` (default s0), the conformal score of Sec. 4.3."""
    costs = option_costs(prob, j, int(prob.s0 if start is None else start))
    return min(costs["C"], costs["S"] - prob.lam if math.isfinite(costs["S"]) else INF)


def label_counts(labels: Sequence[str]) -> Dict[str, int]:
    return {lab: sum(1 for x in labels if x == lab) for lab in LABELS}
