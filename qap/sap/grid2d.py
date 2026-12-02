"""2D grid worlds with exact distances, for unit tests of SAP and the Proposition 6 figure.

Cells are nodes (index r * W + c), moves are 4-connected, walls block cells and a one-way
door (u, v) removes the move v -> u, which makes d* asymmetric like an irreversible step.
d* is computed by BFS from every cell.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Set, Tuple

import numpy as np

from qap.sap.solver import Option, Problem, Step

Cell = Tuple[int, int]


@dataclass
class Grid:
    H: int
    W: int
    walls: Set[Cell] = field(default_factory=set)
    one_way: Set[Tuple[Cell, Cell]] = field(default_factory=set)   # (u, v): u -> v allowed, v -> u not

    def idx(self, rc: Cell) -> int:
        return rc[0] * self.W + rc[1]

    def rc(self, i: int) -> Cell:
        return divmod(int(i), self.W)

    @property
    def N(self) -> int:
        return self.H * self.W

    def succ(self, rc: Cell) -> Iterable[Cell]:
        r, c = rc
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.H and 0 <= nc < self.W and (nr, nc) not in self.walls:
                if ((nr, nc), rc) in self.one_way:      # moving against a one-way door
                    continue
                yield (nr, nc)

    def dist_matrix(self) -> np.ndarray:
        D = np.full((self.N, self.N), np.inf)
        for s in range(self.N):
            if self.rc(s) in self.walls:
                continue
            D[s, s] = 0.0
            q = deque([self.rc(s)])
            while q:
                u = q.popleft()
                for v in self.succ(u):
                    if not np.isfinite(D[s, self.idx(v)]):
                        D[s, self.idx(v)] = D[s, self.idx(u)] + 1
                        q.append(v)
        return D

    def path(self, a: Cell, b: Cell) -> List[Cell]:
        prev: Dict[Cell, Cell] = {a: a}
        q = deque([a])
        while q:
            u = q.popleft()
            if u == b:
                break
            for v in self.succ(u):
                if v not in prev:
                    prev[v] = u
                    q.append(v)
        if b not in prev:
            return []
        out = [b]
        while out[-1] != a:
            out.append(prev[out[-1]])
        return out[::-1]


def prop6_scene():
    """Three demonstrated steps (cup -> kettle -> tray). The robot scene has no kettle and no
    substitute for it. Returns (grid, problem, objects) with tau chosen above the cost of the
    realisable steps."""
    g = Grid(7, 11, walls={(3, c) for c in range(2, 9)})
    objects = {"cup": (1, 2), "kettle": None, "tray": (5, 8)}
    s0 = g.idx((0, 0))
    steps = [
        Step("cup", goals=np.array([g.idx((1, 4))]), options=[Option("cup", "cup", np.array([g.idx((1, 2))]))], tau=30.0),
        Step("kettle", goals=np.array([g.idx((5, 2))]), options=[], tau=30.0),
        Step("tray", goals=np.array([g.idx((6, 9))]), options=[Option("tray", "tray", np.array([g.idx((5, 8))]))], tau=30.0),
    ]
    return g, Problem(g.dist_matrix(), s0, steps, lam=5.0), objects


def substitution_scene(lam: float = 3.0, tau: float = 40.0):
    """One step whose demonstrated object (mug, far) has a functional substitute (cup, near)."""
    g = Grid(5, 12)
    s0 = g.idx((2, 0))
    goal = np.array([g.idx((2, 6))])
    st = Step("mug", goals=goal, tau=tau, options=[
        Option("mug", "mug", np.array([g.idx((0, 11))])),
        Option("cup", "cup", np.array([g.idx((2, 2))])),
    ])
    return g, Problem(g.dist_matrix(), s0, [st], lam=lam)


def random_problem(rng: np.random.Generator, H: int = 6, W: int = 7, M: int = 3, n_opt: int = 2,
                   lam: float = 2.0, consumable: bool = True, scene_cuts: bool = False) -> Problem:
    """Random grid with walls and one-way doors, random steps; used to cross-check solvers."""
    walls = {(int(r), int(c)) for r, c in zip(rng.integers(0, H, 6), rng.integers(0, W, 6))}
    walls.discard((0, 0))
    free = [(r, c) for r in range(H) for c in range(W) if (r, c) not in walls]
    doors = set()
    for _ in range(3):
        u = free[rng.integers(len(free))]
        v = (u[0], u[1] + 1)
        if v in free:
            doors.add((u, v))
    g = Grid(H, W, walls, doors)
    pick = lambda k: np.array([g.idx(free[i]) for i in rng.choice(len(free), size=k, replace=False)])  # noqa: E731
    cats = ["a", "b", "c"]
    steps = []
    for j in range(M):
        opts = []
        for k in range(n_opt):
            name = f"o{j}{k}"
            cap = np.inf
            if consumable and k == 0 and j > 0:
                name, cap = "shared", 1.0         # one consumable affordance offered to several steps
            opts.append(Option(name, cats[int(rng.integers(3))], pick(int(rng.integers(1, 3))), cap))
        steps.append(Step(cats[int(rng.integers(3))], goals=pick(int(rng.integers(1, 3))), options=opts,
                          tau=float(rng.uniform(4, 20)),
                          start=int(pick(1)[0]) if scene_cuts and j > 0 and rng.random() < 0.5 else None))
    return Problem(g.dist_matrix(), g.idx(free[0]), steps, lam=lam)
