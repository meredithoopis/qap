"""CPU unit tests for SAP on 2D grid worlds (run on the server: pytest qap/tests -q)."""

import math

import numpy as np
import pytest

from qap.sap import orca
from qap.sap.conformal import conformal_tau, coverage_report
from qap.sap.drop_dtw import drop_dtw, step_labels_from_match
from qap.sap.grid2d import Grid, prop6_scene, random_problem, substitution_scene
from qap.sap.solver import (Option, Problem, Step, margins, posteriors, solve, solve_bruteforce,
                            solve_dijkstra)


# ------------------------------------------------------------------ exactness
@pytest.mark.parametrize("seed", range(40))
def test_layered_equals_dijkstra_equals_bruteforce(seed):
    rng = np.random.default_rng(seed)
    prob = random_problem(rng, consumable=bool(seed % 2), scene_cuts=seed % 3 == 0)
    a, b, c = solve(prob), solve_dijkstra(prob), solve_bruteforce(prob)
    assert math.isclose(a.cost, c.cost, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(b.cost, c.cost, rel_tol=1e-9, abs_tol=1e-9)
    # the returned decisions really cost what the solver says
    assert math.isclose(sum(d.cost for d in a.decisions), a.cost, rel_tol=1e-9, abs_tol=1e-9)


def test_grid_distances_are_asymmetric_with_one_way_door():
    g = Grid(1, 3, one_way={((0, 0), (0, 1))})
    D = g.dist_matrix()
    assert D[g.idx((0, 0)), g.idx((0, 2))] == 2
    assert not np.isfinite(D[g.idx((0, 2)), g.idx((0, 0))])


# ------------------------------------------------------------------ labels
def test_lambda_trades_fidelity_against_cost():
    # mug realisation costs 20, cup (substitute) costs 6 + lam
    _, p = substitution_scene(lam=3.0)
    assert solve(p).labels == ["S"]
    _, p = substitution_scene(lam=20.0)
    assert solve(p).labels == ["C"]
    _, p = substitution_scene(lam=3.0, tau=5.0)
    assert solve(p).labels == ["A"]


def test_capacity_forces_one_drop():
    g = Grid(3, 6)
    D = g.dist_matrix()
    shared = lambda: Option("pills", "pills", np.array([g.idx((1, 1))]), capacity=1.0)  # noqa: E731
    steps = [Step("pills", np.array([g.idx((1, 3))]), [shared()], tau=50.0, start=g.idx((0, 0))),
             Step("pills", np.array([g.idx((1, 3))]), [shared()], tau=50.0, start=g.idx((0, 0)))]
    p = Problem(D, g.idx((0, 0)), steps)
    assert sorted(solve(p).labels) == ["A", "C"]
    p.use_capacity = False
    assert solve(p).labels == ["C", "C"]


def test_scene_cut_uses_fixed_start():
    g = Grid(1, 10)
    D = g.dist_matrix()
    steps = [Step("x", np.array([9]), [Option("x", "x", np.array([5]))], tau=100.0),
             Step("y", np.array([1]), [Option("y", "y", np.array([0]))], tau=100.0, start=0)]
    sol = solve(Problem(D, 0, steps))
    assert sol.decisions[1].start == 0
    assert math.isclose(sol.cost, 9 + 1)


def test_prop6_sap_drops_only_the_missing_step():
    _, prob, _ = prop6_scene()
    assert solve(prob).labels == ["C", "A", "C"]


# ------------------------------------------------------------------ soft labels
def _soft_bruteforce(prob, eps):
    """Enumerate every (option, entry, goal) path and weight it by exp(-cost / eps)."""
    M = len(prob.steps)
    caps = {n: prob.capacity_of(n) for n in prob.consumables()}
    acc = [dict(C=0.0, S=0.0, A=0.0) for _ in range(M)]

    def rec(j, v, used, cost, labs):
        if j == M:
            w = math.exp(-cost / eps)
            for k, lab in enumerate(labs):
                acc[k][lab] += w
            return
        st = prob.steps[j]
        s = v if st.start is None else st.start
        rec(j + 1, s, used, cost + st.tau, labs + ["A"])
        for o in st.options:
            if o.name in caps and used.get(o.name, 0) >= caps[o.name]:
                continue
            fee = prob.lam if o.category != st.kappa else 0.0
            for w_ in o.entry:
                for g in st.goals:
                    c = prob.D[s, w_] + prob.D[w_, g]
                    if np.isfinite(c):
                        u2 = dict(used)
                        if o.name in caps:
                            u2[o.name] = u2.get(o.name, 0) + 1
                        rec(j + 1, int(g), u2, cost + c + fee, labs + ["C" if o.category == st.kappa else "S"])

    rec(0, prob.s0, {}, 0.0, [])
    out = []
    for a in acc:
        z = sum(a.values())
        out.append({k: v / z for k, v in a.items()})
    return out


@pytest.mark.parametrize("seed", range(10))
def test_posteriors_match_enumeration(seed):
    prob = random_problem(np.random.default_rng(100 + seed), consumable=bool(seed % 2))
    eps = 3.0
    got, ref = posteriors(prob, eps), _soft_bruteforce(prob, eps)
    for g, r in zip(got, ref):
        assert math.isclose(sum(g.values()), 1.0, abs_tol=1e-9)
        for k in "CSA":
            assert math.isclose(g[k], r[k], abs_tol=1e-6)


def test_posteriors_approach_hard_labels():
    _, p = substitution_scene(lam=3.0)
    post = posteriors(p, eps=0.05)
    assert post[0]["S"] > 0.999


# ------------------------------------------------------------------ margins, conformal
def test_margins_theorem4_quantities():
    _, p = substitution_scene(lam=3.0)
    m = margins(p, solve(p))[0]
    assert m["costs"] == dict(C=20.0, S=9.0, A=40.0)
    assert m["best"] == "S" and math.isclose(m["margin"], 11.0)


def test_conformal_tau_level():
    scores = np.arange(1, 101, dtype=float)
    assert conformal_tau(scores, 0.1) == 91.0
    assert conformal_tau(scores[:5], 0.1) == math.inf
    rep = coverage_report(91.0, scores, np.ones(100, bool))
    assert rep["false_abstention"] <= 0.1


# ------------------------------------------------------------------ baselines
def test_orca_collapse_prop6():
    P = np.array([[0.9, 1e-3, 0.9], [0.9, 1e-3, 0.9], [0.9, 1e-3, 0.9]])
    C = orca.coverage(P)
    assert C[-1, 0] > 0.8
    assert C[-1, 1] <= 1e-3 and C[-1, 2] <= 1e-3


def test_drop_dtw_drops_unmatched_frames():
    C = np.array([[0.0, 5.0, 5.0], [5.0, 5.0, 5.0], [5.0, 0.0, 5.0], [5.0, 5.0, 0.0]])
    _, match = drop_dtw(C, dx=1.0, dz=1.0)
    assert match.tolist() == [0, -1, 1, 2]
    lab = step_labels_from_match(match, np.array([0, 1, 2, 2]), 3)
    assert lab.tolist() == [True, False, True]
