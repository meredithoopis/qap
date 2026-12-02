"""Appendix figure for Proposition 6(i): ordered coverage collapses when one step has no
counterpart; SAP drops that step at its price and still realises the later ones.

    python -m qap.sap.figure_prop6 [--out DIR]

Writes prop6_orca_collapse.png/.pdf and prop6_orca_collapse.json (the numbers in the plot).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from qap.common.io import save_json
from qap.common.paths import sub
from qap.sap import orca
from qap.sap.grid2d import prop6_scene
from qap.sap.solver import solve


def compute():
    g, prob, objects = prop6_scene()
    sol = solve(prob)
    # Robot trajectory that executes SAP's solution (BFS paths through entries and goals).
    waypoints = [g.rc(prob.s0)]
    for d in sol.decisions:
        if d.label != "A":
            waypoints += [g.rc(d.w), g.rc(d.g)]
    traj = [waypoints[0]]
    for a, b in zip(waypoints[:-1], waypoints[1:]):
        traj += g.path(a, b)[1:]
    # ORCA match probabilities: P[t, j] = exp(-d*(x_t, G_j)) while the step's object exists,
    # and eps = 1e-3 for the step with no counterpart (the kettle is not in the scene).
    D = prob.D
    T, M = len(traj), len(prob.steps)
    P = np.zeros((T, M))
    for j, st in enumerate(prob.steps):
        for t, rc in enumerate(traj):
            P[t, j] = np.exp(-D[g.idx(rc), st.goals].min()) if st.options else 1e-3
    C = orca.coverage(P)
    return dict(grid=g, prob=prob, objects=objects, sol=sol, traj=traj, P=P, C=C)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = args.out or sub("week3", "figures")
    out.mkdir(parents=True, exist_ok=True)
    r = compute()
    g, prob, sol, C = r["grid"], r["prob"], r["sol"], r["C"]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw=dict(width_ratios=[1.3, 1]))
    grid = np.zeros((g.H, g.W))
    for w in g.walls:
        grid[w] = 1
    ax[0].imshow(grid, cmap="Greys", vmin=0, vmax=1.5)
    names = ["cup", "kettle", "tray"]
    for j, st in enumerate(prob.steps):
        r_, c_ = g.rc(st.goals[0])
        ax[0].scatter(c_, r_, marker="*", s=160, color=f"C{j}", label=f"goal of step {j + 1} ({names[j]})")
        for o in st.options:
            rr, cc = g.rc(o.entry[0])
            ax[0].scatter(cc, rr, marker="s", s=90, color=f"C{j}")
    ys, xs = zip(*r["traj"])
    ax[0].plot(xs, ys, "-", color="k", lw=1.5, alpha=0.7)
    r0, c0 = g.rc(prob.s0)
    ax[0].scatter(c0, r0, marker="o", s=80, color="k", label="start")
    ax[0].set_title("Scene: no kettle and no substitute (step 2)")
    ax[0].set_xticks([]); ax[0].set_yticks([])
    ax[0].legend(fontsize=7, loc="lower left", bbox_to_anchor=(0, -0.42), ncol=2)

    x = np.arange(len(prob.steps))
    ax[1].bar(x - 0.18, C[-1], width=0.36, label="ORCA coverage C[T, j]")
    realised = [0.0 if d.label == "A" else 1.0 for d in sol.decisions]
    ax[1].bar(x + 0.18, realised, width=0.36, label="SAP: realised (1) / dropped (0)")
    for j, d in enumerate(sol.decisions):
        ax[1].text(j + 0.18, realised[j] + 0.03, d.label, ha="center")
    ax[1].set_xticks(x, [f"step {j + 1}\n{n}" for j, n in enumerate(names)])
    ax[1].set_ylim(0, 1.2)
    ax[1].set_title("Prop. 6(i): one missing step zeroes every later step")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"prop6_orca_collapse.{ext}", dpi=200)
    save_json(dict(orca_final=C[-1].tolist(), sap_labels=sol.labels, sap_cost=sol.cost,
                   trajectory_len=len(r["traj"])), out / "prop6_orca_collapse.json")
    print(f"ORCA final coverage per step: {np.round(C[-1], 4).tolist()}")
    print(f"SAP labels: {sol.labels}  cost {sol.cost:.1f}")
    print(f"figure in {out}")


if __name__ == "__main__":
    main()
