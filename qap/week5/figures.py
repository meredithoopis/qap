"""Figures of Week 5 (matplotlib), one file per analysis, PNG and PDF. Called by qap.week5.report.

Style: white surface, one value axis per panel, hairline grid, 2 px lines, series colours in a fixed
order (colour-blind checked), text in ink colours, a legend whenever two or more series are drawn.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from qap.week5.core import ALPHA, MAIN_EXEC

INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e4e4e4", "#ffffff"
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")
SEQ = ("#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e")
GRADE_TICKS = {"G0": "G0\nsame object", "G1": "G1\nnew instance", "G2": "G2\nsame affordance", "G3": "G3\nnew strategy",
               "G4": "G4\nno substitute"}


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 9, "text.color": INK, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.titlesize": 10, "axes.titlelocation": "left", "axes.edgecolor": GRID, "axes.linewidth": 0.8,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "legend.frameon": False,
        "lines.linewidth": 1.6, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "pdf.fonttype": 42})
    return plt


def _save(plt, fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {out / name}.png")


def _err(d: Dict) -> List[float]:
    if d.get("lo") is None:
        return [0.0, 0.0]
    return [max(0.0, d["mean"] - d["lo"]), max(0.0, d["hi"] - d["mean"])]


def _ok(d: Optional[Dict]) -> bool:
    return bool(d) and d.get("mean") is not None and math.isfinite(d["mean"])


def line(ax, x: Sequence, ds: Sequence[Optional[Dict]], i: int, label: str, dodge: float = 0.0) -> None:
    """One series with 95% intervals; colour and marker follow the series index."""
    pts = [(a + dodge, d) for a, d in zip(x, ds) if _ok(d)]
    if not pts:
        return
    ax.errorbar([a for a, _ in pts], [d["mean"] for _, d in pts], yerr=np.array([_err(d) for _, d in pts]).T,
                color=SERIES[i], marker=MARKERS[i], markersize=6.5, markeredgecolor=SURFACE, markeredgewidth=1.0,
                elinewidth=1.0, label=label)


def _legend(ax, below: float = -0.2, ncol: int = 2) -> None:
    ax.legend(loc="upper left", bbox_to_anchor=(0, below), ncol=ncol, fontsize=8, labelcolor=INK, handlelength=1.6,
              borderaxespad=0)


# --------------------------------------------------------------------- ablations
def forest(plt, r: Dict, split: str, out: Path) -> None:
    """Change in macro-F1 against the reference row, one line per variant."""
    from qap.week5.report import GROUPS, ordered

    rows = [(rid, row, row["diff"]["planner"]["macro_f1"]) for rid, row in ordered(r["rows"])
            if _ok(row["diff"].get("planner", {}).get("macro_f1"))]
    if not rows:
        return
    y, ys, heads, last = 0.0, [], [], None
    for _, row, _ in rows:
        if row["group"] != last:
            y += 1.3 if last else 0.0
            heads.append((y, GROUPS.get(row["group"], row["group"])))
            y += 1.0
            last = row["group"]
        ys.append(y)
        y += 1.0
    fig, ax = plt.subplots(figsize=(7.2, 0.21 * y + 0.8))
    ax.axvline(0, color=INK2, lw=1.0)
    ax.errorbar([d["mean"] for *_, d in rows], ys, xerr=np.array([_err(d) for *_, d in rows]).T, fmt="o", color=SERIES[0],
                markersize=6, markeredgecolor=SURFACE, markeredgewidth=1.0, elinewidth=1.4)
    ax.set_yticks(ys, [row["title"] + ("" if row["ref"] == "main" else f"  (vs {row['ref']})") for _, row, _ in rows])
    ax.tick_params(axis="y", labelsize=8, labelcolor=INK)
    for h, t in heads:
        ax.text(-0.01, h, t, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8, fontweight="bold",
                color=INK2)
    ax.set_ylim(y, -0.8)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("change in label macro-F1 against the main method (95% interval)")
    ax.set_title(f"Ablations, {split} split")
    _save(plt, fig, out, "ablations")


def crossover(plt, r: Dict, split: str, out: Path) -> None:
    e = MAIN_EXEC if MAIN_EXEC in r["rows"]["main"]["exec"] else "planner"
    on, off = (r["rows"][k]["by_group"].get(e, {}) for k in ("main", "drops_off"))
    gs = [g for g in ("G0", "G1", "G2", "G3", "G4") if f"grade:{g}" in on]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.9), layout="constrained")
    for ax, key, title in ((axes[0], "handled", "Steps handled correctly"), (axes[1], "wasted_attempts", "Attempts wasted")):
        x = np.arange(len(gs))
        line(ax, x, [on[f"grade:{g}"][key] for g in gs], 0, "drops on (QAP)", -0.04)
        line(ax, x, [off[f"grade:{g}"][key] for g in gs], 1, "drops off (every step realised)", 0.04)
        ax.set_xticks(x, [GRADE_TICKS[g] for g in gs], fontsize=8)
        ax.set_ylim(-0.03, 1.05)
        ax.grid(axis="x", visible=False)
        ax.set_title(title)
    axes[0].set_ylabel(f"share, executor: {e}")
    _legend(axes[0], -0.3, 2)
    _save(plt, fig, out, "drops_crossover")


def reversibility(plt, r: Dict, split: str, out: Path) -> None:
    names = [("main", "QAP (main)"), ("sym_avg", "symmetrised main model"), ("hilp_l2", "HILP l2"), ("tmd_l2", "TMD + l2 head")]
    names = [(k, t) for k, t in names if k in r["rows"]]
    gs = [g for g in ("reversible", "event", "irreversible") if f"rev:{g}" in r["rows"]["main"]["by_group"]["planner"]]
    if len(names) < 2 or not gs:
        return
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    for i, (k, t) in enumerate(names):
        b = r["rows"][k]["by_group"]["planner"]
        ds = [b[f"rev:{g}"]["accuracy"] for g in gs]
        x = np.arange(len(gs)) + (i - (len(names) - 1) / 2) * 0.14
        ax.errorbar(x, [d["mean"] for d in ds], yerr=np.array([_err(d) for d in ds]).T, fmt=MARKERS[i], color=SERIES[i],
                    markersize=6.5, markeredgecolor=SURFACE, markeredgewidth=1.0, elinewidth=1.2, label=t)
    ax.set_xticks(range(len(gs)), gs)
    ax.set_ylabel("label accuracy")
    ax.grid(axis="x", visible=False)
    ax.set_title("Symmetric distances by reversibility of the step")
    _legend(ax, -0.14)
    _save(plt, fig, out, "asymmetry")


def budgets(plt, r: Dict, split: str, out: Path) -> None:
    """Play budget, ensemble size and contexts: one small panel each."""
    R = r["rows"]
    panels = []
    graph = [(0, "graph_play00"), (25, "graph_play25"), (50, "graph_play50"), (100, "main")]
    train = [(0, "tmd_iqe_p00"), (25, "tmd_iqe_p25"), (100, "main")]
    play = [("test-time graph", graph)] + ([("training data", train)] if any(k in R for _, k in train[:-1]) else [])
    panels.append(("Play budget", "% of the play data", play))
    panels.append(("Ensemble size", "members K", [("", [(1, "k1"), (3, "k3"), (5, "main")])]))
    panels.append(("Contexts per task", "IG levels in goal-head training", [("", [(1, "ctx1"), (2, "ctx2"), (3, "ctx3")])]))
    panels = [(t, xl, [(n, [(x, k) for x, k in s if k in R]) for n, s in ser]) for t, xl, ser in panels]
    panels = [p for p in panels if any(len(s) > 1 for _, s in p[2])]
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(2.8 * len(panels), 2.7), squeeze=False, layout="constrained")
    for ax, (t, xl, ser) in zip(axes[0], panels):
        for i, (n, s) in enumerate(ser):
            line(ax, [x for x, _ in s], [R[k]["exec"]["planner"]["macro_f1"] for _, k in s], i, n)
        ax.set_xticks(sorted({x for _, s in ser for x, _ in s}))
        ax.set_xlabel(xl)
        ax.set_title(t)
        if len(ser) > 1:
            _legend(ax, -0.28, 1)
    axes[0][0].set_ylabel("label macro-F1")
    _save(plt, fig, out, "budgets")


# --------------------------------------------------------------------- analyses
def risk(plt, A: Dict, split: str, out: Path) -> None:
    rc = A.get("risk_coverage")
    if not rc:
        return
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    for i, (k, t) in enumerate((("conf", "posterior"), ("margin", "margin"))):
        c = rc[k]
        ax.fill_between(c["coverage"], c["lo"], c["hi"], color=SERIES[i], alpha=0.12, lw=0)
        ax.plot(c["coverage"], c["risk"], color=SERIES[i], lw=2, label=f"by {t} (AURC {c['aurc']:.3f})")
    ax.axhline(rc["error_all"], color=INK2, lw=1.2, ls=(0, (6, 4)), zorder=1)
    ax.text(ax.get_xlim()[0], rc["error_all"], f" all steps: {rc['error_all']:.3f}", va="bottom", fontsize=8, color=INK2)
    ax.set_xlabel("coverage (share of the steps kept, most confident first)")
    ax.set_ylabel("label error on the kept steps")
    ax.set_ylim(bottom=0)
    ax.set_title(f"Risk–coverage, {split}")
    _legend(ax, -0.2)
    _save(plt, fig, out, "risk_coverage")


def false_abst(plt, S: Dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    title = {"val": "calibration tasks, new scenes (val)", "test": "new tasks (test)"}
    for i, s in enumerate(k for k in ("val", "test") if k in S):
        rows = S[s]["false_abstention"]
        line(ax, [r["alpha"] for r in rows], [r["scenes"] for r in rows], i, title[s])
    top = max(r["alpha"] for r in rows)
    ax.plot([0, top], [0, top], color=INK2, lw=1.2, ls=(0, (6, 4)), zorder=1)
    ax.text(top, top, "rate = α ", ha="right", va="bottom", fontsize=8, color=INK2)
    ax.set_xlabel("target α")
    ax.set_ylabel("feasible scenes dropped")
    ax.set_ylim(bottom=0)
    ax.set_title("False abstention against its target")
    _legend(ax, -0.18, 1)
    _save(plt, fig, out, "false_abstention")


def bars(plt, bins: List[Dict], key: Optional[str], names: List[str], title: str, xl: str, yl: str, out: Path, name: str) -> None:
    ds = [b[key] if key else b for b in bins]
    if not all(_ok(d) for d in ds):
        return
    fig, ax = plt.subplots(figsize=(0.75 * len(ds) + 1.6, 2.8))
    ax.bar(range(len(ds)), [d["mean"] for d in ds], width=0.42, color=SERIES[0], yerr=np.array([_err(d) for d in ds]).T,
           error_kw=dict(ecolor=INK2, elinewidth=1.0))
    ax.set_xticks(range(len(ds)), [f"{n}\nn = {d['n']}" for n, d in zip(names, ds)], fontsize=8)
    ax.set_xlabel(xl)
    ax.set_ylabel(yl)
    ax.set_ylim(bottom=0)
    ax.grid(axis="x", visible=False)
    ax.set_title(title)
    _save(plt, fig, out, name)


def degradation(plt, A: Dict, split: str, out: Path) -> None:
    D = A["degradation"]
    gs = D["grades"]
    e = MAIN_EXEC if MAIN_EXEC in D["labelling"] else "planner"
    panels = [(f"Labelling methods, executor: {e}", D["labelling"][e])]
    if len(D["end_to_end"]) > 1:
        panels.append(("End-to-end baselines", D["end_to_end"]))
    fig, axes = plt.subplots(1, len(panels), figsize=(4.3 * len(panels), 3.1), squeeze=False, sharey=True, layout="constrained")
    for ax, (t, curves) in zip(axes[0], panels):
        n = len(curves)
        for i, (m, c) in enumerate(list(curves.items())[:len(SERIES)]):
            line(ax, np.arange(len(gs)), [c[g]["handled"] for g in gs], i, m, (i - (n - 1) / 2) * 0.05)
        ax.set_xticks(range(len(gs)), [GRADE_TICKS[g] for g in gs], fontsize=8)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(-0.03, 1.05)
        ax.set_title(t)
        _legend(ax, -0.26)
    axes[0][0].set_ylabel("steps handled correctly")
    _save(plt, fig, out, "degradation")


def timing(plt, A: Dict, split: str, out: Path) -> None:
    from matplotlib.colors import LinearSegmentedColormap

    T = A["timing"]
    ms = [m for m in T if m != "Realise all (ORCA)"]
    if not ms:
        return
    cmap = LinearSegmentedColormap.from_list("blue", SEQ)
    ts = [t for t in ("unchanged", "shorter", "about equal", "longer") if any(t in T[m] for m in ms)]
    gs = sorted({g for m in ms for t in T[m].values() for g in t})
    fig, axes = plt.subplots(1, len(ms), figsize=(2.3 * len(ms) + 0.8, 2.6), squeeze=False, sharey=True, layout="constrained")
    for ax, m in zip(axes[0], ms):
        Z = np.array([[(T[m].get(t, {}).get(g) or {}).get("mean") for g in gs] for t in ts], dtype=float)
        ax.pcolormesh(np.arange(len(gs) + 1), np.arange(len(ts) + 1), Z, cmap=cmap, vmin=0, vmax=1, edgecolors=SURFACE,
                      linewidth=2)
        for i in range(len(ts)):
            for j in range(len(gs)):
                if np.isfinite(Z[i, j]):
                    ax.text(j + 0.5, i + 0.5, f"{Z[i, j]:.2f}", ha="center", va="center", fontsize=8,
                            color=SURFACE if Z[i, j] > 0.62 else INK)
        ax.set_xticks(np.arange(len(gs)) + 0.5, gs)
        ax.set_yticks(np.arange(len(ts)) + 0.5, ts)
        ax.set_ylim(len(ts), 0)
        ax.grid(visible=False)
        ax.set_title(m, fontsize=9)
    axes[0][0].set_ylabel("length of the human clip")
    fig.suptitle("Label accuracy by clip timing and grade", x=0.01, ha="left", fontsize=10)
    _save(plt, fig, out, "timing_grade")


def frontier(plt, A: Dict, split: str, out: Path) -> None:
    F = A["frontier"]
    panels = [("Choice pairs (copy and substitute both offered)", F["choice"], "faithfulness", "success",
               "demonstrated object used where feasible", "intents achieved (planner)"),
              ("Multi-step labels", F["multistep"], "copy_share", "intents_achieved",
               "share of achieved steps with the demonstrated object", f"intents achieved ({MAIN_EXEC})")]
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.2), layout="constrained")
    for ax, (t, P, kx, ky, xl, yl) in zip(axes, panels):
        P = [p for p in P if _ok(p[kx]) and _ok(p[ky])]
        if not P:
            continue
        S = sorted((p for p in P if p["kind"] in ("sweep", "inf")), key=lambda p: math.inf if p["kind"] == "inf" else p["factor"])
        ax.plot([p[kx]["mean"] for p in S], [p[ky]["mean"] for p in S], color=SERIES[0], marker="o", markersize=4.5, zorder=2)
        for p in P:
            name = "λ = 0" if p["factor"] == 0 else {"lam_hat": "λ = λ̂", "inf": "λ = ∞"}.get(p["kind"])
            if name is None:
                continue
            i = {"λ = 0": 1, "λ = λ̂": 2, "λ = ∞": 3}[name]
            ax.errorbar(p[kx]["mean"], p[ky]["mean"], xerr=np.array([_err(p[kx])]).T, yerr=np.array([_err(p[ky])]).T,
                        color=SERIES[i], marker=MARKERS[i], markersize=8, markeredgecolor=SURFACE, markeredgewidth=1.0,
                        elinewidth=1.0, ls="none", zorder=3, label=name)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(t)
        _legend(ax, -0.22, 3)
    _save(plt, fig, out, "lambda_frontier")


def distance_error(plt, A: Dict, split: str, out: Path) -> None:
    D = A.get("distance_error")
    if not D:
        return
    bins = D["bins"]
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    x = [b["bin"] for b in bins]
    line(ax, x, [b["kept"] for b in bins], 0, "scene kept (not dropped)", -0.04)
    line(ax, x, [b["learned"] for b in bins], 1, f"{MAIN_EXEC} succeeds", 0.04)
    ax.set_xticks(x, [f"{b['err']:.2f}" for b in bins])
    ax.set_xlabel("median error |log(d_θ / planner path)| of the fifth")
    ax.set_ylabel("share of feasible scenes")
    ax.set_ylim(-0.03, 1.05)
    ax.grid(axis="x", visible=False)
    ax.set_title("Distance error and success")
    _legend(ax, -0.2, 1)
    _save(plt, fig, out, "distance_error")


def ranking(plt, rk: Dict, out: Path) -> None:
    from qap.week5.runs import MODELS

    res = rk["results"]
    cols = [c for c in ("held-out", "held-out, reversible", "held-out, irreversible", "undo") if c in next(iter(res.values()))]
    names = list(res)
    fig, axes = plt.subplots(1, len(cols), figsize=(2.1 * len(cols) + 2.0, 0.3 * len(names) + 1.1), squeeze=False, sharey=True,
                             layout="constrained")
    y = np.arange(len(names))
    for ax, c in zip(axes[0], cols):
        for i, n in enumerate(names):
            v = res[n][c]
            ax.plot(v["ci"], [i, i], color=SERIES[0], lw=1.4)
            ax.plot(v["members"], [i + 0.22] * len(v["members"]), ls="none", marker="|", color=INK2, markersize=5)
            ax.plot(v["pr_auc"], i, marker="o", color=SERIES[0], markersize=6.5, markeredgecolor=SURFACE)
        ax.axvline(res[names[0]][c]["pos"] / res[names[0]][c]["n"], color=INK2, lw=1.2, ls=(0, (6, 4)), zorder=1)
        ax.set_title(c, fontsize=9)
        ax.grid(axis="y", visible=False)
    axes[0][0].set_yticks(y, [MODELS[n].title if n in MODELS else n for n in names])
    axes[0][0].tick_params(axis="y", labelcolor=INK)
    axes[0][0].set_ylim(len(names) - 0.4, -0.6)
    fig.supxlabel("PR-AUC (dot: 5 members, 95% interval; ticks: single members; dashed: chance)", fontsize=8, color=INK2)
    _save(plt, fig, out, "ranking")


# --------------------------------------------------------------------- all
def draw_all(r: Dict, analyses: Dict, rk: Optional[Dict], split: str, out: Path) -> None:
    plt = _plt()
    jobs = [(forest, (plt, r, split, out)), (crossover, (plt, r, split, out)), (reversibility, (plt, r, split, out)),
            (budgets, (plt, r, split, out))]
    A = analyses.get(split)
    if A:
        mb = A.get("margin_bins", [])
        names = [str(b["bin"]) if isinstance(b["bin"], int) else "no\nalternative" for b in mb]
        jobs += [(risk, (plt, A, split, out)), (false_abst, (plt, analyses, out)), (degradation, (plt, A, split, out)),
                 (timing, (plt, A, split, out)), (frontier, (plt, A, split, out)), (distance_error, (plt, A, split, out)),
                 (bars, (plt, mb, None, names, "Label errors by margin", "fifth of the margin (1 = smallest)", "label error",
                         out, "margin_errors"))]
        ib = (A.get("intent_error") or {}).get("bins", [])
        if ib:
            jobs.append((bars, (plt, ib, "right", [b["bin"] for b in ib], "Perceived goal error and labels",
                                "wrong states in the perceived goal set", "correct label", out, "intent_error")))
    if rk:
        jobs.append((ranking, (plt, rk, out)))
    failed = []
    for fn, args in jobs:
        try:
            fn(*args)
        except Exception as ex:            # one figure must not cost the others; the names are repeated below
            failed.append(f"{fn.__name__}: {type(ex).__name__}: {ex}")
    if failed:
        print("FIGURES THAT FAILED:\n  " + "\n  ".join(failed))
        raise SystemExit(1)
    print(f"alpha = {ALPHA}; figures in {out}")
