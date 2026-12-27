"""Ranking quality of every trained distance on the planner-certified triples (GPU, minutes).

PR-AUC and ROC-AUC of -cost against planner feasibility (Week 2 protocol, qap.feasibility.prauc) for
  each model as a 5-member ensemble (mean + 1 std), each of its members alone (5 seeds), and the
  model symmetrised (mean of the two directions).
Subsets: all held-out tasks (calibration + test), by reversibility of the task, by grade, and
  "undo": the successful planner runs of the irreversible tasks against the same runs reversed
  (goal -> start, label 0 by construction). A symmetric distance cannot separate those two.
-> week5/ranking.json

    python -m qap.week5.ranking [--boot 500]
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import numpy as np
import torch

from qap.common.io import load_json, save_json
from qap.common.paths import FROZEN_DIR, labels_dir
from qap.feasibility.label_triples import SOURCES
from qap.feasibility.prauc import _states, average_precision, load_triples, roc_auc
from qap.week1.inventory_spec import INVENTORY_BY_NAME
from qap.week5 import runs
from qap.week5.core import out_dir


@torch.no_grad()
def member_costs(ckpt: Path, T: Dict[str, np.ndarray], device, batch: int = 1024):
    """Forward and symmetrised costs per member, [K, n]: d(s, w) + d(w, g), or d(s, g) without an entry state."""
    from qap.quasimetric.model import load_checkpoint

    ens = load_checkpoint(ckpt, device)
    n = len(T["label"])
    fwd, sym = np.zeros((len(ens), n)), np.zeros((len(ens), n))
    for i in range(0, n, batch):
        idx = np.arange(i, min(n, i + batch))
        z = {p: ens.embed(_states(T, p, idx, device)) for p in ("s", "w", "g")}
        has_w = torch.as_tensor(T["has_w"][idx].astype(bool), device=device)
        for k, m in enumerate(ens.members):
            d = lambda a, b: m.dist_z(z[a][k], z[b][k])                                    # noqa: E731
            f = torch.where(has_w, d("s", "w") + d("w", "g"), d("s", "g"))
            r = torch.where(has_w, d("w", "s") + d("g", "w"), d("g", "s"))
            fwd[k, idx] = f.cpu().numpy()
            sym[k, idx] = ((f + r) / 2).cpu().numpy()
    return fwd, sym


def price(c: np.ndarray) -> np.ndarray:
    return c[0] if len(c) == 1 else c.mean(0) + c.std(0, ddof=1)


def subsets(T: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    split = {t: k for k, v in load_json(FROZEN_DIR / "splits.json")["splits"].items() for t in v}
    held = np.array([split.get(t) in ("calibration", "test") for t in T["task"]])
    rev = np.array([INVENTORY_BY_NAME[t].reversibility if t in INVENTORY_BY_NAME else "?" for t in T["task"]])
    src = np.array([SOURCES[i] for i in T["source"]])
    y = T["label"].astype(bool)
    out = {"held-out": held, "test": np.array([split.get(t) == "test" for t in T["task"]])}
    for r in ("reversible", "event", "irreversible"):
        out[f"held-out, {r}"] = held & (rev == r)
    for g in ("G0", "G1", "G3"):
        out[f"held-out, {g}"] = held & (T["grade"] == g)
    out["undo"] = held & (((src == "planner") & y & (rev == "irreversible")) | (src == "reverse_irr"))
    return {k: m for k, m in out.items() if m.sum() >= 10 and 0 < y[m].sum() < m.sum()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    T = load_triples(labels_dir() / "triples")
    y = T["label"].astype(int)
    S = subsets(T)
    scores, members = {}, {}
    for run in runs.MODELS:
        if not runs.trained(run):
            print(f"{run}: not trained, skipped")
            continue
        fwd, sym = member_costs(runs.model_dir(run) / "ckpt.pt", T, a.device)
        scores[run], members[run] = -price(fwd), -fwd
        if run == runs.MAIN:
            scores[f"{run} (symmetrised)"], members[f"{run} (symmetrised)"] = -price(sym), -sym
        print(f"{run}: scored {len(y)} triples", flush=True)
    if runs.MAIN not in scores:
        raise SystemExit(f"{runs.MAIN} is not trained")
    res = {name: {} for name in scores}
    for sname, m in S.items():
        idx, yy = np.nonzero(m)[0], y[m]
        rng = np.random.default_rng(0)
        draws = [rng.integers(0, len(idx), len(idx)) for _ in range(a.boot)]                # shared by all models
        base = np.array([average_precision(yy[d], scores[runs.MAIN][idx][d]) for d in draws])
        for name in scores:
            s = scores[name][idx]
            b = np.array([average_precision(yy[d], s[d]) for d in draws])
            mem = [average_precision(yy, ms[idx]) for ms in members[name]]
            res[name][sname] = dict(
                n=int(len(idx)), pos=int(yy.sum()), pr_auc=average_precision(yy, s), roc_auc=roc_auc(yy, s),
                ci=[float(np.nanpercentile(b, q)) for q in (2.5, 97.5)],
                diff_vs_main=average_precision(yy, s) - average_precision(yy, scores[runs.MAIN][idx]),
                diff_ci=[float(np.nanpercentile(b - base, q)) for q in (2.5, 97.5)],
                members=[float(v) for v in mem], member_std=float(np.std(mem, ddof=1)) if len(mem) > 1 else None)
        print(f"  {sname}: {len(idx)} triples, {int(yy.sum())} feasible", flush=True)
    old = labels_dir() / "prauc_results.json"
    visual = load_json(old)["results"].get("visual_cosine") if old.exists() else None
    save_json(dict(boot=a.boot, results=res, visual_cosine_week2=visual), out_dir() / "ranking.json")
    print("\nPR-AUC (5-member price)")
    print(f"{'model':28s} " + " ".join(f"{c[-18:]:>18s}" for c in S))
    for name, r in res.items():
        print(f"{name:28s} " + " ".join(f"{r[c]['pr_auc']:18.3f}" for c in S))
    print(f"-> {out_dir() / 'ranking.json'}")


if __name__ == "__main__":
    main()
