"""Test-time graph and reach costs for every step-bank scene (GPU).

For a scene (task, grade, seed):
  s0        its reset state
  W         entry states of the scene's affordance: attempt and play states at contact
            onsets with the affordance object. The object index is fixed per (task, grade)
            (the most common first-touched object over that grade's successful attempts); for
            G4, whose substitute is parked out of reach, it and the entry states are imported
            from the G3 scene of the same seed (the Week 2 g4_vs_g3 construction).
  G         oracle goal set of the step: success states of the attempts of the same task and
            seed at every grade (a layout shares its seed across grades). Variant "xgoal"
            drops the scene's own grade from G, so that the scene's own planner run cannot
            contribute a goal node (a leak check).
  V         + play states of the scene, subsampled so that |V| <= --nmax.
All-pairs pessimistic d_theta (mean + 1 std over the ensemble, in transitions) and the
mean-only version; then distances among [s0, W, G] through the kNN graph (k, D_max; default
k = 30 and no cutoff, chosen on val by the Week 3 graph sweep: k = 10 with a 25% quantile cutoff
connected only 26% of the feasible calibration scenes) and
directly. Saved to $QAP_DATA_ROOT/week3/costs/<task>/<grade>/s<seed>.npz:

  D_<mode>_<stat>   [n, n] with mode in {knn, direct}, stat in {pess, mean}
  n_w, n_g          node layout: 0 = s0, 1..n_w = W, n_w+1.. = G
  g_grade           grade of each goal node (for the xgoal variant)
  nodes_<k>         robot / obj / events / cat of the core nodes (k in robot, obj, events, cat),
                    the executor's subgoals in Week 4; files from before this key need --overwrite

    python -m qap.multistep.costs --ckpt $QAP_DATA_ROOT/runs/tmd_iqe_k5/ckpt.pt [--k 30 --dmax inf] [--tag T]

--tag T writes to week3/costs_<T>/ instead (graph sweep); evaluate reads the same folder with
--costs-tag T (or QAP_COSTS_TAG). Per task, the log reports how many scenes have a graph path
for each hop (s0 -> W, W -> G, s0 -> W -> G), to show where a disconnected graph breaks.

Week 5 ablation options (qap/week5/runs.py lists the runs):
  --members 0 2     use only these ensemble members (one member: no pessimism, price = its distance)
  --sym avg|min     symmetrise all pairs before the graph is built: (d(u,v) + d(v,u)) / 2, or the min
  --play-frac f     only the first fraction f of each scene's play states (graph nodes and entry states)
  --light           save D_knn_pess, n_w, n_g and g_grade only (~15 MB per run instead of ~100)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

from qap.common.io import save_json
from qap.common.paths import sub
from qap.multistep.stepbank import bank_dir
from qap.sap.graph import compact_matrix, default_dmax, load_distance, pairwise

KEYS = ("robot", "obj", "events", "cat")


def costs_dir(tag: Optional[str] = None) -> Path:
    """week3/costs, or week3/costs_<tag> for a graph-sweep setting (tag from QAP_COSTS_TAG if not given)."""
    tag = os.environ.get("QAP_COSTS_TAG", "") if tag is None else tag
    return sub("week3", f"costs_{tag}" if tag else "costs")


def hops(r: Dict, stat: str = "pess") -> Dict[str, bool]:
    """Which hops of the kNN graph have a finite path: s0 -> W, W -> G, and s0 -> W -> G."""
    D = r[f"D_knn_{stat}"]
    n_w, n_g = int(r["n_w"]), int(r["n_g"])
    W, G = np.arange(1, 1 + n_w), np.arange(1 + n_w, 1 + n_w + n_g)
    if not n_w or not n_g:
        return dict(s0_w=False, w_g=False, full=False)
    sw = D[0, W]
    wg = D[np.ix_(W, G)]
    return dict(s0_w=bool(np.isfinite(sw).any()), w_g=bool(np.isfinite(wg).any()),
                full=bool(np.isfinite(sw[:, None] + wg).any()))


def load_scene(p: Path) -> Optional[Dict]:
    if not p.exists():
        return None
    meta = json.load(open(p.with_suffix(".json"), encoding="utf-8"))
    with np.load(p) as z:
        d = {k: z[k] for k in z.files}
    if "entry_objidx" not in d:
        raise RuntimeError(f"{p} is from the old step-bank format (entry_obj overwritten): rerun STAGE=stepbank")
    d["meta"] = meta
    return d


def _part(sc: Dict, prefix: str, idx=None) -> Dict[str, np.ndarray]:
    """States of one block of a scene, each with the scene's object categories."""
    out = {k: sc[f"{prefix}_{k}"] for k in KEYS if k != "cat"}
    out["cat"] = np.repeat(sc["cat"][None], len(out["robot"]), 0)
    if idx is not None:
        out = {k: v[np.asarray(idx, dtype=np.int64)] for k, v in out.items()}
    return out


def trim_play(sc: Dict, frac: float) -> Dict:
    """Scene with only the first `frac` of its recorded play (less exploration time)."""
    n = int(round(frac * len(sc["play_robot"])))
    keep = sc["play_onset_idx"] < n
    out = dict(sc)
    for k in ("robot", "obj", "events", "success"):
        out[f"play_{k}"] = sc[f"play_{k}"][:n]
    out["play_onset_idx"], out["play_onset_obj"] = sc["play_onset_idx"][keep], sc["play_onset_obj"][keep]
    return out


def symmetrise(D: np.ndarray, how: str) -> np.ndarray:
    return (D + D.T) / 2 if how == "avg" else np.minimum(D, D.T)


def target_objects(scenes: Dict[str, Dict[int, Dict]]) -> Dict[str, int]:
    """grade -> object index of the affordance (mode over successful attempts)."""
    out = {}
    for g, by_seed in scenes.items():
        c = Counter(sc["meta"]["target_obj"] for sc in by_seed.values()
                    if sc["meta"]["planner_success"] and sc["meta"]["target_obj"] >= 0)
        out[g] = c.most_common(1)[0][0] if c else -1
    if "G4" in out and "G3" in out:
        out["G4"] = out["G3"]
    return out


def entries(sc: Dict, target: int, cap: int) -> Dict[str, np.ndarray]:
    own = np.nonzero(sc["entry_objidx"] == target)[0] if target >= 0 else np.arange(len(sc["entry_objidx"]))
    play = sc["play_onset_idx"][sc["play_onset_obj"] == target] if target >= 0 else sc["play_onset_idx"]
    parts = [_part(sc, "entry", own[:cap]), _part(sc, "play", play[: max(0, cap - len(own))])]
    return {k: np.concatenate([p[k] for p in parts]) for k in KEYS}


def build_scene(ens, unit, device, task: str, grade: str, seed: int, scenes: Dict[str, Dict[int, Dict]],
                targets: Dict[str, int], args, rng: np.random.Generator) -> Optional[Dict]:
    sc = scenes[grade].get(seed)
    if sc is None:
        return None
    # entry states
    W = entries(sc, targets.get(grade, -1), args.wmax)
    if grade == "G4" and "G3" in scenes and seed in scenes["G3"]:
        W3 = entries(scenes["G3"][seed], targets.get("G3", -1), args.wmax)
        W = {k: np.concatenate([W[k], W3[k]])[: args.wmax] for k in KEYS}
    # goal pool from every grade of this seed
    G_parts, g_grade = [], []
    for g, by_seed in sorted(scenes.items()):
        s = by_seed.get(seed)
        if s is None or len(s["goal_robot"]) == 0:
            continue
        G_parts.append(_part(s, "goal"))
        g_grade += [g] * len(s["goal_robot"])
    G = {k: np.concatenate([p[k] for p in G_parts]) for k in KEYS} if G_parts else _part(sc, "goal")
    g_grade = np.array(g_grade)
    if len(g_grade) > args.gmax:
        keep = np.sort(rng.choice(len(g_grade), args.gmax, replace=False))
        G = {k: v[keep] for k, v in G.items()}
        g_grade = g_grade[keep]
    s0 = _part(sc, "s0")
    n_w, n_g = len(W["robot"]), len(G["robot"])
    n_core = 1 + n_w + n_g
    n_play = len(sc["play_robot"])
    take = np.sort(rng.choice(n_play, min(n_play, max(0, args.nmax - n_core)), replace=False)) if n_play else np.zeros(0, int)
    P = _part(sc, "play", take)
    S = {k: np.concatenate([s0[k], W[k], G[k], P[k]]) for k in KEYS}
    pess, mean = pairwise(ens, S, device, unit, kappa=args.kappa)
    if args.sym != "none":
        pess, mean = symmetrise(pess, args.sym), symmetrise(mean, args.sym)
    dmax = default_dmax(pess, args.dmax_q) if args.dmax == "auto" else float(args.dmax)
    core = np.arange(n_core)
    out = dict(n_w=n_w, n_g=n_g, n_nodes=len(S["robot"]), dmax=dmax, g_grade=g_grade.astype("U2"))
    if args.light:
        out["D_knn_pess"] = compact_matrix(pess, core, "knn", k=args.k, d_max=dmax).astype(np.float32)
        return out
    # states of the core nodes [s0, W, G]: the learned executor (Week 4) uses the chosen w and g as subgoals
    for k in KEYS:
        out[f"nodes_{k}"] = S[k][:n_core]
    for stat, D in (("pess", pess), ("mean", mean)):
        out[f"D_direct_{stat}"] = compact_matrix(D, core, "direct").astype(np.float32)
        out[f"D_knn_{stat}"] = compact_matrix(D, core, "knn", k=args.k, d_max=dmax).astype(np.float32)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--k", type=int, default=30)
    ap.add_argument("--dmax", default="inf", help="'auto' (per-scene quantile --dmax-q) or a number of transitions")
    ap.add_argument("--dmax-q", type=float, default=0.25)
    ap.add_argument("--nmax", type=int, default=1200)
    ap.add_argument("--wmax", type=int, default=24)
    ap.add_argument("--gmax", type=int, default=48)
    ap.add_argument("--kappa", type=float, default=1.0)
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--tag", default=None, help="write to week3/costs_<tag> (graph sweep)")
    ap.add_argument("--members", type=int, nargs="+", default=None, help="ensemble members to use (default all)")
    ap.add_argument("--sym", choices=["none", "avg", "min"], default="none")
    ap.add_argument("--play-frac", type=float, default=1.0)
    ap.add_argument("--light", action="store_true")
    args = ap.parse_args()
    if args.tag is not None:
        os.environ["QAP_COSTS_TAG"] = args.tag
    print(f"k={args.k} dmax={args.dmax} dmax_q={args.dmax_q} -> {costs_dir()}", flush=True)

    ens, unit = load_distance(args.ckpt, args.device)
    if args.members is not None:
        ens.members = torch.nn.ModuleList([ens.members[i] for i in args.members])
    print(f"distance {args.ckpt} ({len(ens)} members), {unit:.4f} units per transition", flush=True)
    root = bank_dir()
    tasks = args.tasks or sorted(p.name for p in root.iterdir() if p.is_dir())
    t0, n = time.time(), 0
    for task in tasks:
        scenes: Dict[str, Dict[int, Dict]] = {}
        for gdir in sorted((root / task).iterdir()):
            if not gdir.is_dir():
                continue
            scenes[gdir.name] = {}
            for f in sorted(gdir.glob("s*.npz")):
                sc = load_scene(f)
                if sc is not None:
                    if args.play_frac < 1:
                        sc = trim_play(sc, args.play_frac)
                    scenes[gdir.name][int(sc["meta"]["seed"])] = sc
        targets = target_objects(scenes)
        print(f"{task}: grades {sorted(scenes)}, target objects {targets}", flush=True)
        conn = {}                                  # grade -> Counter of finite hops (feasible scenes only)
        for grade, by_seed in sorted(scenes.items()):
            c = conn.setdefault(grade, Counter())
            for seed in sorted(by_seed):
                out = costs_dir() / task / grade / f"s{seed}.npz"
                if out.exists() and not args.overwrite:
                    with np.load(out) as z:
                        r = {k: z[k] for k in z.files}
                else:
                    rng = np.random.default_rng(seed)
                    r = build_scene(ens, unit, args.device, task, grade, seed, scenes, targets, args, rng)
                    if r is None:
                        continue
                    out.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(out, **r)
                    n += 1
                if by_seed[seed]["meta"]["planner_success"]:
                    c["n"] += 1
                    c.update(k for k, ok in hops(r).items() if ok)
        print(f"  {n} scenes done, {(time.time() - t0) / 60:.1f} min", flush=True)
        for grade, c in sorted(conn.items()):
            if c["n"]:
                print(f"    {grade} graph paths on {c['n']} feasible scenes: s0->W {c['s0_w']}, W->G {c['w_g']}, "
                      f"s0->W->G {c['full']}", flush=True)
    save_json(dict(ckpt=str(args.ckpt), unit=unit, k=args.k, dmax=args.dmax, dmax_q=args.dmax_q, nmax=args.nmax,
                   wmax=args.wmax, gmax=args.gmax, kappa=args.kappa, members=args.members, sym=args.sym,
                   play_frac=args.play_frac, light=args.light), costs_dir() / "config.json")
    print(f"wrote {n} scene cost files to {costs_dir()}")


if __name__ == "__main__":
    main()
