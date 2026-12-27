"""Perceived-intent goal sets and reach costs (GPU).

Oracle tier (Week 3): G_j = success states of the planner attempts of the step's layout.
Perceived tier: G_j is chosen by the goal head from the human clip alone. For a step (scene of
task / grade / seed, human clip h):
    e = g_phi(human end frame), b = g_phi(human start frame)       (perception/tokens)
    candidates  pool "bank": play states of the scene + the success states of every grade of the
                             seed (the oracle pool, but nothing tells which are goals)
                pool "play": play states of the scene only (strict: no planner state at all)
    G_j = the --gmax candidates nearest to e among those nearer to e than to b.
The rule compares scores within one demonstration only, so no fixed threshold is needed (Week 3
showed none transfers across tasks). Entry states W and s0 are as in the oracle tier.
Diagnostic per step: precision = share of G_j that are success states of the scene's layout.
-> week4/costs_perceived_<pool>/<task>/<grade>/s<seed>__<clip>.npz   (same keys as week3/costs)

    python -m qap.week4.perceived --ckpt $R/tmd_iqe_k5/ckpt.pt --goal-ckpt $R/goal_head_c3/ckpt.pt [--pool bank]

Week 5 (contexts per task): --tag T writes to costs_perceived_<pool>_<T>/, --recode computes the
clip codes with --goal-ckpt from the stored object tokens (the tokens files hold the codes of the
c3 goal head), and --light keeps only what the labels need.
"""

from __future__ import annotations

import argparse
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from qap.common.io import load_json, save_json
from qap.common.paths import sub
from qap.multistep.costs import KEYS, _part, entries, load_scene, target_objects
from qap.multistep.stepbank import bank_dir
from qap.perception.common import clip_of_step, perc_dir
from qap.sap.graph import compact_matrix, default_dmax, load_distance, pairwise


def perceived_dir(pool: str) -> Path:
    return sub("week4", f"costs_perceived_{pool}")


def step_key(st: Dict) -> str:
    return f"{st['task']}/{st['grade']}/s{st['seed']}__{clip_of_step(st)}"


def load_task_scenes(task: str) -> Dict[str, Dict[int, Dict]]:
    scenes: Dict[str, Dict[int, Dict]] = {}
    for gdir in sorted((bank_dir() / task).iterdir()):
        if gdir.is_dir():
            scenes[gdir.name] = {}
            for f in sorted(gdir.glob("s*.npz")):
                sc = load_scene(f)
                scenes[gdir.name][int(sc["meta"]["seed"])] = sc
    return scenes


def build(ens, unit, model, device, st: Dict, scenes, targets, code_end, code_start, pool: str, args,
          rng: np.random.Generator):
    from qap.intent.goal_head import encode

    grade, seed = st["grade"], int(st["seed"])
    sc = scenes[grade].get(seed)
    if sc is None:
        return None
    W = entries(sc, targets.get(grade, -1), args.wmax)
    if grade == "G4" and "G3" in scenes and seed in scenes["G3"]:
        W3 = entries(scenes["G3"][seed], targets.get("G3", -1), args.wmax)
        W = {k: np.concatenate([W[k], W3[k]])[: args.wmax] for k in KEYS}
    parts, tags, succ = [], [], []
    n_play = len(sc["play_robot"])
    take = np.sort(rng.choice(n_play, min(n_play, args.cand_play), replace=False)) if n_play else np.zeros(0, int)
    P = _part(sc, "play", take)
    parts.append(P)
    tags += ["play"] * len(P["robot"])
    succ += sc["play_success"][take].astype(bool).tolist()
    if pool == "bank":
        for g, by_seed in sorted(scenes.items()):
            s = by_seed.get(seed)
            if s is None or len(s["goal_robot"]) == 0:
                continue
            parts.append(_part(s, "goal"))
            tags += [g] * len(s["goal_robot"])
            succ += [True] * len(s["goal_robot"])
    C = {k: np.concatenate([p[k] for p in parts]) for k in KEYS}
    tags, succ = np.asarray(tags), np.asarray(succ, bool)
    codes = encode(model, C["obj"], C["cat"], device)
    de = np.linalg.norm(codes - code_end, axis=1)
    db = np.linalg.norm(codes - code_start, axis=1)
    ok = np.nonzero(de < db)[0]
    sel = ok[np.argsort(de[ok])][: args.gmax]
    G = {k: v[sel] for k, v in C.items()}
    s0 = _part(sc, "s0")
    n_w, n_g = len(W["robot"]), len(sel)
    n_core = 1 + n_w + n_g
    rest = np.setdiff1d(np.arange(len(tags)), sel)
    rest = rest[tags[rest] == "play"]
    fill = np.sort(rng.choice(rest, min(len(rest), max(0, args.nmax - n_core)), replace=False)) if len(rest) else rest
    F = {k: v[fill] for k, v in C.items()}
    S = {k: np.concatenate([s0[k], W[k], G[k], F[k]]) for k in KEYS}
    pess, mean = pairwise(ens, S, device, unit, kappa=args.kappa)
    dmax = default_dmax(pess, args.dmax_q) if args.dmax == "auto" else float(args.dmax)
    core = np.arange(n_core)
    out = dict(n_w=n_w, n_g=n_g, n_nodes=len(S["robot"]), dmax=dmax, g_grade=tags[sel].astype("U4"),
               g_success=succ[sel], n_candidates=len(tags), n_pass=len(ok),
               precision=float(succ[sel].mean()) if n_g else np.nan)
    if args.light:
        out["D_knn_pess"] = compact_matrix(pess, core, "knn", k=args.k, d_max=dmax).astype(np.float32)
        return out
    for stat, D in (("pess", pess), ("mean", mean)):
        out[f"D_direct_{stat}"] = compact_matrix(D, core, "direct").astype(np.float32)
        out[f"D_knn_{stat}"] = compact_matrix(D, core, "knn", k=args.k, d_max=dmax).astype(np.float32)
    for k in KEYS:
        out[f"nodes_{k}"] = S[k][:n_core]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True, help="d_theta checkpoint (Week 2 choice)")
    ap.add_argument("--goal-ckpt", type=Path, required=True)
    ap.add_argument("--pool", choices=["bank", "play"], default="bank")
    ap.add_argument("--k", type=int, default=30)
    ap.add_argument("--dmax", default="inf")
    ap.add_argument("--dmax-q", type=float, default=0.25)
    ap.add_argument("--nmax", type=int, default=1200)
    ap.add_argument("--cand-play", type=int, default=1000, help="play states offered as goal candidates")
    ap.add_argument("--wmax", type=int, default=24)
    ap.add_argument("--gmax", type=int, default=48)
    ap.add_argument("--kappa", type=float, default=1.0)
    ap.add_argument("--splits", nargs="+", default=["calib", "val", "test"])
    ap.add_argument("--tag", default=None, help="write to costs_perceived_<pool>_<tag>")
    ap.add_argument("--recode", action="store_true", help="clip codes from --goal-ckpt instead of the tokens file")
    ap.add_argument("--light", action="store_true", help="save D_knn_pess and the diagnostics only")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    from qap.intent.goal_head import encode, load_goal_head

    ens, unit = load_distance(args.ckpt, args.device)
    model = load_goal_head(args.goal_ckpt, args.device)
    tdir = perc_dir("tokens")
    steps: Dict[str, Dict] = {}
    for s in args.splits:
        p = sub("week3") / f"instances_{s}.json"
        for x in (load_json(p) if p.exists() else []):
            for st in x["steps"]:
                steps.setdefault(step_key(st), st)
    by_task: Dict[str, List[str]] = defaultdict(list)
    for k, st in steps.items():
        by_task[st["task"]].append(k)
    out_root = perceived_dir(f"{args.pool}_{args.tag}" if args.tag else args.pool)
    print(f"{len(steps)} (scene, clip) pairs, pool {args.pool} -> {out_root}", flush=True)
    t0, n, missing = time.time(), 0, 0
    prec = defaultdict(list)
    for task, keys in sorted(by_task.items()):
        scenes = load_task_scenes(task)
        targets = target_objects(scenes)
        for k in sorted(keys):
            st = steps[k]
            out = out_root / f"{k}.npz"
            if out.exists():
                with np.load(out) as z:
                    prec[st["grade"]].append(float(z["precision"]))
                continue
            tok = tdir / f"{clip_of_step(st)}.npz"
            if not tok.exists():
                missing += 1
                continue
            with np.load(tok) as z:
                code = encode(model, z["obj"], np.repeat(z["cat"][None], len(z["obj"]), 0), args.device) \
                    if args.recode else z["code"]
            r = build(ens, unit, model, args.device, st, scenes, targets, code[-1], code[0], args.pool, args,
                      np.random.default_rng(int(st["seed"])))
            if r is None:
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out, **r)
            prec[st["grade"]].append(float(r["precision"]))
            n += 1
        print(f"  {task}: done, {n} files, {(time.time() - t0) / 60:.1f} min", flush=True)
    summ = {g: dict(n=len(v), precision=float(np.nanmean(v)) if v else None,
                    empty=float(np.mean(np.isnan(v))) if v else None) for g, v in sorted(prec.items())}
    save_json(dict(pool=args.pool, missing_tokens=missing, by_grade=summ), out_root / "summary.json")
    print(f"goal-set precision by grade (share of selected nodes that are success states; empty = no node "
          f"passed): {summ}")
    if missing:
        print(f"WARNING: {missing} steps have no perception tokens (run STAGE=pose and STAGE=tokens)")


if __name__ == "__main__":
    main()
