"""Learned executor: the Week 2 AWR policy executes a step in its robot scene (GPU renderer).

For every scene used by the val / test multi-step instances and a subgoal source ("tier"):
  oracle             w, g = argmin over W x G of D[s0, w] + D[w, g] in week3/costs (kNN graph,
                     pessimistic; the direct d_theta if the graph has no path)
  perceived_<pool>   the same on the perceived goal set (week4/costs_perceived_<pool>, per clip)
the scene is reset to its seed and pi(a | s, subgoal) runs towards w (until an arm touches the
object w touches, or --budget-w steps), then towards g (--budget-g steps). Success is the task's
success predicate. Each (scene[, clip]) is rolled out once and reused by every labelling method:
a method that realises the step gets this outcome, a method that drops it gets nothing.
-> week4/exec/<tier>[_<tag>].json   {key: {success, reached_w, steps}}

The policy is the Week 2 AWR policy or the goal-conditioned chunking executor of
qap.week4.gc_act (the checkpoint says which); give the second one --tag gcact so its rollouts
are stored apart. --splits calib rolls out the calibration scenes, to choose between executors
without looking at val / test.

    python -m qap.week4.executor --policy $R/awr_main/policy.pt --tier oracle --procs 15
    python -m qap.week4.executor --policy $R/gc_act/policy.pt --tier oracle --tag gcact --procs 15
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from qap.common.io import load_json, save_json
from qap.common.paths import sub


def exec_dir() -> Path:
    return sub("week4", "exec")


def subgoals(D: np.ndarray, n_w: int, n_g: int):
    """(w, g) node indices of the cheapest s0 -> w -> g path, or None."""
    if not n_w or not n_g:
        return None
    W, G = np.arange(1, 1 + n_w), np.arange(1 + n_w, 1 + n_w + n_g)
    tot = D[0, W][:, None] + D[np.ix_(W, G)]
    if not np.isfinite(tot).any():
        return None
    i, j = np.unravel_index(np.argmin(tot), tot.shape)
    return int(W[i]), int(G[j])


def load_targets(path: Path) -> Optional[Dict]:
    if not path.exists():
        return None
    with np.load(path) as z:
        if "nodes_obj" not in z.files:
            raise SystemExit(f"{path} has no node states: rerun Week 3 costs with --overwrite (STAGE=costs4)")
        n_w, n_g = int(z["n_w"]), int(z["n_g"])
        wg = subgoals(z["D_knn_pess"].astype(np.float64), n_w, n_g) or subgoals(z["D_direct_pess"].astype(np.float64), n_w, n_g)
        if wg is None:
            return dict(w=None, g=None)
        nodes = {k: z[f"nodes_{k}"] for k in ("robot", "obj", "events", "cat")}
    return {name: {k: v[i] for k, v in nodes.items()} for name, i in (("w", wg[0]), ("g", wg[1]))}


def jobs_for(tier: str, splits: List[str]) -> Dict[str, Dict]:
    from qap.multistep.costs import costs_dir
    from qap.perception.common import clip_of_step
    from qap.week4.perceived import perceived_dir

    out = {}
    for s in splits:
        p = sub("week3") / f"instances_{s}.json"
        for x in (load_json(p) if p.exists() else []):
            for st in x["steps"]:
                base = f"{st['task']}/{st['grade']}/s{st['seed']}"
                if tier == "oracle":
                    out.setdefault(base, dict(task=st["task"], grade=st["grade"], seed=int(st["seed"]),
                                              path=str(costs_dir("") / f"{base}.npz")))
                else:
                    key = f"{base}__{clip_of_step(st)}"
                    out.setdefault(key, dict(task=st["task"], grade=st["grade"], seed=int(st["seed"]),
                                             path=str(perceived_dir(tier.split("_", 1)[1]) / f"{key}.npz")))
    return out


def two_phase(rec, pol, tg: Dict, seed: int, budget_w: int, budget_g: int, device: str, vocab) -> Dict:
    """Reset rec to seed; pi(a | s, w) until an arm touches the object w touches (or budget_w steps),
    then pi(a | s, g). tg = {w: node arrays, g: node arrays}. -> {success, reached_w, steps}."""
    from qap.quasimetric.data import state_from_arrays
    from qap.state.schema import FLAG_INDEX

    keys = [f"panda_wristcam-{i}" for i in (0, 1)]
    gw = state_from_arrays(tg["w"]["robot"], tg["w"]["obj"], tg["w"]["cat"], tg["w"]["events"], device=device)
    gg = state_from_arrays(tg["g"]["robot"], tg["g"]["obj"], tg["g"]["cat"], tg["g"]["events"], device=device)
    if hasattr(pol, "begin"):                 # chunking executor: conditions on (w, g) together
        pol.begin(gw, gg)
    # the object w touches, and with which arm (contact flags of the entry state)
    touch = [(arm, o) for o in range(tg["w"]["obj"].shape[0]) for arm in (0, 1)
             if tg["w"]["obj"][o, FLAG_INDEX[f"contact_{arm}"]] > 0.5]
    rec.reset(seed=seed)
    cat = np.array([vocab.id(s.category) for s in rec.ex.slots], np.int64)
    reached_w, ok, t = not touch, False, 0
    for t in range(budget_w + budget_g):
        s = rec.ex.extract(rec.last_info)
        st = state_from_arrays(s["robot"], s["obj"], cat, s["events"].astype(np.float32), device=device)
        if not reached_w and any(bool(s["contact"][a, o]) for a, o in touch if o < s["contact"].shape[1]):
            reached_w = True
        goal = gw if (not reached_w and t < budget_w) else gg
        a = pol.act(st, goal)[0].cpu().numpy()
        rec.step({keys[0]: a[:8], keys[1]: a[8:]})
        if bool(rec.unwrapped.evaluate()["success"].reshape(-1)[0].item()):
            ok = True
            break
    rec.flush(Path("."), {}, save=False)
    return dict(success=ok, reached_w=bool(reached_w), steps=t + 1)


def rollout_group(task: str, grade: str, items: List, policy: str, budget_w: int, budget_g: int,
                  device: str) -> Dict:
    from qap.scenes.graded import make_graded_env
    from qap.state.categories import CategoryVocab
    from qap.state.recorder import StateRecorder

    res = {}
    try:
        env, _, spec = make_graded_env(task, grade)
    except Exception as e:
        return {k: dict(error=f"{type(e).__name__}: {e}") for k, _ in items}
    rec = StateRecorder(env, task=task, level=str(spec["level"]))
    from qap.week4.gc_act import load_executor
    pol = load_executor(Path(policy), device)
    vocab = CategoryVocab()
    for key, job in items:
        try:
            tg = load_targets(Path(job["path"]))
            if tg is None or tg.get("g") is None:
                res[key] = dict(success=False, reached_w=False, steps=0, no_subgoal=True)
                continue
            res[key] = two_phase(rec, pol, tg, int(job["seed"]), budget_w, budget_g, device, vocab)
        except Exception as e:
            res[key] = dict(error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc(limit=3))
            try:
                rec.flush(Path("."), {}, save=False)
            except Exception:
                pass
    env.close()
    return res


def _worker(job):
    return rollout_group(*job)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--tier", default="oracle", help="oracle | perceived_bank | perceived_play")
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--budget-w", type=int, default=200)
    ap.add_argument("--budget-g", type=int, default=400)
    ap.add_argument("--chunk", type=int, default=8, help="rollouts per worker job")
    ap.add_argument("--procs", type=int, default=15)
    ap.add_argument("--device", default="cpu", help="policy device inside the workers")
    ap.add_argument("--tag", default="", help="executor tag in the output name (gcact for qap.week4.gc_act)")
    args = ap.parse_args()
    out = exec_dir() / (f"{args.tier}_{args.tag}.json" if args.tag else f"{args.tier}.json")
    done = load_json(out) if out.exists() else {}
    wanted = jobs_for(args.tier, args.splits)
    todo = {k: v for k, v in wanted.items() if k not in done or "error" in done[k]}
    groups = defaultdict(list)
    for k, v in sorted(todo.items()):
        groups[(v["task"], v["grade"])].append((k, v))
    jobs = [(t, g, items[i:i + args.chunk], args.policy, args.budget_w, args.budget_g, args.device)
            for (t, g), items in groups.items() for i in range(0, len(items), args.chunk)]
    print(f"tier {args.tier}: {len(todo)} rollouts to do ({len(done)} cached), {len(jobs)} jobs", flush=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.procs, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(_worker, jobs):
            done.update(r)
            save_json(done, out)
            ok = [v["success"] for v in r.values() if "success" in v]
            err = [v["error"] for v in r.values() if "error" in v]
            k0 = next(iter(r))
            print(f"  {k0.split('/s')[0]}: {sum(ok)}/{len(ok)} succeeded" + (f", {len(err)} errors: {err[0]}" if err else ""),
                  flush=True)
    by = defaultdict(list)
    for k, v in done.items():
        if k in wanted and "success" in v:
            by[k.split("/")[1]].append((v["success"], v["reached_w"]))
    print(json.dumps({g: dict(n=len(v), success=float(np.mean([a for a, _ in v])), reached_w=float(np.mean([b for _, b in v])))
                      for g, v in sorted(by.items())}, indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
