"""QAP's learned executor on IG's official eval lists (seen / unseen, L0-L3), oracle-goal tier.

IG's protocol: per env id (e.g. L1_TwoRobotStirSpoon-v1) --episodes episodes of at most 500
control steps; success = success at any step. QAP has no goal for an official episode without
perception, so this is the oracle-goal tier: the IG planner first solves the same seed, its
first contact-onset state is w and its last success state is g; then the scene is reset to that
seed and the AWR policy runs pi(a | s, w) -> pi(a | s, g) (qap.week4.executor.two_phase) with
budget_w + budget_g = 500. Seeds where the planner fails have no oracle goal: they count as
failures and are reported (planner_success). Seeds 20000+ (disjoint from every earlier stage).
-> week4/baselines/qap_oracle[_<tag>]/official.json   {env_id: {success, planner_success, episodes}}

    python -m qap.week4.official --policy $R/awr_main/policy.pt [--episodes 10 --procs 15]
    python -m qap.week4.official --policy $R/gc_act/policy.pt --tag gcact     (chunking executor)
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import traceback
from pathlib import Path
from typing import Dict, List

import numpy as np

from qap.common.io import load_json, save_json
from qap.common.paths import sub


def out_path(tag: str = "") -> Path:
    return sub("week4", "baselines", f"qap_oracle_{tag}" if tag else "qap_oracle") / "official.json"


def node(arr: Dict[str, np.ndarray], t: int) -> Dict[str, np.ndarray]:
    return dict(robot=arr["robot"][t], obj=arr["obj"][t], events=arr["events"][t].astype(np.float32),
                cat=arr["obj_cat"].astype(np.int64))


def run_env(job) -> tuple:
    env_id, task, level, seeds, policy, budget_w, budget_g, device = job
    from qap.common.envs import make_env, mp_solution
    from qap.common.timeout import time_limit, trial_timeout
    from qap.state.categories import CategoryVocab
    from qap.state.recorder import StateRecorder
    from qap.week4.executor import two_phase
    from qap.week4.gc_act import load_executor

    out = {}
    try:
        env = make_env(task, level)
        solve = mp_solution(task, level)
    except Exception as e:
        return env_id, {s: dict(error=f"{type(e).__name__}: {e}") for s in seeds}
    rec = StateRecorder(env, task=task, level=level, sim_state_every=1000000)
    pol = load_executor(Path(policy), device)
    vocab = CategoryVocab()
    for seed in seeds:
        try:
            ok = False
            try:
                with time_limit(trial_timeout()):
                    left, right = solve(rec, seed=seed, debug=False, vis=False)
                ok = bool(rec.unwrapped.evaluate()["success"].reshape(-1)[0].item()) \
                    and not (isinstance(left, int) or isinstance(right, int))
            except Exception:
                ok = False
            arr = rec.episode_arrays()
            rec.flush(Path("."), {}, save=False)
            succ_t = np.nonzero(arr["success"] > 0)[0] if arr else np.zeros(0, np.int64)
            if not ok or not len(succ_t):
                out[seed] = dict(success=False, planner_success=False, no_subgoal=True)
                continue
            on = arr["onsets"]
            w_t = int(on[0, 0]) if len(on) else 0
            tg = dict(w=node(arr, w_t), g=node(arr, int(succ_t[-1])))
            r = two_phase(rec, pol, tg, seed, budget_w, budget_g, device, vocab)
            out[seed] = dict(planner_success=True, **r)
        except Exception as e:
            out[seed] = dict(error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc(limit=3))
            try:
                rec.flush(Path("."), {}, save=False)
            except Exception:
                pass
    env.close()
    return env_id, out


def main() -> None:
    from qap.week4.state_bc import official_envs

    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--lists", nargs="+", default=["seen_5tasks_env_list.txt", "unseen_5tasks_env_list.txt"])
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--seed0", type=int, default=20000)
    ap.add_argument("--budget-w", type=int, default=200)
    ap.add_argument("--budget-g", type=int, default=300)
    ap.add_argument("--procs", type=int, default=15)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tag", default="", help="executor tag (gcact for qap.week4.gc_act)")
    args = ap.parse_args()
    p = out_path(args.tag)
    done: Dict = load_json(p) if p.exists() else {}
    envs = official_envs(args.lists)
    jobs: List[tuple] = []
    for split, level, task, env_id in envs:
        prev = done.get(env_id, {})
        have = {int(e["seed"]) for e in prev.get("episodes", []) if "error" not in e}
        todo = [s for s in range(args.seed0, args.seed0 + args.episodes) if s not in have]
        for s in todo:                                   # one job per seed: planner + rollout are slow
            jobs.append((env_id, task, level, [s], args.policy, args.budget_w, args.budget_g, args.device))
    meta = {e: dict(split=sp, level=lv, task=t) for sp, lv, t, e in envs}
    print(f"official: {len(envs)} env ids, {len(jobs)} episodes to run", flush=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.procs, maxtasksperchild=1) as pool:
        for env_id, r in pool.imap_unordered(run_env, jobs):
            d = done.setdefault(env_id, dict(meta[env_id], episodes=[]))
            seen = {int(s) for s in r}
            d["episodes"] = [e for e in d["episodes"] if int(e["seed"]) not in seen] \
                + [dict(seed=int(s), **v) for s, v in r.items()]
            ok = [e for e in d["episodes"] if "error" not in e]
            d["n"] = len(ok)
            d["success"] = float(np.mean([e["success"] for e in ok])) if ok else None
            d["planner_success"] = float(np.mean([e["planner_success"] for e in ok])) if ok else None
            save_json(done, p)
            v = next(iter(r.values()))
            print(f"  {env_id} s{next(iter(r))}: " + ("ERROR " + v["error"] if "error" in v else
                  f"success {v['success']} (planner {v['planner_success']})"), flush=True)
    for sp in sorted({m["split"] for m in meta.values()}):
        rows = [d for e, d in done.items() if meta.get(e, {}).get("split") == sp and d.get("success") is not None]
        if rows:
            print(f"{sp}: mean success {np.mean([d['success'] for d in rows]):.3f} over {len(rows)} env ids "
                  f"(planner {np.mean([d['planner_success'] for d in rows]):.3f})")
    print(f"-> {p}")


if __name__ == "__main__":
    main()
