"""Why does ZILOT not move the objects? The world model and the planner against the simulator.

`zilot diagnose` tests the values on recorded data. This tests the rest of the chain on a few evaluation
scenes, one link at a time, with the code the evaluation uses (qap/week4/zilot.py, zilot_model.py).

1. interface: the IG motion planner solves the scene; its joint targets are replayed after the same reset
     raw       as recorded, every control step          fails -> the reset does not reproduce the scene, so the
                                                        oracle goals belong to another scene
     encoded   as ZILOT sends them: one decision per 4 control steps, scaled, clipped to [-1, 1]; open loop, so
               small errors add up
     feedback  the same, but every decision aims at the recorded target from where the arm really is
                                                        fails (raw works) -> our action space cannot do the task
2. planning: from two states of that solution (the reset, and 8 decisions before the first object moves), the
   OT cost over the next 16 decisions, in decisions (cost x value_scale, lower is better)
     still       the state does not change              (reference)
     expert      the motion planner's own actions       predicted by the model / reached in the simulator
     zilot       iCEM's plan, ZILOT's sampling          predicted / reached
     std0.2      iCEM's plan, arm sampling std 0.2 (the size of our data's actions) instead of 0.5
     std0.1      the same with 0.1
   expert reached >= still                              -> the objective does not reward progress (values)
   expert predicted far from expert reached             -> the model is wrong even on expert actions
   zilot predicted < expert, but reached near still     -> the plan exploits errors of the model
   zilot predicted > expert                             -> the search does not find good plans
3. closed loop: whole episodes with every sampling: success, goal fraction, largest object motion.
   Calibration tasks (val split) only, because the sampling std is chosen here: most successes, then the
   lowest cost reached in part 2 on the same tasks

    python -m qap.week4.zilot_check [--scenes 2] [--closed-scenes 6] [--procs 8]        # GPU
Output: runs/zilot/check.json (written after every job) and the tables printed at the end. Scenes: the first
ones of IG-Sub G0 per val / test task. Nothing here writes to the evaluation results.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
import traceback
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from qap.collect.heldout import heldout_tasks
from qap.common.io import save_json
from qap.common.paths import runs_dir
from qap.week4.zilot import (K, arm_std, decode_action, encode_action, goal_vec, igsub_scene_clips, moving_slots,
                             obs_vec, pad_obj, reached, rollout_scene, subsample)

KEYS = [f"panda_wristcam-{i}" for i in (0, 1)]


# our data's mean absolute action is about 0.21
VARIANTS = {"zilot": arm_std(0.5), "std0.2": arm_std(0.2), "std0.1": arm_std(0.1)}


# --------------------------------------------------------------------------- simulator helpers

class Sim:
    """The evaluation's view of one scene (StateRecorder states, decisions of K control steps)."""

    def __init__(self, rec, stats):
        self.rec, self.stats, self.prev = rec, stats, None

    def reset(self, seed: int):
        self.rec.reset(seed=seed)
        self.prev = None
        return self.state()

    def state(self):
        s = self.rec.ex.extract(self.rec.last_info)
        o, m = pad_obj(s["obj"].astype(np.float32))
        return s["robot"].astype(np.float32), o, m, s["events"].astype(np.float32)

    def step(self, target: np.ndarray) -> bool:
        self.prev = np.asarray(target, np.float32)
        self.rec.step({KEYS[0]: target[:8], KEYS[1]: target[8:]})
        return bool(self.rec.unwrapped.evaluate()["success"].reshape(-1)[0].item())

    def decide(self, a: np.ndarray, robot: np.ndarray) -> bool:
        ok = False
        for tgt in decode_action(a, robot[:, :7], self.prev, self.stats):
            ok = self.step(tgt) or ok
        return ok

    def close(self) -> None:
        self.rec.flush(Path("."), {}, save=False)


def vec(state, device) -> torch.Tensor:
    return obs_vec(*(torch.as_tensor(x)[None] for x in state))[0].to(device)


def goal_of(state) -> np.ndarray:
    return goal_vec(torch.from_numpy(state[1]), torch.from_numpy(state[3])).numpy()


def motion(states: List, moving: np.ndarray) -> float:
    """Largest distance (m) of a moving slot from its position in the first state."""
    p = np.stack([s[1][moving, :3] for s in states])
    return float(np.linalg.norm(p - p[:1], axis=2).max())


def fraction(states: List, goals: np.ndarray, moving: np.ndarray) -> float:
    n = 0
    for s in states:
        g = goal_of(s)
        while n < len(goals) and reached(goals[n], g, moving):
            n += 1
    return n / len(goals)


# --------------------------------------------------------------------------- 1 + 2: one scene

def probe(model, sim: Sim, solve, seed: int, device) -> Dict:
    from qap.common.timeout import time_limit, trial_timeout
    from qap.week4.zilot_model import ZILOTPlanner

    ok = False
    try:
        with time_limit(trial_timeout()):
            left, right = solve(sim.rec, seed=seed, debug=False, vis=False)
        ok = bool(sim.rec.unwrapped.evaluate()["success"].reshape(-1)[0].item()) \
            and not (isinstance(left, int) or isinstance(right, int))
    except Exception:
        ok = False
    arr = sim.rec.episode_arrays()
    sim.close()
    if not arr or arr["action"].shape[0] <= 2 * K:
        raise RuntimeError("the motion planner produced no trajectory")
    act = arr["action"].astype(np.float32)                                   # [T, 16] joint targets
    robot, ev = arr["robot"].astype(np.float32), arr["events"].astype(np.float32)
    obj, mask = pad_obj(arr["obj"].astype(np.float32))
    T = len(act)
    demo = [(robot[t], obj[t], mask, ev[t]) for t in range(T + 1)]
    k = subsample(T + 1)
    goals = goal_vec(torch.from_numpy(obj[k]), torch.from_numpy(ev[k])).numpy()
    moving = moving_slots(goals, mask)
    enc = np.stack([encode_action(act[min(i + K - 1, T - 1)], robot[i, :, :7], sim.stats) for i in range(0, T, K)])
    out = dict(planner_success=ok, steps=T, clipped=float((np.abs(enc) > 1 + 1e-6).any(1).mean()),
               abs_action=float(np.abs(np.clip(enc, -1, 1)).mean()))

    # 1. interface
    s = sim.reset(seed)
    out["reset_gap"] = float(np.linalg.norm(s[1][mask, :3] - obj[0][mask, :3], axis=1).max())
    states, done = [s], False
    for t in range(T):
        done = sim.step(act[t]) or done
        if (t + 1) % K == 0 or t == T - 1:
            states.append(sim.state())
    sim.close()
    out["raw"] = dict(success=done, goal_frac=fraction(states, goals, moving))
    for name in ("encoded", "feedback"):
        s = sim.reset(seed)
        states, done = [s], False
        for i, a in enumerate(enc):
            if name == "feedback":
                a = encode_action(act[min(i * K + K - 1, T - 1)], s[0][:, :7], sim.stats)
            done = sim.decide(a, s[0]) or done
            s = sim.state()
            states.append(s)
        sim.close()
        out[name] = dict(success=done, goal_frac=fraction(states, goals, moving))

    # 2. planning. Object motion is counted from decision 1 on: objects may settle right after the reset
    p = obj[K:, moving, :3]
    far = np.linalg.norm(p - p[:1], axis=2).max(1) > 0.01
    first = (K + int(far.argmax())) // K if far.any() else 0
    out["first_motion"] = first
    scale = model.value_scale
    gt = torch.as_tensor(goals, dtype=torch.float32, device=device)
    out["starts"] = []
    for name, d0 in (("reset", 0), ("before contact", max(0, first - 8))):
        row = dict(start=name, decision=d0)
        for var, kw in VARIANTS.items():
            pl = ZILOTPlanner(model, **kw)
            pl.reset(gt)
            for i in range(d0 + 1):                                          # the states visited so far
                pl.observe(vec(demo[min(i * K, T)], device))
            H = pl.H

            def real(states) -> float:
                return scale * float(pl.cost(model.encode(torch.stack([vec(x, device) for x in states]))[None])[0])

            if var == "zilot":                                               # references, the same for both
                idx = [min((d0 + 1 + h) * K, T) for h in range(H)]
                a_exp = np.stack([enc[min(d0 + h, len(enc) - 1)] for h in range(H)]).clip(-1, 1)
                f = pl._rollout(pl.z, torch.as_tensor(a_exp, dtype=torch.float32, device=device)[None])
                row["still"] = scale * float(pl.cost(pl.z[None, None].expand(1, H, -1))[0])
                row["expert"] = dict(predicted=scale * float(pl.cost(f)[0]), reached=real([demo[i] for i in idx]),
                                     motion=motion([demo[min(d0 * K, T)]] + [demo[i] for i in idx], moving))
            plan = pl.plan().cpu().numpy()
            s = sim.reset(seed)
            for t in range(min(d0 * K, T)):                                  # the expert up to the start state
                sim.step(act[t])
            s = sim.state()
            states = [s]
            for a in plan:
                sim.decide(a, s[0])
                s = sim.state()
                states.append(s)
            sim.close()
            row[var] = dict(predicted=-scale * pl.opt.best_value, reached=real(states[1:]), motion=motion(states, moving),
                            abs_action=float(np.abs(plan).mean()))
        out["starts"].append(row)
    return out


def _job(job):
    kind, task, grade, seeds, budget, device = job
    from qap.scenes.graded import make_graded_env
    from qap.state.recorder import StateRecorder
    from qap.week4.zilot_model import load_model

    try:
        model, ck = load_model(runs_dir("zilot") / "model.pt", device)

        def make():
            env, solve, spec = make_graded_env(task, grade)
            return env, str(spec["level"]), solve

        if kind != "probe":
            r = rollout_scene(model, ck["stats"], make, task, grade, seeds, "oracle", {}, budget, device,
                              planner_kw=VARIANTS[kind])
            return kind, task, grade, r
        env, level, solve = make()
        sim = Sim(StateRecorder(env, task=task, level=level), ck["stats"])
        r = {}
        with torch.no_grad():
            for seed in seeds:
                try:
                    r[seed] = probe(model, sim, solve, seed, device)
                except Exception as e:
                    r[seed] = dict(error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc(limit=4))
                    try:
                        sim.close()
                    except Exception:
                        pass
        env.close()
        return kind, task, grade, r
    except Exception as e:
        return kind, task, grade, {s: dict(error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc(limit=4))
                                   for s in seeds}


# --------------------------------------------------------------------------- report

def report(res: Dict) -> None:
    good = {k: {s: v for s, v in r.items() if "error" not in v} for k, r in res.items()}
    yes = lambda b: "yes" if b else "no"                                     # noqa: E731
    P = [(k.split("/", 1)[1] + f"/s{s}", v) for k, r in sorted(good.items()) if k.startswith("probe/") for s, v in r.items()]
    print("\n1. INTERFACE (the motion planner's own actions, replayed)")
    print(f"{'scene':32s}{'planner':>8s}{'steps':>7s}{'raw':>6s}{'encoded':>9s}{'feedback':>10s}{'goal_frac r/e/f':>21s}{'clipped':>9s}"
          f"{'reset gap (m)':>15s}")
    for n, v in P:
        gf = " / ".join(f"{v[x]['goal_frac']:.2f}" for x in ("raw", "encoded", "feedback"))
        print(f"{n:32s}{yes(v['planner_success']):>8s}{v['steps']:7d}{yes(v['raw']['success']):>6s}"
              f"{yes(v['encoded']['success']):>9s}{yes(v['feedback']['success']):>10s}{gf:>21s}{v['clipped']:9.2f}{v['reset_gap']:15.3f}")
    print("\n2. PLANNING (OT cost over 16 decisions, in decisions, lower is better; p = predicted, r = reached;"
          "\n   cm = largest object motion in the simulator)")
    cols = ("expert", *VARIANTS)
    print(f"{'scene':32s}{'start':>15s}{'still':>7s}" + "".join(f"{x + ' p/r (cm)':>21s}" for x in cols))
    rows = [(n, r) for n, v in P for r in v["starts"]]
    cell = lambda c: f"{c['predicted']:.1f}/{c['reached']:.1f} ({100 * c['motion']:.0f})"                   # noqa: E731
    for n, r in rows:
        print(f"{n:32s}{r['start']:>15s}{r['still']:7.1f}" + "".join(f"{cell(r[x]):>21s}" for x in cols))
    for start in ("reset", "before contact"):
        rs = [r for _, r in rows if r["start"] == start]
        if rs:
            m = {x: {q: float(np.mean([r[x][q] for r in rs])) for q in ("predicted", "reached", "motion")}
                 for x in cols}
            print(f"{'MEAN':32s}{start:>15s}{np.mean([r['still'] for r in rs]):7.1f}"
                  + "".join(f"{cell(m[x]):>21s}" for x in cols))
    print("\n3. CLOSED LOOP (whole episodes, calibration tasks)")
    print(f"{'task':32s}" + "".join(f"{v + ': success, goal_frac, cm':>34s}" for v in VARIANTS))
    for t in sorted({k.split("/", 1)[1] for k in res if not k.startswith("probe/")}):
        line = f"{t:32s}"
        for v in VARIANTS:
            x = list(good.get(f"{v}/{t}", {}).values())
            cl = (f"{sum(a['success'] for a in x)}/{len(x)}, {np.mean([a['goal_frac'] for a in x]):.2f}, "
                  f"{100 * np.mean([a['obj_move'] for a in x]):.0f}") if x else "-"
            line += f"{cl:>34s}"
        print(line)
    for k, r in sorted(res.items()):
        for s, v in r.items():
            if "error" in v:
                print(f"error in {k}/s{s}: {v['error']}\n{v.get('traceback', '')}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", type=int, default=2, help="scenes per task in parts 1 and 2")
    ap.add_argument("--closed-scenes", type=int, default=6, help="scenes per calibration task in part 3")
    ap.add_argument("--tasks", nargs="+", default=None, help="default: every val / test task with G0 scenes")
    ap.add_argument("--budget", type=int, default=500)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    calib = set(heldout_tasks(("calibration",)))
    seeds, closed = {}, {}
    for tg, sc in sorted(igsub_scene_clips(("val", "test")).items()):
        task, grade = tg.split("/")
        if grade == "G0" and (args.tasks is None or task in args.tasks):
            seeds[task] = sorted(sc)[:args.scenes]
            if task in calib:
                closed[task] = sorted(sc)[:args.closed_scenes]
    if not seeds:
        raise SystemExit("no G0 scenes found in week3/instances_{val,test}.json")
    jobs = [("probe", t, "G0", s, args.budget, args.device) for t, s in seeds.items()]
    jobs += [(v, t, "G0", s[i:i + 3], args.budget, args.device) for v in VARIANTS for t, s in closed.items()
             for i in range(0, len(s), 3)]
    print(f"zilot check: {len(seeds)} tasks ({len(closed)} in closed loop), {len(jobs)} jobs", flush=True)
    res: Dict[str, Dict] = {}
    p = runs_dir("zilot") / "check.json"
    t0 = time.time()
    with mp.get_context("spawn").Pool(args.procs, maxtasksperchild=1) as pool:
        for kind, task, grade, r in pool.imap_unordered(_job, jobs):
            res.setdefault(f"{kind}/{task}/{grade}", {}).update({str(s): v for s, v in r.items()})
            save_json(res, p)
            bad = [v["error"] for v in r.values() if "error" in v]
            print(f"  {kind} {task}: done{', error: ' + json.dumps(bad[0]) if bad else ''}, "
                  f"{(time.time() - t0) / 60:.0f} min", flush=True)
    report(res)
    print(f"\n-> {p}")


if __name__ == "__main__":
    main()
