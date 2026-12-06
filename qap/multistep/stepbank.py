"""Step bank: one robot scene per (task, grade, seed), recorded once and reused by every method.

For every calibration and test task, every grade G0-G4 that IG-Sub defines and every seed:
  attempt   the scene's IG motion planner, run once from the reset state (outcome-blind:
            the run is recorded whether it succeeds or not). Its success is the planner
            certificate that defines the ground-truth label, and the executor outcome.
  play      P episodes of scripted play (Week 1 primitives) from the same reset state: the
            exploration budget of the test-time graph (proposal Sec. 4.3).
  images    with --images, the zed2i RGB of the reset state (for DINOv2 / the VLM chooser).

Saved per scene ($QAP_DATA_ROOT/week3/stepbank/<task>/<grade>/s<seed>.npz + .json):
  play_*      play states every `stride` frames (robot, obj, events, success), padded to 16 objects
  s0_*        the reset state
  entry_*     attempt states at gripper-contact onsets; entry_objidx = the object index touched
  goal_*      attempt states with success = 1 (final state + up to 4 earlier success frames)
  play_onset_*  play states at contact onsets (more entry candidates)
  cat         object categories (vocabulary ids), img_s0 (optional)
The attempt's intermediate frames are NOT stored as graph nodes: they would hand the graph
the planner's own path.

    python -m qap.multistep.stepbank --seeds 24 --play 2 --procs 15 [--images]
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
import traceback
import zlib
from pathlib import Path
from typing import Dict, List

import numpy as np

from qap.common.io import load_json, save_json
from qap.common.paths import FROZEN_DIR, sub
from qap.common.timeout import time_limit, trial_timeout
from qap.scenes.graded_runner import GT_LABEL
from qap.scenes.graded_specs import GRADES, grade_spec
from qap.state.schema import OBJ_DIM

MAXN = 16
SEED0 = 7000          # disjoint from Week 1 (0..), Week 2 labels (5000..) and goal-reaching seeds


def bank_dir() -> Path:
    return sub("week3", "stepbank")


def scene_path(task: str, grade: str, seed: int) -> Path:
    return bank_dir() / task / grade / f"s{seed}.npz"


def _pad(obj: np.ndarray) -> np.ndarray:
    o = np.zeros(obj.shape[:-2] + (MAXN, OBJ_DIM), np.float32)
    n = min(MAXN, obj.shape[-2])
    o[..., :n, :] = obj[..., :n, :]
    return o


def _take(arr: Dict[str, np.ndarray], idx: np.ndarray) -> Dict[str, np.ndarray]:
    idx = np.asarray(idx, dtype=np.int64)
    return dict(robot=arr["robot"][idx].astype(np.float32), obj=_pad(arr["obj"][idx]),
                events=arr["events"][idx].astype(np.float32), success=arr["success"][idx].astype(np.uint8))


def _cat(parts: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    parts = [p for p in parts if p and len(p["robot"])]
    if not parts:
        return dict(robot=np.zeros((0, 2, 16), np.float32), obj=np.zeros((0, MAXN, OBJ_DIM), np.float32),
                    events=np.zeros((0, 12), np.float32), success=np.zeros(0, np.uint8))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def is_current(p: Path) -> bool:
    """Scene saved in the current format (files from before the entry_objidx fix are redone)."""
    if not p.exists() or not p.with_suffix(".json").exists():
        return False
    try:
        with np.load(p) as z:
            return "entry_objidx" in z.files and z["entry_obj"].ndim == 3
    except Exception:
        return False


def record_scene(task: str, grade: str, seeds: List[int], n_play: int, stride: int, images: bool,
                 play_steps: int) -> Dict:
    from qap.collect.play import play_episode
    from qap.feasibility.start_state import StartStateOverride, capture_rgb
    from qap.scenes.graded import make_graded_env
    from qap.state.recorder import StateRecorder

    res = dict(task=task, grade=grade, scenes=0, planner_success=0, errors=0)
    try:
        env, solve, spec = make_graded_env(task, grade, obs_mode="rgb" if images else "none")
    except Exception as e:
        res["fatal"] = f"{type(e).__name__}: {e}"
        return res
    over = StartStateOverride(env)
    rec = StateRecorder(over, task=task, sim_state_every=1000000, level=str(spec["level"]), max_steps=play_steps)
    t0 = time.time()
    for seed in seeds:
        out = scene_path(task, grade, seed)
        if is_current(out):
            res["scenes"] += 1
            continue
        try:
            # 1) planner attempt
            ok, err = False, None
            img_s0 = None
            rec.max_steps = None                 # record the whole attempt
            try:
                if images:                       # the solver resets to the same seed itself
                    rec.reset(seed=seed)
                    img_s0 = capture_rgb(rec)
                with time_limit(trial_timeout()):
                    left, right = solve(rec, seed=seed, debug=False, vis=False)
                ev = rec.unwrapped.evaluate()
                ok = bool(ev["success"].reshape(-1)[0].item()) and not (isinstance(left, int) or isinstance(right, int))
            except Exception as e:
                err = f"{type(e).__name__}: {e}"
            arr = rec.episode_arrays()
            desc = rec.ex.describe()
            rec.flush(out.parent, {}, save=False)
            if not arr:
                res["errors"] += 1
                continue
            T = arr["robot"].shape[0]
            on = arr["onsets"]
            entry_t = on[:, 0].astype(np.int64) if len(on) else np.zeros(0, np.int64)
            entry_obj = on[:, 2].astype(np.int64) if len(on) else np.zeros(0, np.int64)
            succ_t = np.nonzero(arr["success"] > 0)[0]
            goal_t = np.unique(np.concatenate([succ_t[:: max(1, len(succ_t) // 4)][:4], succ_t[-1:]])) if len(succ_t) else np.zeros(0, np.int64)
            cats = arr["obj_cat"]
            # 2) play from the same reset state
            plays, p_on, p_on_obj = [], [], []
            rec.max_steps = play_steps
            for p in range(n_play):
                rng = np.random.default_rng(seed * 7919 + 31 * p + zlib.crc32(f"{task}/{grade}".encode()) % 1000)
                try:
                    rec.reset(seed=seed)
                    with time_limit(trial_timeout()):
                        play_episode(rec, rng, int(rng.integers(4, 10)), play_steps)
                except Exception:
                    pass
                pa = rec.episode_arrays()
                rec.flush(out.parent, {}, save=False)
                if not pa:
                    continue
                Tp = pa["robot"].shape[0]
                idx = np.arange(0, Tp, stride)
                base = sum(len(x["robot"]) for x in plays)      # offset of this episode in the play block
                plays.append(_take(pa, idx))
                po = pa["onsets"]
                if len(po):
                    keep = po[:, 0] < Tp
                    on_t = po[keep, 0].astype(np.int64)
                    plays.append(_take(pa, on_t))
                    start = base + len(idx)
                    p_on += list(range(start, start + len(on_t)))
                    p_on_obj += po[keep, 2].astype(np.int64).tolist()
            play = _cat(plays)
            s0 = _take(arr, np.array([0]))
            entry = _take(arr, entry_t)
            goal = _take(arr, goal_t)
            npz = {f"play_{k}": v for k, v in play.items()}
            npz.update({f"s0_{k}": v for k, v in s0.items()})
            npz.update({f"entry_{k}": v for k, v in entry.items()})
            npz.update({f"goal_{k}": v for k, v in goal.items()})
            npz["entry_objidx"] = entry_obj      # object index per entry (entry_obj is the object STATES)
            npz["entry_t"] = entry_t
            npz["play_onset_idx"] = np.asarray(p_on, np.int64)
            npz["play_onset_obj"] = np.asarray(p_on_obj, np.int64)
            c = np.zeros(MAXN, np.int64)
            c[: min(MAXN, len(cats))] = cats[:MAXN]
            npz["cat"] = c
            if img_s0 is not None:
                npz["img_s0"] = img_s0
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(f".{out.stem}.tmp.npz")
            np.savez_compressed(tmp, **npz)
            tmp.replace(out)
            save_json(dict(task=task, grade=grade, seed=seed, level=str(spec["level"]), solver=str(spec["solver"]),
                           planner_success=ok, err=err, gt_label=GT_LABEL[grade] if ok else "A",
                           attempt_len=int(T), n_play_states=int(len(play["robot"])), n_entry=int(len(entry_t)),
                           n_goal=int(len(goal_t)), target_obj=int(entry_obj[0]) if len(entry_obj) else -1,
                           obj_names=desc.get("obj_names"), obj_categories=desc.get("obj_categories"),
                           has_image=img_s0 is not None),
                      out.with_suffix(".json"))
            res["scenes"] += 1
            res["planner_success"] += int(ok)
        except Exception:
            res["errors"] += 1
            res["last_error"] = traceback.format_exc(limit=3)
    res["minutes"] = round((time.time() - t0) / 60, 1)
    try:
        env.close()
    except Exception:
        pass
    return res


def _worker(job):
    return record_scene(*job)


def bank_tasks() -> List[str]:
    sp = load_json(FROZEN_DIR / "splits.json")["splits"]
    return list(sp["calibration"]) + list(sp["test"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--grades", nargs="+", default=list(GRADES))
    ap.add_argument("--seeds", type=int, default=24)
    ap.add_argument("--seed0", type=int, default=SEED0)
    ap.add_argument("--play", type=int, default=2, help="play episodes per scene")
    ap.add_argument("--play-steps", type=int, default=600)
    ap.add_argument("--stride", type=int, default=5, help="keep every k-th play frame (k = the distance's frame skip)")
    ap.add_argument("--images", action="store_true")
    ap.add_argument("--chunk", type=int, default=6, help="seeds per job")
    ap.add_argument("--procs", type=int, default=15)
    args = ap.parse_args()
    tasks = args.tasks or bank_tasks()
    seeds = list(range(args.seed0, args.seed0 + args.seeds))
    chunks = [seeds[i:i + args.chunk] for i in range(0, len(seeds), args.chunk)]
    jobs = [(t, g, ch, args.play, args.stride, args.images, args.play_steps)
            for t in tasks for g in args.grades if grade_spec(t, g) is not None for ch in chunks]
    print(f"{len(jobs)} jobs: {len(tasks)} tasks, grades {args.grades}, {len(seeds)} seeds -> {bank_dir()}", flush=True)
    tot = dict(scenes=0, planner_success=0, errors=0)
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.procs, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(_worker, jobs):
            for k in tot:
                tot[k] += r.get(k, 0)
            print(json.dumps({k: v for k, v in r.items() if k != "last_error"}), flush=True)
            if r.get("last_error"):
                print(r["last_error"], flush=True)
    print(f"done: {tot}")


if __name__ == "__main__":
    main()
