"""Run IG's video-conditioned baselines (ACT/DINOv2, DP/DINOv2, XSkill) in IG-Sub graded scenes.

IG's own eval scripts are used unchanged (checkpoint loading, human-video conditioning through
HumanVideoSimEvaluateProcessor, action decoding, success = success_once); this shim only changes
WHICH scene each episode runs in. Per (task, grade) group a child process:
  * replaces the module's load_eval_config with one entry per scene, num_episodes = 1. The id is
    IG's level-prefixed one (L3_TwoRobotX-v1), NOT the gym id: IG's processor looks up both the human
    video and the action/state normalisation statistics with it;
  * disables IG's resume logic (several scenes share one env id);
  * replaces make_eval_envs_with_level: QAP's level flags + the grade's asset remap (but, as in all
    IG evaluators, the arms are not swapped in the mirrored L2 scenes), shader from
    --shader (rt-fast needs OptiX), and a first wrapper that resets at the scene's seed and parks
    the G4-hidden objects (the same scene QAP's executor and the planner run);
  * wraps evaluate_single_env to record success per scene.
One process per group because the asset remaps are process-global monkeypatches.
The conditioning video is whatever IG's processor samples for the task (IG protocol), not the
specific clip of a multi-step step.

    python -m qap.week4.ig_graded --write-configs       # IG eval dataset configs for the IG-Sub tasks
    python -m qap.week4.ig_graded --method act|dp|xskill|rhyme [--shader default] -- <IG eval args>
      IG eval args: everything the IG script needs except --eval-config/--num-episodes/--num-envs/
      --output-dir (e.g. --checkpoint ... --input-mode ... --human-root ... --sim-root ...).
    python -m qap.week4.ig_graded --method ... --official [--shader default] -- <all IG eval args>
      IG's evaluator on its own lists, unchanged except the shader (ACT hardcodes rt-fast).
Output: week4/baselines/ig_<method>/igsub.json   {"task/grade/sSEED": {success, ...}}
"""

from __future__ import annotations

import argparse
import faulthandler
import importlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from collections import deque
from functools import partial
from pathlib import Path
from typing import Dict, List

from qap.common.io import load_json, save_json
from qap.common.paths import REPO_ROOT, sub

MODULES = {
    "act": "examples.baselines.act.eval_act_imitator",
    "dp": "examples.baselines.diffusion_policy.eval_dp_imitator",
    "xskill": REPO_ROOT / "examples" / "baselines" / "xskill" / "scripts" / "eval_xskill.py",
    # RHyME's policy is an XSkill stage-2 policy (trained on retrieved pairs): same evaluator
    "rhyme": REPO_ROOT / "examples" / "baselines" / "xskill" / "scripts" / "eval_xskill.py",
}


# Bump when a fix changes what an episode measures: entries with another value are set aside and redone.
#   2: IG's level-prefixed ids (before: gym ids, so L0/L2 scenes used the L3 statistics and L3 scenes
#      failed), arms unswapped in L2 scenes
PROTOCOL = 2
SCENE_TIMEOUT = int(os.environ.get("IG_SCENE_TIMEOUT", 900))   # seconds per episode (XSkill needs ~100)


def watchdog(seconds: int) -> None:
    """(Re)start the freeze timer: when it runs out, print every thread's stack and exit with code 1.
    It runs in a C thread, so it also fires when a simulator or driver call never returns."""
    faulthandler.dump_traceback_later(seconds, exit=True)


def out_path(method: str) -> Path:
    return sub("week4", "baselines", f"ig_{method}") / "igsub.json"


def load_module(method: str):
    sys.path.insert(0, str(REPO_ROOT))
    m = MODULES[method]
    if isinstance(m, Path):
        sys.path.insert(0, str(REPO_ROOT / "examples" / "baselines" / "xskill"))
        spec = importlib.util.spec_from_file_location("eval_xskill", m)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["eval_xskill"] = mod
        spec.loader.exec_module(mod)
        return mod
    return importlib.import_module(m)


def graded_reset_wrapper():
    from qap.scenes.graded import HideActors

    class GradedReset(HideActors):
        """Reset at a fixed seed (the scene), then park the hidden objects and refresh obs."""

        def __init__(self, env, seed: int, names: List[str]):
            super().__init__(env, names)
            self.fixed_seed = int(seed)

        def reset(self, **kwargs):
            kwargs["seed"] = self.fixed_seed
            obs, info = self.env.reset(**kwargs)
            if self.names:
                self._park()
                u = self.env.unwrapped
                try:
                    obs = u.get_obs(u.get_info())
                except TypeError:
                    obs = u.get_obs()
            return obs, info

    return GradedReset


def child(args, passthrough: List[str]) -> None:
    from qap.common.envs import set_level_flags
    from qap.common.tasks import dataset_id, env_id_for
    from qap.scenes.graded import install_asset_remap, resolve_hide
    from qap.scenes.graded_specs import grade_spec

    watchdog(2 * SCENE_TIMEOUT)                     # loading the model and the data
    task, grade = args.group.split("/")
    seeds = [int(s) for s in args.seeds.split(",")]
    spec = grade_spec(task, grade)
    level = str(spec["level"])
    env_id = env_id_for(task, level)                # gym id, only for building the env
    ig_id = dataset_id(task, level)                 # id for IG's processor (videos, statistics)
    hide = resolve_hide(task, spec["hide"]) if spec.get("hide") else []
    GradedReset = graded_reset_wrapper()
    mod = load_module(args.method)
    queue, cur, state = deque(seeds), {}, dict(remap=False)
    res_p = out_path(args.method)

    def load_eval_config(_path):
        return {"eval_name": f"igsub_{task}_{grade}", "environments": [{"env_id": ig_id} for _ in seeds]}

    def make_eval_envs_with_level(base_env_name, level, num_envs, sim_backend, env_kwargs, other_kwargs,
                                  video_dir, wrappers, **_ignored):
        # Same scene as QAP's executors: L3 is a separate env class with the legacy L3 switch off, so
        # clear IG's env vars and set QAP's flags. mirror_robot_pose=False is IG's protocol: in L2
        # scenes the objects are mirrored but each arm keeps the side it has in the training data.
        mod.set_l_level("L0")
        set_level_flags(str(spec["level"]), mirror_robot_pose=False)
        if spec.get("remap") and not state["remap"]:
            install_asset_remap(task, str(spec["level"]), spec["remap"])
            state["remap"] = True
        ekw = {k: v for k, v in env_kwargs.items() if k != "l_level"}
        ekw["sensor_configs"] = dict(shader_pack=args.shader)
        ekw["human_render_camera_configs"] = dict(shader_pack=args.shader)
        w = [partial(GradedReset, seed=cur["seed"], names=hide)] + list(wrappers)
        return mod.make_eval_envs(env_id, num_envs, sim_backend, ekw, other_kwargs,
                                  video_dir=video_dir if args.videos else None, wrappers=w, l_level=None)

    orig_single = mod.evaluate_single_env

    def evaluate_single_env(*a, **kw):
        seed = queue.popleft()
        cur["seed"] = seed
        watchdog(SCENE_TIMEOUT)
        t0 = time.time()
        try:
            r = orig_single(*a, **kw)
        except Exception as e:                       # keep going with the next scene
            r = dict(status="error", error=f"{type(e).__name__}: {e}")
        rec = dict(status=r.get("status"), sec=round(time.time() - t0, 1), protocol=PROTOCOL)
        if r.get("status") == "success":
            rec.update(success=bool((r.get("success_once_mean") or 0.0) > 0.5),
                       success_at_end=bool((r.get("success_at_end_mean") or 0.0) > 0.5))
        else:
            rec["error"] = str(r.get("error", r.get("status")))[:500]
        done = load_json(res_p) if res_p.exists() else {}
        done[f"{task}/{grade}/s{seed}"] = rec
        save_json(done, res_p)
        print(f"[igsub] {task}/{grade}/s{seed}: {json.dumps(rec)}", flush=True)
        return r

    mod.load_eval_config = load_eval_config
    mod.load_existing_results = lambda *a, **k: {}
    mod.is_env_already_evaluated = lambda *a, **k: False
    mod.make_eval_envs_with_level = make_eval_envs_with_level
    mod.evaluate_single_env = evaluate_single_env
    raw = sub("week4", "baselines", f"ig_{args.method}", "raw")
    sys.argv = [str(MODULES[args.method])] + passthrough + [
        "--eval-config", f"igsub_{task}_{grade}.txt", "--num-episodes", "1", "--num-envs", "1",
        "--output-dir", str(raw)]
    mod.main()
    faulthandler.cancel_dump_traceback_later()


def official(args, passthrough: List[str]) -> None:
    """IG's evaluator unchanged (official env lists, its own resume and output), except the shader:
    eval_act_imitator hardcodes rt-fast, which needs OptiX."""
    mod = load_module(args.method)
    orig = mod.make_eval_envs_with_level

    def make_eval_envs_with_level(*a, **kw):
        ekw = dict(kw["env_kwargs"])
        ekw["sensor_configs"] = dict(shader_pack=args.shader)
        ekw["human_render_camera_configs"] = dict(shader_pack=args.shader)
        kw["env_kwargs"] = ekw
        if not args.videos:
            kw["video_dir"] = None
        return orig(*a, **kw)

    orig_single = mod.evaluate_single_env

    def evaluate_single_env(*a, **kw):               # one env id = --num-episodes (10) episodes
        watchdog(10 * SCENE_TIMEOUT)
        return orig_single(*a, **kw)

    mod.make_eval_envs_with_level = make_eval_envs_with_level
    mod.evaluate_single_env = evaluate_single_env
    sys.argv = [str(MODULES[args.method])] + passthrough
    mod.main()
    faulthandler.cancel_dump_traceback_later()


def set_aside_old(res_p: Path) -> None:
    """Move entries of an earlier protocol to igsub_old.json, so they are redone and never tabulated."""
    done = load_json(res_p) if res_p.exists() else {}
    old = {k: v for k, v in done.items() if v.get("protocol") != PROTOCOL}
    if old:
        old_p = res_p.with_name("igsub_old.json")
        save_json({**(load_json(old_p) if old_p.exists() else {}), **old}, old_p)
        save_json({k: v for k, v in done.items() if k not in old}, res_p)
        print(f"{len(old)} scenes from an earlier protocol moved to {old_p}; they will be rerun", flush=True)


def parent(args, passthrough: List[str]) -> None:
    from qap.week4.state_bc import igsub_scenes

    res_p = out_path(args.method)
    set_aside_old(res_p)
    groups: Dict[str, List[int]] = {}
    for tg, seeds in sorted(igsub_scenes().items()):
        done = load_json(res_p) if res_p.exists() else {}
        todo = [s for s in seeds if f"{tg}/s{s}" not in done
                or (args.retry_errors and "success" not in done[f"{tg}/s{s}"])]
        if todo:
            groups[tg] = todo
    n = sum(len(v) for v in groups.values())
    print(f"ig_{args.method}: {len(groups)} (task, grade) groups, {n} scenes to run", flush=True)
    skipped = 0                                      # groups in a row that finished no scene
    for i, (tg, seeds) in enumerate(groups.items()):
        stalls = 0
        while seeds and stalls < 2:
            cmd = [sys.executable, "-m", "qap.week4.ig_graded", "--method", args.method, "--shader", args.shader,
                   "--group", tg, "--seeds", ",".join(map(str, seeds))] + (["--videos"] if args.videos else []) \
                + ["--"] + passthrough
            print(f"[{i + 1}/{len(groups)}] {tg}: {len(seeds)} scenes", flush=True)
            rc = subprocess.call(cmd, cwd=str(REPO_ROOT))
            if rc == 0:
                break
            done = load_json(res_p) if res_p.exists() else {}
            left = [s for s in seeds if f"{tg}/s{s}" not in done]
            stalls = stalls + 1 if len(left) == len(seeds) else 0
            seeds = left
            print(f"  {tg}: child exited {rc} (crash or freeze), {len(left)} scenes left", flush=True)
        skipped = skipped + 1 if stalls >= 2 else 0
        if skipped >= 2:
            raise SystemExit("two groups in a row finished no scene: see the stack above. Finished scenes are "
                             "saved; resubmit to continue (another GPU or node may help)")
    done = load_json(res_p) if res_p.exists() else {}
    ok = [v.get("success") for v in done.values() if "success" in v]
    print(f"-> {res_p}: {len(done)} scenes, {sum(ok)}/{len(ok)} successes, "
          f"{len(done) - len(ok)} errors")


def write_configs() -> None:
    """IG eval dataset configs covering the IG-Sub tasks (human videos for conditioning, sim
    datasets for the per-dataset normalisation stats), in IG's exp_configs format."""
    from qap.common.tasks import dataset_id, human_id
    from qap.week4.state_bc import igsub_scenes

    tasks = sorted({tg.split("/")[0] for tg in igsub_scenes()})
    if not tasks:
        raise SystemExit("no multi-step instances: run Week 3 compose first")
    d = sub("week4", "baselines", "ig_configs")
    human = [dict(repo_id=h, root=h, train="0:50", test="") for h in dict.fromkeys(human_id(t) for t in tasks) if h]
    sim = [dict(repo_id=dataset_id(t, lv), root=dataset_id(t, lv), train="0:50", test="")
           for t in tasks for lv in ("L0", "L1", "L2", "L3")]
    save_json(human, d / "human_igsub.json")
    save_json(sim, d / "sim_igsub.json")
    print(f"{len(tasks)} tasks -> {d}/human_igsub.json, {d}/sim_igsub.json")


def main() -> None:
    argv = sys.argv[1:]
    passthrough: List[str] = []
    if "--" in argv:
        k = argv.index("--")
        argv, passthrough = argv[:k], argv[k + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-configs", action="store_true", help="only write the IG-Sub eval dataset configs")
    ap.add_argument("--method", choices=list(MODULES), default=None)
    ap.add_argument("--shader", default="default")
    ap.add_argument("--videos", action="store_true", help="record IG's rollout videos (slow)")
    ap.add_argument("--retry-errors", action="store_true")
    ap.add_argument("--official", action="store_true",
                    help="run IG's evaluator as is (pass --eval-config etc.) with only the shader replaced")
    ap.add_argument("--group", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--seeds", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.write_configs:
        write_configs()
        return
    if args.method is None:
        ap.error("--method is required")
    if args.official:
        official(args, passthrough)
    elif args.group:
        child(args, passthrough)
    else:
        parent(args, passthrough)


if __name__ == "__main__":
    main()
