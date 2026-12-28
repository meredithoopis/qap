"""ZILOT (Rupf et al., 2024): zero-shot imitation by planning a goal-conditioned world model to
match a goal sequence with optimal transport. Week 4 baseline, oracle and naive goal mapping.

Model and planner: qap/week4/zilot_model.py (ported from martius-lab/zilot, ZILOT's settings).
Here: our data, observation / goal spaces, actions and the two goal mappings.

  observation  flattened object-centric state: 2 robot tokens (32) + 16 object slots x 24 + slot
               mask (16) + event bits (12) = 444
  goal space   per slot xyz (48) + open fraction (16) + event bits (12) = 76; "reached" for the
               in-order diagnostic: every moving slot within 5 cm and its open fraction within 0.25
  actions      one decision per K = 4 control steps (500-step budget = 125 decisions): joint-target
               change over the K steps relative to the current qpos, scaled per joint by the
               99.5th percentile of the data into [-1, 1], plus the gripper command mapped to
               [-1, 1]; executed by moving the targets linearly over the K steps, from the last
               commanded target (not from the qpos: see decode_action)
  training     reward-free: planner + play + graded episodes (held-out scenes excluded, as for
               d_theta / AWR), hindsight goals: 60% future (geometric, gamma 0.985, in decisions),
               20% next state, 20% random state; value_scale = 125 decisions. TD targets use the
               data's next action (see zilot_model.py: the original target collapsed on our data)
  goals        16 goal-space states, the first one being the start:
                 oracle  the IG motion planner run on the evaluation scene itself (outcome-blind,
                         cached); ZILOT's "oracle": the expert trajectory in the agent's goal space
                 naive   the human clip's perceived object tokens (week4/perception/tokens), used as
                         goals as they are: human slots matched to the scene's slots by category,
                         unmatched slots keep their reset pose, events 0 (no correction for scene or
                         embodiment)
  rollout      re-plan every decision; stop when the task's evaluate() reports success. Also
               records ZILOT's goal fraction (goals reached in order) and the clip used.

    python -m qap.week4.zilot train  [--steps 300000]
    python -m qap.week4.zilot diagnose                     # is the value a time-to-goal? run before rollout
    python -m qap.week4.zilot rollout --mapping oracle|naive --mode igsub|official [--procs 8]
Output: runs/zilot/model.pt ; week4/baselines/zilot_<mapping>/{igsub,official}.json (same format
as state ACT / DP); oracle goals cached in week4/baselines/zilot_oracle/goals/.
IG-Sub scenes are shared by several instance steps with different clips; naive uses the clip of
the first step (sorted) of a scene, so there is one rollout per scene as for the other baselines.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from qap.common.io import load_json, save_json
from qap.common.paths import episodes_dir, runs_dir, sub
from qap.state.schema import EVENT_TYPES, FLAG_INDEX, OBJ_DIM, ROBOT_DIM

K = 4                       # control steps per decision
NSLOT = 16
N_GOALS = 16
PROTOCOL = 2                # 1 (until 2026-12-28): targets ramped from the qpos, so the arm fell behind its actions
POS_TOL, OPEN_TOL = 0.05, 0.25
OPEN = FLAG_INDEX["open_frac"]
OBS_DIM = 2 * ROBOT_DIM + NSLOT * OBJ_DIM + NSLOT + len(EVENT_TYPES)
GOAL_DIM = NSLOT * 4 + len(EVENT_TYPES)
ACT_DIM = 16
GRIP = (7, 15)
JOINTS = [i for i in range(16) if i not in GRIP]


def out_dir(mapping: str) -> Path:
    return sub("week4", "baselines", f"zilot_{mapping}")


# --------------------------------------------------------------------------- spaces (torch, batched)

def obs_vec(robot, obj, mask, events):
    """robot [..., 2, 16], obj [..., 16, 24], mask [..., 16], events [..., E] -> [..., 444]"""
    lead = robot.shape[:-2]
    return torch.cat([robot.reshape(*lead, -1), obj.reshape(*lead, -1), mask.float(), events.float()], -1)


def goal_vec(obj, events):
    """obj [..., 16, 24], events [..., E] -> [..., 76]"""
    lead = obj.shape[:-2]
    return torch.cat([obj[..., :3].reshape(*lead, -1), obj[..., OPEN], events.float()], -1)


def pad_obj(obj: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    o = np.zeros((obj.shape[0], NSLOT, OBJ_DIM), np.float32) if obj.ndim == 3 else np.zeros((NSLOT, OBJ_DIM), np.float32)
    n = min(obj.shape[-2], NSLOT)
    o[..., :n, :] = obj[..., :n, :]
    m = np.zeros(NSLOT, bool)
    m[:n] = True
    return o, m


def reached(goal: np.ndarray, state_goal: np.ndarray, moving: np.ndarray) -> bool:
    """goal / state_goal [76]; moving [16] bool (slots compared)."""
    p = np.linalg.norm(goal[:48].reshape(NSLOT, 3) - state_goal[:48].reshape(NSLOT, 3), axis=1)
    o = np.abs(goal[48:64] - state_goal[48:64])
    return bool(np.all(p[moving] <= POS_TOL) and np.all(o[moving] <= OPEN_TOL))


# --------------------------------------------------------------------------- data

class Data:
    """(n_steps + 1)-long decision sequences with hindsight goals from an EpisodeStore (frame skip K)."""

    def __init__(self, store, n_steps: int, gamma: float, stats: Optional[Dict] = None):
        self.st, self.n, self.gamma = store, n_steps, gamma
        t_in, L = store.t_in, store.ep_len[store.ep_of]
        self.start = torch.nonzero(t_in + n_steps * K < L).squeeze(1)       # sequences inside the episode
        self.stats = stats or self._stats()
        self.scale = torch.tensor(self.stats["scale"])
        self.glo, self.ghi = torch.tensor(self.stats["grip_lo"]), torch.tensor(self.stats["grip_hi"])

    def _raw_delta(self, i):
        st = self.st
        # target at the last sub-step; the last state of an episode has no action: the final target (hold)
        final = st.ep_start[st.ep_of[i]] + st.ep_len[st.ep_of[i]] - 2
        a = st.action[torch.minimum(i + K - 1, final)].clone()
        q = self.st.robot[i]
        for arm in (0, 1):
            a[:, arm * 8: arm * 8 + 7] -= q[:, arm, :7]
        return a

    def _stats(self) -> Dict:
        i = self.start[torch.randint(len(self.start), (min(200_000, len(self.start)),))]
        d = self._raw_delta(i)
        scale = torch.quantile(d.abs(), 0.995, dim=0).clamp_min(1e-3)
        g = d[:, list(GRIP)]
        lo, hi = g.min(0).values, g.max(0).values
        hi = torch.where(hi - lo < 1e-6, lo + 1.0, hi)
        return dict(scale=scale.tolist(), grip_lo=lo.tolist(), grip_hi=hi.tolist())

    def norm_action(self, i):
        d = self._raw_delta(i)
        a = d / self.scale
        a[:, list(GRIP)] = 2 * (d[:, list(GRIP)] - self.glo) / (self.ghi - self.glo) - 1
        return a.clamp(-1, 1)

    def batch(self, B: int, device) -> Dict[str, torch.Tensor]:
        st = self.st
        i0 = self.start[torch.randint(len(self.start), (B,))]
        ep = st.ep_of[i0]
        last = st.ep_start[ep] + st.ep_len[ep] - 1
        idx = torch.stack([i0 + t * K for t in range(self.n + 1)])          # [T+1, B]
        flat = idx.reshape(-1)
        # one goal per time step, as in ZILOT's buffer: 20% next decision, 20% random state, 60%
        # geometric future (units of K), the first and last clamped to the episode end
        n, end = len(flat), last.repeat(self.n + 1)
        geo = torch.distributions.Geometric(probs=torch.full((n,), 1.0 - self.gamma)).sample().long() + 1
        u = torch.rand(n)
        gi = torch.minimum(torch.where(u < 0.2, flat + K, flat + geo * K), end)
        gi = torch.where(u >= 0.8, torch.randint(st.num_states, (n,)), gi)

        def gv(j):
            return goal_vec(st.obj[j].float(), st.events[j])

        obs = obs_vec(st.robot[flat], st.obj[flat].float(), st.mask[flat], st.events[flat]).view(self.n + 1, B, -1)
        ag = gv(flat).view(self.n + 1, B, -1)
        goal = gv(gi).view(self.n + 1, B, -1)
        done = ((ag[:-1] - goal[:-1]).abs().max(-1).values <= 1e-6)[..., None]
        next_done = ((ag[1:] - goal[:-1]).abs().max(-1).values <= 1e-6)[..., None]
        act = torch.stack([self.norm_action(idx[t]) for t in range(self.n + 1)])     # [T+1, B, A]
        return dict(obs=obs.to(device), ag=ag.to(device), goal=goal.to(device), done=done.to(device),
                    next_done=next_done.to(device), action=act.to(device))


def train(args) -> None:
    from qap.collect.heldout import heldout_tasks, keep_episode
    from qap.quasimetric.data import EpisodeStore, StoreConfig
    from qap.week4.zilot_model import Trainer, WorldModel, save_model

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    held = heldout_tasks()
    dirs = [d for d in (episodes_dir("mp"), episodes_dir("play"), episodes_dir("graded")) if d.exists()]
    store = EpisodeStore(dirs, StoreConfig(frame_skip=K, max_episodes=args.max_episodes, obj_dtype=args.obj_dtype),
                         keep=lambda m: keep_episode(m, held))
    run = runs_dir("zilot")
    path = run / "model.pt"
    ck = torch.load(str(path), map_location="cpu", weights_only=False) if path.exists() else None
    if ck and ck.get("td_action", "policy") != args.td_action:        # another training target: start afresh
        old = ck.get("td_action", "policy")
        for f in (path, run / "log.jsonl", run / "diagnose.json"):
            if f.exists():
                f.replace(f.with_name(f"{f.stem}_td_{old}{f.suffix}"))
        print(f"checkpoint with td_action={old} set aside; training from scratch", flush=True)
        ck = None
    data = Data(store, args.n_steps, args.gamma, stats=ck["stats"] if ck else None)
    model = WorldModel(OBS_DIM, GOAL_DIM, ACT_DIM, value_scale=args.budget // K).to(device)
    tr = Trainer(model, td_action=args.td_action)
    step0 = 0
    if ck:
        model.load_state_dict(ck["state_dict"])
        for k_, o in (("opt", tr.opt), ("pi_opt", tr.pi_opt), ("v_opt", tr.v_opt)):
            if k_ in ck:
                o.load_state_dict(ck[k_])
        step0 = int(ck.get("step", 0))
        print(f"resuming ZILOT training from step {step0}", flush=True)
    log = open(run / "log.jsonl", "a")
    t0 = time.time()
    print(f"zilot: {len(store.metas)} episodes, {store.num_states} states, {len(data.start)} sequences, "
          f"obs {OBS_DIM}, goal {GOAL_DIM}, value_scale {model.value_scale:.0f}, td_action {args.td_action}, "
          f"device {device}", flush=True)
    for step in range(step0 + 1, args.steps + 1):
        info = tr.update(data.batch(args.batch, device))
        if step % 1000 == 0 or step == step0 + 1:
            rec = dict(step=step, **{k_: round(v, 5) for k_, v in info.items()}, sec=round(time.time() - t0))
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
        if step % args.save_every == 0 or step == args.steps:
            save_model(path, model, dict(stats=data.stats, step=step, K=K, td_action=args.td_action, opt=tr.opt.state_dict(),
                                         pi_opt=tr.pi_opt.state_dict(), v_opt=tr.v_opt.state_dict()))
    print(f"done -> {path}")


@torch.no_grad()
def diagnose(args) -> None:
    """Does the trained value measure time? V, Vg and Q should be about -d for a goal that the episode
    itself first reaches d decisions later, and close to -value_scale for a random state of another
    task. If instead Q is far higher (nearer 0) at the policy's action than at the data's action, the
    policy exploits actions outside the data and the TD targets are too high."""
    from qap.collect.heldout import heldout_tasks, keep_episode
    from qap.quasimetric.data import EpisodeStore, StoreConfig
    from qap.week4.zilot_model import load_model

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    model, ck = load_model(runs_dir("zilot") / "model.pt", device)
    held = heldout_tasks()
    dirs = [d for d in (episodes_dir("mp"), episodes_dir("play"), episodes_dir("graded")) if d.exists()]
    st = EpisodeStore(dirs, StoreConfig(frame_skip=K, max_episodes=args.max_episodes, obj_dtype=args.obj_dtype),
                      keep=lambda m: keep_episode(m, held))
    data = Data(st, args.n_steps, args.gamma, stats=ck["stats"])
    end = (st.ep_start + st.ep_len - 1)[st.ep_of]
    task_ids = {t: j for j, t in enumerate(sorted({str(m.get("task")) for m in st.metas}))}
    task = torch.tensor([task_ids[str(m.get("task"))] for m in st.metas])[st.ep_of]

    def gv(j):
        return goal_vec(st.obj[j].float(), st.events[j])

    def row(name, i, g):
        z = model.encode(obs_vec(st.robot[i], st.obj[i].float(), st.mask[i], st.events[i]).to(device))
        zg, zag = model.encode_goal(gv(g).to(device)), model.encode_goal(gv(i).to(device))
        a = data.norm_action(i).to(device)
        mu = model.pi(z, zg)[0]
        q = {k: model.Q(z, x, zg, return_type="avg").mean().item() for k, x in (("data", a), ("pi", mu))}
        rec = dict(goal=name, n=len(i), V=model.V(z, zg).mean().item(), Vg=model.Vg(zag, zg).mean().item(),
                   Q_data_action=q["data"], Q_policy_action=q["pi"], data_abs_action=a.abs().mean().item(),
                   policy_abs_action=mu.abs().mean().item(), policy_saturated=(mu.abs() > 0.95).float().mean().item())
        print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in rec.items()}), flush=True)
        return rec

    print(f"step {ck.get('step')}, td_action {ck.get('td_action', 'policy')} (with 'data' the policy is "
          f"untrained: ignore the policy columns), {len(task_ids)} tasks, value_scale {model.value_scale:.0f}", flush=True)
    rows, N = [], 4096
    for d in (1, 2, 4, 8, 16, 32, 64):
        i = data.start[torch.randint(len(data.start), (N * 16,))]
        i = i[i + d * K <= end[i]]
        g = i + d * K
        # the goal is new at decision d: an object moved > 1 mm (or an event fired) in the last one
        new = ((gv(g) - gv(g - K)).abs().max(-1).values > 1e-3) & ((gv(g) - gv(i)).abs().max(-1).values > 1e-3)
        i, g = i[new][:N], g[new][:N]
        if len(i) >= 32:
            rows.append(row(f"own episode, {d} decisions ahead", i, g))
    i = data.start[torch.randint(len(data.start), (N,))]
    g = torch.randint(st.num_states, (N,))
    for name, keep in (("random state, another task", task[i] != task[g]),
                       ("random state, same task, another episode", (task[i] == task[g]) & (st.ep_of[i] != st.ep_of[g]))):
        if int(keep.sum()) >= 32:
            rows.append(row(name, i[keep], g[keep]))
    done = torch.cat([data.batch(256, "cpu")["done"].float().flatten() for _ in range(8)]).mean().item()
    print(f"share of training goals already reached at s_t (exact match): {done:.3f}")
    save_json(dict(step=ck.get("step"), rows=rows, done_share=done), runs_dir("zilot") / "diagnose.json")


# --------------------------------------------------------------------------- goals

def subsample(n: int, k: int = N_GOALS) -> np.ndarray:
    return np.round(np.linspace(0, n - 1, min(k, n))).astype(np.int64)


def oracle_goals(rec, solve, task: str, grade: str, seed: int) -> Dict:
    """Goal-space trajectory of the IG planner run on this scene (cached)."""
    from qap.common.timeout import time_limit, trial_timeout

    p = out_dir("oracle") / "goals" / task / grade / f"s{seed}.npz"
    if p.exists():
        with np.load(p) as z:
            return dict(goals=z["goals"], planner_success=bool(z["planner_success"]))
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
    if not arr or arr["obj"].shape[0] < 2:
        raise RuntimeError("the planner produced no trajectory for the oracle goals")
    obj, _ = pad_obj(arr["obj"].astype(np.float32))
    k = subsample(obj.shape[0])
    g = goal_vec(torch.from_numpy(obj[k]), torch.from_numpy(arr["events"][k].astype(np.float32))).numpy()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.stem}.{os.getpid()}.npz")          # another process may be reading this scene
    np.savez_compressed(tmp, goals=g, planner_success=ok)
    os.replace(tmp, p)
    return dict(goals=g, planner_success=ok)


def naive_goals(clip: str, scene_cat: np.ndarray, s0_obj: np.ndarray) -> np.ndarray:
    """Perceived human tokens as goals; human slots matched to scene slots by category."""
    from qap.perception.common import perc_dir

    with np.load(perc_dir() / "tokens" / f"{clip}.npz") as z:
        hobj, hcat = z["obj"].astype(np.float32), z["cat"].astype(np.int64)
    k = subsample(hobj.shape[0])
    obj = np.repeat(s0_obj[None], len(k), 0)                 # unmatched slots keep their reset pose
    used = set()
    for j, c in enumerate(scene_cat[:NSLOT]):
        cand = [i for i in range(len(hcat)) if hcat[i] == c and i not in used and np.abs(hobj[:, i, :3]).sum() > 0]
        if cand:
            used.add(cand[0])
            obj[:, j] = hobj[k, cand[0]]
    return goal_vec(torch.from_numpy(obj), torch.zeros(len(k), len(EVENT_TYPES))).numpy()


# --------------------------------------------------------------------------- actions in the simulator

def encode_action(target: np.ndarray, q: np.ndarray, stats: Dict) -> np.ndarray:
    """Joint targets [16] of a decision's last control step, seen from qpos q [2, 7] -> normalised action
    before clipping (what Data.norm_action does for the training data)."""
    a = np.asarray(target, np.float32).copy()
    for arm in (0, 1):
        a[arm * 8: arm * 8 + 7] -= q[arm]
    a /= np.asarray(stats["scale"], np.float32)
    glo, ghi = np.asarray(stats["grip_lo"], np.float32), np.asarray(stats["grip_hi"], np.float32)
    a[list(GRIP)] = 2 * (np.asarray(target, np.float32)[list(GRIP)] - glo) / (ghi - glo) - 1
    return a


def arm_std(std: float) -> Dict:
    """Planner options: iCEM's initial sampling std of the arm joints (ZILOT: 0.5); the grippers keep 0.5."""
    return dict(init_std=[0.5 if i in GRIP else float(std) for i in range(ACT_DIM)])


def decode_action(a: np.ndarray, q: np.ndarray, prev: Optional[np.ndarray], stats: Dict) -> np.ndarray:
    """Normalised action [16] of one decision, seen from qpos q [2, 7] -> joint targets [K, 16].
    The last target is q + the action, as in the training data. The ramp starts at the previous
    commanded target prev [16] (None: at q, after a reset). The arm lags behind its target, so a ramp
    from q would restart behind it at every decision and move the arm less than the same action did in
    the data."""
    d = np.clip(a, -1, 1) * np.asarray(stats["scale"], np.float32)
    glo, ghi = np.asarray(stats["grip_lo"], np.float32), np.asarray(stats["grip_hi"], np.float32)
    g = glo + (np.clip(a[list(GRIP)], -1, 1) + 1) / 2 * (ghi - glo)
    tgt = np.empty((K, 16), np.float32)
    for j in range(1, K + 1):
        for arm in (0, 1):
            r = slice(arm * 8, arm * 8 + 7)
            p = q[arm] if prev is None else prev[r]
            tgt[j - 1, r] = p + j / K * (q[arm] + d[r] - p)
            tgt[j - 1, arm * 8 + 7] = g[arm]
    return tgt


def moving_slots(goals: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """[16] bool: slots that move more than 2 cm along the goals (all slots of the scene if none does)."""
    p = goals[:, :48].reshape(len(goals), NSLOT, 3)
    mv = (np.linalg.norm(p - p[:1], axis=2).max(0) > 0.02) & mask
    return mv if mv.any() else mask


# --------------------------------------------------------------------------- rollouts

def rollout_scene(model, stats, make, task: str, grade: str, seeds: List[int], mapping: str, clips: Dict,
                  budget: int, device, planner_kw: Optional[Dict] = None) -> Dict:
    from qap.state.categories import CategoryVocab
    from qap.state.recorder import StateRecorder
    from qap.week4.zilot_model import ZILOTPlanner

    env, level, solve = make()
    rec = StateRecorder(env, task=task, level=level)
    vocab = CategoryVocab()
    planner = ZILOTPlanner(model, **(planner_kw or {}))
    keys = [f"panda_wristcam-{i}" for i in (0, 1)]
    out = {}
    for seed in seeds:
        try:
            extra = {}
            if mapping == "oracle":
                og = oracle_goals(rec, solve, task, grade, seed)
                goals, extra["planner_success"] = og["goals"], og["planner_success"]
            rec.reset(seed=seed)
            cat = np.array([vocab.id(s.category) for s in rec.ex.slots], np.int64)

            def state():
                s = rec.ex.extract(rec.last_info)
                o, m = pad_obj(s["obj"].astype(np.float32))
                return s["robot"].astype(np.float32), o, m, s["events"].astype(np.float32)

            robot, o, m, ev = state()
            if mapping == "naive":
                goals = naive_goals(clips[seed], cat, o)
                extra["clip"] = clips[seed]
            gt = torch.as_tensor(goals, dtype=torch.float32, device=device)
            planner.reset(gt)
            moving = moving_slots(goals, m)
            gptr, ok, t = 0, False, 0
            # the start counts too: an object that falls or rolls right after the reset leaves the first
            # goal before the first decision ends, and the in-order count would stay at 0
            sg = goal_vec(torch.from_numpy(o), torch.from_numpy(ev)).numpy()
            while gptr < len(goals) and reached(goals[gptr], sg, moving):
                gptr += 1
            prev = None                                    # last commanded target
            p0, obj_move = None, 0.0                       # largest object motion (m) after the first decision
            while t < budget and not ok:
                ob = obs_vec(*(torch.as_tensor(x)[None] for x in (robot, o, m, ev)))[0].to(device)
                a = planner.act(ob).cpu().numpy()
                for tgt in decode_action(a, robot[:, :7], prev, stats):
                    prev = tgt
                    rec.step({keys[0]: tgt[:8], keys[1]: tgt[8:]})
                    t += 1
                    if bool(rec.unwrapped.evaluate()["success"].reshape(-1)[0].item()):
                        ok = True
                        break
                    if t >= budget:
                        break
                robot, o, m, ev = state()
                p0 = o[moving, :3].copy() if p0 is None else p0
                obj_move = max(obj_move, float(np.linalg.norm(o[moving, :3] - p0, axis=1).max()))
                sg = goal_vec(torch.from_numpy(o), torch.from_numpy(ev)).numpy()
                while gptr < len(goals) and reached(goals[gptr], sg, moving):
                    gptr += 1
            rec.flush(Path("."), {}, save=False)
            out[seed] = dict(success=ok, steps=t, goal_frac=gptr / len(goals), obj_move=obj_move, **extra)
        except Exception as e:
            out[seed] = dict(error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc(limit=3))
            try:
                rec.flush(Path("."), {}, save=False)
            except Exception:
                pass
    env.close()
    return out


def _job(job):
    mapping, mode, task, where, seeds, clips, budget, device, std, model_file = job
    from qap.common.envs import make_env, mp_solution
    from qap.scenes.graded import make_graded_env
    from qap.week4.zilot_model import load_model

    model, ck = load_model(runs_dir("zilot") / model_file, device)
    if mode == "igsub":
        def make():
            env, solve, spec = make_graded_env(task, where)
            return env, str(spec["level"]), solve
    else:
        def make():
            return make_env(task, where), where, mp_solution(task, where)
    try:
        r = rollout_scene(model, ck["stats"], make, task, where, seeds, mapping, clips, budget, device,
                          planner_kw=arm_std(std))
        for v in r.values():
            v.update(protocol=PROTOCOL, arm_std=std, model_step=int(ck["step"]))
    except Exception as e:
        r = {s: dict(error=f"{type(e).__name__}: {e}") for s in seeds}
    return mode, task, where, r


def igsub_scene_clips(splits) -> Dict[str, Dict[int, str]]:
    """(task/grade) -> {seed: clip of the first (sorted) instance step of that scene}."""
    from qap.perception.common import clip_of_step

    out = defaultdict(dict)
    for s in splits:
        p = sub("week3") / f"instances_{s}.json"
        for x in sorted(load_json(p) if p.exists() else [], key=lambda x: str(x.get("id", ""))):
            for st in x["steps"]:
                tg = f"{st['task']}/{st['grade']}"
                if int(st["seed"]) not in out[tg]:
                    out[tg][int(st["seed"])] = clip_of_step(st)
    return dict(out)


def set_aside(done: Dict, args, out_p: Path) -> Dict:
    """Results of another protocol, sampling std or model go to <mode>_old.json; returns the ones to keep."""
    def same(v) -> bool:
        return all(e.get("protocol") == PROTOCOL and e.get("arm_std") == args.arm_std
                   and e.get("model_step") == args.model_step
                   for e in v.get("episodes", [v]) if "error" not in e)

    old = {k: v for k, v in done.items() if not same(v)}
    if old:
        old_p = out_p.with_name(f"{out_p.stem}_old.json")
        prev = load_json(old_p) if old_p.exists() else []
        save_json([*prev, old], old_p)
        done = {k: v for k, v in done.items() if k not in old}
        save_json(done, out_p)
        print(f"{len(old)} earlier results (other protocol / arm std / model) moved to {old_p}", flush=True)
    return done


def rollout(args) -> None:
    from qap.week4.state_bc import official_envs

    if args.mapping == "naive" and args.mode == "official":
        raise SystemExit("naive goals need perceived tokens of the human clip: IG-Sub only")
    ck = torch.load(str(runs_dir("zilot") / args.model), map_location="cpu", weights_only=False)
    args.model_step = int(ck["step"])
    del ck
    print(f"model {args.model}, trained for {args.model_step} steps", flush=True)
    out_p = out_dir(args.mapping) / f"{args.mode}.json"
    done = set_aside(load_json(out_p) if out_p.exists() else {}, args, out_p)
    jobs = []
    if args.mode == "igsub":
        for tg, sc in sorted(igsub_scene_clips(tuple(args.splits)).items()):
            task, grade = tg.split("/")
            todo = [s for s in sorted(sc) if "success" not in done.get(f"{tg}/s{s}", {})]
            for i in range(0, len(todo), args.chunk):
                part = todo[i:i + args.chunk]
                jobs.append((args.mapping, "igsub", task, grade, part, {s: sc[s] for s in part}, args.budget, args.device,
                             args.arm_std, args.model))
    else:
        for split, level, task, env_id in official_envs(args.lists):
            if env_id in done and not any("error" in e for e in done[env_id]["episodes"]):
                continue
            jobs.append((args.mapping, "official", task, level,
                         list(range(args.official_seed0, args.official_seed0 + args.episodes)), {}, args.budget,
                         args.device, args.arm_std, args.model))
    print(f"zilot-{args.mapping} {args.mode}: {len(jobs)} jobs, arm std {args.arm_std}", flush=True)
    ctx = mp.get_context("spawn")
    t0 = time.time()
    with ctx.Pool(args.procs, maxtasksperchild=1) as pool:
        for mode, task, where, r in pool.imap_unordered(_job, jobs):
            if mode == "igsub":
                for s, v in r.items():
                    done[f"{task}/{where}/s{s}"] = v
            else:
                env_id = next(e for _, lv, t, e in official_envs(args.lists) if t == task and lv == where)
                done[env_id] = dict(episodes=[dict(seed=s, **v) for s, v in r.items()],
                                    success=float(np.mean([v.get("success", False) for v in r.values()])))
            save_json(done, out_p)
            ok = [v.get("success", False) for v in r.values()]
            gf = [v["goal_frac"] for v in r.values() if "goal_frac" in v]
            err = [v["error"] for v in r.values() if "error" in v]
            print(f"  {task} {where}: {sum(ok)}/{len(ok)} success, goal_frac {np.mean(gf) if gf else float('nan'):.2f}"
                  f"{', error: ' + err[0] if err else ''}, {(time.time() - t0) / 60:.0f} min", flush=True)
    print(f"-> {out_p}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["train", "diagnose", "rollout"])
    ap.add_argument("--steps", type=int, default=300_000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--n-steps", type=int, default=3)
    ap.add_argument("--gamma", type=float, default=0.985,
                    help="geometric future-goal offset, in decisions (ZILOT: 0.975 at episode length 50, 0.99 at 200)")
    ap.add_argument("--td-action", choices=["data", "policy"], default="data",
                    help="next action in the TD target: the data's (ours) or the policy's (ZILOT's original)")
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--obj-dtype", default="float32", help="float16 halves the store's memory")
    ap.add_argument("--save-every", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mapping", choices=["oracle", "naive"], default="oracle")
    ap.add_argument("--mode", choices=["igsub", "official"], default="igsub")
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--lists", nargs="+", default=["seen_5tasks_env_list.txt", "unseen_5tasks_env_list.txt"])
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--official-seed0", type=int, default=20000)
    ap.add_argument("--budget", type=int, default=500, help="control steps (value_scale = budget / K decisions)")
    ap.add_argument("--arm-std", type=float, default=0.5,
                    help="iCEM's initial sampling std of the arm joints (ZILOT: 0.5); choose it with zilot_check on val")
    ap.add_argument("--model", default="model.pt", help="rollout: checkpoint file in runs/zilot/")
    ap.add_argument("--chunk", type=int, default=4)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    {"train": train, "diagnose": diagnose, "rollout": rollout}[args.cmd](args)


if __name__ == "__main__":
    main()
