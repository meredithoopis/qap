"""State-based ACT and Diffusion Policy on QAP's object tokens (Week 4 baseline).

They see the same object-centric states as QAP, which removes the state-access confound of the
IG video baselines (those see RGB). Conditioning: the demonstration as K = 4 key states
(start, 1/3, 2/3, end) of a planner episode of the same task at L0 (the oracle tier's analogue of
a human clip). Training data: successful planner episodes (episodes/mp + episodes/graded, minus
the held-out G2-G4 / L3 scenes of calibration and test tasks, as for d_theta and AWR); the
demonstration of a sample is another L0 episode of the same task.
  act  CVAE action-chunk transformer (Zhao et al., 2023): chunk 16, latent 32, KL weight 10
  dp   1D conditional UNet (IG's ConditionalUnet1D) with DDPM training (100 steps), DDIM (10) at test
Actions: joint deltas relative to the qpos at the query (scaled by 0.05 rad) + gripper, both arms;
a chunk is queried every --exec-horizon steps. They never abstain.

    python -m qap.week4.state_bc train   --kind act|dp [--steps 100000]
    python -m qap.week4.state_bc rollout --kind act|dp --mode igsub|official [--procs 15]
    python -m qap.week4.state_bc rollout --kind act|dp --mode igsub --splits calib   # executor choice
Output: runs/state_<kind>/policy.pt ; week4/baselines/state_<kind>/{igsub,official}.json
(igsub.json holds one rollout per scene; the table also uses it as an executor for every
labelling method: the method's labels decide which steps run, this rollout decides their outcome.
A task without a recorded planner episode gets its demonstration from a planner run on seeds
19000-19009.)
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from qap.common.io import iter_episode_files, load_json, save_json
from qap.common.paths import episodes_dir, runs_dir, sub

ACT_DIM, H, K_DEMO = 16, 16, 4
DELTA = 0.05


def out_dir(kind: str) -> Path:
    return sub("week4", "baselines", f"state_{kind}")


def to_delta(actions: torch.Tensor, qpos: torch.Tensor) -> torch.Tensor:
    """actions [B, H, 16] absolute targets, qpos [B, 2, 16] robot tokens -> normalised deltas."""
    a = actions.clone()
    for arm in (0, 1):
        a[..., arm * 8: arm * 8 + 7] = (actions[..., arm * 8: arm * 8 + 7] - qpos[:, None, arm, :7]) / DELTA
    return a


def from_delta(d: torch.Tensor, qpos: torch.Tensor) -> torch.Tensor:
    a = d.clone()
    for arm in (0, 1):
        a[..., arm * 8: arm * 8 + 7] = d[..., arm * 8: arm * 8 + 7] * DELTA + qpos[:, None, arm, :7]
        a[..., arm * 8 + 7] = torch.where(d[..., arm * 8 + 7] >= 0, 1.0, -1.0)
    return a


# --------------------------------------------------------------------- models
class Backbone(nn.Module):
    def __init__(self, n_cat: int, emb: int = 256, k: int = K_DEMO):
        super().__init__()
        from qap.quasimetric.encoder import EncoderConfig, ObjectTokenEncoder
        self.enc = ObjectTokenEncoder(EncoderConfig(num_categories=n_cat, d_model=256, n_layers=4, out_dim=emb))
        self.emb, self.k = emb, k

    def forward(self, s, demo):
        """s: state batch [B]; demo: conditioning states [B * k] -> (z_s [B, E], z_demo [B, k, E])."""
        zs = self.enc(s)
        zd = self.enc(demo).view(zs.shape[0], self.k, -1)
        return zs, zd


class StateACT(nn.Module):
    def __init__(self, n_cat: int, emb: int = 256, latent: int = 32, kl: float = 10.0, k: int = K_DEMO):
        super().__init__()
        self.cfg = dict(kind="act", n_cat=n_cat, emb=emb, latent=latent, kl=kl, k=k)
        self.bb = Backbone(n_cat, emb, k)
        self.act_in = nn.Linear(ACT_DIM, emb)
        self.pos = nn.Parameter(torch.randn(H + 2, emb) * 0.02)
        enc = nn.TransformerEncoderLayer(emb, 8, 4 * emb, 0.0, batch_first=True, norm_first=True)
        self.cvae = nn.TransformerEncoder(enc, 2, enable_nested_tensor=False)
        self.to_lat = nn.Linear(emb, 2 * latent)
        self.lat_in = nn.Linear(latent, emb)
        mem = nn.TransformerEncoderLayer(emb, 8, 4 * emb, 0.0, batch_first=True, norm_first=True)
        self.mem = nn.TransformerEncoder(mem, 2, enable_nested_tensor=False)
        dec = nn.TransformerDecoderLayer(emb, 8, 4 * emb, 0.0, batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(dec, 4)
        self.queries = nn.Parameter(torch.randn(H, emb) * 0.02)
        self.head = nn.Linear(emb, ACT_DIM)
        self.latent = latent

    def _decode(self, zs, zd, z):
        m = self.mem(torch.cat([zs[:, None], zd, self.lat_in(z)[:, None]], 1))
        return self.head(self.dec(self.queries[None].expand(zs.shape[0], -1, -1), m))

    def loss(self, s, demo, target):
        zs, zd = self.bb(s, demo)
        B = zs.shape[0]
        x = torch.cat([torch.zeros(B, 1, zs.shape[1], device=zs.device), zs[:, None], self.act_in(target)], 1) + self.pos[None]
        mu, logvar = self.to_lat(self.cvae(x)[:, 0]).chunk(2, -1)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        pred = self._decode(zs, zd, z)
        l1 = F.l1_loss(pred, target)
        kl = (-0.5 * (1 + logvar - mu ** 2 - logvar.exp())).sum(-1).mean()
        return l1 + self.cfg["kl"] * kl, dict(l1=float(l1), kl=float(kl))

    @torch.no_grad()
    def sample(self, s, demo):
        zs, zd = self.bb(s, demo)
        return self._decode(zs, zd, torch.zeros(zs.shape[0], self.latent, device=zs.device))


class StateDP(nn.Module):
    def __init__(self, n_cat: int, emb: int = 256, train_steps: int = 100, infer_steps: int = 10, k: int = K_DEMO):
        super().__init__()
        import sys

        from qap.common.paths import REPO_ROOT
        sys.path.insert(0, str(REPO_ROOT))
        from examples.baselines.diffusion_policy.diffusion_policy.conditional_unet1d import ConditionalUnet1D

        self.cfg = dict(kind="dp", n_cat=n_cat, emb=emb, train_steps=train_steps, infer_steps=infer_steps, k=k)
        self.bb = Backbone(n_cat, emb, k)
        self.unet = ConditionalUnet1D(input_dim=ACT_DIM, global_cond_dim=emb * (1 + k), down_dims=[256, 512, 1024])
        self._sched = None

    def scheds(self):
        if self._sched is None:
            from diffusers.schedulers.scheduling_ddim import DDIMScheduler
            from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
            kw = dict(num_train_timesteps=self.cfg["train_steps"], beta_schedule="squaredcos_cap_v2",
                      clip_sample=False, prediction_type="epsilon")     # deltas / 0.05 exceed [-1, 1]
            self._sched = (DDPMScheduler(**kw), DDIMScheduler(**kw))
        return self._sched

    def cond(self, s, demo):
        zs, zd = self.bb(s, demo)
        return torch.cat([zs, zd.flatten(1)], -1)

    def loss(self, s, demo, target):
        ddpm, _ = self.scheds()
        c = self.cond(s, demo)
        x = target
        noise = torch.randn_like(x)
        t = torch.randint(0, self.cfg["train_steps"], (x.shape[0],), device=x.device)
        xn = ddpm.add_noise(x, noise, t)
        l = F.mse_loss(self.unet(xn, t, global_cond=c), noise)
        return l, dict(mse=float(l))

    @torch.no_grad()
    def sample(self, s, demo):
        _, ddim = self.scheds()
        c = self.cond(s, demo)
        x = torch.randn(c.shape[0], H, ACT_DIM, device=c.device)
        ddim.set_timesteps(self.cfg["infer_steps"])
        for t in ddim.timesteps:
            x = ddim.step(self.unet(x, t, global_cond=c), t, x).prev_sample
        return x


def build(cfg: Dict) -> nn.Module:
    kw = {k: v for k, v in cfg.items() if k != "kind"}
    return StateACT(**kw) if cfg["kind"] == "act" else StateDP(**kw)


def load_model(path: Path, device) -> nn.Module:
    ck = torch.load(path, map_location=device, weights_only=False)
    m = build(ck["cfg"])
    m.load_state_dict(ck["state_dict"])
    m.norm = ck.get("norm")
    return m.to(device).eval()


# --------------------------------------------------------------------- data
class ChunkData:
    def __init__(self, store):
        self.st = store
        self.task = np.array([str(m.get("task")) for m in store.metas])
        level = np.array([str(m.get("grade") or m.get("level") or "") for m in store.metas])
        starts, lens = store.ep_start.numpy(), store.ep_len.numpy()
        fr = np.linspace(0, 1, K_DEMO)
        self.key = np.stack([starts[e] + np.round(fr * (lens[e] - 1)).astype(np.int64) for e in range(len(lens))])
        self.demo_eps = defaultdict(list)
        for e, (t, lv) in enumerate(zip(self.task, level)):
            if lv.upper() in ("L0", "G0"):
                self.demo_eps[t].append(e)
        for e, t in enumerate(self.task):       # tasks without L0 episodes: any of their episodes
            if not self.demo_eps.get(t):
                self.demo_eps[t] = [f for f in range(len(self.task)) if self.task[f] == t]
        self.idx = store.valid_t.numpy()

    def batch(self, B: int, device, rng: np.random.Generator):
        st = self.st
        i = self.idx[rng.integers(len(self.idx), size=B)]
        ep = st.ep_of[i].numpy()
        # the store pads each episode's actions with a zero row at its last state: never use it
        last = (st.ep_start[ep] + st.ep_len[ep] - 2).numpy()
        ch = np.minimum(i[:, None] + np.arange(H)[None], last[:, None])
        demo = []
        for e in ep:
            cand = self.demo_eps[self.task[e]]
            d = cand[rng.integers(len(cand))]
            if d == e and len(cand) > 1:
                d = cand[(cand.index(d) + 1) % len(cand)]
            demo.append(self.key[d])
        demo = np.concatenate(demo)
        s = st.gather(torch.as_tensor(i), device)
        dm = st.gather(torch.as_tensor(demo), device)
        act = st.action[torch.as_tensor(ch)].to(device)
        return s, dm, to_delta(act, s["robot"])


def train(args) -> None:
    from qap.collect.heldout import heldout_tasks, keep_episode
    from qap.quasimetric.data import EpisodeStore, StoreConfig
    from qap.state.categories import CategoryVocab

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    held = heldout_tasks()
    dirs = [episodes_dir("mp"), episodes_dir("graded")]
    store = EpisodeStore([d for d in dirs if d.exists()], StoreConfig(frame_skip=1, max_episodes=args.max_episodes),
                         keep=lambda m: keep_episode(m, held) and bool(m.get("final_success", True)))
    data = ChunkData(store)
    vocab = CategoryVocab()
    model = build(dict(kind="act", n_cat=max(64, len(vocab) + 8)) if args.kind == "act"
                  else dict(kind="dp", n_cat=max(64, len(vocab) + 8))).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    run = runs_dir(f"state_{args.kind}")
    log = open(run / "log.jsonl", "a")
    t0 = time.time()
    print(f"state-{args.kind}: {len(store.metas)} episodes, {len(set(data.task))} tasks, device {device}", flush=True)
    for step in range(1, args.steps + 1):
        s, dm, tgt = data.batch(args.batch, device, rng)
        loss, info = model.loss(s, dm, tgt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        sched.step()
        if step % 500 == 0 or step == 1:
            rec = dict(step=step, loss=float(loss), **info, sec=round(time.time() - t0))
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
        if step % args.save_every == 0 or step == args.steps:
            torch.save(dict(cfg=model.cfg, state_dict=model.state_dict(), step=step), run / "policy.pt")
    print(f"done -> {run / 'policy.pt'}")


# --------------------------------------------------------------------- rollouts
def demo_states(task: str, n: int = 1, level: Optional[str] = None) -> List[Dict[str, np.ndarray]]:
    """Key states of the first n successful recorded planner episodes of a task (the demonstration).
    Looks in L0 first, then the episode's own level, then any other recorded level."""
    from qap.state.categories import CategoryVocab

    vocab = CategoryVocab()
    out = []
    root = episodes_dir("mp") / task
    levels = ["L0"] + ([level] if level and level != "L0" else [])
    levels += sorted(p.name for p in root.iterdir() if p.is_dir() and p.name not in levels) if root.exists() else []
    for lv in levels:
        d = root / lv
        for f in sorted(iter_episode_files(d)) if d.exists() else []:
            side = f.with_suffix(".json")
            meta = json.load(open(side, encoding="utf-8")) if side.exists() else {}
            if not meta.get("final_success", True):
                continue
            with np.load(f) as z:
                T = z["robot"].shape[0]
                k = np.round(np.linspace(0, 1, K_DEMO) * (T - 1)).astype(np.int64)
                names = meta.get("obj_categories")
                cat = np.array([vocab.id(x) for x in names], np.int64) if names else z["obj_cat"].astype(np.int64)
                out.append(dict(robot=z["robot"][k], obj=z["obj"][k], events=z["events"][k].astype(np.float32), cat=cat))
            if len(out) >= n:
                return out
    if not out:
        raise RuntimeError(f"no successful recorded planner episode of {task} for the demonstration")
    return out


def planner_demo(task: str, level: str, seeds=range(19000, 19010)) -> Dict[str, np.ndarray]:
    """Fallback demonstration for a task with no recorded planner episode (e.g. an unseen official
    task): solve it with the planner on seeds disjoint from the evaluation seeds (20000+) and keep
    K_DEMO key states of the first success."""
    from qap.common.envs import make_env, mp_solution
    from qap.common.timeout import time_limit, trial_timeout
    from qap.state.recorder import StateRecorder

    env = make_env(task, level)
    solve = mp_solution(task, level)
    rec = StateRecorder(env, task=task, level=level, sim_state_every=1000000)
    try:
        for seed in seeds:
            try:
                with time_limit(trial_timeout()):
                    left, right = solve(rec, seed=seed, debug=False, vis=False)
                ok = bool(rec.unwrapped.evaluate()["success"].reshape(-1)[0].item()) \
                    and not (isinstance(left, int) or isinstance(right, int))
            except Exception:
                ok = False
            arr = rec.episode_arrays()
            rec.flush(Path("."), {}, save=False)
            if ok and arr:
                T = arr["robot"].shape[0]
                k = np.round(np.linspace(0, 1, K_DEMO) * (T - 1)).astype(np.int64)
                return dict(robot=arr["robot"][k], obj=arr["obj"][k], events=arr["events"][k].astype(np.float32),
                            cat=arr["obj_cat"].astype(np.int64))
    finally:
        env.close()
    raise RuntimeError(f"the planner solved none of seeds {seeds.start}-{seeds.stop - 1} of {task} {level}")


def rollout_scene(model, make, task: str, seeds: List[int], demo: Dict, budget: int, exec_h: int, device) -> Dict:
    from qap.quasimetric.data import state_from_arrays
    from qap.state.categories import CategoryVocab
    from qap.state.recorder import StateRecorder

    env, level = make()
    rec = StateRecorder(env, task=task, level=level)
    vocab = CategoryVocab()
    dm = state_from_arrays(demo["robot"], demo["obj"], demo["cat"], demo["events"], device=device)
    keys = [f"panda_wristcam-{i}" for i in (0, 1)]
    out = {}
    for seed in seeds:
        try:
            rec.reset(seed=seed)
            cat = np.array([vocab.id(s.category) for s in rec.ex.slots], np.int64)
            ok, chunk, t = False, None, 0
            for t in range(budget):
                if t % exec_h == 0:
                    s = rec.ex.extract(rec.last_info)
                    st = state_from_arrays(s["robot"], s["obj"], cat, s["events"].astype(np.float32), device=device)
                    chunk = from_delta(model.sample(st, dm), st["robot"])[0].cpu().numpy()
                a = chunk[t % exec_h]
                rec.step({keys[0]: a[:8], keys[1]: a[8:]})
                if bool(rec.unwrapped.evaluate()["success"].reshape(-1)[0].item()):
                    ok = True
                    break
            rec.flush(Path("."), {}, save=False)
            out[seed] = dict(success=ok, steps=t + 1)
        except Exception as e:
            out[seed] = dict(error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc(limit=3))
            try:
                rec.flush(Path("."), {}, save=False)
            except Exception:
                pass
    env.close()
    return out


def _job(job):
    kind, mode, task, where, seeds, budget, exec_h, device = job
    from qap.common.envs import make_env
    from qap.scenes.graded import make_graded_env

    model = load_model(runs_dir(f"state_{kind}") / "policy.pt", device)
    try:
        try:
            demo = demo_states(task, level=None if mode == "igsub" else where)[0]
        except RuntimeError:
            if mode == "igsub":
                raise
            demo = planner_demo(task, where)        # unseen official task: no recorded episode
    except Exception as e:
        return mode, task, where, {s: dict(error=f"no demonstration: {type(e).__name__}: {e}") for s in seeds}
    if mode == "igsub":
        def make():
            env, _, spec = make_graded_env(task, where)
            return env, str(spec["level"])
    else:
        make = lambda: (make_env(task, where), where)                                          # noqa: E731
    try:
        r = rollout_scene(model, make, task, seeds, demo, budget, exec_h, device)
    except Exception as e:
        r = {s: dict(error=f"{type(e).__name__}: {e}") for s in seeds}
    return mode, task, where, r


def official_envs(lists: List[str]) -> List[tuple]:
    from qap.common.paths import REPO_ROOT
    from qap.common.tasks import task_from_any

    out = []
    for name in lists:
        p = REPO_ROOT / "examples" / "baselines" / "lerobot_dataset" / "eval" / "exp_list" / name
        for line in open(p, encoding="utf-8"):
            e = line.strip()
            if e and not e.startswith("#"):
                out.append((name.split("_")[0], e.split("_", 1)[0], task_from_any(e), e))   # split, level, task, env id
    return out


def igsub_scenes(splits=("val", "test")) -> Dict[str, List[int]]:
    """(task/grade) -> seeds used by the multi-step instances (the scenes QAP's executor runs)."""
    out = defaultdict(set)
    for s in splits:
        p = sub("week3") / f"instances_{s}.json"
        for x in (load_json(p) if p.exists() else []):
            for st in x["steps"]:
                out[f"{st['task']}/{st['grade']}"].add(int(st["seed"]))
    return {k: sorted(v) for k, v in out.items()}


def rollout(args) -> None:
    out_p = out_dir(args.kind) / f"{args.mode}.json"
    done = load_json(out_p) if out_p.exists() else {}
    jobs = []
    if args.mode == "igsub":
        for tg, seeds in sorted(igsub_scenes(tuple(args.splits)).items()):
            task, grade = tg.split("/")
            todo = [s for s in seeds if "success" not in done.get(f"{tg}/s{s}", {})]   # new or errored
            for i in range(0, len(todo), args.chunk):
                jobs.append((args.kind, "igsub", task, grade, todo[i:i + args.chunk], args.budget, args.exec_horizon, args.device))
    else:
        for split, level, task, env_id in official_envs(args.lists):
            if env_id in done and not any("error" in e for e in done[env_id]["episodes"]):
                continue                                                # finished without errors
            jobs.append((args.kind, "official", task, level,
                         list(range(args.official_seed0, args.official_seed0 + args.episodes)), args.budget,
                         args.exec_horizon, args.device))
    print(f"state-{args.kind} {args.mode}: {len(jobs)} jobs", flush=True)
    ctx = mp.get_context("spawn")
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
            print(f"  {task} {where}: {sum(ok)}/{len(ok)}", flush=True)
    print(f"-> {out_p}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "rollout"])
    ap.add_argument("--kind", choices=["act", "dp"], required=True)
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--save-every", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", choices=["igsub", "official"], default="igsub")
    ap.add_argument("--splits", nargs="+", default=["val", "test"],
                    help="igsub: instance splits whose scenes to roll out (calib = executor choice, table D)")
    ap.add_argument("--lists", nargs="+", default=["seen_5tasks_env_list.txt", "unseen_5tasks_env_list.txt"])
    ap.add_argument("--episodes", type=int, default=10, help="official: episodes per env (IG uses 10)")
    ap.add_argument("--official-seed0", type=int, default=20000)
    ap.add_argument("--budget", type=int, default=500, help="control steps (IG's max_episode_steps)")
    ap.add_argument("--exec-horizon", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=6)
    ap.add_argument("--procs", type=int, default=15)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.cmd == "train":
        train(args)
    else:
        if args.device == "cuda" and args.procs > 4:
            print("note: every worker loads the model on the GPU; use --device cpu for many workers")
        rollout(args)


if __name__ == "__main__":
    main()
