"""Goal-conditioned action-chunking executor ("gcact"): an alternative to the Week 2 AWR policy.

The AWR policy predicts one action at a time with an MLP. In Week 2 it reached the oracle object
in about 76% of trials but completed the task in about 4%: it gets to the object and then
stalls. Grasp-and-place needs coherent multi-step action sequences, which is what action
chunking addresses. This executor is the state ACT of qap.week4.state_bc (object-token
transformer, CVAE, chunk 16) conditioned on k = 2 states (w, g) instead of 4 demo key states.
It is used by the executor through the same two-phase interface as AWR:
  phase w (before contact with w's object):  condition (w, g)
  phase g (after):                           condition (g, g)
A chunk is queried every --exec-horizon steps and again whenever the phase changes.

Training (hindsight relabelling on the successful planner episodes, minus the held-out G2-G4 /
L3 scenes of calibration and test tasks, as for d_theta, AWR and the state baselines):
  state t of an episode; g = its last state with probability --p-final, else a uniform later
  state; w = the next contact onset after t (a new (arm, object) contact) if it comes no later
  than g, else w = g (nothing left to reach first). Target: the next 16 actions as joint deltas.

    python -m qap.week4.gc_act --steps 100000          # -> runs/gc_act/policy.pt
Then point the executor at it (the checkpoint says which executor it is):
    python -m qap.week4.executor --policy $R/gc_act/policy.pt --tier oracle --tag gcact
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from qap.common.paths import episodes_dir, runs_dir
from qap.week4.state_bc import H, StateACT, from_delta, load_model, to_delta

K = 2                 # conditioning states: (w, g)
EXECUTOR = "gcact"


class GCData:
    """Hindsight (w, g) sampler over an EpisodeStore with frame_skip = 1."""

    def __init__(self, store):
        from qap.state.schema import FLAG_INDEX

        self.st = store
        cols = [FLAG_INDEX["contact_0"], FLAG_INDEX["contact_1"]]
        c = (store.obj[:, :, cols] > 0.5).numpy()                   # [N, n_obj, 2]
        prev = np.concatenate([np.zeros_like(c[:1]), c[:-1]], 0)
        first = (store.t_in == 0).numpy()
        prev[first] = False                                          # an episode starts without contact
        onset = (c & ~prev).any((1, 2))
        self.onsets = np.nonzero(onset)[0]
        self.ep_of = store.ep_of.numpy()
        self.last = (store.ep_start + store.ep_len - 1).numpy()      # last state index per episode
        self.idx = store.valid_t.numpy()
        print(f"gcact data: {len(self.idx)} states, {len(self.onsets)} contact onsets", flush=True)

    def batch(self, B: int, p_final: float, device, rng: np.random.Generator):
        st = self.st
        i = self.idx[rng.integers(len(self.idx), size=B)]
        ep = self.ep_of[i]
        last = self.last[ep]
        later = i + 1 + np.floor(rng.random(B) * (last - i)).astype(np.int64)
        g = np.where(rng.random(B) < p_final, last, np.minimum(later, last))
        j = np.searchsorted(self.onsets, i, side="right")
        n = np.where(j < len(self.onsets), self.onsets[np.minimum(j, len(self.onsets) - 1)], -1)
        ok = (n >= 0) & (self.ep_of[np.maximum(n, 0)] == ep) & (n <= g)
        w = np.where(ok, n, g)
        # actions: the store pads each episode with a zero action at its last state; never use it
        ch = np.minimum(i[:, None] + np.arange(H)[None], (last - 1)[:, None])
        s = st.gather(torch.as_tensor(i), device)
        cond = st.gather(torch.as_tensor(np.stack([w, g], 1).reshape(-1)), device)
        act = st.action[torch.as_tensor(ch)].to(device)
        return s, cond, to_delta(act, s["robot"]), float(ok.mean())


class GCExecutor:
    """Two-phase executor interface used by qap.week4.executor.two_phase:
    begin(gw, gg) once per rollout, then act(state, goal) every control step."""

    def __init__(self, model: nn.Module, device, exec_h: int = 8):
        self.model, self.device, self.exec_h = model, device, exec_h
        self.gw = self.gg = None
        self.chunk, self.k, self.phase = None, 0, None

    def begin(self, gw, gg) -> None:
        self.gw, self.gg = gw, gg
        self.chunk, self.k, self.phase = None, 0, None

    @torch.no_grad()
    def act(self, st, goal) -> torch.Tensor:
        from qap.quasimetric.data import stack_states

        phase = "g" if goal is self.gg else "w"
        if self.chunk is None or self.k >= self.exec_h or phase != self.phase:
            first = self.gw if phase == "w" else self.gg
            d = self.model.sample(st, stack_states([first, self.gg]))
            self.chunk, self.k, self.phase = from_delta(d, st["robot"])[0], 0, phase
        a = self.chunk[self.k]
        self.k += 1
        return a[None]


def load_executor(path: Path, device, exec_h: int = 8):
    """The executor stored at path: gcact (this module) or the Week 2 AWR policy."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ck, dict) and ck.get("executor") == EXECUTOR:
        return GCExecutor(load_model(path, device), device, exec_h)
    from qap.policy.awr import load_policy
    return load_policy(Path(path), device)


def train(args) -> None:
    from qap.collect.heldout import heldout_tasks, keep_episode
    from qap.quasimetric.data import EpisodeStore, StoreConfig
    from qap.state.categories import CategoryVocab

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    held = heldout_tasks()
    dirs = [episodes_dir("mp"), episodes_dir("graded")]
    store = EpisodeStore([d for d in dirs if d.exists()], StoreConfig(frame_skip=1, max_episodes=args.max_episodes),
                         keep=lambda m: keep_episode(m, held) and bool(m.get("final_success", True)))
    data = GCData(store)
    vocab = CategoryVocab()
    model = StateACT(n_cat=max(64, len(vocab) + 8), k=K).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    run = runs_dir("gc_act")
    log = open(run / "log.jsonl", "a")
    t0 = time.time()
    print(f"gcact: {len(store.metas)} episodes, device {device}", flush=True)
    for step in range(1, args.steps + 1):
        s, cond, tgt, w_frac = data.batch(args.batch, args.p_final, device, rng)
        loss, info = model.loss(s, cond, tgt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        sched.step()
        if step % 500 == 0 or step == 1:
            rec = dict(step=step, loss=float(loss), **info, w_before_g=round(w_frac, 3), sec=round(time.time() - t0))
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
        if step % args.save_every == 0 or step == args.steps:
            torch.save(dict(cfg=model.cfg, state_dict=model.state_dict(), step=step, executor=EXECUTOR,
                            p_final=args.p_final), run / "policy.pt")
    print(f"done -> {run / 'policy.pt'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--p-final", type=float, default=0.5, help="share of goals that are the episode's last state")
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--save-every", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    train(ap.parse_args())


if __name__ == "__main__":
    main()
