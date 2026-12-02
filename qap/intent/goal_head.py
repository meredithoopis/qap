"""Goal head g_phi (proposal Sec. 4.1, Theorem 7(i)).

psi(x) keeps only what a human video can also show: patient-object tokens. Robot tokens are
removed, and so are the per-object flags that name the robot (grasped_0/1, contact_0/1).
Positions are taken relative to the centroid of the scene's objects. The scene events are
*not* an input; they are the predicate targets.

    L_goal = w_inv * ||g(psi(x_c)) - g(psi(x_c'))||^2             end states of one task in two contexts
           + w_var * hinge(1 - std(g)) + w_cov * offdiag(cov(g))^2   (VICReg; Bardes et al., 2022)
           + w_pred * BCE(head(g(psi(x))), events)                    predicates of end, start and mid states

Contexts are IG levels L0, L1, L2 of the motion-planner corpus (different layouts and
distractors, same intent). ``--contexts 1`` uses L0 only (invariance across seeds), 2 uses
L0-L1, 3 uses L0-L2: Theorem 7(i) predicts better goal codes with more contexts.

Training excludes the calibration and test tasks of qap/data/splits.json; evaluation on
those tasks:
    goal-set membership. Prototype c_T = mean code of L0 success end states of task T.
    A state is in the estimated goal set if ||g(x) - c_T|| <= eps, eps = 95% quantile of the
    same distance for held-in (training) tasks' L1/L2 end states.
    positives: success end states of T at L1/L2 (unseen contexts)
    negatives: start and mid-episode states of T, and success end states of other tasks
    -> TPR, FPR at eps, AUROC.

    python -m qap.intent.goal_head --contexts 3 [--steps 20000] [--device cuda]

Output: $QAP_DATA_ROOT/runs/goal_head_c<n>/ckpt.pt and week3/goalhead/goal_head_c<n>.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from qap.common.io import iter_episode_files, load_json, save_json
from qap.common.paths import FROZEN_DIR, episodes_dir, runs_dir, sub
from qap.state.categories import CategoryVocab
from qap.state.schema import EVENT_TYPES, FLAG_INDEX, OBJ_DIM

MAXN = 16
ROBOT_FLAGS = [FLAG_INDEX[f] for f in ("grasped_0", "grasped_1", "contact_0", "contact_1")]
PRED_IDX = [i for i, e in enumerate(EVENT_TYPES) if e != "success"]
PRED_NAMES = [EVENT_TYPES[i] for i in PRED_IDX]
LEVELS = ("L0", "L1", "L2")


# --------------------------------------------------------------------- psi
def psi(obj: np.ndarray, cat: np.ndarray):
    """obj [..., N, 24], cat [..., N] -> (tokens, cat, mask) with robot-specific content removed."""
    tok = np.array(obj, dtype=np.float32, copy=True)
    mask = (np.abs(tok).sum(-1) > 0) | (cat > 0)
    tok[..., ROBOT_FLAGS] = 0.0
    w = mask[..., None].astype(np.float32)
    centre = (tok[..., :3] * w).sum(-2, keepdims=True) / np.maximum(w.sum(-2, keepdims=True), 1.0)
    tok[..., :3] = (tok[..., :3] - centre) * w
    return tok, cat, mask


def pad_obj(obj: np.ndarray) -> np.ndarray:
    out = np.zeros(obj.shape[:-2] + (MAXN, OBJ_DIM), np.float32)
    n = min(MAXN, obj.shape[-2])
    out[..., :n, :] = obj[..., :n, :]
    return out


def pad_cat(cat: np.ndarray) -> np.ndarray:
    out = np.zeros(MAXN, np.int64)
    n = min(MAXN, len(cat))
    out[:n] = cat[:n]
    return out


# --------------------------------------------------------------------- model
class GoalHead(nn.Module):
    def __init__(self, num_categories: int = 512, d: int = 128, layers: int = 2, heads: int = 4, code: int = 32):
        super().__init__()
        self.cfg = dict(num_categories=num_categories, d=d, layers=layers, heads=heads, code=code)
        self.inp = nn.Linear(OBJ_DIM, d)
        self.cat = nn.Embedding(num_categories, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, code))
        self.pred = nn.Linear(code, len(PRED_IDX))

    def forward(self, tok: torch.Tensor, cat: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask = mask.clone()
        mask[~mask.any(-1), 0] = True                     # an empty scene would make attention NaN
        h = self.inp(tok) + self.cat(cat.clamp(0, self.cfg["num_categories"] - 1))
        h = self.enc(h, src_key_padding_mask=~mask)
        m = mask.unsqueeze(-1).float()
        return self.out((h * m).sum(1) / m.sum(1).clamp_min(1.0))


def load_goal_head(path: Path, device="cpu") -> GoalHead:
    ck = torch.load(path, map_location=device, weights_only=False)
    m = GoalHead(**ck["cfg"])
    m.load_state_dict(ck["state_dict"])
    return m.to(device).eval()


@torch.no_grad()
def encode(model: GoalHead, obj: np.ndarray, cat: np.ndarray, device, batch: int = 2048) -> np.ndarray:
    """obj [B, 16, 24], cat [B, 16] -> codes [B, code]."""
    tok, cat, mask = psi(obj, cat)
    out = []
    for i in range(0, len(tok), batch):
        out.append(model(torch.as_tensor(tok[i:i + batch], device=device),
                         torch.as_tensor(cat[i:i + batch], dtype=torch.long, device=device),
                         torch.as_tensor(mask[i:i + batch], device=device)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, model.cfg["code"]), np.float32)


# --------------------------------------------------------------------- data
def split_tasks() -> Dict[str, List[str]]:
    return load_json(FROZEN_DIR / "splits.json")["splits"]


def load_corpus(levels=LEVELS, max_per_scene: int = 60, root: Optional[Path] = None, verbose: bool = True) -> Dict:
    """Start, mid and final states of successful planner episodes, per (task, level)."""
    root = Path(root or episodes_dir("mp"))
    vocab = CategoryVocab()
    rows = dict(task=[], level=[], obj_end=[], obj_start=[], obj_mid=[], cat=[], ev_end=[], ev_start=[], ev_mid=[])
    for tdir in sorted(p for p in root.iterdir() if p.is_dir()):
        for lv in levels:
            files = sorted(iter_episode_files(tdir / lv)) if (tdir / lv).exists() else []
            kept = 0
            for f in files:
                if kept >= max_per_scene:
                    break
                side = f.with_suffix(".json")
                meta = json.load(open(side, encoding="utf-8")) if side.exists() else {}
                if not meta.get("final_success", True):
                    continue
                try:
                    with np.load(f) as z:
                        obj, ev, succ = z["obj"], z["events"], z["success"]
                        names = meta.get("obj_categories")
                        cat = np.array([vocab.id(x) for x in names], np.int64) if names else z["obj_cat"].astype(np.int64)
                except Exception:
                    continue
                if not succ[-1]:
                    continue
                T = obj.shape[0]
                rows["task"].append(tdir.name)
                rows["level"].append(lv)
                rows["obj_end"].append(pad_obj(obj[-1]))
                rows["obj_start"].append(pad_obj(obj[0]))
                rows["obj_mid"].append(pad_obj(obj[T // 2]))
                rows["cat"].append(pad_cat(cat))
                for k, t in (("ev_end", -1), ("ev_start", 0), ("ev_mid", T // 2)):
                    rows[k].append(ev[t][PRED_IDX].astype(np.float32))
                kept += 1
        if verbose:
            print(f"  {tdir.name}: {sum(1 for t in rows['task'] if t == tdir.name)} episodes", flush=True)
    out = {k: np.asarray(v) for k, v in rows.items()}
    print(f"corpus: {len(out['task'])} successful episodes, {len(set(out['task']))} tasks")
    return out


# --------------------------------------------------------------------- losses
def vicreg_var_cov(z: torch.Tensor):
    z = z - z.mean(0)
    std = torch.sqrt(z.var(0) + 1e-4)
    var = F.relu(1.0 - std).mean()
    cov = (z.T @ z) / max(1, z.shape[0] - 1)
    off = cov - torch.diag(torch.diag(cov))
    return var, (off ** 2).sum() / z.shape[1]


def roc_auc(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y, bool)
    if y.all() or (~y).all():
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    # average ranks of ties
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    ranks = (sums / cnt)[inv]
    n1, n0 = y.sum(), (~y).sum()
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# --------------------------------------------------------------------- train / eval
def train(C: Dict, train_tasks: List[str], contexts: int, steps: int, batch: int, device, seed: int,
          w_inv: float, w_var: float, w_cov: float, w_pred: float) -> GoalHead:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    levels = LEVELS[:contexts]
    by: Dict[str, Dict[str, np.ndarray]] = {}
    for t in train_tasks:
        d = {lv: np.nonzero((C["task"] == t) & (C["level"] == lv))[0] for lv in levels}
        d = {lv: ix for lv, ix in d.items() if len(ix)}
        if sum(len(ix) for ix in d.values()) >= 2:
            by[t] = d
    tasks = sorted(by)
    if len(tasks) < 2:
        raise RuntimeError(f"need >= 2 training tasks with episodes at {levels}, got {tasks}")
    print(f"training on {len(tasks)} tasks, contexts {levels}")
    all_idx = np.nonzero(np.isin(C["task"], tasks))[0]
    model = GoalHead().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)

    def T(obj, cat):
        tok, c, m = psi(obj, cat)
        return (torch.as_tensor(tok, device=device), torch.as_tensor(c, dtype=torch.long, device=device),
                torch.as_tensor(m, device=device))

    t0 = time.time()
    for it in range(1, steps + 1):
        i1, i2 = [], []
        for t in rng.choice(tasks, size=batch):
            d = by[t]
            lvs = list(d)
            if len(lvs) >= 2:
                a, b = rng.choice(len(lvs), 2, replace=False)
                la, lb = lvs[a], lvs[b]
            else:
                la = lb = lvs[0]
            i1.append(rng.choice(d[la]))
            i2.append(rng.choice(d[lb]))
        i1, i2 = np.array(i1), np.array(i2)
        z1 = model(*T(C["obj_end"][i1], C["cat"][i1]))
        z2 = model(*T(C["obj_end"][i2], C["cat"][i2]))
        inv = ((z1 - z2) ** 2).sum(-1).mean()
        v1, c1 = vicreg_var_cov(z1)
        v2, c2 = vicreg_var_cov(z2)
        # predicates on end states and on start / mid states (which are not goals)
        j = rng.choice(all_idx, size=batch)
        zs = model(*T(C["obj_start"][j], C["cat"][j]))
        zm = model(*T(C["obj_mid"][j], C["cat"][j]))
        logits = model.pred(torch.cat([z1, zs, zm]))
        target = torch.as_tensor(np.concatenate([C["ev_end"][i1], C["ev_start"][j], C["ev_mid"][j]]), device=device)
        pred = F.binary_cross_entropy_with_logits(logits, target)
        loss = w_inv * inv + w_var * (v1 + v2) / 2 + w_cov * (c1 + c2) / 2 + w_pred * pred
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if it % 500 == 0 or it == 1:
            print(f"step {it:6d}  loss {loss.item():.4f}  inv {inv.item():.4f}  var {(v1 + v2).item() / 2:.4f}  "
                  f"cov {(c1 + c2).item() / 2:.4f}  pred {pred.item():.4f}  {time.time() - t0:.0f}s", flush=True)
    return model.eval()


def evaluate(model: GoalHead, C: Dict, train_tasks: List[str], eval_tasks: List[str], device, q: float = 0.95) -> Dict:
    Z_end = encode(model, C["obj_end"], C["cat"], device)
    Z_start = encode(model, C["obj_start"], C["cat"], device)
    Z_mid = encode(model, C["obj_mid"], C["cat"], device)

    def proto(t):
        ix = np.nonzero((C["task"] == t) & (C["level"] == "L0"))[0]
        return Z_end[ix].mean(0) if len(ix) else None

    # eps from held-in tasks
    d_in = []
    for t in train_tasks:
        c = proto(t)
        ix = np.nonzero((C["task"] == t) & (C["level"] != "L0"))[0]
        if c is not None and len(ix):
            d_in.append(np.linalg.norm(Z_end[ix] - c, axis=1))
    eps = float(np.quantile(np.concatenate(d_in), q)) if d_in else float("nan")

    per_task, ys, ss = {}, [], []
    end_tasks = [t for t in eval_tasks if proto(t) is not None]
    for t in end_tasks:
        c = proto(t)
        own = C["task"] == t
        pos = np.nonzero(own & (C["level"] != "L0"))[0]
        neg_states = np.concatenate([Z_start[own], Z_mid[own]])
        # success end states of other evaluation tasks
        other = np.nonzero(np.isin(C["task"], end_tasks) & ~own)[0]
        d_pos = np.linalg.norm(Z_end[pos] - c, axis=1)
        d_neg = np.concatenate([np.linalg.norm(neg_states - c, axis=1), np.linalg.norm(Z_end[other] - c, axis=1)])
        y =np.concatenate([np.ones(len(d_pos), bool), np.zeros(len(d_neg), bool)])
        s = -np.concatenate([d_pos, d_neg])
        per_task[t] = dict(n_pos=int(len(d_pos)), n_neg=int(len(d_neg)),
                           tpr=float((d_pos <= eps).mean()) if len(d_pos) else float("nan"),
                           fpr=float((d_neg <= eps).mean()) if len(d_neg) else float("nan"),
                           auroc=roc_auc(y, s))
        ys.append(y)
        ss.append(s)
    pooled = {}
    if ys:
        y, s = np.concatenate(ys), np.concatenate(ss)
        pooled = dict(tpr=float(((-s) <= eps)[y].mean()), fpr=float(((-s) <= eps)[~y].mean()), auroc=roc_auc(y, s),
                      n_pos=int(y.sum()), n_neg=int((~y).sum()))
    # predicate accuracy on evaluation end states
    ix = np.nonzero(np.isin(C["task"], eval_tasks))[0]
    with torch.no_grad():
        lg = model.pred(torch.as_tensor(Z_end[ix], device=device)).cpu().numpy()
    acc = ((lg > 0) == (C["ev_end"][ix] > 0.5)).mean(0) if len(ix) else np.zeros(len(PRED_IDX))
    return dict(eps=eps, quantile=q, pooled=pooled, per_task=per_task,
                predicate_acc={n: float(a) for n, a in zip(PRED_NAMES, acc)})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--contexts", type=int, default=3, choices=[1, 2, 3])
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--max-per-scene", type=int, default=60)
    ap.add_argument("--w-inv", type=float, default=25.0)
    ap.add_argument("--w-var", type=float, default=25.0)
    ap.add_argument("--w-cov", type=float, default=1.0)
    ap.add_argument("--w-pred", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    C = load_corpus(max_per_scene=args.max_per_scene)
    sp = split_tasks()
    held = set(sp["test"]) | set(sp["calibration"])
    train_tasks = sorted(set(C["task"]) - held)
    model = train(C, train_tasks, args.contexts, args.steps, args.batch, args.device, args.seed,
                  args.w_inv, args.w_var, args.w_cov, args.w_pred)
    name = f"goal_head_c{args.contexts}"
    ck = runs_dir(name) / "ckpt.pt"
    torch.save(dict(cfg=model.cfg, state_dict=model.state_dict(), args=vars(args), train_tasks=train_tasks), ck)
    res = dict(contexts=args.contexts, train_tasks=len(train_tasks),
               test=evaluate(model, C, train_tasks, sp["test"], args.device),
               calibration=evaluate(model, C, train_tasks, sp["calibration"], args.device))
    out = sub("week3", "goalhead") / f"{name}.json"
    save_json(res, out)
    for k in ("test", "calibration"):
        p = res[k]["pooled"]
        if p:
            print(f"{k:12s} eps={res[k]['eps']:.3f}  TPR {p['tpr']:.3f}  FPR {p['fpr']:.3f}  AUROC {p['auroc']:.3f}  "
                  f"(pos {p['n_pos']}, neg {p['n_neg']})")
    print(f"checkpoint {ck}\nresults {out}")
    if not math.isfinite(res["test"].get("eps", float("nan"))):
        print("WARNING: eps is undefined (no L1/L2 end states for training tasks)")


if __name__ == "__main__":
    main()
