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
    A state is in the estimated goal set if ||g(x) - c_T|| <= eps. Two thresholds are reported:
      eps       = 95% quantile of the same distance for held-in (training) tasks' L1/L2 end
                  states (too tight for unseen tasks: training packs its own tasks closely);
      eps_calib = conformal --q-cal quantile over the calibration tasks' L1/L2 end states,
                  applied to the test tasks (calibration figures at eps_calib are in-sample);
      eps_ratio = the same on distance / task scale, where the task scale is the median distance
                  of the task's L0 start states to c_T (distances have a different scale per task;
                  at deployment the demonstration's first frame gives the scale).
    positives: success end states of T at L1/L2 (unseen contexts)
    negatives: start and mid-episode states of T, and success end states of other tasks
    -> TPR, FPR at eps, AUROC.

    python -m qap.intent.goal_head --contexts 3 [--steps 20000] [--q-cal 0.9] [--eval-only] [--device cuda]

Output: $QAP_DATA_ROOT/runs/goal_head_c<n>/ckpt.pt and week3/goalhead/goal_head_c<n>.json
(--seed s > 0 adds _s<s> to both names)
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


def conformal_quantile(d: np.ndarray, q: float) -> float:
    """Finite-sample (split-conformal) q-quantile: the ceil((n+1) q)-th smallest value."""
    d = np.sort(np.asarray(d, dtype=np.float64))
    if not len(d):
        return float("nan")
    k = int(math.ceil((len(d) + 1) * q))
    return float(d[min(k, len(d)) - 1])


def encode_corpus(model: GoalHead, C: Dict, device) -> Dict[str, np.ndarray]:
    return {k: encode(model, C[f"obj_{k}"], C["cat"], device) for k in ("end", "start", "mid")}


def _proto(Z: Dict, C: Dict, t: str):
    ix = np.nonzero((C["task"] == t) & (C["level"] == "L0"))[0]
    return Z["end"][ix].mean(0) if len(ix) else None


def task_scale(Z: Dict, C: Dict, t: str, c: np.ndarray) -> float:
    """Median distance of task t's L0 start states to its prototype: how far 'same objects, goal
    not reached' lies for this task. At deployment the demonstration's own first frame plays this role."""
    ix = np.nonzero((C["task"] == t) & (C["level"] == "L0"))[0]
    return float(np.median(np.linalg.norm(Z["start"][ix] - c, axis=1))) if len(ix) else float("nan")


def own_end_dists(Z: Dict, C: Dict, tasks: List[str], ratio: bool = False) -> np.ndarray:
    """Distances of L1/L2 success end states to their own task's L0 prototype
    (divided by the task's scale if ratio)."""
    out = []
    for t in tasks:
        c = _proto(Z, C, t)
        ix = np.nonzero((C["task"] == t) & (C["level"] != "L0"))[0]
        if c is not None and len(ix):
            d = np.linalg.norm(Z["end"][ix] - c, axis=1)
            out.append(d / max(task_scale(Z, C, t, c), 1e-9) if ratio else d)
    return np.concatenate(out) if out else np.zeros(0)


def _rates(pos: np.ndarray, neg_own: np.ndarray, neg_other: np.ndarray, e: float) -> Dict:
    neg = np.concatenate([neg_own, neg_other])

    def mean(x):
        return float((x <= e).mean()) if len(x) else float("nan")
    return dict(tpr=mean(pos), fpr=mean(neg), fpr_own=mean(neg_own), fpr_other=mean(neg_other))


def evaluate(model: GoalHead, C: Dict, train_tasks: List[str], eval_tasks: List[str], device,
             q: float = 0.95, eps_cal: Optional[float] = None, eps_ratio: Optional[float] = None,
             Z: Optional[Dict] = None) -> Dict:
    """Goal-set membership on eval_tasks under three rules:
      train: distance <= eps, the q-quantile of training tasks' distances (the original rule);
      calib: distance <= eps_cal, set on the calibration tasks;
      ratio: distance / task scale <= eps_ratio, set on the calibration tasks.
    FPR is split into the task's own start / mid states (fpr_own) and other tasks' end states (fpr_other)."""
    Z = Z if Z is not None else encode_corpus(model, C, device)
    d_in = own_end_dists(Z, C, train_tasks)
    eps = float(np.quantile(d_in, q)) if len(d_in) else float("nan")
    rules = {"train": ("dist", eps)}
    if eps_cal is not None and math.isfinite(eps_cal):
        rules["calib"] = ("dist", float(eps_cal))
    if eps_ratio is not None and math.isfinite(eps_ratio):
        rules["ratio"] = ("ratio", float(eps_ratio))

    per_task = {}
    pool = {kind: dict(pos=[], own=[], other=[]) for kind in ("dist", "ratio")}
    end_tasks = [t for t in eval_tasks if _proto(Z, C, t) is not None]
    for t in end_tasks:
        c = _proto(Z, C, t)
        sc = max(task_scale(Z, C, t, c), 1e-9)
        own = C["task"] == t
        pos = np.nonzero(own & (C["level"] != "L0"))[0]
        other = np.nonzero(np.isin(C["task"], end_tasks) & ~own)[0]      # success end states of other tasks
        d = dict(pos=np.linalg.norm(Z["end"][pos] - c, axis=1),
                 own=np.linalg.norm(np.concatenate([Z["start"][own], Z["mid"][own]]) - c, axis=1),
                 other=np.linalg.norm(Z["end"][other] - c, axis=1))
        sets = {"dist": d, "ratio": {k: v / sc for k, v in d.items()}}
        y = np.concatenate([np.ones(len(d["pos"]), bool), np.zeros(len(d["own"]) + len(d["other"]), bool)])
        r = dict(n_pos=int(len(d["pos"])), n_neg_own=int(len(d["own"])), n_neg_other=int(len(d["other"])),
                 auroc=roc_auc(y, -np.concatenate([d["pos"], d["own"], d["other"]])), scale=float(sc),
                 d_pos_median=float(np.median(d["pos"])) if len(d["pos"]) else float("nan"))
        for name, (kind, e) in rules.items():
            r[name] = _rates(sets[kind]["pos"], sets[kind]["own"], sets[kind]["other"], e)
        per_task[t] = r
        for kind in pool:
            for k in ("pos", "own", "other"):
                pool[kind][k].append(sets[kind][k])
    pooled = {}
    if per_task:
        P = {kind: {k: np.concatenate(v) for k, v in pk.items()} for kind, pk in pool.items()}
        for kind in ("dist", "ratio"):
            y = np.concatenate([np.ones(len(P[kind]["pos"]), bool),
                                np.zeros(len(P[kind]["own"]) + len(P[kind]["other"]), bool)])
            sc_ = -np.concatenate([P[kind]["pos"], P[kind]["own"], P[kind]["other"]])
            pooled["auroc" if kind == "dist" else "auroc_ratio"] = roc_auc(y, sc_)
        pooled.update(n_pos=int(len(P["dist"]["pos"])), n_neg_own=int(len(P["dist"]["own"])),
                      n_neg_other=int(len(P["dist"]["other"])))
        for name, (kind, e) in rules.items():
            pooled[name] = _rates(P[kind]["pos"], P[kind]["own"], P[kind]["other"], e)
    # predicate accuracy on evaluation end states
    ix = np.nonzero(np.isin(C["task"], eval_tasks))[0]
    with torch.no_grad():
        lg = model.pred(torch.as_tensor(Z["end"][ix], device=device)).cpu().numpy()
    acc = ((lg > 0) == (C["ev_end"][ix] > 0.5)).mean(0) if len(ix) else np.zeros(len(PRED_IDX))
    return dict(eps=eps, eps_calib=rules.get("calib", (None, None))[1], eps_ratio=rules.get("ratio", (None, None))[1],
                quantile=q, pooled=pooled, per_task=per_task,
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
    ap.add_argument("--q-cal", type=float, default=0.9,
                    help="eps_calib = conformal q-quantile of calibration tasks' goal distances (target TPR)")
    ap.add_argument("--eval-only", action="store_true", help="load runs/goal_head_c<n>/ckpt.pt instead of training")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    C = load_corpus(max_per_scene=args.max_per_scene, verbose=not args.eval_only)
    sp = split_tasks()
    held = set(sp["test"]) | set(sp["calibration"])
    train_tasks = sorted(set(C["task"]) - held)
    name = f"goal_head_c{args.contexts}" + (f"_s{args.seed}" if args.seed else "")
    ck = runs_dir(name) / "ckpt.pt"
    if args.eval_only:
        if not ck.exists():
            raise SystemExit(f"--eval-only: missing {ck}")
        model = load_goal_head(ck, args.device)
        print(f"loaded {ck}")
    else:
        model = train(C, train_tasks, args.contexts, args.steps, args.batch, args.device, args.seed,
                      args.w_inv, args.w_var, args.w_cov, args.w_pred)
        torch.save(dict(cfg=model.cfg, state_dict=model.state_dict(), args=vars(args), train_tasks=train_tasks), ck)
    Z = encode_corpus(model, C, args.device)
    # thresholds set on the calibration tasks (unseen at training, like the test tasks), then applied to test
    d_cal = own_end_dists(Z, C, sp["calibration"])
    eps_cal = conformal_quantile(d_cal, args.q_cal)
    eps_ratio = conformal_quantile(own_end_dists(Z, C, sp["calibration"], ratio=True), args.q_cal)
    kw = dict(eps_cal=eps_cal, eps_ratio=eps_ratio, Z=Z)
    res = dict(contexts=args.contexts, train_tasks=len(train_tasks), q_cal=args.q_cal, n_cal_pos=int(len(d_cal)),
               test=evaluate(model, C, train_tasks, sp["test"], args.device, **kw),
               calibration=evaluate(model, C, train_tasks, sp["calibration"], args.device, **kw))
    out = sub("week3", "goalhead") / f"{name}.json"
    save_json(res, out)
    print(f"thresholds: eps (training tasks, q=0.95) = {res['test']['eps']:.4f}   "
          f"eps_calib = {eps_cal:.4f}   eps_ratio = {eps_ratio:.4f} x task scale   "
          f"(calibration tasks, conformal q={args.q_cal}, n={len(d_cal)})")
    print("  task scale = median distance of the task's L0 start states to its prototype")
    rule_txt = {"train": "dist <= eps", "calib": "dist <= eps_calib", "ratio": "dist/scale <= eps_ratio"}
    for k in ("test", "calibration"):
        p = res[k]["pooled"]
        if not p:
            continue
        print(f"\n{k}  AUROC {p['auroc']:.3f} (distance), {p['auroc_ratio']:.3f} (scaled)   "
              f"pos {p['n_pos']}, neg own start/mid {p['n_neg_own']}, neg other tasks' ends {p['n_neg_other']}"
              + ("   [calibration-set rules are in-sample here]" if k == "calibration" else ""))
        for name, txt in rule_txt.items():
            if name in p:
                m = p[name]
                print(f"  {name:6s} {txt:24s} TPR {m['tpr']:.3f}  FPR {m['fpr']:.3f}  "
                      f"(own start/mid {m['fpr_own']:.3f}, other tasks {m['fpr_other']:.3f})")
    print("\nper test task (scaled rule):")
    for t, r in res["test"]["per_task"].items():
        m = r.get("ratio")
        if m:
            print(f"  {t:22s} AUROC {r['auroc']:.3f}  scale {r['scale']:.3f}  TPR {m['tpr']:.3f}  "
                  f"FPR own {m['fpr_own']:.3f}  other {m['fpr_other']:.3f}")
    print(f"checkpoint {ck}")
    print(f"results {out}")
    if not math.isfinite(res["test"].get("eps", float("nan"))):
        print("WARNING: eps is undefined (no L1/L2 end states for training tasks)")


if __name__ == "__main__":
    main()
