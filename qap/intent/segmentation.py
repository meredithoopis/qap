"""Demonstration segmentation at contact onsets and goal-code changes (proposal Sec. 4.1),
checked against the IG sub-goal phases.

For one episode: codes g_t = g_phi(psi(x_t)) every frame; change signal
c_t = ||g_t - g_{t-w}||; a boundary is placed at every contact onset and at every local
maximum of c_t above median(c) + k * MAD(c); boundaries closer than `min_gap` frames are
merged (the earlier one is kept). A step is the span between two boundaries.

Reference: IG's ground-truth task descriptions list sub-goal phases "(a) ... (b) ...";
phases that say an arm stays still are not steps. We compare the number of segments with
the number of phases, and check that the success onset (first frame with success = 1) lies
within `tol` frames of a boundary or of the episode end.

This runs on robot (motion-planner) episodes at L0 of the calibration and test tasks;
human video segmentation needs the perception front end (Week 4).

    python -m qap.intent.segmentation --ckpt $QAP_DATA_ROOT/runs/goal_head_c3/ckpt.pt
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from qap.common.io import iter_episode_files, save_json
from qap.common.paths import IG_LEROBOT_DIR, episodes_dir, sub
from qap.common.tasks import dataset_id
from qap.intent.goal_head import encode, load_goal_head, pad_cat, pad_obj, split_tasks
from qap.state.categories import CategoryVocab

GT_SIM = IG_LEROBOT_DIR / "task_desc" / "gt_desc" / "sim.json"
_PHASE = re.compile(r"\(([a-z])\)\s*([^()]*)")
_IDLE = re.compile(r"remain(s)?\s+(still|stationary)|stays?\s+still|does\s+not\s+move|stationary|idle", re.I)


def gt_phases(task: str, level: str = "L0") -> Optional[List[str]]:
    try:
        d = json.load(open(GT_SIM, encoding="utf-8-sig"))
    except Exception:
        return None
    txt = d.get(dataset_id(task, level))
    if not txt:
        return None
    return [p.strip(" ;,.") for _, p in _PHASE.findall(txt) if not _IDLE.search(p)]


def boundaries(codes: np.ndarray, onsets: np.ndarray, w: int = 5, k: float = 3.0, min_gap: int = 15) -> np.ndarray:
    T = len(codes)
    c = np.zeros(T)
    if T > w:
        c[w:] = np.linalg.norm(codes[w:] - codes[:-w], axis=1)
    med = np.median(c)
    mad = np.median(np.abs(c - med)) + 1e-9
    thr = med + k * mad
    peaks = [t for t in range(1, T - 1) if c[t] > thr and c[t] >= c[t - 1] and c[t] >= c[t + 1]]
    cand = sorted(set(int(t) for t in onsets if 0 < t < T) | set(peaks))
    out: List[int] = []
    for t in cand:
        if not out or t - out[-1] >= min_gap:
            out.append(t)
    return np.asarray(out, dtype=np.int64)


def segment_episode(model, f: Path, vocab: CategoryVocab, device, **kw) -> Optional[Dict]:
    side = f.with_suffix(".json")
    meta = json.load(open(side, encoding="utf-8")) if side.exists() else {}
    with np.load(f) as z:
        obj, succ = z["obj"], z["success"]
        onsets = z["onsets"][:, 0] if z["onsets"].size else np.zeros(0, np.int64)
        names = meta.get("obj_categories")
        cat = np.array([vocab.id(x) for x in names], np.int64) if names else z["obj_cat"].astype(np.int64)
    if not succ.any():
        return None
    T = obj.shape[0]
    codes = encode(model, pad_obj(obj), np.repeat(pad_cat(cat)[None], T, 0), device)
    b = boundaries(codes, onsets, **kw)
    t_succ = int(np.argmax(succ > 0))
    return dict(T=T, n_boundaries=int(len(b)), n_segments=int(len(b) + 1), n_onsets=int(len(onsets)),
                success_onset=t_succ, boundaries=b.tolist())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--episodes", type=int, default=10, help="per task")
    ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--k", type=float, default=3.0)
    ap.add_argument("--min-gap", type=int, default=15)
    ap.add_argument("--tol", type=int, default=15)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    model = load_goal_head(args.ckpt, args.device)
    vocab = CategoryVocab()
    sp = split_tasks()
    res: Dict = {}
    rows = []
    for split in ("calibration", "test"):
        for task in sp[split]:
            phases = gt_phases(task)
            d = episodes_dir("mp") / task / "L0"
            files = sorted(iter_episode_files(d))[: args.episodes] if d.exists() else []
            eps = []
            for f in files:
                r = segment_episode(model, f, vocab, args.device, w=args.window, k=args.k, min_gap=args.min_gap)
                if r is None:
                    continue
                b = np.asarray(r["boundaries"] + [r["T"] - 1])
                r["success_hit"] = bool(np.abs(b - r["success_onset"]).min() <= args.tol)
                eps.append(r)
            if not eps:
                continue
            n_ph = len(phases) if phases else None
            segs = np.array([e["n_segments"] for e in eps])
            ons = np.array([e["n_onsets"] + 1 for e in eps])
            res[task] = dict(split=split, n_phases=n_ph, phases=phases, n_episodes=len(eps),
                             segments_mean=float(segs.mean()), onset_only_segments_mean=float(ons.mean()),
                             abs_err=float(np.abs(segs - n_ph).mean()) if n_ph else None,
                             within1=float((np.abs(segs - n_ph) <= 1).mean()) if n_ph else None,
                             onset_only_abs_err=float(np.abs(ons - n_ph).mean()) if n_ph else None,
                             success_recall=float(np.mean([e["success_hit"] for e in eps])))
            rows.append(res[task])
            print(f"{task:22s} phases {n_ph}  segments {segs.mean():.1f} (onsets only {ons.mean():.1f})  "
                  f"success onset recall {res[task]['success_recall']:.2f}", flush=True)
    ok = [r for r in rows if r["abs_err"] is not None]
    summary = dict(tasks=len(rows),
                   abs_err=float(np.mean([r["abs_err"] for r in ok])) if ok else None,
                   within1=float(np.mean([r["within1"] for r in ok])) if ok else None,
                   onset_only_abs_err=float(np.mean([r["onset_only_abs_err"] for r in ok])) if ok else None,
                   success_recall=float(np.mean([r["success_recall"] for r in rows])) if rows else None)
    out = sub("week3", "goalhead") / f"segmentation_{args.ckpt.parent.name}.json"
    save_json(dict(summary=summary, per_task=res, args={k: str(v) for k, v in vars(args).items()}), out)
    print(json.dumps(summary, indent=1))
    print(f"results {out}")


if __name__ == "__main__":
    main()
