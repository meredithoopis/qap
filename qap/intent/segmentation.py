"""Demonstration segmentation at contact onsets and goal-code changes (proposal Sec. 4.1),
checked against the IG sub-goal phases.

For one episode: codes g_t = g_phi(psi(x_t)) every frame; change signal
c_t = ||g_t - g_{t-w}||; a boundary is placed at every contact onset and at every local
maximum of c_t above median(c) + k * MAD(c); boundaries closer than `min_gap` frames are
merged (the earlier one is kept). A step is the span between two boundaries.

Reference: IG's ground-truth task descriptions list sub-goal phases "(a) ... (b) ...";
phases that say an arm stays still are not steps. We compare the number of segments with
the number of phases, and check that the success onset (first frame with success = 1) lies
within `tol` frames of a boundary or of the episode end. Since many boundaries make that check
easy, "chance" reports the share of all frames within `tol` of a boundary.

The setting (window, k, min_gap, contact onsets on/off; k = inf means no code-change peaks) is
chosen on the calibration tasks by segment-count error and then reported on the test tasks,
next to the default (w=5, k=3, min_gap=15), onsets alone, and a constant-count baseline
(n equal segments for every episode, n chosen on calibration), which shows how much of the
count score a fixed prior gets without looking at the episode.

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


def boundaries(codes: np.ndarray, onsets: np.ndarray, w: int = 5, k: float = 3.0, min_gap: int = 15,
               use_onsets: bool = True) -> np.ndarray:
    """k = inf: no code-change peaks (contact onsets only, merged by min_gap)."""
    T = len(codes)
    peaks: List[int] = []
    if np.isfinite(k):
        c = np.zeros(T)
        if T > w:
            c[w:] = np.linalg.norm(codes[w:] - codes[:-w], axis=1)
        med = np.median(c)
        mad = np.median(np.abs(c - med)) + 1e-9
        thr = med + k * mad
        peaks = [t for t in range(1, T - 1) if c[t] > thr and c[t] >= c[t - 1] and c[t] >= c[t + 1]]
    ons = set(int(t) for t in onsets if 0 < t < T) if use_onsets else set()
    cand = sorted(ons | set(peaks))
    out: List[int] = []
    for t in cand:
        if not out or t - out[-1] >= min_gap:
            out.append(t)
    return np.asarray(out, dtype=np.int64)


def load_episode(model, f: Path, vocab: CategoryVocab, device) -> Optional[Dict]:
    """Codes of every frame plus contact onsets and the success onset (encoded once, reused by the grid)."""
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
    return dict(T=T, codes=codes, onsets=np.asarray(onsets), success_onset=int(np.argmax(succ > 0)))


def score(data: Dict[str, Dict], cfg: Dict, tol: int) -> Dict:
    """Per-task and pooled scores of one setting. data[task] = dict(n_phases, episodes)."""
    per_task = {}
    for task, d in data.items():
        segs, hits, cover = [], [], []
        for e in d["episodes"]:
            if "uniform" in cfg:                      # baseline: n equal segments, no use of the episode
                n = int(cfg["uniform"])
                b = np.asarray([int(round(e["T"] * i / n)) for i in range(1, n)], dtype=np.int64)
            else:
                b = boundaries(e["codes"], e["onsets"], **cfg)
            segs.append(len(b) + 1)
            bb = np.asarray(b.tolist() + [e["T"] - 1])
            hits.append(bool(np.abs(bb - e["success_onset"]).min() <= tol))
            # share of frames within tol of a boundary: the success recall a random frame would get
            t = np.arange(e["T"])
            cover.append(float((np.abs(t[:, None] - bb[None]).min(1) <= tol).mean()))
        segs = np.asarray(segs)
        n_ph = d["n_phases"]
        ons = np.asarray([len(e["onsets"]) + 1 for e in d["episodes"]])
        per_task[task] = dict(split=d["split"], n_phases=n_ph, n_episodes=len(segs),
                              segments_mean=float(segs.mean()), onset_only_segments_mean=float(ons.mean()),
                              abs_err=float(np.abs(segs - n_ph).mean()) if n_ph else None,
                              within1=float((np.abs(segs - n_ph) <= 1).mean()) if n_ph else None,
                              onset_only_abs_err=float(np.abs(ons - n_ph).mean()) if n_ph else None,
                              success_recall=float(np.mean(hits)), chance_recall=float(np.mean(cover)))
    rows = list(per_task.values())
    ok = [r for r in rows if r["abs_err"] is not None]

    def m(key, rs):
        return float(np.mean([r[key] for r in rs])) if rs else None
    summary = dict(tasks=len(rows), abs_err=m("abs_err", ok), within1=m("within1", ok),
                   onset_only_abs_err=m("onset_only_abs_err", ok), segments_mean=m("segments_mean", rows),
                   success_recall=m("success_recall", rows), chance_recall=m("chance_recall", rows))
    return dict(summary=summary, per_task=per_task)


def grid(windows, ks, gaps) -> List[Dict]:
    out = []
    for w in windows:
        for k in ks:
            for g in gaps:
                for on in (True, False):
                    if not np.isfinite(k) and (not on or w != windows[0]):
                        continue                      # no peaks: window is irrelevant; nothing at all without onsets
                    out.append(dict(w=int(w), k=float(k), min_gap=int(g), use_onsets=on))
    return out


def _f(x, nd: int = 2) -> str:
    return "-" if x is None else f"{x:.{nd}f}"


def _cfg_str(c: Dict) -> str:
    if "uniform" in c:
        return f"{c['uniform']} equal segments (ignores the episode)"
    k = "inf" if not np.isfinite(c["k"]) else f"{c['k']:g}"
    return f"w={c['w']} k={k} min_gap={c['min_gap']} onsets={'y' if c['use_onsets'] else 'n'}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--episodes", type=int, default=10, help="per task")
    ap.add_argument("--window", type=int, default=5, help="default setting (reported next to the tuned one)")
    ap.add_argument("--k", type=float, default=3.0)
    ap.add_argument("--min-gap", type=int, default=15)
    ap.add_argument("--tol", type=int, default=15)
    ap.add_argument("--grid-windows", type=int, nargs="+", default=[3, 5, 10, 20])
    ap.add_argument("--grid-k", type=float, nargs="+", default=[3, 5, 8, 12, 20, 40, float("inf")])
    ap.add_argument("--grid-gaps", type=int, nargs="+", default=[15, 30, 45, 60, 90])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    model = load_goal_head(args.ckpt, args.device)
    vocab = CategoryVocab()
    sp = split_tasks()
    data: Dict[str, Dict[str, Dict]] = {"calibration": {}, "test": {}}
    for split in ("calibration", "test"):
        for task in sp[split]:
            phases = gt_phases(task)
            d = episodes_dir("mp") / task / "L0"
            files = sorted(iter_episode_files(d))[: args.episodes] if d.exists() else []
            eps = [e for e in (load_episode(model, f, vocab, args.device) for f in files) if e is not None]
            if eps:
                data[split][task] = dict(split=split, n_phases=len(phases) if phases else None, phases=phases,
                                         episodes=eps)
        print(f"{split}: {len(data[split])} tasks, {sum(len(v['episodes']) for v in data[split].values())} episodes")

    default = dict(w=args.window, k=args.k, min_gap=args.min_gap, use_onsets=True)
    onset_gap = dict(w=args.window, k=float("inf"), min_gap=args.min_gap, use_onsets=True)
    # choose the setting on the calibration tasks only: lowest segment-count error, then more within +-1
    cands = grid(args.grid_windows, args.grid_k, args.grid_gaps)
    table = []
    for c in cands:
        s = score(data["calibration"], c, args.tol)["summary"]
        if s["abs_err"] is not None:
            table.append((s["abs_err"], -s["within1"], c, s))
    if not table:
        raise SystemExit("no calibration task with ground-truth phases")
    table.sort(key=lambda r: (r[0], r[1]))
    best = table[0][2]
    print(f"\ngrid: {len(table)} settings scored on calibration tasks; best 8:")
    for err, nw, c, s in table[:8]:
        print(f"  {_cfg_str(c):42s} abs_err {err:.2f}  within1 {-nw:.2f}  segments {s['segments_mean']:.1f}")
    best_codes = [r for r in table if np.isfinite(r[2]["k"])][0]
    print(f"  best setting that uses code-change peaks: {_cfg_str(best_codes[2])} abs_err {best_codes[0]:.2f}")

    # constant-count baseline: the same number of equal segments for every episode, count chosen on calibration
    uni = sorted(((score(data["calibration"], dict(uniform=n), args.tol)["summary"]["abs_err"], n)
                  for n in range(1, 13)))[0][1]
    settings = {"default": default, "tuned": best, "tuned_with_codes": best_codes[2], "onsets_merged": onset_gap,
                "uniform": dict(uniform=uni)}
    res: Dict = dict(tuned_on="calibration", criterion="abs_err, then within1", tol=args.tol,
                     settings={n: (dict(c, k=str(c["k"])) if "k" in c else c) for n, c in settings.items()}, splits={})
    for split in ("calibration", "test"):
        res["splits"][split] = {n: score(data[split], c, args.tol) for n, c in settings.items()}
    for split in ("calibration", "test"):
        print(f"\n{split}" + ("  (tuned settings are in-sample here)" if split == "calibration" else ""))
        print(f"  {'setting':18s} {'config':42s} {'abs_err':>7s} {'within1':>7s} {'segs':>5s} {'succ_rec':>8s} {'chance':>6s}")
        for n, c in settings.items():
            s = res["splits"][split][n]["summary"]
            print(f"  {n:18s} {_cfg_str(c):42s} {_f(s['abs_err']):>7s} {_f(s['within1']):>7s} "
                  f"{_f(s['segments_mean'], 1):>5s} {_f(s['success_recall']):>8s} {_f(s['chance_recall']):>6s}")
        s0 = res["splits"][split]["default"]["summary"]
        print(f"  {'onset count (raw)':18s} {'contact onsets + 1, no merging':42s} {_f(s0['onset_only_abs_err']):>7s}")
    print("\nper test task (tuned):")
    for t, r in res["splits"]["test"]["tuned"]["per_task"].items():
        print(f"  {t:22s} phases {r['n_phases']}  segments {r['segments_mean']:.1f} "
              f"(onsets only {r['onset_only_segments_mean']:.1f})  success recall {r['success_recall']:.2f} "
              f"(chance {r['chance_recall']:.2f})")
    out = sub("week3", "goalhead") / f"segmentation_{args.ckpt.parent.name}.json"
    save_json(dict(res, phases={t: d["phases"] for sp_ in data.values() for t, d in sp_.items()},
                   args={k: str(v) for k, v in vars(args).items()}), out)
    print(f"results {out}")


if __name__ == "__main__":
    main()
