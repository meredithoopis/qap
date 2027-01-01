"""Record the two-box scenes: find a layout that works, then planner attempts and play per scene.

    python -m qap.pilot.record look      choose where the boxes stand (both reachable, no collisions) and draw every
                                         condition -> pilot/layout.json, pilot/scenes.png
    python -m qap.pilot.record scenes    per (condition, seed): one planner attempt per box and play from the reset state
                                         -> pilot/scenes/<condition>/s<seed>.npz + .json

Which box stands where alternates with the seed, so position says nothing about the right choice.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
import traceback
from pathlib import Path
from typing import Dict, List

import numpy as np

from qap.common.io import load_json, save_json
from qap.common.paths import sub
from qap.common.timeout import time_limit, trial_timeout

OPTIONS = ("demo", "sub")
CONDITIONS = ("oo", "os", "so", "ss")
EXPECTED = {"oo": "C", "os": "C", "so": "S", "ss": "A"}
SEED0 = 9000                      # disjoint from every earlier seed range
LEFT_BASE = np.array([-0.60, -0.30])
DROP_DX = dict(demo=0.0, sub=-0.1)                     # release points, as in scene.DROP


def root() -> Path:
    return sub("pilot")


def scene_file(cond: str, seed: int) -> Path:
    return root() / "scenes" / cond / f"s{seed}.npz"


def layout_kwargs(layout: Dict, swap: int) -> Dict:
    p, q = layout["p"], layout["q"]
    return dict(pos_demo=q if swap else p, pos_sub=p if swap else q)


# ---------------------------------------------------------------------- one scene
def recorder(cond: str, kw: Dict, render: bool, max_steps=None):
    from qap.pilot.scene import make
    from qap.state.recorder import StateRecorder

    return StateRecorder(make(cond, render=render, **kw), task="PutBox", sim_state_every=10 ** 6, level="L0",
                         max_steps=max_steps)


def shot(env) -> np.ndarray:
    im = env.unwrapped.render_rgb_array()
    im = im.detach().cpu().numpy() if hasattr(im, "detach") else np.asarray(im)
    return (im[0] if im.ndim == 4 else im).astype(np.uint8)


def attempt(rec, option: str, seed: int) -> Dict:
    """One planner attempt: {ok, planned, err, arr}. ok = the food ends up inside that box, released."""
    from qap.pilot.scene import solve

    planned, err = False, None
    rec.max_steps = None
    try:
        with time_limit(trial_timeout(120)):
            planned = bool(solve(rec, option, seed))
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
    arr = rec.episode_arrays()
    if not arr:
        raise RuntimeError(f"no states recorded: {err}")
    inside = arr["preds"][:, rec.ex.pred_names.index(f"inside_{option}")].astype(bool)
    c, z = rec.unwrapped.food_position()
    return dict(ok=bool(inside[-1]), planned=planned, err=err, arr=arr, inside=inside,
                food=[round(float(v), 3) for v in (*c, z)], rim=rec.unwrapped._region[option]["rim"])


def record_scene(job) -> Dict:
    from qap.collect.play import play_episode
    from qap.multistep.stepbank import MAXN, _cat, _take

    cond, seeds, layout, n_play, play_steps, stride = job
    res = dict(condition=cond, scenes=0, as_expected=0, errors=0)
    t0 = time.time()
    for swap in (0, 1):
        todo = [s for s in seeds if s % 2 == swap and not scene_file(cond, s).with_suffix(".json").exists()]
        if not todo:
            continue
        kw = layout_kwargs(layout, swap)
        rec = recorder(cond, kw, render=False)
        for seed in todo:
            try:
                npz, ok, notes = {}, {}, {}
                for o in OPTIONS:
                    a = attempt(rec, o, seed)
                    arr, names = a["arr"], rec.ex.describe()["obj_names"]
                    food = next(i for i, n in enumerate(names)
                                if n not in ("062_plasticbox", "008_tray") and not n.startswith("box1"))
                    on = arr["onsets"]
                    first = [int(t) for t, _, j in on if j == food][:1]        # the grasp, not later touches
                    goal_t = np.nonzero(a["inside"])[0] if a["ok"] else np.zeros(0, int)
                    goal_t = np.unique(np.r_[goal_t[:: max(1, len(goal_t) // 4)][:4], goal_t[-1:]]).astype(int)
                    for name, idx in (("entry", first), ("goal", goal_t)):
                        npz.update({f"{name}_{o}_{k}": v for k, v in _take(arr, np.asarray(idx, int)).items()})
                    if o == OPTIONS[0]:
                        npz.update({f"s0_{k}": v for k, v in _take(arr, np.array([0])).items()})
                    ok[o] = a["ok"]
                    notes[o] = dict(planned=a["planned"], err=a["err"], food_xyz_bottom=a["food"], rim=a["rim"])
                cats = arr["obj_cat"]
                plays, on_t, n = [], [], 0
                for p in range(n_play):
                    rng = np.random.default_rng(seed * 7919 + 31 * p + CONDITIONS.index(cond))
                    rec.max_steps = play_steps
                    try:
                        rec.reset(seed=seed)
                        with time_limit(trial_timeout(120)):
                            play_episode(rec, rng, int(rng.integers(4, 10)), play_steps)
                    except Exception:
                        pass
                    pa = rec.episode_arrays()
                    if not pa:
                        continue
                    T = len(pa["robot"])
                    touch = np.array([t for t, _, j in pa["onsets"] if j == food and t < T], int)
                    idx = np.arange(0, T, stride)
                    plays += [_take(pa, idx), _take(pa, touch)]
                    on_t += list(range(n + len(idx), n + len(idx) + len(touch)))
                    n += len(idx) + len(touch)
                npz.update({f"play_{k}": v for k, v in _cat(plays).items()})
                npz["play_onset_idx"] = np.asarray(on_t, np.int64)
                c = np.zeros(MAXN, np.int64)
                c[: min(MAXN, len(cats))] = cats[:MAXN]
                npz["cat"] = c
                out = scene_file(cond, seed)
                out.parent.mkdir(parents=True, exist_ok=True)
                tmp = out.with_name(f".{out.stem}.tmp.npz")
                np.savez_compressed(tmp, **npz)
                tmp.replace(out)
                gt = "C" if ok["demo"] else "S" if ok["sub"] else "A"
                save_json(dict(condition=cond, seed=seed, swap=swap, ok=ok, gt=gt, expected=EXPECTED[cond], notes=notes,
                               n_play=n, obj_names=names, **{k: [float(x) for x in v] for k, v in kw.items()}),
                          out.with_suffix(".json"))             # written last: marks a complete scene
                res["scenes"] += 1
                res["as_expected"] += gt == EXPECTED[cond]
            except Exception:
                res["errors"] += 1
                res["last_error"] = traceback.format_exc(limit=4)
        rec.close()
    res["minutes"] = round((time.time() - t0) / 60, 1)
    return res


# ---------------------------------------------------------------------- layout
def _probe(_) -> Dict:
    from qap.pilot.scene import make

    env = make("oo", (-0.1, 0.0), (-0.1, 0.5))
    env.reset(seed=SEED0)
    u = env.unwrapped
    out = dict(sizes=u.sizes(), foot={k: v.tolist() for k, v in u.footprints().items()})
    env.close()
    return out


def candidates(foot: Dict[str, List[float]], n: int, gap: float = 0.02) -> List[Dict]:
    """Pairs of box positions (p, q) that work both ways round: no overlap with each other, the food, the left
    gripper's start or the robots, and both release points within easy reach. Nearest first, spread out."""
    F = {k: np.asarray(v) for k, v in foot.items()}
    keep_out = [np.array([-0.33, -0.38, -0.15, -0.20]), np.array([-0.05, -0.38, 0.08, -0.22])]   # food, left gripper

    def rect(o, c):
        return F[o] + np.r_[c, c]

    def apart(a, b, g):
        return max(a[0] - b[2], b[0] - a[2], a[1] - b[3], b[1] - a[3]) >= g

    def good(o, c):
        r = rect(o, c)
        d = np.linalg.norm(np.asarray(c) + [DROP_DX[o], 0.0] - LEFT_BASE)
        return 0.30 <= d <= 0.74 and r[0] >= -0.44 and all(apart(r, k, 0.0) for k in keep_out)

    grid = [(round(float(x), 3), round(float(y), 3)) for x in np.arange(-0.34, 0.15, 0.03)
            for y in np.arange(-0.20, 0.42, 0.03)]
    both = [c for c in grid if good("demo", c) and good("sub", c)]
    pairs = []
    for i, p in enumerate(both):
        for q in both[i + 1:]:
            if apart(rect("demo", p), rect("sub", q), gap) and apart(rect("demo", q), rect("sub", p), gap):
                far = max(np.linalg.norm(np.asarray(c) + [DROP_DX[o], 0.0] - LEFT_BASE) for c in (p, q) for o in OPTIONS)
                pairs.append((far, p, q))
    out: List[Dict] = []
    for far, p, q in sorted(pairs):
        v = np.r_[p, q]
        if all(np.abs(v - np.r_[c["p"], c["q"]]).max() >= 0.09 for c in out):
            out.append(dict(p=list(p), q=list(q), reach=round(float(far), 3)))
        if len(out) == n:
            break
    return out


def _try(job) -> Dict:
    k, layout, swap, cond, seeds, render = job
    res = dict(layout=k, swap=swap, condition=cond, tries=[], images=[])
    try:
        rec = recorder(cond, layout_kwargs(layout, swap), render=render)
        for s in seeds:
            for o in OPTIONS:
                if render and o == OPTIONS[0]:
                    rec.reset(seed=s)
                    res["images"].append(("start", shot(rec)))
                a = attempt(rec, o, s)
                res["tries"].append(dict(seed=s, option=o, ok=a["ok"], planned=a["planned"], err=a["err"],
                                         food=a["food"], rim=round(a["rim"], 3)))
                if render:
                    res["images"].append((f"{'hinged' if o == 'demo' else 'plastic'}: "
                                          f"{'inside' if a['ok'] else 'not inside'}", shot(rec)))
        rec.close()
    except Exception:
        res["error"] = traceback.format_exc(limit=4)
    return res


def sheet(rows: List[Dict], out: Path) -> None:
    from PIL import Image, ImageDraw

    rows = [r for r in rows if r["images"]]
    if not rows:
        return
    h, w = rows[0]["images"][0][1].shape[:2]
    im = Image.new("RGB", (w * max(len(r["images"]) for r in rows), (h + 22) * len(rows)), "white")
    d = ImageDraw.Draw(im)
    word = dict(o="open", s="shut")
    for i, r in enumerate(rows):
        for j, (title, a) in enumerate(r["images"]):
            im.paste(Image.fromarray(a[..., :3]), (j * w, i * (h + 22) + 22))
            c = r["condition"]
            d.text((j * w + 6, i * (h + 22) + 5), f"hinged {word[c[0]]}, plastic {word[c[1]]} | swap {r['swap']} | {title}",
                   fill="black")
    im.save(out)


def look(a) -> None:
    ctx = mp.get_context("spawn")
    with ctx.Pool(1) as pool:
        pr = pool.map(_probe, [0])[0]
    print("sizes in metres:", json.dumps(pr["sizes"]))
    print("table area each box needs [xlo ylo xhi yhi]:", {k: np.round(v, 3).tolist() for k, v in pr["foot"].items()})
    cand = candidates(pr["foot"], a.layouts)
    if not cand:
        raise SystemExit("no position pair fits both boxes: send the two lines above")
    seeds = [SEED0 - 100, SEED0 - 99, SEED0 - 98]               # never used for recording
    jobs = [(k, c, swap, "oo", seeds, False) for k, c in enumerate(cand) for swap in (0, 1)]
    got: Dict[int, List[Dict]] = {k: [] for k in range(len(cand))}
    with ctx.Pool(min(a.procs, len(jobs)), maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(_try, jobs):
            if "error" in r:
                print(r["error"], flush=True)
            got[r["layout"]] += [dict(t, swap=r["swap"]) for t in r["tries"]]
    best, arg = -1.0, 0
    print(f"\nlayouts, both boxes open ({2 * len(seeds)} attempts per box):  first position, second position")
    for k, c in enumerate(cand):
        rate = {o: (sum(t["ok"] for t in got[k] if t["option"] == o) / (2 * len(seeds))) for o in OPTIONS}
        print(f"  {k}: {c['p']} {c['q']} reach {c['reach']:.2f}  hinged {rate['demo']:.2f}  plastic {rate['sub']:.2f}")
        if min(rate.values()) > best:
            best, arg = min(rate.values()), k
    bad = [t for t in got[arg] if not t["ok"]]
    for t in bad[:6]:
        print(f"    failed in layout {arg}: {t}")
    lay = dict(cand[arg], rate=best, sizes=pr["sizes"], foot=pr["foot"])
    render = os.environ.get("QAP_RENDER_BACKEND", "") != "none"     # no GPU: no pictures, everything else the same
    with ctx.Pool(min(a.procs, 8), maxtasksperchild=1) as pool:
        rows = pool.map(_try, [(arg, lay, swap, c, [SEED0 - 90 + swap], render) for c in CONDITIONS for swap in (0, 1)],
                        chunksize=1)
    print(f"\nlayout {arg}, every condition (food = x, y, z of the centre, then its lowest point; inside needs lowest < rim - 0.015)")
    for r in rows:
        if "error" in r:
            print(r["error"])
        for t in r["tries"]:
            want = r["condition"][OPTIONS.index(t["option"])] == "o"
            print(f"  {r['condition']} swap {r['swap']} {t['option']:4s} inside={t['ok']!s:5s} "
                  f"{'as expected' if t['ok'] == want else 'UNEXPECTED'}  food {t['food']} rim {t['rim']} {t['err'] or ''}")
    try:
        if render:
            sheet(rows, root() / "scenes.png")
            print(f"pictures: {root() / 'scenes.png'}")
        else:
            print("no pictures without a GPU")
    except Exception as e:
        print(f"no pictures: {type(e).__name__}: {e}")
    if best < a.min_rate:
        raise SystemExit(f"STOP: the best layout reaches only {best:.2f} (< {a.min_rate}); layout.json was not written")
    save_json(lay, root() / "layout.json")
    print(f"layout {arg} ({best:.2f}) -> {root() / 'layout.json'}")


def scenes(a) -> None:
    p = root() / "layout.json"
    if not p.exists():
        raise SystemExit("run `look` first")
    lay = load_json(p)
    seeds = list(range(SEED0, SEED0 + a.seeds))
    chunks = [seeds[i:i + a.chunk] for i in range(0, len(seeds), a.chunk)]
    jobs = [(c, ch, lay, a.play, a.play_steps, a.stride) for ch in chunks for c in CONDITIONS]
    print(f"{len(CONDITIONS) * len(seeds)} scenes in {len(jobs)} jobs, {a.procs} processes", flush=True)
    tot = dict(scenes=0, as_expected=0, errors=0)
    with mp.get_context("spawn").Pool(a.procs, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(record_scene, jobs):
            for k in tot:
                tot[k] += r[k]
            print(json.dumps({k: v for k, v in r.items() if k != "last_error"}), flush=True)
            if r.get("last_error"):
                print(r["last_error"], flush=True)
    print(f"done: {tot}")
    if tot["errors"]:
        print("WARNING: some scenes failed; submit the same stage again to retry only those")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["look", "scenes"])
    ap.add_argument("--procs", type=int, default=15)
    ap.add_argument("--layouts", type=int, default=8)
    ap.add_argument("--min-rate", type=float, default=0.8)
    ap.add_argument("--seeds", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=4)
    ap.add_argument("--play", type=int, default=4, help="play episodes per scene")
    ap.add_argument("--play-steps", type=int, default=600)
    ap.add_argument("--stride", type=int, default=5)
    a = ap.parse_args()
    look(a) if a.what == "look" else scenes(a)


if __name__ == "__main__":
    main()
