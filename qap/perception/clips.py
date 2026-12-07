"""Key frames of the human clips for pose estimation (CPU; main venv).

For every (human dataset, episode) used by the multi-step instances: --frames key frames spread
uniformly over the clip (first and last frame included; timing perturbations change when a
frame is shown, not what the end state is), each with
    rgb    zed2i colour                         [n, H, W, 3] uint8
    depth  zed2i depth in metres                [n, H, W] float32 (decoded value x depth_scale)
    mask   object ids of the task's object map  [n, H, W] uint8 (0 = none; i+1 = objects[i])
downscaled by --scale (K is scaled with it). Masks come from the IG maskgen output
($QAP_HUMAN_MASK_ROOT/human_H<N>/, video key observation.images.zed2i_mask).
-> week4/perception/clips/<hid>_ep<k>.npz

    python -m qap.perception.clips --list F.txt   # '<hid> <episode>' per needed clip (maskgen input)
    python -m qap.perception.clips --check        # depth encoding + mask availability, prints only
    python -m qap.perception.clips [--frames 8 --scale 0.5]
"""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from typing import Dict, List, Optional

import numpy as np

from qap.common.io import load_json
from qap.perception.common import (DEPTH_KEY, MASK_KEY, RGB_KEY, intrinsics, mask_root, needed_clips, perc_dir)
from qap.perception.objects import words


@lru_cache(maxsize=None)
def _mask_dataset(hid: str):
    import sys

    from qap.common.paths import REPO_ROOT
    sys.path.insert(0, str(REPO_ROOT))
    from examples.baselines.lerobot_dataset.lerobot_dataset import LeRobotDataset

    root = mask_root()
    if root is None or not (root / hid).exists():
        return None
    return LeRobotDataset(repo_id=hid, root=root / hid, video_backend="pyav", tolerance_s=1e-3)


def _snap(ds, T: float, ts: List[float]) -> List[float]:
    n_frames = max(1, int(round(T * ds.fps)))
    k = np.clip(np.rint(np.asarray(ts, np.float64) * ds.fps), 0, n_frames - 1).astype(np.int64)
    return [float(i) / ds.fps for i in k]


def read_key(ds, key: str, ep: int, ts: List[float]) -> np.ndarray:
    """[k, H, W, C] float32 as decoded by LeRobot (usually in [0, 1])."""
    x = ds._query_videos({key: ts}, ep)[key]
    x = x.numpy() if hasattr(x, "numpy") else np.asarray(x)
    if x.ndim == 3:
        x = x[None]
    if x.shape[1] in (1, 3):
        x = x.transpose(0, 2, 3, 1)
    return x.astype(np.float32)


def mask_labels(hid: str) -> Dict[int, str]:
    root = mask_root()
    if root is None:
        return {}
    for p in (root / hid / "meta" / "mask_labels").glob(f"*/{MASK_KEY}/global.json"):
        return {int(k): str(v) for k, v in json.load(open(p, encoding="utf-8")).items()}
    return {}


def label_to_object(labels: Dict[int, str], objects: List[Dict]) -> Dict[int, int]:
    """mask id -> index into the task's object map (exact label match first, then shared words)."""
    out = {}
    for mid, lab in labels.items():
        l = lab.strip().lower()
        hit = [i for i, o in enumerate(objects) if o["label"].strip().lower() == l]
        if not hit:
            lw = set(words(lab))
            sc = [(len(lw & set(words(o["label"]))), i) for i, o in enumerate(objects)]
            sc = [s for s in sc if s[0] > 0]
            hit = [max(sc)[1]] if sc else []
        if hit:
            out[mid] = hit[0]
    return out


def resize(img: np.ndarray, scale: float, nearest: bool = False) -> np.ndarray:
    if scale == 1.0:
        return img
    import cv2

    h, w = img.shape[:2]
    return cv2.resize(img, (int(round(w * scale)), int(round(h * scale))),
                      interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_AREA)


def check() -> None:
    from qap.multistep import human

    clips = needed_clips()
    if not clips:
        raise SystemExit("no instances: run Week 3 STAGE=compose first")
    name, c = next(iter(sorted(clips.items())))
    ds, ep, T = human.clip(c["hid"], c["ep"])
    feats = ds.meta.info.get("features", {})
    print(f"{len(clips)} clips needed; checking {name} (T = {T:.1f} s, fps {ds.fps})")
    for k in (RGB_KEY, DEPTH_KEY):
        print(f"  {k}: {json.dumps(feats.get(k), default=str)[:600]}")
    if DEPTH_KEY in feats:
        d = read_key(ds, DEPTH_KEY, ep, _snap(ds, T, [0.0, T / 2]))
        print(f"  decoded depth: shape {d.shape}, dtype {d.dtype}, min {d.min():.5f}, max {d.max():.5f}, "
              f"median {np.median(d):.5f}, channels equal: {bool(np.allclose(d[..., 0], d[..., -1]))}")
        print("  -> depth_scale = metres per decoded unit. Example: values in [0, 1] from a 16-bit video of "
              "millimetres need depth_scale = 65.535; check against a known distance (table ~0.6-1.0 m).")
    else:
        print(f"  WARNING: {DEPTH_KEY} not in this dataset")
    root = mask_root()
    print(f"QAP_HUMAN_MASK_ROOT = {root}")
    mds = _mask_dataset(c["hid"])
    if mds is None:
        print("  masks: NOT FOUND (run IG maskgen for the human tasks, see WEEK4_RUN_GUIDE.md)")
    else:
        print(f"  masks: {MASK_KEY} in {c['hid']}: {MASK_KEY in mds.meta.info.get('features', {})}; "
              f"labels {mask_labels(c['hid'])}")


def extract(name: str, c: Dict, n: int, scale: float) -> Optional[str]:
    from qap.multistep import human

    out = perc_dir("clips") / f"{name}.npz"
    if out.exists():
        return None
    omap_p = perc_dir("objects") / f"{c['task']}.json"
    if not omap_p.exists():
        return f"{name}: no object map {omap_p} (run STAGE=objects)"
    objects = load_json(omap_p)["objects"]
    ds, ep, T = human.clip(c["hid"], c["ep"])
    ts = _snap(ds, T, list(np.linspace(0.0, max(0.0, T - 1.0 / ds.fps), n)))
    rgb = read_key(ds, RGB_KEY, ep, ts)
    depth = read_key(ds, DEPTH_KEY, ep, ts)[..., 0]
    mds = _mask_dataset(c["hid"])
    if mds is None:
        return f"{name}: no mask dataset under $QAP_HUMAN_MASK_ROOT"
    mraw = read_key(mds, MASK_KEY, ep, ts)[..., 0]
    mid = np.rint(mraw * 255.0 if mraw.max() <= 1.0 + 1e-6 else mraw).astype(np.int64)
    l2o = label_to_object(mask_labels(c["hid"]), objects)
    mask = np.zeros(mid.shape, np.uint8)
    for m, o in l2o.items():
        mask[mid == m] = o + 1
    K, dscale = intrinsics(c["hid"])
    K = K.copy()
    K[:2] *= scale
    rgb8 = np.clip(rgb * (255.0 if rgb.max() <= 1.0 + 1e-6 else 1.0), 0, 255).astype(np.uint8)
    np.savez_compressed(out,
                        rgb=np.stack([resize(f, scale) for f in rgb8]),
                        depth=np.stack([resize(f, scale, nearest=True) for f in depth]).astype(np.float32) * dscale,
                        mask=np.stack([resize(f, scale, nearest=True) for f in mask]),
                        t=np.asarray(ts, np.float32), K=K, T=np.float32(T),
                        objects=np.asarray(json.dumps(objects)), hid=np.asarray(c["hid"]), ep=np.int64(ep),
                        task=np.asarray(c["task"]))
    seen = sorted(set(np.unique(mask).tolist()) - {0})
    return f"{name}: {len(ts)} frames, objects seen {[objects[i - 1]['label'] for i in seen]}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--list", type=str, default=None,
                    help="write the needed clips as '<hid> <episode>' lines to this file and exit (for maskgen)")
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--scale", type=float, default=0.5)
    args = ap.parse_args()
    if args.check:
        check()
        return
    if args.list:
        clips = needed_clips()
        if not clips:
            raise SystemExit("no instances: run Week 3 STAGE=compose first")
        lines = sorted({f"{c['hid']} {c['ep']}" for c in clips.values()})
        with open(args.list, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        hids = sorted({c["hid"] for c in clips.values()})
        print(f"{len(lines)} clips in {len(hids)} human datasets ({','.join(hids)}) -> {args.list}")
        return
    clips = needed_clips()
    perc_dir("clips").mkdir(parents=True, exist_ok=True)
    print(f"{len(clips)} clips -> {perc_dir('clips')}", flush=True)
    fails = 0
    for i, (name, c) in enumerate(sorted(clips.items())):
        try:
            msg = extract(name, c, args.frames, args.scale)
        except SystemExit:
            raise
        except Exception as e:
            msg, fails = f"{name}: FAILED {type(e).__name__}: {e}", fails + 1
        if msg:
            print(f"[{i + 1}/{len(clips)}] {msg}", flush=True)
    print(f"done, {fails} failures")


if __name__ == "__main__":
    main()
