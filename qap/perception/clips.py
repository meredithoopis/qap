"""Key frames of the human clips for pose estimation (CPU; main venv).

For every (human dataset, episode) used by the multi-step instances: --frames key frames spread
uniformly over the clip (first and last frame included; timing perturbations change when a
frame is shown, not what the end state is), each with
    rgb    colour of camera $QAP_HUMAN_CAM       [n, H, W, 3] uint8
    depth  its depth in metres                  [n, H, W] float32 (IG hue encoding, 0 = invalid)
    mask   object ids of the task's object map  [n, H, W] uint8 (0 = none; i+1 = objects[i])
downscaled by --scale (K is scaled with it). The camera is $QAP_HUMAN_CAM (default cam2, the
top-down RealSense; zed2i has no depth in the released data). Masks: the first of
$QAP_HUMAN_MASK_ROOT/human_H<N>/ (IG maskgen output) and $QAP_HUMAN_ROOT/human_H<N>/ (the released
data) whose info.json has observation.images.<cam>_mask.
-> week4/perception/clips/<hid>_ep<k>.npz

    python -m qap.perception.clips --list F.txt   # '<hid> <episode>' per needed clip (maskgen input)
    python -m qap.perception.clips --check        # every camera: depth encoding, masks, previews
    python -m qap.perception.clips --peek human_H22   # start / middle / end previews of 2 used episodes
    python -m qap.perception.clips [--frames 8 --scale 0.5]
"""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from typing import Dict, List, Optional

import numpy as np

from qap.common.io import load_json
from qap.perception.common import (CAMS, DEPTH_KEY, HUMAN_CAM, MASK_KEY, RGB_KEY, cam_keys, decode_hue_depth,
                                   depth_metres, intrinsics, mask_roots, needed_clips, perc_dir)
from qap.perception.objects import words


def _mask_root_of(hid: str, key: str = MASK_KEY):
    """First root whose copy of `hid` has the mask video `key`, else None."""
    for root in mask_roots():
        info = root / hid / "meta" / "info.json"
        if info.exists() and key in json.load(open(info, encoding="utf-8")).get("features", {}):
            return root
    return None


@lru_cache(maxsize=None)
def _mask_dataset(hid: str, key: str = MASK_KEY):
    import sys

    from qap.common.paths import REPO_ROOT
    sys.path.insert(0, str(REPO_ROOT))
    from examples.baselines.lerobot_dataset.lerobot_dataset import LeRobotDataset

    root = _mask_root_of(hid, key)
    if root is None:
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


def mask_labels(hid: str, key: str = MASK_KEY) -> Dict[int, str]:
    root = _mask_root_of(hid, key)
    if root is None:
        return {}
    for p in (root / hid / "meta" / "mask_labels").glob(f"*/{key}/global.json"):
        return {int(k): str(v) for k, v in json.load(open(p, encoding="utf-8")).items()}
    return {}


def label_to_object(labels: Dict[int, str], objects: List[Dict]) -> Dict[int, int]:
    """mask id -> index into the task's object map (exact label match first, then shared words)."""
    out = {}
    for mid, lab in labels.items():
        l = lab.strip().lower()
        hit = [i for i, o in enumerate(objects) if o["label"].strip().lower() == l]
        if not hit:
            # GroundingDINO sometimes returns a fragment of the prompt ("cyan", "small"): a fragment
            # that fits several objects equally well is ambiguous and is left out
            lw = set(words(lab))
            sc = [(len(lw & set(words(o["label"]))), i) for i, o in enumerate(objects)]
            sc = [s for s in sc if s[0] > 0]
            best = max((s[0] for s in sc), default=0)
            top = [i for s, i in sc if s == best]
            hit = top if len(top) == 1 else []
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


def _depth_stats(d: np.ndarray) -> str:
    """Per-channel min / median / max of decoded depth frames [k, H, W, C]."""
    chans = []
    for i in range(d.shape[-1]):
        x = d[..., i]
        chans.append(f"ch{i} min {x.min():.5f} median {np.median(x):.5f} max {x.max():.5f}")
    return "; ".join(chans)


def _preview(ds, mds, cam: str, ep: int, t: float, labels: Dict[int, str], out) -> None:
    """RGB | depth (colour-mapped, 2-98th percentile) | mask overlay of one frame, as a PNG."""
    import cv2

    rk, dk, mk = cam_keys(cam)
    feats = ds.meta.info.get("features", {})
    rgb = read_key(ds, rk, ep, [t])[0]
    rgb = np.clip(rgb * (255.0 if rgb.max() <= 1.0 + 1e-6 else 1.0), 0, 255).astype(np.uint8)
    panels = [rgb]
    if dk in feats:
        d = decode_hue_depth(read_key(ds, dk, ep, [t])[0])
        v = d[d > 0]
        lo, hi = np.percentile(v, [2, 98]) if v.size else (0.0, 1.0)
        dn = np.clip((d - lo) / max(hi - lo, 1e-9) * 255.0, 0, 255).astype(np.uint8)
        dc = cv2.applyColorMap(dn, cv2.COLORMAP_TURBO)[..., ::-1].copy()
        dc[d <= 0] = 0
        cv2.putText(dc, f"{lo:.2f}-{hi:.2f} m", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        panels.append(dc)
    if mds is not None:
        m = read_key(mds, mk, ep, [t])[0][..., 0]
        mid = np.rint(m * 255.0 if m.max() <= 1.0 + 1e-6 else m).astype(np.int64)
        ov = rgb.copy()
        rng = np.random.default_rng(0)
        for v in sorted(set(np.unique(mid).tolist()) - {0}):
            col = rng.integers(64, 256, 3)
            ov[mid == v] = (0.45 * ov[mid == v] + 0.55 * col).astype(np.uint8)
            ys, xs = np.nonzero(mid == v)
            cv2.putText(ov, str(labels.get(v, v)), (int(xs.mean()), int(ys.mean())),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        panels.append(ov)
    h = 360
    panels = [cv2.resize(p, (int(round(p.shape[1] * h / p.shape[0])), h)) for p in panels]
    cv2.imwrite(str(out), np.concatenate(panels, axis=1)[..., ::-1])


FX_CANDIDATES = (385.0, 610.0)   # RealSense colour at 640x480: D455-class (wide) vs D415/D435-class


def _object_sizes(ds, mds, cam: str, ep: int, t: float, labels: Dict[int, str]) -> None:
    """Pixel extent (major / minor axis, 2nd-98th percentile) and median depth of every mask in one
    frame, with the metric size each candidate focal length implies: the focal length that gives
    the objects their real size is the camera's."""
    rk, dk, mk = cam_keys(cam)
    z = decode_hue_depth(read_key(ds, dk, ep, [t])[0])
    m = read_key(mds, mk, ep, [t])[0][..., 0]
    mid = np.rint(m * 255.0 if m.max() <= 1.0 + 1e-6 else m).astype(np.int64)
    for v in sorted(set(np.unique(mid).tolist()) - {0}):
        ys, xs = np.nonzero(mid == v)
        zz = z[ys, xs]
        zz = zz[zz > 0]
        if len(xs) < 50 or zz.size < 20:
            continue
        P = np.stack([xs, ys], 1).astype(np.float64)
        P -= P.mean(0)
        _, _, Vt = np.linalg.svd(P, full_matrices=False)
        proj = P @ Vt.T
        ext = np.percentile(proj, 98, axis=0) - np.percentile(proj, 2, axis=0)
        Z = float(np.median(zz))
        sizes = ", ".join(f"fx {f:.0f}: {ext[0] * Z / f * 100:.1f} x {ext[1] * Z / f * 100:.1f} cm" for f in FX_CANDIDATES)
        print(f"    object {labels.get(v, v)!r}: {ext[0]:.0f} x {ext[1]:.0f} px at {Z:.3f} m -> {sizes}")


def check(n_preview: int = 3) -> None:
    """Every human camera of the first needed clip: features, decoded depth range, masks and label
    maps. Writes previews (RGB | depth | masks) of one clip from up to n_preview datasets."""
    from qap.multistep import human

    clips = needed_clips()
    if not clips:
        raise SystemExit("no instances: run Week 3 STAGE=compose first")
    items = sorted(clips.items())
    name, c = items[0]
    ds, ep, T = human.clip(c["hid"], c["ep"])
    feats = ds.meta.info.get("features", {})
    print(f"{len(clips)} clips needed; checking {name} (T = {T:.1f} s, fps {ds.fps}); "
          f"perception camera QAP_HUMAN_CAM = {HUMAN_CAM}")
    print(f"mask roots, in order: {[str(r) for r in mask_roots()]}")
    for cam in CAMS:
        rk, dk, mk = cam_keys(cam)
        print(f"[{cam}]")
        f = feats.get(rk) or {}
        print(f"  rgb: shape {f.get('shape')}, info {json.dumps(f.get('info'), default=str)[:300]}")
        if dk in feats:
            print(f"  depth feature: {json.dumps(feats[dk], default=str)[:600]}")
            d = read_key(ds, dk, ep, _snap(ds, T, [0.0, T / 2]))
            print(f"  decoded depth video: shape {d.shape}, {_depth_stats(d)}, "
                  f"channels equal: {bool(np.allclose(d[..., 0], d[..., -1]))}")
            z = decode_hue_depth(d)
            v = z[z > 0]
            if v.size:
                print(f"  metric depth (hue / 300 x 4 m): valid {v.size / z.size:.0%}, "
                      f"p5 {np.percentile(v, 5):.3f} m, median {np.median(v):.3f} m, p95 {np.percentile(v, 95):.3f} m")
            else:
                print("  metric depth: no valid pixel (not IG's hue encoding?)")
        else:
            print("  depth: none")
        root = _mask_root_of(c["hid"], mk)
        labels = mask_labels(c["hid"], mk)
        print(f"  masks: {mk} in {root / c['hid'] if root else 'NOT FOUND'}; labels {labels}")
        if root is not None and dk in feats:
            _object_sizes(ds, _mask_dataset(c["hid"], mk), cam, ep, _snap(ds, T, [0.0])[0], labels)
    print("-> depth: IG hue encoding over [0, 4] m (cameras.json depth_encoding / depth_range); "
          "object sizes above: pick the fx that makes them real-sized.")
    out_dir = perc_dir("check")
    out_dir.mkdir(parents=True, exist_ok=True)
    seen = set()
    for name, c in items:
        if c["hid"] in seen or len(seen) >= n_preview:
            continue
        seen.add(c["hid"])
        ds, ep, T = human.clip(c["hid"], c["ep"])
        t = _snap(ds, T, [T / 2])[0]
        for cam in CAMS:
            mk = cam_keys(cam)[2]
            out = out_dir / f"{name}_{cam}.png"
            try:
                _preview(ds, _mask_dataset(c["hid"], mk), cam, ep, t, mask_labels(c["hid"], mk), out)
                print(f"preview -> {out}")
            except Exception as e:
                print(f"preview {name} {cam}: FAILED {type(e).__name__}: {e}")


def peek(hid: str, n_eps: int = 2, n_t: int = 3) -> None:
    """Previews (RGB | depth | labelled masks) at the start, middle and end of the first n_eps
    episodes of `hid` that the instances use, to see which human object is which."""
    from qap.multistep import human

    eps = sorted({c["ep"] for c in needed_clips().values() if c["hid"] == hid})[:n_eps]
    if not eps:
        raise SystemExit(f"{hid}: no clip of this dataset is used by the instances")
    out_dir = perc_dir("check")
    out_dir.mkdir(parents=True, exist_ok=True)
    mds, labels = _mask_dataset(hid), mask_labels(hid)
    print(f"{hid} mask labels: {labels}")
    for ep in eps:
        ds, ep, T = human.clip(hid, ep)
        for i, t in enumerate(_snap(ds, T, list(np.linspace(0.0, max(0.0, T - 1.0 / ds.fps), n_t)))):
            out = out_dir / f"peek_{hid}_ep{ep:04d}_{i}.png"
            _preview(ds, mds, HUMAN_CAM, ep, t, labels, out)
            print(f"{hid} episode {ep}: t = {t:.1f} of {T:.1f} s -> {out}")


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
    depth = depth_metres(c["hid"], read_key(ds, DEPTH_KEY, ep, ts))
    mds = _mask_dataset(c["hid"])
    if mds is None:
        return f"{name}: no {MASK_KEY} video under {[str(r) for r in mask_roots()]}"
    mraw = read_key(mds, MASK_KEY, ep, ts)[..., 0]
    mid = np.rint(mraw * 255.0 if mraw.max() <= 1.0 + 1e-6 else mraw).astype(np.int64)
    l2o = label_to_object(mask_labels(c["hid"]), objects)
    mask = np.zeros(mid.shape, np.uint8)
    for m, o in l2o.items():
        mask[mid == m] = o + 1
    K, _ = intrinsics(c["hid"])
    K = K.copy()
    K[:2] *= scale
    rgb8 = np.clip(rgb * (255.0 if rgb.max() <= 1.0 + 1e-6 else 1.0), 0, 255).astype(np.uint8)
    np.savez_compressed(out,
                        rgb=np.stack([resize(f, scale) for f in rgb8]),
                        depth=np.stack([resize(f, scale, nearest=True) for f in depth]).astype(np.float32),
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
    ap.add_argument("--peek", type=str, default=None,
                    help="human dataset (e.g. human_H22): previews at the start / middle / end of 2 used episodes")
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--scale", type=float, default=0.5)
    args = ap.parse_args()
    if args.check:
        check()
        return
    if args.peek:
        peek(args.peek)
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
