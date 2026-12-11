"""Paths, camera parameters and the clip list shared by the perception stages."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from qap.common.io import load_json
from qap.common.paths import sub

CAMERAS_FILE = Path(__file__).with_name("cameras.json")
# Human rig (IG paper): cam1 / cam2 / cam3 are RealSense RGB-D views (left-frontal, top-down,
# right-frontal; 640x480 with *_depth videos), zed2i is the ego-centric RGB-only view (1280x720,
# no depth in the released data). FoundationPose needs depth, so perception uses a RealSense view.
CAMS = ("cam1", "cam2", "cam3", "zed2i")
HUMAN_CAM = os.environ.get("QAP_HUMAN_CAM", "cam2")
if HUMAN_CAM not in CAMS:
    raise SystemExit(f"QAP_HUMAN_CAM={HUMAN_CAM!r}: use one of {CAMS}")


def cam_keys(cam: str) -> Tuple[str, str, str]:
    """(rgb, depth, mask) LeRobot video keys of a human camera."""
    k = f"observation.images.{cam}"
    return k, f"{k}_depth", f"{k}_mask"


RGB_KEY, DEPTH_KEY, MASK_KEY = cam_keys(HUMAN_CAM)
# IG stores depth as a hue video: d = (z - z0) / (z1 - z0) -> hue d * 300 deg, s = v = 1; invalid
# pixels black. Human RealSense views use z in [0, 4] m (lerobot_human_dataset.decode_depth).
DEPTH_RANGE = (0.0, 4.0)


def decode_hue_depth(rgb: np.ndarray, zrange=DEPTH_RANGE, max_hue: float = 300.0,
                     min_s: float = 0.1, min_v: float = 0.1) -> np.ndarray:
    """Metric depth [..., H, W] (0 = invalid) from IG's hue-encoded depth frames [..., H, W, 3] in [0, 1]
    (or uint8), as IG's lerobot_human_dataset.decode_depth."""
    rgb = np.asarray(rgb, np.float32)
    if rgb.max() > 1.0 + 1e-6:
        rgb = rgb / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx, mn, am = rgb.max(-1), rgb.min(-1), rgb.argmax(-1)
    rng = mx - mn
    with np.errstate(divide="ignore", invalid="ignore"):
        h = np.where(am == 0, (g - b) / rng, np.where(am == 1, 2.0 + (b - r) / rng, 4.0 + (r - g) / rng)) * 60.0
        s = np.where(mx > 0, rng / mx, 0.0)
    h = np.where(h < 0, h + 360.0, h)
    ok = (rng > 0) & (s >= min_s) & (mx >= min_v) & (h <= max_hue)
    z = h / max_hue * (zrange[1] - zrange[0]) + zrange[0]
    return np.where(ok, z, 0.0).astype(np.float32)


def perc_dir(*parts: str) -> Path:
    return sub("week4", "perception", *parts)


def mask_root() -> Optional[Path]:
    """Root of the human datasets with mask videos (IG maskgen output, human_H<N>/ inside)."""
    p = os.environ.get("QAP_HUMAN_MASK_ROOT")
    return Path(p) if p else None


def mask_roots() -> List[Path]:
    """Where to look for mask videos, in order: masks of $QAP_HUMAN_CAM made again by maskgen
    (week4/perception/human_masks_<cam>, setup_week4.sbatch MG_KEY=...; only the datasets segmented
    again), the zed2i maskgen output, then the human datasets themselves (the released IG data
    already carries *_mask videos for every camera)."""
    from qap.multistep.human import human_root

    roots = [r for r in (perc_dir(f"human_masks_{HUMAN_CAM}"), mask_root(), human_root())
             if r is not None and r.exists()]
    return list(dict.fromkeys(roots))


def camera(hid: str, cam: str = HUMAN_CAM) -> Dict:
    """Parameters of one human camera: cameras.json section `cam`, overridden by '<hid>/<cam>'."""
    cfg = json.load(open(CAMERAS_FILE, encoding="utf-8"))
    c = dict(cfg.get(cam, {}))
    c.update(cfg.get(f"{hid}/{cam}", {}))
    return c


def depth_metres(hid: str, raw: np.ndarray) -> np.ndarray:
    """Decoded depth video frames [k, H, W, C] -> metres [k, H, W] (0 = invalid), per cameras.json:
    depth_encoding 'hue' (IG, default) with depth_range, or 'gray' (channel 0 x depth_scale)."""
    c = camera(hid)
    if c.get("depth_encoding", "hue") == "hue":
        return decode_hue_depth(raw, tuple(c.get("depth_range") or DEPTH_RANGE)) * float(c.get("depth_scale") or 1.0)
    return raw[..., 0].astype(np.float32) * float(c["depth_scale"])


def intrinsics(hid: str) -> Tuple[np.ndarray, float]:
    """(K [3, 3], depth_scale). Raises if cameras.json is not filled in."""
    c = camera(hid)
    missing = [k for k in ("fx", "fy", "cx", "cy") if c.get(k) is None]
    if missing:
        raise SystemExit(f"{CAMERAS_FILE}: fill in {missing} under \"{HUMAN_CAM}\" (or \"{hid}/{HUMAN_CAM}\") "
                         f"before running perception (QAP_HUMAN_CAM={HUMAN_CAM})")
    K = np.array([[c["fx"], 0.0, c["cx"]], [0.0, c["fy"], c["cy"]], [0.0, 0.0, 1.0]], np.float64)
    return K, float(c.get("depth_scale") or 1.0)


def clip_name(hid: str, ep: int) -> str:
    return f"{hid}_ep{int(ep):04d}"


def needed_clips(splits=("calib", "val", "test")) -> Dict[str, Dict]:
    """Every (human dataset, episode) used by the composed multi-step instances.
    Returns clip name -> dict(hid, ep, task)."""
    from qap.multistep import human

    out: Dict[str, Dict] = {}
    for s in splits:
        p = sub("week3") / f"instances_{s}.json"
        if not p.exists():
            continue
        for x in load_json(p):
            for st in x["steps"]:
                h = st["human"]
                try:
                    _, ep, _ = human.clip(h["hid"], h["ep_seed"])
                except Exception as e:                                   # dataset missing on this node
                    raise SystemExit(f"cannot open human dataset {h['hid']}: {type(e).__name__}: {e}")
                out.setdefault(clip_name(h["hid"], ep), dict(hid=h["hid"], ep=int(ep), task=st["task"]))
    return out


def clip_of_step(st: Dict) -> str:
    from qap.multistep import human

    _, ep, _ = human.clip(st["human"]["hid"], st["human"]["ep_seed"])
    return clip_name(st["human"]["hid"], ep)


def quat_wxyz_from_R(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> unit quaternion (w, x, y, z), w >= 0 (the extractor's convention)."""
    m = np.asarray(R, np.float64)
    tr = np.trace(m)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.asarray(q, np.float64)
    q /= np.linalg.norm(q) + 1e-12
    return -q if q[0] < 0 else q
