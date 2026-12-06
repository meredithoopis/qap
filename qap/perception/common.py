"""Paths, camera parameters and the clip list shared by the perception stages."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from qap.common.io import load_json
from qap.common.paths import sub

CAMERAS_FILE = Path(__file__).with_name("cameras.json")
RGB_KEY = "observation.images.zed2i"
DEPTH_KEY = "observation.images.zed2i_depth"
MASK_KEY = "observation.images.zed2i_mask"


def perc_dir(*parts: str) -> Path:
    return sub("week4", "perception", *parts)


def mask_root() -> Optional[Path]:
    """Root of the human datasets with mask videos (IG maskgen output, human_H<N>/ inside)."""
    p = os.environ.get("QAP_HUMAN_MASK_ROOT")
    return Path(p) if p else None


def camera(hid: str) -> Dict:
    cfg = json.load(open(CAMERAS_FILE, encoding="utf-8"))
    cam = dict(cfg.get("default", {}))
    cam.update(cfg.get(hid, {}))
    return cam


def intrinsics(hid: str) -> Tuple[np.ndarray, float]:
    """(K [3, 3], depth_scale). Raises if cameras.json is not filled in."""
    c = camera(hid)
    missing = [k for k in ("fx", "fy", "cx", "cy", "depth_scale") if c.get(k) is None]
    if missing:
        raise SystemExit(f"{CAMERAS_FILE}: fill in {missing} for {hid} (or 'default') before running perception")
    K = np.array([[c["fx"], 0.0, c["cx"]], [0.0, c["fy"], c["cy"]], [0.0, 0.0, 1.0]], np.float64)
    return K, float(c["depth_scale"])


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
