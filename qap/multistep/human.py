"""Human demonstration clips of the Imitator Game (LeRobot v3, one dataset per task).

    $QAP_HUMAN_ROOT/human_H<N>/    (default <repo>/demos/imitator_human_v1)

A step's clip is chosen by `ep_seed % n_episodes`; frames are read at timestamps produced
by the timing perturbation (qap.multistep.timing).
"""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from qap.common.paths import IG_LEROBOT_DIR, REPO_ROOT
from qap.multistep.timing import original_times

GT_HUMAN = IG_LEROBOT_DIR / "task_desc" / "gt_desc" / "human.json"
CAM_PREFERENCE = ("observation.images.zed2i", "observation.images.cam1", "observation.images.cam2")


def human_root() -> Path:
    return Path(os.environ.get("QAP_HUMAN_ROOT", REPO_ROOT / "demos" / "imitator_human_v1"))


@lru_cache(maxsize=None)
def _dataset(hid: str):
    import sys
    sys.path.insert(0, str(REPO_ROOT))
    from examples.baselines.lerobot_dataset.lerobot_dataset import LeRobotDataset

    # times are snapped to the frame grid in frames(); the looser tolerance only absorbs float
    # error from adding the episode's offset in the shared mp4
    return LeRobotDataset(repo_id=hid, root=human_root() / hid, video_backend="pyav", tolerance_s=1e-3)


def camera_key(ds) -> str:
    keys = list(ds.meta.video_keys)
    for k in CAM_PREFERENCE:
        if k in keys:
            return k
    rgb = [k for k in keys if not re.search(r"depth|mask", k)]
    return rgb[0] if rgb else keys[0]


def clip(hid: str, ep_seed: int) -> Tuple[object, int, float]:
    ds = _dataset(hid)
    n = len(ds.meta.episodes)
    ep = int(ep_seed) % n
    e = ds.meta.episodes[ep]
    T = (int(e["dataset_to_index"]) - int(e["dataset_from_index"])) / float(ds.fps)
    return ds, ep, T


def frames(hid: str, ep_seed: int, timing: Dict, n: Optional[int] = None, rate: Optional[float] = None) -> np.ndarray:
    """[k, H, W, 3] uint8 frames sampled uniformly in the perturbed timeline."""
    ds, ep, T = clip(hid, ep_seed)
    ts = original_times(T, timing, n=n, rate=rate)
    # LeRobot only returns frames within tolerance_s (1e-4 s) of a stored frame: snap each
    # perturbed time to the nearest frame of the clip (frames sit at k / fps from the clip start).
    n_frames = max(1, int(round(T * ds.fps)))
    k = np.clip(np.rint(np.asarray(ts, dtype=np.float64) * ds.fps), 0, n_frames - 1).astype(np.int64)
    ts = [float(i) / ds.fps for i in k]
    key = camera_key(ds)
    x = ds._query_videos({key: ts}, ep)[key]                 # [k, C, H, W] float in [0, 1]
    x = x.numpy() if hasattr(x, "numpy") else np.asarray(x)
    if x.ndim == 3:
        x = x[None]
    if x.shape[1] in (1, 3):
        x = x.transpose(0, 2, 3, 1)
    if x.dtype != np.uint8:
        x = (np.clip(x, 0, 1) * 255).astype(np.uint8)
    return x


@lru_cache(maxsize=1)
def _descriptions() -> Dict[str, str]:
    try:
        return json.load(open(GT_HUMAN, encoding="utf-8-sig"))
    except Exception:
        return {}


def intent_text(hid: str) -> str:
    """The goal sentence of the human clip's ground-truth description (before the scene and phase lists)."""
    d = _descriptions().get(hid, "")
    return d.split(";")[0].strip() if d else ""


def phase_texts(hid: str) -> List[str]:
    d = _descriptions().get(hid, "")
    return [p.strip(" ;,.") for _, p in re.findall(r"\(([a-z])\)\s*([^()]*)", d)]
