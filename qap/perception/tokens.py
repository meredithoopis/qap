"""Object tokens and goal codes of the human clips (GPU optional; main venv).

Per key frame, the robot-state object tokens of the task's scene are rebuilt from the human
poses: every simulator slot starts from its pose in the step-bank G0 scene (seed SEED0), and a
slot that a human object maps to (perception/objects/<task>.json) takes the human pose
T_world_cam @ T_cam_obj instead (if several human objects map to one slot, the one that moved
most in that clip; two static slots of one category, such as two bowls, are assigned by their
distances to the moving objects, see match_twins). Flags: is_static / is_articulated from the slot, lifted and
upright from the pose (lifted against the object's first observed height), robot flags 0,
latched flags 0. A slot without a pose in a frame keeps its last observed pose (else the next).
Codes g_phi(psi(x)) use the Week 3 goal head.
-> week4/perception/tokens/<clip>.npz  obj [n, 16, 24], cat [16], code [n, d], observed [n, 16]

Intent check printed at the end: the share of clips whose END code is nearest to the prototype
of their own task among the calibration + test tasks (prototype = mean code of the step bank's
G0/G1 goal states), and the same for the START code (should be lower).

    python -m qap.perception.tokens --goal-ckpt $QAP_DATA_ROOT/runs/goal_head_c3/ckpt.pt
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from qap.common.io import load_json, save_json
from qap.perception.common import HUMAN_CAM, camera, perc_dir, quat_wxyz_from_R
from qap.state.schema import FLAG_INDEX, LIFT_EPS, OBJ_DIM, UPRIGHT_COS

MAXN = 16


def world_from_cam(hid: str, omap: Dict) -> np.ndarray:
    c = camera(hid)
    if c.get("T_world_cam") is not None:
        return np.asarray(c["T_world_cam"], np.float64)
    T = (omap.get("sim_cameras") or {}).get(HUMAN_CAM, {}).get("T_world_cam")
    if T is None:
        raise SystemExit(f"no camera pose for {hid}/{HUMAN_CAM}: set T_world_cam in cameras.json, or rerun "
                         f"STAGE=objects (it now exports every simulated camera)")
    return np.asarray(T, np.float64)


def scene_defaults(task: str):
    """(obj [16, 24], cat [16]) of the step-bank G0 scene at SEED0: poses of unobserved slots."""
    from qap.multistep.stepbank import SEED0, scene_path

    for seed in range(SEED0, SEED0 + 24):
        p = scene_path(task, "G0", seed)
        if p.exists():
            with np.load(p) as z:
                return z["s0_obj"][0].astype(np.float32), z["cat"].astype(np.int64)
    raise SystemExit(f"no step-bank G0 scene for {task}")


def _first_pos(P, Twc: np.ndarray, o: int) -> np.ndarray:
    f = int(np.argmax(P["valid"][:, o]))
    return (Twc @ P["pose"][f, o].astype(np.float64))[:3, 3]


def match_twins(use: Dict[int, int], slots: List[Dict], base: np.ndarray, P, Twc: np.ndarray) -> Dict[int, int]:
    """Static slots of one category (TransFood's source and destination bowls) are told apart by
    role, not by the colour word of the mask label (GroundingDINO mixes up grey / cyan): per clip,
    their human objects are permuted so that the first-frame distances to the moving objects best
    match the slots' distances in the G0 scene (the spoon starts in the source bowl)."""
    movers = [si for si in use if not slots[si]["is_static"]]
    groups: Dict[str, List[int]] = defaultdict(list)
    for si, s in enumerate(slots[:MAXN]):
        if s["is_static"]:
            groups[s["category"]].append(si)
    out = dict(use)
    for sis in groups.values():
        objs = [use[s] for s in sis if s in use]
        if len(sis) < 2 or not objs or not movers:
            continue
        mpos = {m: _first_pos(P, Twc, use[m]) for m in movers}

        def cost(perm) -> float:     # perm: the slots taken by objs, in order
            return sum(abs(float(np.linalg.norm(base[s, :3] - base[m, :3]))
                           - float(np.linalg.norm(_first_pos(P, Twc, o) - mpos[m])))
                       for s, o in zip(perm, objs) for m in movers)

        for s in sis:                 # an observed bowl may take either slot, even if the other has no pose
            out.pop(s, None)
        out.update(zip(min(itertools.permutations(sis, len(objs)), key=cost), objs))
    return out


def build_tokens(clip: Path, poses: Path) -> Dict:
    z, P = np.load(clip), np.load(poses)
    task, hid = str(z["task"]), str(z["hid"])
    omap = load_json(perc_dir("objects") / f"{task}.json")
    slots = omap["slots"]
    slot_idx = {s["name"]: i for i, s in enumerate(slots)}
    objects = json.loads(str(z["objects"]))
    base, cat = scene_defaults(task)
    Twc = world_from_cam(hid, omap)
    n_f = P["pose"].shape[0]
    obj = np.repeat(base[None], n_f, 0).copy()
    observed = np.zeros((n_f, MAXN), bool)
    # Several human objects may map to one slot (e.g. two books, one simulated book): per clip,
    # the slot takes the one that moved most (largest distance from its first observed position).
    cand: Dict[int, List[int]] = defaultdict(list)
    for o, ob in enumerate(objects):
        si = slot_idx.get(ob.get("slot"))
        if si is not None and si < MAXN and P["valid"][:, o].any():
            cand[si].append(o)

    def moved(o: int) -> float:
        t = (Twc @ P["pose"][P["valid"][:, o], o].astype(np.float64))[:, :3, 3]
        return float(np.linalg.norm(t - t[0], axis=1).max())

    use = match_twins({si: max(os_, key=moved) for si, os_ in cand.items()}, slots, base, P, Twc)
    for si, o in sorted(use.items()):
        frames = [f for f in range(n_f) if P["valid"][f, o]]
        Tw = {f: Twc @ P["pose"][f, o].astype(np.float64) for f in frames}
        z0 = float(Tw[frames[0]][2, 3])
        for f in range(n_f):
            src = f if f in Tw else max([g for g in frames if g < f], default=min(frames))
            T = Tw[src]
            q = quat_wxyz_from_R(T[:3, :3])
            tok = obj[f, si]
            tok[:3] = T[:3, 3]
            tok[3:7] = q
            tok[7:10] = slots[si]["half_extents"]
            zax = T[:3, 2]
            tok[FLAG_INDEX["is_static"]] = float(slots[si]["is_static"])
            tok[FLAG_INDEX["is_articulated"]] = float(slots[si]["kind"] == "articulation")
            for k in ("grasped_0", "grasped_1", "contact_0", "contact_1", "open_frac", "is_open",
                      "filled", "cut", "dispensed", "cleaned"):
                tok[FLAG_INDEX[k]] = 0.0
            tok[FLAG_INDEX["lifted"]] = float(T[2, 3] > z0 + LIFT_EPS)
            tok[FLAG_INDEX["upright"]] = float(zax[2] > UPRIGHT_COS)
            observed[f, si] = f in Tw
    assert obj.shape[-1] == OBJ_DIM
    return dict(obj=obj, cat=cat, observed=observed, task=task, hid=hid)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--goal-ckpt", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    from qap.intent.goal_head import encode, load_goal_head
    from qap.multistep.stepbank import bank_dir

    model = load_goal_head(args.goal_ckpt, args.device)
    out_dir = perc_dir("tokens")
    out_dir.mkdir(parents=True, exist_ok=True)
    pose_files = sorted(perc_dir("poses").glob("*.npz"))
    if not pose_files:
        raise SystemExit("no poses: run STAGE=pose (FoundationPose) first")
    ends, starts, task_of = {}, {}, {}
    n_obs = []
    for p in pose_files:
        r = build_tokens(perc_dir("clips") / p.name, p)
        code = encode(model, r["obj"], np.repeat(r["cat"][None], len(r["obj"]), 0), args.device)
        np.savez_compressed(out_dir / p.name, obj=r["obj"], cat=r["cat"], code=code, observed=r["observed"],
                            task=np.asarray(r["task"]), hid=np.asarray(r["hid"]))
        ends[p.stem], starts[p.stem], task_of[p.stem] = code[-1], code[0], r["task"]
        n_obs.append(r["observed"].any(0).sum())
    # prototypes from the step bank's G0 / G1 goal states
    protos = {}
    for t in sorted(set(task_of.values())):
        Z = []
        for g in ("G0", "G1"):
            for f in sorted((bank_dir() / t / g).glob("s*.npz")):
                with np.load(f) as z:
                    if len(z["goal_obj"]):
                        Z.append(encode(model, z["goal_obj"], np.repeat(z["cat"][None], len(z["goal_obj"]), 0),
                                        args.device))
        if Z:
            protos[t] = np.concatenate(Z).mean(0)
    names = sorted(protos)
    P = np.stack([protos[t] for t in names]) if names else np.zeros((0, 1))
    acc = defaultdict(list)
    for k in ends:
        for which, c in (("end", ends[k]), ("start", starts[k])):
            if len(names):
                acc[which].append(names[int(np.argmin(np.linalg.norm(P - c, axis=1)))] == task_of[k])
    summary = dict(clips=len(ends), mean_observed_slots=float(np.mean(n_obs)) if n_obs else 0.0,
                   end_nearest_own_task=float(np.mean(acc["end"])) if acc["end"] else None,
                   start_nearest_own_task=float(np.mean(acc["start"])) if acc["start"] else None,
                   chance=1.0 / max(1, len(names)), tasks=names)
    save_json(summary, perc_dir() / "tokens_summary.json")  # perc_dir() mkdirs its argument
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
