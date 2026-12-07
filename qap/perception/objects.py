"""Object maps and meshes for the perceived-intent tier (GPU renderer; one process per task).

For every calibration and test task:
  * builds its L0 scene (IG-Sub G0) at the step-bank seed SEED0 and lists the extractor's
    object slots (the same objects and order as the robot states);
  * exports each slot's mesh in its own body frame, in metres
    (-> week4/perception/meshes/<task>/<slot>.obj; visual mesh, else collision mesh);
  * matches the human clip's mask prompts (maskgen object_list_all.json, "human" namespace) to
    slots by shared words; unmatched prompts are kept with slot = null;
  * stores every simulated camera (cam1-3 and zed2i: intrinsics and camera-to-world pose, OpenCV
    axes; the env is built with hi_res=True, otherwise only a 224x224 zed2i exists). The human
    camera $QAP_HUMAN_CAM is assumed to sit where the simulated camera of the same name does,
    unless cameras.json gives T_world_cam.
-> week4/perception/objects/<task>.json   (REVIEW IT: fix "slot" where the match is wrong)

    python -m qap.perception.objects [--tasks ...]
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import re
import traceback
from typing import Dict, List

import numpy as np

from qap.common.io import load_json, save_json
from qap.common.paths import FROZEN_DIR, REPO_ROOT
from qap.common.tasks import human_id
from qap.perception.common import HUMAN_CAM, perc_dir

OBJECT_LIST = REPO_ROOT / "examples" / "baselines" / "lerobot_dataset" / "maskgen" / "object_list_all.json"
_STOP = {"the", "a", "an", "of", "and", "with", "small", "big", "large", "little", "two", "three"}


def words(s: str) -> List[str]:
    out = []
    for w in re.split(r"[^a-z]+", s.lower()):
        if len(w) < 3 or w in _STOP:
            continue
        out.append(w[:-1] if w.endswith("s") and len(w) > 3 else w)
    return out


def human_prompts(task: str) -> List[str]:
    hid = human_id(task) or ""
    key = hid.replace("human_", "")
    txt = load_json(OBJECT_LIST).get("human", {}).get(key, "")
    return [p.strip(" .") for p in txt.split(",") if p.strip(" .")]


def match(prompts: List[str], slots: List[Dict]) -> List[Dict]:
    out = []
    for p in prompts:
        pw = set(words(p))
        best, score = None, 0
        for s in slots:
            sw = set(words(s["name"])) | set(words(s["category"]))
            sc = len(pw & sw)
            if sc > score:
                best, score = s["name"], sc
        out.append(dict(label=p, slot=best, score=score))
    return out


def export_task(task: str) -> Dict:
    from mani_skill.utils.geometry.trimesh_utils import get_actor_visual_mesh

    from qap.multistep.stepbank import SEED0
    from qap.scenes.graded import make_graded_env
    from qap.state.recorder import StateRecorder

    res = dict(task=task)
    try:
        env, _, spec = make_graded_env(task, "G0", obs_mode="rgb", env_kwargs=dict(hi_res=True))
        rec = StateRecorder(env, task=task, level=str(spec["level"]))
        rec.reset(seed=SEED0)
        mdir = perc_dir("meshes", task)
        mdir.mkdir(parents=True, exist_ok=True)
        slots = []
        for s in rec.ex.slots:
            mesh, src = None, None
            try:
                if s.kind == "actor":
                    mesh, src = get_actor_visual_mesh(s.entities[0]), "visual"
            except Exception:
                mesh = None
            if mesh is None:
                try:
                    mesh, src = s.handle.get_first_collision_mesh(to_world_frame=False), "collision"
                except Exception:
                    mesh = None
            path = None
            if mesh is not None:
                path = mdir / f"{s.name}.obj"
                mesh.export(path)
            slots.append(dict(name=s.name, category=s.category, kind=s.kind, is_static=bool(s.is_static),
                              half_extents=[float(v) for v in s.half_extents], mesh=str(path) if path else None,
                              mesh_source=src))
        cams = {}
        try:
            sensors = rec.unwrapped.scene.sensors
            for name in sensors:
                try:
                    prm = sensors[name].get_params()
                    E = prm["extrinsic_cv"]
                    E = np.asarray(E.cpu().numpy() if hasattr(E, "cpu") else E).reshape(-1, 3, 4)[0]
                    T_cam_world = np.eye(4)
                    T_cam_world[:3] = E
                    Ki = prm["intrinsic_cv"]
                    Ki = np.asarray(Ki.cpu().numpy() if hasattr(Ki, "cpu") else Ki).reshape(-1, 3, 3)[0]
                    cams[name] = dict(name=name, T_world_cam=np.linalg.inv(T_cam_world).tolist(), K_sim=Ki.tolist())
                except Exception as e:
                    cams[name] = dict(name=name, error=f"{type(e).__name__}: {e}")
        except Exception as e:
            cams = dict(error=f"{type(e).__name__}: {e}")
        cam = cams.get(HUMAN_CAM) or dict(error=f"no simulated {HUMAN_CAM}: {cams.get('error', sorted(cams))}")
        prompts = human_prompts(task)
        res.update(hid=human_id(task), slots=slots, objects=match(prompts, slots), sim_camera=cam, sim_cameras=cams,
                   rest_z={s.name: float(s.rest_z) for s in rec.ex.slots})
        env.close()
    except Exception:
        res["error"] = traceback.format_exc(limit=4)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--procs", type=int, default=4)
    args = ap.parse_args()
    sp = load_json(FROZEN_DIR / "splits.json")["splits"]
    tasks = args.tasks or list(sp["calibration"]) + list(sp["test"])
    ctx = mp.get_context("spawn")
    with ctx.Pool(min(args.procs, len(tasks)), maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(export_task, tasks):
            out = perc_dir("objects") / f"{r['task']}.json"
            if "error" in r:
                print(f"{r['task']}: FAILED\n{r['error']}", flush=True)
                continue
            old = load_json(out) if out.exists() else None
            if old and old.get("reviewed"):
                # keep a reviewed map; refresh meshes and camera only
                r["objects"], r["reviewed"] = old["objects"], True
            save_json(r, out)
            print(f"{r['task']} ({r['hid']}): {len(r['slots'])} slots; prompts -> slots: "
                  + json.dumps({o['label']: o['slot'] for o in r['objects']}), flush=True)
    print(f"maps in {perc_dir('objects')}: check every 'slot', fix wrong ones and set \"reviewed\": true")


if __name__ == "__main__":
    main()
