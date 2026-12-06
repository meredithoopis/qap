"""FoundationPose on the key frames of the human clips. Runs INSIDE the FoundationPose conda env,
from the FoundationPose checkout (it imports `estimater`), so it uses only numpy + trimesh and
does not import the qap package.

Each object of a clip is registered independently on every key frame where its mask has at
least --min-pixels pixels (key frames are far apart, so frame-to-frame tracking is not used).
Poses are object(mesh)-to-camera, OpenCV axes, metres; frames without a pose are NaN.
-> <perc_dir>/poses/<clip>.npz   pose [n_frames, n_obj, 4, 4], valid [n_frames, n_obj], mask_px

    cd $FP_ROOT && python /path/to/repo/qap/perception/fp_runner.py --perc-dir $QAP_DATA_ROOT/week4/perception
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--perc-dir", type=Path, required=True)
    ap.add_argument("--fp-root", type=Path, default=Path.cwd(), help="FoundationPose checkout (with weights/)")
    ap.add_argument("--est-iter", type=int, default=5)
    ap.add_argument("--min-pixels", type=int, default=100)
    ap.add_argument("--clips", nargs="*", default=None, help="clip names (default: all without poses)")
    args = ap.parse_args()

    sys.path.insert(0, str(args.fp_root))
    import nvdiffrast.torch as dr
    import trimesh
    from estimater import FoundationPose, PoseRefinePredictor, ScorePredictor  # noqa: E402

    scorer, refiner, glctx = ScorePredictor(), PoseRefinePredictor(), dr.RasterizeCudaContext()
    est = None
    cdir, pdir = args.perc_dir / "clips", args.perc_dir / "poses"
    pdir.mkdir(parents=True, exist_ok=True)
    names = args.clips or sorted(p.stem for p in cdir.glob("*.npz"))
    t0 = time.time()
    for i, name in enumerate(names):
        out = pdir / f"{name}.npz"
        if out.exists():
            continue
        z = np.load(cdir / f"{name}.npz")
        rgb, depth, mask, K = z["rgb"], z["depth"].astype(np.float32), z["mask"], z["K"].astype(np.float64)
        objects = json.loads(str(z["objects"]))
        task = str(z["task"])
        n_f, n_o = rgb.shape[0], len(objects)
        pose = np.full((n_f, n_o, 4, 4), np.nan, np.float32)
        valid = np.zeros((n_f, n_o), bool)
        px = np.zeros((n_f, n_o), np.int64)
        for o, ob in enumerate(objects):
            mp = args.perc_dir / "meshes" / task / f"{ob.get('slot')}.obj"
            if not ob.get("slot") or not mp.exists():
                continue
            mesh = trimesh.load(mp, force="mesh")
            if est is None:
                est = FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh,
                                     scorer=scorer, refiner=refiner, glctx=glctx, debug=0,
                                     debug_dir=str(args.perc_dir / "fp_debug"))
            else:
                est.reset_object(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh)
            for f in range(n_f):
                m = mask[f] == o + 1
                px[f, o] = int(m.sum())
                if px[f, o] < args.min_pixels:
                    continue
                try:
                    P = est.register(K=K, rgb=rgb[f], depth=depth[f], ob_mask=m, iteration=args.est_iter)
                    pose[f, o] = np.asarray(P, np.float32).reshape(4, 4)
                    valid[f, o] = True
                except Exception as e:
                    print(f"  {name} frame {f} {ob['label']}: {type(e).__name__}: {e}", flush=True)
        np.savez_compressed(out, pose=pose, valid=valid, mask_px=px)
        print(f"[{i + 1}/{len(names)}] {name}: valid poses per object {valid.sum(0).tolist()} / {n_f} frames, "
              f"{(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
