"""Does the distance model know how far the robot can reach? (GPU, ~10 minutes; reads the Week 3 step bank only)

Calibration tasks only, no simulator, no test task. In feasible G3 scenes the object the robot must grasp is moved on
the table, in the model's input, and the step is priced again exactly as the main method prices G4: same graph, entry
states W imported from the unmoved scene, same goal states. In the play states the object lies untouched at its new place.

A price can also rise only because the object was moved. So moves of the SAME length from the same scene are compared:
one that ends inside the robots' reach against one that ends outside. Distances are to the nearest robot base.

    matched AUC   P(the move that ends inside reach is cheaper | same scene, same length); 0.5 = reach is not seen

Limits, fixed before the first run: go on to record edge-of-reach scenes only if the matched AUC of the graph price is
at least 0.80 with the lower end of its interval above 0.65, and at least two tasks can be tested.
-> pilot/REACH.md, pilot/reach.json

    python -m qap.pilot.reach --ckpt $QAP_DATA_ROOT/runs/tmd_iqe_k5/ckpt.pt
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Tuple

import numpy as np

from qap.common.io import load_json, save_json
from qap.common.paths import data_root, sub
from qap.state.schema import FLAG_INDEX

TASKS = ("PlaceMagazineFolder", "PutBox", "TransFood")       # the calibration tasks
LENGTHS = (0.20, 0.35, 0.50, 0.70)                           # metres
INSIDE, OUTSIDE = 0.70, 0.90                                 # Panda: 0.855 m at full stretch, less for a top-down grasp
ZONES = dict(inside=2, edge=1, outside=2)                    # positions per scene and length
TABLE = (-0.68, -0.96, 0.44, 0.96)                           # table top, 4 cm from its border
BINS = (0.25, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.4)
MODES = ("knn", "direct")
GO_AUC, GO_LOW = 0.80, 0.65
STATIC = FLAG_INDEX["is_static"]
TOUCH = [FLAG_INDEX[k] for k in ("grasped_0", "grasped_1", "contact_0", "contact_1", "lifted")]


# ---------------------------------------------------------------------- robot bases from joint angles and tcp pose
def _rot(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def panda_fk(q: np.ndarray) -> np.ndarray:
    """Base -> tcp of the Franka Panda (its published DH table, hand turned by -45 deg, tcp 0.1034 m ahead)."""
    h = np.pi / 2
    a = (0, 0, 0, 0.0825, -0.0825, 0, 0.088)
    d = (0.333, 0, 0.316, 0, 0.384, 0, 0)
    al = (0, -h, h, h, -h, h, h)
    T = np.eye(4)
    for i in range(7):
        ct, st, ca, sa = np.cos(q[i]), np.sin(q[i]), np.cos(al[i]), np.sin(al[i])
        T = T @ np.array([[ct, -st, 0, a[i]], [st * ca, ct * ca, -sa, -sa * d[i]], [st * sa, ct * sa, ca, ca * d[i]],
                          [0, 0, 0, 1]])
    c = np.cos(-np.pi / 4)
    s = np.sin(-np.pi / 4)
    return T @ np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0.107 + 0.1034], [0, 0, 0, 1]])


def bases(robot: np.ndarray) -> np.ndarray:
    """[2, 2] xy of both robot bases, from one state's robot tokens (joints 0:7, tcp position 9:12, quaternion 12:16)."""
    out = []
    for r in np.asarray(robot, float):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = _rot(r[12:16]), r[9:12]
        out.append((T @ np.linalg.inv(panda_fk(r[:7])))[:2, 3])
    return np.array(out)


def reach(xy, base: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(xy) - base, axis=1).min())


# ---------------------------------------------------------------------- moves
def movers(obj: np.ndarray, j: int) -> List[int]:
    """The object and whatever lies in or on it (movable, centre within 6 cm)."""
    used = np.abs(obj).sum(1) > 0
    near = np.linalg.norm(obj[:, :2] - obj[j, :2], axis=1) < 0.06
    return [i for i in np.nonzero(used)[0] if i == j or (near[i] and not obj[i, STATIC])]


def positions(obj: np.ndarray, j: int, base: np.ndarray, rng: np.random.Generator) -> List[Dict]:
    """Free places on the table, for every length at most ZONES[zone] per zone."""
    mv = set(movers(obj, j))
    others = np.array([obj[i, :2] for i in range(len(obj)) if i not in mv and np.abs(obj[i]).sum() > 0]).reshape(-1, 2)
    out = []
    for length in LENGTHS:
        got: Dict[str, List[Dict]] = {z: [] for z in ZONES}
        for t in rng.permutation(72) * (2 * np.pi / 72):
            xy = obj[j, :2] + length * np.array([np.cos(t), np.sin(t)])
            r = reach(xy, base)
            if not (TABLE[0] <= xy[0] <= TABLE[2] and TABLE[1] <= xy[1] <= TABLE[3]) or r < 0.28:
                continue
            if len(others) and np.linalg.norm(others - xy, axis=1).min() < 0.14:
                continue
            z = "inside" if r <= INSIDE else "outside" if r >= OUTSIDE else "edge"
            if len(got[z]) < ZONES[z]:
                got[z].append(dict(xy=xy, length=length, reach=r, zone=z))
        out += [p for v in got.values() for p in v]
    return out


def moved(sc: Dict, j: int, xy) -> Dict:
    """The scene as a G4 scene: object at xy and never touched, no entry or goal states of its own."""
    out = dict(sc)
    s0 = sc["s0_obj"][0]
    mv = movers(s0, j)
    new = s0[mv].copy()
    new[:, :2] += np.asarray(xy) - s0[j, :2]
    new[:, TOUCH] = 0.0
    for p in ("s0", "play"):
        o = sc[f"{p}_obj"].copy()
        o[:, mv] = new
        out[f"{p}_obj"] = o
    for p in ("entry", "goal"):
        for k in ("robot", "obj", "events"):
            out[f"{p}_{k}"] = sc[f"{p}_{k}"][:0]
    out["entry_objidx"] = sc["entry_objidx"][:0]
    out["play_onset_idx"], out["play_onset_obj"] = sc["play_onset_idx"][:0], sc["play_onset_obj"][:0]
    return out


def cheapest(r: Dict, mode: str) -> float:
    D, n_w, n_g = r[f"D_{mode}_pess"], int(r["n_w"]), int(r["n_g"])
    if not n_w or not n_g:
        return math.inf
    W, G = np.arange(1, 1 + n_w), np.arange(1 + n_w, 1 + n_w + n_g)
    return float((D[0, W][:, None] + D[np.ix_(W, G)]).min())


# ---------------------------------------------------------------------- statistics
def wins(rows: List[Dict], mode: str, good=lambda r: r["zone"] == "inside", bad=lambda r: r["zone"] == "outside",
         matched: bool = True) -> Tuple[float, int]:
    """(pairs in which the good move is cheaper, ties half; pairs), within one scene and, if matched, one length."""
    w, n = 0.0, 0
    for a in filter(good, rows):
        for b in filter(bad, rows):
            if matched and a["length"] != b["length"]:
                continue
            x, y = a[mode], b[mode]
            w, n = w + (x < y) + 0.5 * (x == y), n + 1
    return w, n


def mean_auc(scenes: List[List[Dict]], mode: str, **kw) -> Tuple[float, float, float, int]:
    """Every scene counts the same; the interval resamples scenes."""
    v = np.array([w / n for w, n in (wins(r, mode, **kw) for r in scenes) if n])
    if not len(v):
        return math.nan, math.nan, math.nan, 0
    b = v[np.random.default_rng(0).integers(len(v), size=(2000, len(v)))].mean(1)
    return float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), len(v)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--seeds", type=int, default=8, help="scenes per task")
    a = ap.parse_args()
    import torch

    from qap.multistep.costs import build_scene, load_scene, target_objects
    from qap.multistep.stepbank import bank_dir
    from qap.sap.graph import load_distance

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ens, unit = load_distance(a.ckpt or data_root() / "runs" / "tmd_iqe_k5" / "ckpt.pt", dev)
    opt = SimpleNamespace(wmax=24, gmax=48, nmax=1200, kappa=1.0, sym="none", dmax="inf", dmax_q=0.25, k=30, light=False)
    lab = data_root() / "week4" / "labels_test.json"
    tau = float(load_json(lab)["info"]["tau"]["sap"]) if lab.exists() else math.nan
    L: List[str] = ["# Does the distance know the robot's reach?", ""]

    def say(x: str = "") -> None:
        print(x, flush=True)
        L.append(x)

    t0 = time.time()
    data: Dict[str, List[List[Dict]]] = {}
    for task in TASKS:
        scenes = {g.name: {} for g in sorted((bank_dir() / task).iterdir()) if g.is_dir()}
        for g in scenes:
            for f in sorted((bank_dir() / task / g).glob("s*.npz")):
                sc = load_scene(f)
                if sc is not None:
                    scenes[g][int(sc["meta"]["seed"])] = sc
        g3 = scenes.get("G3", {})
        seeds = [s for s in sorted(g3) if g3[s]["meta"]["planner_success"]][: a.seeds]
        j = target_objects(scenes).get("G3", -1)
        if not seeds or j < 0:
            say(f"- {task}: no feasible G3 scene, left out")
            continue
        name = (g3[seeds[0]]["meta"].get("obj_names") or {})
        name = name[j] if len(name) > j else j
        if g3[seeds[0]]["s0_obj"][0, j, STATIC]:
            say(f"- {task}: the first object touched ({name}) cannot be moved, left out")
            continue
        base = bases(g3[seeds[0]]["s0_robot"][0])
        say(f"- {task}: moves '{name}', robot bases at {np.round(base, 2).tolist()}")
        if task == "PutBox" and np.abs(base - [[-0.6, -0.3], [-0.6, 0.3]]).max() > 0.03:
            raise SystemExit("PutBox's bases should be [[-0.6, -0.3], [-0.6, 0.3]]: the arm geometry is wrong, send this log")
        others = {g: v for g, v in scenes.items() if g != "G4"}
        rows: List[List[Dict]] = []
        for s in seeds:
            obj = g3[s]["s0_obj"][0]
            here = dict(xy=obj[j, :2].copy(), length=0.0, reach=reach(obj[j, :2], base), zone="start")
            park = dict(xy=np.array([2.5, 0.0]), length=-1.0, reach=reach([2.5, 0.0], base), zone="parked")
            one = []
            for p in [here, park, *positions(obj, j, base, np.random.default_rng(s))]:
                r = build_scene(ens, unit, dev, task, "G4", s, {**others, "G4": {s: moved(g3[s], j, p["xy"])}},
                                {"G3": j, "G4": j}, opt, np.random.default_rng(s))
                one.append(dict(p, xy=[float(x) for x in p["xy"]], seed=s, **{m: cheapest(r, m) for m in MODES}))
            rows.append(one)
        data[task] = rows
        print(f"  {sum(map(len, rows))} prices, {(time.time() - t0) / 60:.1f} min", flush=True)
    if not data:
        raise SystemExit("no task can be tested")
    every = [r for rows in data.values() for r in rows]

    say("\n## 1. Price against the distance to the nearest robot base")
    say(f"Share cheap enough to act on: price at most tau = {tau:.0f} (the main method's).")
    say("| object | n | graph: median | cheap enough | no path | direct: median |")
    say("|---|---|---|---|---|---|")
    flat = [r for one in every for r in one]
    groups = [("not moved", [r for r in flat if r["zone"] == "start"])]
    groups += [(f"moved, {lo:.2f}-{hi:.2f} m", [r for r in flat if r["length"] > 0 and lo <= r["reach"] < hi])
               for lo, hi in zip(BINS, BINS[1:])]
    groups += [("parked at 2.5 m, as in G4", [r for r in flat if r["zone"] == "parked"])]
    for name, g in groups:
        if g:
            say(f"| {name} | {len(g)} | {np.median([r['knn'] for r in g]):.0f} | {np.mean([r['knn'] <= tau for r in g]):.2f} "
                f"| {np.mean([math.isinf(r['knn']) for r in g]):.2f} | {np.median([r['direct'] for r in g]):.0f} |")

    say("\n## 2. Same move length, inside against outside reach")
    say(f"Inside: at most {INSIDE} m from a base. Outside: at least {OUTSIDE} m. 0.5 = the model does not see reach.")
    say("| scenes | graph: matched AUC [95% CI] | direct: matched AUC [95% CI] | scenes compared |")
    say("|---|---|---|---|")
    res: Dict[str, Dict] = {}
    for name, rows in [*data.items(), ("all", every)]:
        m = {k: mean_auc(rows, k) for k in MODES}
        res[name] = {k: dict(auc=v[0], lo=v[1], hi=v[2], n=v[3]) for k, v in m.items()}
        say(f"| {name} | " + " | ".join(f"{m[k][0]:.2f} [{m[k][1]:.2f}, {m[k][2]:.2f}]" for k in MODES) + f" | {m['knn'][3]} |")
    ctl = mean_auc(every, "knn", good=lambda r: r["zone"] == "start", bad=lambda r: r["zone"] == "parked", matched=False)
    far = mean_auc(every, "knn", bad=lambda r: r["zone"] == "parked", matched=False)
    say(f"\nControls (graph): not moved against parked {ctl[0]:.2f}; moved inside reach against parked {far[0]:.2f}. Both should be "
        "close to 1, as the main results rest on them.")
    short = [f"{x:.2f} m: {v[0]:.2f}" for x in LENGTHS
             for v in [mean_auc([[r for r in one if r["length"] == x] for one in every], "knn")] if v[3]]
    say("By length of the move (graph): " + ", ".join(short))

    al = res["all"]["knn"]
    used = sum(res[t]["knn"]["n"] > 0 for t in data)
    ok = [("matched AUC of the graph price at least 0.80", al["auc"] >= GO_AUC, f"{al['auc']:.2f}"),
          ("lower end of its interval above 0.65", al["lo"] > GO_LOW, f"{al['lo']:.2f}"),
          ("at least two tasks could be compared", used >= 2, str(used))]
    say("\n## 3. Verdict (limits fixed before the first run)")
    for t, good, v in ok:
        say(f"- {'PASS' if good else 'FAIL'}: {t} ({v})")
    say(f"\n**{'GO: record edge-of-reach scenes' if all(x[1] for x in ok) else 'NO GO: the price does not follow the reach well enough'}**")
    (sub("pilot") / "REACH.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    save_json(dict(auc=res, tau=tau, rows=data), sub("pilot") / "reach.json")
    print(f"\n-> {sub('pilot') / 'REACH.md'}   ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
