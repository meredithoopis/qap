"""Compose IG-Sub multi-step instances from the step bank.

An instance is a demonstration of 3-4 steps, each a human clip of one task, executed in
that step's robot scene (a scene cut between steps: each step starts from its own scene's
reset state). Per instance:
  n_sub in {0, 1, 2} substituted steps (balanced), at random positions (first / middle / last);
  substituted steps take a grade from {G2, G3, G4}, the others from {G0, G1};
  at least a third of the instances repeat a consumable task (u_a = 1): both occurrences
  share one affordance id with capacity 1, so at most one of them can be realised;
  each step's human clip gets a timing perturbation (factors 0.5 / 1 / 2 on 3 segments)
  in half of the instances.

Labels (planner certificates): a step is C (G0, G1) or S (G2, G3) if the scene's planner
attempt succeeded, otherwise A (G4 is always A: its substitute is out of reach). For a
consumable pair whose scenes are both feasible exactly one is realised: the evaluation
accepts either assignment (see evaluate.resolve_capacity).

Categories: G0/G1 scenes use the demonstrated object (category demo:<task> = kappa), G2 a
different instance (g2:<task>), G3/G4 the L3 substitute (l3:<task>).

Splits (tasks from qap/data/splits.json; seed halves of the step bank):
  calib  calibration tasks, first half of the seeds    -> tau, baseline percentiles
  val    calibration tasks, second half of the seeds   -> go / no-go
  test   test tasks, all seeds                         -> reported

    python -m qap.multistep.compose [--n-calib 150 --n-val 200 --n-test 300]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from typing import Dict, List

import numpy as np

from qap.common.io import load_json, save_json
from qap.common.paths import FROZEN_DIR, sub
from qap.common.tasks import human_id
from qap.multistep.stepbank import SEED0, bank_dir
from qap.multistep.timing import is_perturbed, make_perturbation

CONSUMABLE_TASKS = ("TransFood", "PourKetchupFries", "PlacePillBox")
KEEP_GRADES = ("G0", "G1")
SUB_GRADES = ("G2", "G3", "G4")


def category(task: str, grade: str) -> str:
    return {"G0": f"demo:{task}", "G1": f"demo:{task}", "G2": f"g2:{task}"}.get(grade, f"l3:{task}")


def scene_index() -> Dict[str, Dict[str, Dict[int, Dict]]]:
    idx: Dict[str, Dict[str, Dict[int, Dict]]] = {}
    root = bank_dir()
    for f in sorted(root.glob("*/*/s*.json")):
        m = json.load(open(f, encoding="utf-8"))
        idx.setdefault(m["task"], {}).setdefault(m["grade"], {})[int(m["seed"])] = m
    return idx


def split_scenes(idx, tasks: List[str], seed_lo: int, seed_hi: int):
    return {t: {g: {s: m for s, m in by.items() if seed_lo <= s < seed_hi} for g, by in idx.get(t, {}).items()}
            for t in tasks if t in idx}


def compose(rng: np.random.Generator, scenes, n: int, name: str) -> List[Dict]:
    tasks = sorted(t for t in scenes if any(scenes[t].values()))
    cons_tasks = [t for t in tasks if t in CONSUMABLE_TASKS]
    out = []
    for i in range(n):
        M = int(rng.choice([3, 4]))
        n_sub = i % 3
        want_cons = bool(cons_tasks) and (i % 3 == 1 or rng.random() < 0.15)
        seq: List[str] = []
        if want_cons:
            ct = str(rng.choice(cons_tasks))
            seq += [ct, ct]
        others = [t for t in tasks if t not in seq]
        while len(seq) < M:
            pool = others if others else tasks
            t = str(rng.choice(pool))
            seq.append(t)
            if t in others:
                others.remove(t)
        order = rng.permutation(M)
        seq = [seq[k] for k in order]
        sub_pos = set(rng.choice(M, size=n_sub, replace=False).tolist())
        perturb = bool(rng.random() < 0.5)
        steps, used = [], set()
        for j, t in enumerate(seq):
            grades = SUB_GRADES if j in sub_pos else KEEP_GRADES
            avail = [g for g in grades if scenes[t].get(g)]
            if not avail:
                avail = [g for g in (KEEP_GRADES + SUB_GRADES) if scenes[t].get(g)]
            g = str(rng.choice(avail))
            seeds = [s for s in scenes[t][g] if (t, g, s) not in used] or list(scenes[t][g])
            s = int(rng.choice(seeds))
            used.add((t, g, s))
            m = scenes[t][g][s]
            hid = human_id(t)
            steps.append(dict(task=t, grade=g, seed=s, kappa=f"demo:{t}", category=category(t, g),
                              gt=m["gt_label"], planner_success=bool(m["planner_success"]),
                              substituted=g in SUB_GRADES,
                              position="first" if j == 0 else ("last" if j == M - 1 else "middle"),
                              consumable=bool(want_cons and t == seq_cons(seq)),
                              human=dict(hid=hid, ep_seed=int(rng.integers(1 << 30)),
                                         timing=make_perturbation(rng, 3, perturb))))
        cap_id = None
        if want_cons:
            cap_id = f"cons:{seq_cons(seq)}"
            for st in steps:
                if st["consumable"]:
                    st["cap_id"] = cap_id
        out.append(dict(id=f"{name}_{i:04d}", split=name, steps=steps, n_steps=M,
                        n_sub=sum(st["substituted"] for st in steps),
                        consumable=bool(want_cons), timing_perturbed=any(is_perturbed(st["human"]["timing"]) for st in steps)))
    return out


def seq_cons(seq: List[str]):
    c = Counter(seq)
    rep = [t for t in seq if c[t] > 1 and t in CONSUMABLE_TASKS]
    return rep[0] if rep else None


def summary(inst: List[Dict]) -> Dict:
    steps = [s for x in inst for s in x["steps"]]
    return dict(instances=len(inst), steps=len(steps),
                labels=dict(Counter(s["gt"] for s in steps)),
                grades=dict(Counter(s["grade"] for s in steps)),
                n_sub=dict(Counter(x["n_sub"] for x in inst)),
                consumable_frac=float(np.mean([x["consumable"] for x in inst])) if inst else 0.0,
                timing_frac=float(np.mean([x["timing_perturbed"] for x in inst])) if inst else 0.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-calib", type=int, default=150)
    ap.add_argument("--n-val", type=int, default=200)
    ap.add_argument("--n-test", type=int, default=300)
    ap.add_argument("--seeds", type=int, default=24, help="seeds in the step bank (to find the halves)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    sp = load_json(FROZEN_DIR / "splits.json")["splits"]
    idx = scene_index()
    half = SEED0 + args.seeds // 2
    sets = dict(calib=split_scenes(idx, sp["calibration"], SEED0, half),
                val=split_scenes(idx, sp["calibration"], half, SEED0 + args.seeds),
                test=split_scenes(idx, sp["test"], SEED0, SEED0 + args.seeds))
    rng = np.random.default_rng(args.seed)
    out_dir = sub("week3")
    for name, n in (("calib", args.n_calib), ("val", args.n_val), ("test", args.n_test)):
        if not sets[name]:
            print(f"{name}: no scenes in the step bank, skipped")
            continue
        inst = compose(rng, sets[name], n, name)
        save_json(inst, out_dir / f"instances_{name}.json")
        print(f"{name}: {json.dumps(summary(inst))}")
    print(f"instances in {out_dir}")


if __name__ == "__main__":
    main()
