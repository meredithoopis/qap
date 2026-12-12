"""Labels of every labelling method on the multi-step splits (CPU).

All methods below price a step with the same d_theta reach costs (kNN graph, pessimistic) and
differ only in how they align the demonstration with the robot's options:
  sap              QAP: SAP with conformal tau and capacities, oracle intent        (Week 3 method)
  sap_perc_bank    QAP with perceived intent, candidate pool "bank"  (week4/perceived.py)
  sap_perc_play    QAP with perceived intent, candidate pool "play"
                   (perceived tau: calibrated on the feasible calib steps with a finite perceived
                   cost; a step whose perceived goal set is empty or unreachable abstains)
  orca_chain       ORCA ordered coverage, no drops: every step realised
  dropdtw_dtheta   Drop-DTW with d_theta costs and a percentile drop price (tuned on calib)
  pot              unordered partial OT (Chapel et al., 2020; POT's ot.partial): steps -> affordances
                   (capacity = 1 per affordance, a consumable shares one), a total mass fraction
                   tuned on calib is transported; a step is realised if >= half its mass moves
  vlm_scene        Qwen2.5-VL chooser (Week 3 answers), realised steps take the scene's category
  oracle           ground-truth labels (planner certificates), a reference for the executor
-> week4/labels_<split>.json   {method: {instance id: [C|S|A per step]}}, plus tau / tuned values

    python -m qap.week4.labels [--alpha 0.1]
"""

from __future__ import annotations

import argparse
import math
from typing import Callable, Dict, List, Optional

import numpy as np

from qap.common.io import load_json, save_json
from qap.common.paths import FROZEN_DIR, sub
from qap.multistep.compose import scene_index, split_scenes
from qap.multistep.evaluate import VARIANTS, Costs, f1_scores, flat, resolve_capacity, run_orca, run_sap
from qap.multistep.stepbank import SEED0
from qap.sap.conformal import conformal_tau
from qap.sap.drop_dtw import drop_dtw
from qap.sap.solver import INF, Option, Problem, Step, solve

V = VARIANTS["sap"]
BIG = 1e12


def scene_label(st: Dict) -> str:
    return "C" if st["category"] == st["kappa"] else "S"


# --------------------------------------------------------------------- perceived costs
class PerceivedCosts:
    """Costs keyed by (scene, clip) from week4/costs_perceived_<pool>."""

    def __init__(self, pool: str):
        from qap.week4.perceived import perceived_dir
        self.dir = perceived_dir(pool)
        self.cache: Dict[str, Optional[Dict]] = {}

    def get(self, st: Dict) -> Optional[Dict]:
        from qap.week4.perceived import step_key
        k = step_key(st)
        if k not in self.cache:
            p = self.dir / f"{k}.npz"
            if p.exists():
                with np.load(p) as z:
                    self.cache[k] = {n: z[n] for n in ("D_knn_pess", "n_w", "n_g")}
            else:
                self.cache[k] = None
        return self.cache[k]

    def nodes(self, st: Dict):
        cf = self.get(st)
        if cf is None:
            return None
        n_w, n_g = int(cf["n_w"]), int(cf["n_g"])
        return cf["D_knn_pess"].astype(np.float64), np.arange(1, 1 + n_w), np.arange(1 + n_w, 1 + n_w + n_g)

    def reach(self, st: Dict) -> float:
        r = self.nodes(st)
        if r is None or not len(r[1]) or not len(r[2]):
            return INF
        D, W, G = r
        return float((D[0, W][:, None] + D[np.ix_(W, G)]).min())


def run_sap_steps(inst: List[Dict], nodes: Callable[[Dict], Optional[tuple]], tau: float) -> Dict[str, List[str]]:
    """SAP with a per-step node resolver (the perceived tier has one cost file per scene and clip)."""
    preds = {}
    for x in inst:
        blocks, steps, off = [], [], 0
        for j, st in enumerate(x["steps"]):
            r = nodes(st)
            D, W, G = r if r is not None else (np.zeros((1, 1)), np.zeros(0, int), np.zeros(0, int))
            blocks.append(D)
            steps.append(Step(st["kappa"], goals=off + G, tau=tau, start=off,
                              options=[Option(st.get("cap_id") or f"a{j}", st["category"], off + W,
                                              1.0 if st.get("cap_id") else INF)]))
            off += D.shape[0]
        Dall = np.full((off, off), INF)
        o = 0
        for D in blocks:
            Dall[o:o + D.shape[0], o:o + D.shape[0]] = D
            o += D.shape[0]
        sol = solve(Problem(Dall, 0, steps, lam=0.0, use_capacity=True))
        ok = math.isfinite(sol.cost) and len(sol.decisions) == len(x["steps"])
        preds[x["id"]] = sol.labels if ok else ["A"] * len(x["steps"])
    return preds


# --------------------------------------------------------------------- alignment variants
def step_reach(inst: List[Dict], reach: Callable[[Dict], float]) -> Dict[str, np.ndarray]:
    return {x["id"]: np.array([reach(st) for st in x["steps"]]) for x in inst}


def run_dropdtw_dtheta(inst: List[Dict], R: Dict[str, np.ndarray], price: float) -> Dict[str, List[str]]:
    preds = {}
    for x in inst:
        r = R[x["id"]]
        M = len(r)
        C = np.full((M, M), BIG)
        C[np.arange(M), np.arange(M)] = np.where(np.isfinite(r), r, BIG)
        _, match = drop_dtw(C, dx=price, dz=price)
        preds[x["id"]] = [scene_label(st) if (match[j] == j and np.isfinite(r[j])) else "A"
                          for j, st in enumerate(x["steps"])]
    return preds


def partial_ot(C: np.ndarray, a: np.ndarray, b: np.ndarray, m: float) -> np.ndarray:
    """min <T, C> s.t. T 1 <= a, T^T 1 <= b, 1^T T 1 = m, T >= 0; entries with C = inf are forbidden.
    Uses POT (ot.partial.partial_wasserstein) when installed, else the same LP with scipy."""
    fin = np.isfinite(C)
    if m <= 0 or not fin.any():
        return np.zeros_like(C)
    try:
        import ot

        Cf = np.where(fin, C, C[fin].max() * 10 + 1e6)
        T = ot.partial.partial_wasserstein(a.astype(np.float64), b.astype(np.float64), Cf, m=m)
        return np.where(fin, T, 0.0)
    except ImportError:
        pass
    from scipy.optimize import linprog

    idx = np.argwhere(fin)
    n = len(idx)
    A_ub, b_ub = [], []
    for i in range(C.shape[0]):
        A_ub.append((idx[:, 0] == i).astype(float))
        b_ub.append(a[i])
    for k in range(C.shape[1]):
        A_ub.append((idx[:, 1] == k).astype(float))
        b_ub.append(b[k])
    r = linprog(C[fin], A_ub=np.array(A_ub), b_ub=np.array(b_ub), A_eq=np.ones((1, n)), b_eq=[m],
                bounds=(0, None), method="highs")
    T = np.zeros_like(C)
    if r.success:
        T[idx[:, 0], idx[:, 1]] = r.x
    return T


def run_pot(inst: List[Dict], R: Dict[str, np.ndarray], frac: float) -> Dict[str, List[str]]:
    preds = {}
    for x in inst:
        r = R[x["id"]]
        names = [st.get("cap_id") or f"a{j}" for j, st in enumerate(x["steps"])]
        aff = sorted(set(names))
        C = np.full((len(r), len(aff)), INF)
        for j, nm in enumerate(names):
            C[j, aff.index(nm)] = r[j]
        a = np.ones(len(r))
        b = np.ones(len(aff))                       # capacity 1 per affordance (a consumable pair shares one)
        # most mass that can move at all (finite entries, capacities)
        cap = sum(min(1.0, float(np.isfinite(C[:, k]).sum())) for k in range(len(aff)))
        m = min(frac * len(r), cap)
        T = partial_ot(C, a, b, m)
        moved = T.sum(1)
        preds[x["id"]] = [scene_label(st) if moved[j] >= 0.5 else "A" for j, st in enumerate(x["steps"])]
    return preds


def tune(grid, fn, inst) -> float:
    best, arg = -1.0, grid[0]
    for g in grid:
        f = f1_scores(*flat(inst, fn(g)))["macro_f1"]
        if f > best:
            best, arg = f, g
    return arg


def load_vlm(split: str, inst: List[Dict]) -> Optional[Dict[str, List[str]]]:
    p = sub("week3", "visual") / f"vlm_{split}.json"
    if not p.exists():
        return None
    from qap.multistep.visual import parse_decisions_info

    raw = load_json(p)
    out = {}
    for x in inst:
        v = raw.get(x["id"])
        if v is None:
            continue
        labs = parse_decisions_info(v.get("raw", ""), x["n_steps"])[0] if "raw" in v else v["labels"]
        out[x["id"]] = [scene_label(st) if l != "A" else "A" for st, l in zip(x["steps"], labs)]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--seeds", type=int, default=24)
    args = ap.parse_args()
    inst = {s: (load_json(sub("week3") / f"instances_{s}.json") if (sub("week3") / f"instances_{s}.json").exists() else [])
            for s in ("calib", "val", "test")}
    if not inst["calib"]:
        raise SystemExit("no instances: run Week 3 first")
    costs = Costs()
    sp = load_json(FROZEN_DIR / "splits.json")["splits"]
    calib_scenes = split_scenes(scene_index(), sp["calibration"], SEED0, SEED0 + args.seeds // 2)
    scores, feas = [], []
    for t, by in calib_scenes.items():
        for g, seeds in by.items():
            for s, m in seeds.items():
                scores.append(costs.reach(t, g, s, V))
                feas.append(bool(m["planner_success"]))
    scores, feas = np.asarray(scores), np.asarray(feas)
    info = dict(alpha=args.alpha, tau={}, tuned={})
    tau = conformal_tau(scores[feas], args.alpha)
    info["tau"]["sap"] = tau
    oracle_reach = lambda st: costs.reach(st["task"], st["grade"], st["seed"], V)   # noqa: E731
    # perceived tiers: tau from the feasible steps of the calib instances (one cost file per scene and clip)
    perc = {}
    for pool in ("bank", "play"):
        pc = PerceivedCosts(pool)
        if not pc.dir.exists():
            continue
        sc = [(pc.reach(st), st["planner_success"]) for x in inst["calib"] for st in x["steps"] if pc.get(st) is not None]
        if not sc:
            continue
        s_, f_ = np.array([a for a, _ in sc]), np.array([b for _, b in sc], bool)
        # An infinite perceived cost mostly means perception chose no goal (empty G_j), not that the
        # step is infeasible. Kept in, they push tau to inf whenever more than alpha of the feasible
        # steps have one, and an infinite abstention price then turns every instance holding such a
        # step into all-A. So tau is calibrated on the finite ones: the guarantee holds for steps with
        # a perceived goal set, and the rest abstain (their share is reported).
        fin_ = np.isfinite(s_)
        perc[pool] = (pc, conformal_tau(s_[f_ & fin_], args.alpha))
        info["tau"][f"sap_perc_{pool}"] = perc[pool][1]
        info[f"perc_{pool}_infinite_feasible_calib"] = float((~fin_[f_]).mean()) if f_.any() else None
        info[f"perc_{pool}_coverage_calib"] = len(sc) / sum(len(x["steps"]) for x in inst["calib"])
    # alignment variants: drop price / mass tuned on calib
    Rc = step_reach(inst["calib"], oracle_reach)
    fin = np.concatenate([r[np.isfinite(r)] for r in Rc.values()])
    grid_p = [float(np.percentile(fin, q)) for q in range(5, 100, 5)] if len(fin) else [INF]
    price = tune(grid_p, lambda p: run_dropdtw_dtheta(inst["calib"], Rc, p), inst["calib"])
    frac = tune([round(0.1 * i, 1) for i in range(1, 11)], lambda f: run_pot(inst["calib"], Rc, f), inst["calib"])
    info["tuned"] = dict(dropdtw_dtheta_price=price, pot_mass_fraction=frac)
    print(f"tau[sap] = {tau:.2f}; perceived taus {({k: round(v[1], 2) for k, v in perc.items()})} "
          f"(share of feasible calib steps with no finite perceived cost: "
          f"{({k: info[f'perc_{k}_infinite_feasible_calib'] for k in perc})}); "
          f"Drop-DTW price {price:.2f}; POT mass fraction {frac}")
    for split in ("val", "test"):
        I = inst[split]
        if not I:
            continue
        R = step_reach(I, oracle_reach)
        L: Dict[str, Dict[str, List[str]]] = {}
        L["sap"], _ = run_sap(I, costs, V, tau, 0.0)
        for pool, (pc, t_) in perc.items():
            L[f"sap_perc_{pool}"] = run_sap_steps(I, pc.nodes, t_)
        L["orca_chain"], _ = run_orca(I, costs, V)
        L["dropdtw_dtheta"] = run_dropdtw_dtheta(I, R, price)
        L["pot"] = run_pot(I, R, frac)
        v = load_vlm(split, I)
        if v is not None:
            L["vlm_scene"] = v
        # capacity-consistent ground truth (a feasible consumable pair realises its first step only)
        L["oracle"] = {x["id"]: resolve_capacity(x, [st["gt"] for st in x["steps"]]) for x in I}
        save_json(dict(info=info, labels=L), sub("week4") / f"labels_{split}.json")
        print(f"\n{split}: macro-F1 of the labels (no execution)")
        for k, P in L.items():
            m = f1_scores(*flat(I, P))
            print(f"  {k:16s} {m['macro_f1']:.3f}  acc {m['accuracy']:.3f}  coverage {len(P) / len(I):.2f}")
    print(f"-> {sub('week4')}/labels_<split>.json")


if __name__ == "__main__":
    main()
