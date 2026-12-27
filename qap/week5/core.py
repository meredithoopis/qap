"""Shared pieces of the Week 5 ablations: data, prices, and SAP labels from step costs.

In the multi-step benchmark every step starts from its own scene and has one affordance, so the
SAP solution splits into steps, coupled only by a shared consumable. ``sap_labels`` uses that
closed form (milliseconds per split, which makes the sweeps cheap):

    realise step j  iff  r_j + lam * [substitute] <= tau,
    and of the steps sharing a consumable only the one with the largest saving is realised.

``ablate.py`` checks it against the real solver (qap.sap.solver) on every run before using it.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from qap.common.io import load_json
from qap.common.paths import FROZEN_DIR, data_root, sub
from qap.multistep.compose import scene_index, split_scenes
from qap.multistep.evaluate import VARIANTS, Costs
from qap.multistep.stepbank import SEED0
from qap.sap.conformal import conformal_tau
from qap.sap.solver import INF
from qap.week4.labels import scene_label
from qap.week4.table import exec_file, lookup, scene_key
from qap.week5.runs import costs_path
from qap.week5.stats import planner_ok

V = VARIANTS["sap"]                 # kNN graph, pessimistic price, capacities
EVAL_SPLITS = ("val", "test")
MAIN_EXEC = "state ACT"             # the learned executor chosen on the calibration scenes (Week 4, table D)
ALPHA = 0.1
LAMBDAS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)      # sweep of the fidelity price, in units of tau


def out_dir():
    return sub("week5")


# --------------------------------------------------------------------- data
class Data:
    def __init__(self, seeds: int = 24):
        d = data_root() / "week3"
        self.inst: Dict[str, List[Dict]] = {}
        for s in ("calib",) + EVAL_SPLITS:
            p = d / f"instances_{s}.json"
            if not p.exists():
                raise SystemExit(f"missing {p}: run Week 3 first (STAGE=compose)")
            self.inst[s] = load_json(p)
        sp = load_json(FROZEN_DIR / "splits.json")["splits"]
        idx = scene_index()
        half = SEED0 + seeds // 2
        self.scenes = dict(calib=split_scenes(idx, sp["calibration"], SEED0, half),
                           val=split_scenes(idx, sp["calibration"], half, SEED0 + seeds),
                           test=split_scenes(idx, sp["test"], SEED0, SEED0 + seeds))
        self.execs = self._executors()

    @staticmethod
    def _executors() -> Dict[str, Callable[[Dict], Optional[bool]]]:
        """name -> recorded outcome of a scene. Demo-conditioned executors have one rollout per scene;
        gcact and AWR were rolled out towards the main method's oracle goals."""
        files = {"state ACT": sub("week4") / "baselines/state_act/igsub.json",
                 "state DP": sub("week4") / "baselines/state_dp/igsub.json",
                 "gcact": exec_file("oracle", "gcact"), "AWR": exec_file("oracle", "awr")}
        out: Dict[str, Callable] = {"planner": planner_ok}
        for name, p in files.items():
            if p.exists():
                tab = load_json(p)
                out[name] = lambda st, t=tab: lookup(t, scene_key(st))
        return out

    def scene_list(self, split: str) -> List[Dict]:
        return [m for by in self.scenes[split].values() for seeds in by.values() for m in seeds.values()]


# --------------------------------------------------------------------- prices
class TagCosts(Costs):
    """Reach costs of one cost run (week3/costs_w5_<tag>)."""

    def __init__(self, tag: str):
        super().__init__()
        self.dir = costs_path(tag)

    def get(self, task: str, grade: str, seed: int) -> Optional[Dict]:
        key = (task, grade, seed)
        if key not in self.cache:
            p = self.dir / task / grade / f"s{seed}.npz"
            if p.exists():
                with np.load(p) as z:
                    self.cache[key] = {k: z[k] for k in z.files if not k.startswith("nodes_")}
            else:
                self.cache[key] = None
        return self.cache[key]


class Priced:
    """Step costs of every split under one distance, with tau from the feasible calibration scenes."""

    def __init__(self, data: Data, tag: str, variant: Dict = V, alpha: float = ALPHA):
        self.data, self.tag, self.variant = data, tag, variant
        self.costs = TagCosts(tag)
        self._r: Dict[Tuple, float] = {}
        cal = data.scene_list("calib")
        self.cal_scores = np.array([self.scene(m) for m in cal])
        self.cal_feas = np.array([bool(m["planner_success"]) for m in cal])
        self.tau = conformal_tau(self.cal_scores[self.cal_feas], alpha)

    def scene(self, m: Dict) -> float:
        k = (m["task"], m["grade"], int(m["seed"]))
        if k not in self._r:
            self._r[k] = self.costs.reach(*k, self.variant)
        return self._r[k]

    def steps(self, split: str) -> Dict[str, np.ndarray]:
        return {x["id"]: np.array([self.scene(st) for st in x["steps"]]) for x in self.data.inst[split]}

    def tau_at(self, alpha: float) -> float:
        return conformal_tau(self.cal_scores[self.cal_feas], alpha)

    def lam_grid(self) -> List[float]:
        scale = self.tau if math.isfinite(self.tau) else 1.0
        return [f * scale for f in LAMBDAS]

    def lam_hat(self) -> float:
        """Fidelity price "chosen on validation to trade success against faithfulness" (proposal, Sec. 4.3):
        the grid value with the best harmonic mean of the two on the val choice pairs (smallest on ties).
        On the multi-step instances lam can only drop a substitution (or hand a shared consumable to the
        copy step), so the trade-off barely exists there; qap.week5.analyses reports what the rule picks."""
        pairs, best, arg = choice_pairs(self, "val"), -1.0, 0.0
        for lam in self.lam_grid():
            o = [choice_outcome(c, lam, self.tau) for c in pairs]
            f = [a for a, _ in o if a is not None]
            s = [b for _, b in o if b is not None]
            if not f or not s:
                return 0.0
            f, s = float(np.mean(f)), float(np.mean(s))
            h = 2 * f * s / (f + s) if f + s > 0 else 0.0
            if h > best + 1e-12:
                best, arg = h, lam
        return arg


def choice_pairs(pr: Priced, split: str) -> List[Dict]:
    """A copy scene (G0 or G1) and the substitute scene (G3) of the same task and seed, seen as two
    options for one step. The benchmark's own scenes hold one option each, so this is the only place
    where the fidelity price can move one step from S to C."""
    out = []
    for t, by in pr.data.scenes[split].items():
        for g in ("G0", "G1"):
            for s, mc in by.get(g, {}).items():
                ms = by.get("G3", {}).get(s)
                if ms is None:
                    continue
                out.append(dict(task=t, seed=s, grade=g, r_c=pr.scene(mc), r_s=pr.scene(ms), scene_c=mc, scene_s=ms,
                                ok_c=bool(mc["planner_success"]), ok_s=bool(ms["planner_success"])))
    return out


def choose(c: Dict, lam: float, tau: float) -> int:
    """SAP on one choice pair: 0 copy, 1 substitute, 2 abstain (an unreachable option is never chosen)."""
    cost = [c["r_c"], c["r_s"] + lam, tau]
    return int(np.argmin(cost)) if math.isfinite(min(cost)) else 2


def choice_outcome(c: Dict, lam: float, tau: float) -> Tuple[Optional[float], Optional[float]]:
    """(faithful, successful) under the planner: faithful is None if the copy is infeasible, successful is
    None if both options are."""
    j = choose(c, lam, tau)
    done = c["ok_c"] if j == 0 else c["ok_s"] if j == 1 else False
    return (float(j == 0) if c["ok_c"] else None), (float(done) if c["ok_c"] or c["ok_s"] else None)


# --------------------------------------------------------------------- SAP labels in closed form
def sap_labels(inst: List[Dict], R: Dict[str, np.ndarray], tau, lam: float = 0.0, cap: bool = True) -> Dict[str, List[str]]:
    """`tau`: one price, or a dict of prices per instance id."""
    out = {}
    for x in inst:
        r, t = R[x["id"]], tau[x["id"]] if isinstance(tau, dict) else tau
        labs = [scene_label(st) for st in x["steps"]]
        fee = np.array([lam if l == "S" else 0.0 for l in labs])
        cost = r + fee
        groups = defaultdict(list)
        if cap:
            for j, st in enumerate(x["steps"]):
                if st.get("cap_id"):
                    groups[st["cap_id"]].append(j)
        if math.isinf(t):          # no finite price for a drop: one unreachable or surplus step sinks the instance
            ok = bool(np.isfinite(cost).all()) and all(len(js) < 2 for js in groups.values())
            out[x["id"]] = labs if ok else ["A"] * len(labs)
            continue
        real = cost <= t
        for js in groups.values():
            on = [j for j in js if real[j]]
            for j in sorted(on, key=lambda j: cost[j])[1:]:
                real[j] = False
        out[x["id"]] = [l if k else "A" for l, k in zip(labs, real)]
    return out


# --------------------------------------------------------------------- visual costs
def visual_steps(data: Data, split: str, ref: str) -> Optional[Dict[str, np.ndarray]]:
    """1 - cosine similarity (DINOv2) of each step's robot scene to
      ref = "human"  the closest frame of the demonstration clip
      ref = "robot"  the closest G0 scene of the same task (other seeds): what the demonstrated setup looks
                     like to the robot, without the human-to-robot appearance gap."""
    from qap.multistep.evaluate import load_dino

    feats = load_dino(split)
    if feats is None:
        return None
    unit = lambda a: a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)      # noqa: E731
    g0 = defaultdict(list)
    for k, v in feats.items():
        if k.startswith("r__"):
            _, t, g, s = k.split("__")
            if g == "G0":
                g0[t].append((int(s), unit(v).reshape(1, -1)))
    out = {}
    for x in data.inst[split]:
        r = []
        for j, st in enumerate(x["steps"]):
            z = feats.get(f"r__{st['task']}__{st['grade']}__{st['seed']}")
            if ref == "human":
                h = feats.get(f"h__{x['id']}__{j}")
                H = None if h is None else unit(h)
            else:
                H = [v for s, v in g0[st["task"]] if s != int(st["seed"])]
                H = np.concatenate(H) if H else None
            r.append(INF if z is None or H is None else float(1.0 - (H @ unit(z).reshape(-1)).max()))
        out[x["id"]] = np.array(r)
    return out


def tau_from_steps(inst: List[Dict], R: Dict[str, np.ndarray], alpha: float = ALPHA, finite_only: bool = False) -> float:
    """Conformal tau from the feasible steps of the calibration instances (prices that depend on the clip)."""
    s = np.array([r for x in inst for r, st in zip(R[x["id"]], x["steps"]) if st["planner_success"]])
    return conformal_tau(s[np.isfinite(s)] if finite_only else s, alpha)
