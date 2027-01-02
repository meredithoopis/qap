"""Additions to the Week 4 comparison (CPU, minutes; reads saved files only, trains and rolls out nothing).

1. Perceived QAP without the blanket abstention. Perception finds no goal for some steps (no candidate state looks
   more like the end of the clip than like its start), and until now every such step was dropped. "No goal found" says
   something about perception, not about the robot. Such a step is now priced by what is still known, the cost of
   reaching the object:  r_entry = min_w d(s0, w),  against its own tau (same alpha, feasible calib steps).
     abstain   drop these steps (the Week 4 behaviour)
     entry     realise if r_entry <= tau_entry
     realise   always realise them
   Two rows: "default: act" (`realise`) and "by reach cost" (`entry`), both fixed in advance or on CALIB and both
   reported. The first run (2027-01-02) chose `realise` on calib by a small margin, and that mode accepts every step
   without a goal, also the impossible ones. So it is a default, not a judgement, and must be described as one.
2. Simple rules, with no learned part. Both know each scene's object category, as every method here does, and remember
   which consumable is used up.
     rule_names   never abstain except on a used consumable
     rule_reach   also abstain if any object of the scene lies further than R from both robot bases; R is set on calib.
                  It measures positions in the reset state and never reads the grade.
   Neither needs the demonstration's goal, so the same rows stand next to the oracle and the perceived tier.
3. Drop-DTW and partial OT on the perceived costs, with and without the same treatment of steps that have no goal.
   ORCA never abstains, so its labels do not depend on the intent.
4. Results per task, with intervals that resample the tasks as well as the instances.
5. The same policies under different labels, with paired intervals.
6. Drop-DTW with the used-once rule (`*_once`): after the alignment, of two realised steps that share a consumable only
   the cheaper one is kept, as in QAP; its price is tuned again on calib. Every step has one candidate match here, so
   Drop-DTW realises a step iff its cost is at most dx + dz = 2 * price: with the rule it is QAP with a tuned price.
7. The perceived rows for every trained goal head (1, 2, 3 contexts x 3 seeds, Week 5), all settings per goal head on
   calib. Week 4 used one of them (3 contexts, seed 0).

-> week4/EXTRA.md, week4/extra.json, week4/labels_extra_<split>.json   (table.py adds the two rules, Drop-DTW
   with the used-once rule and the fixed perceived rows, averaged over the seeds with 3 contexts, to its table)

    python -m qap.week4.extra [--alpha 0.1 --boot 1000]
"""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from qap.common.io import load_json, save_json
from qap.common.paths import data_root, sub
from qap.multistep.evaluate import VARIANTS, Costs, f1_scores, flat, resolve_capacity
from qap.multistep.stepbank import scene_path
from qap.pilot.reach import bases
from qap.sap.conformal import conformal_tau
from qap.week4.labels import PerceivedCosts, run_dropdtw_dtheta, run_pot, scene_label, tune
from qap.week4.table import lookup, scene_key
from qap.week5 import runs
from qap.week5.core import sap_labels
from qap.week5.stats import LAB, NF, Boot, count, metrics, planner_ok

INF = math.inf
Preds = Dict[str, List[str]]
Prices = Dict[str, np.ndarray]
MODES = ("abstain", "entry", "realise")
POOLS = ("bank", "play")
POLICIES = {"state ACT": "state_act", "state DP": "state_dp", "IG DP": "ig_dp", "IG ACT": "ig_act"}
NAMES = {"orca_chain": "never abstain (ORCA)", "rule_names": "Rule: names", "rule_reach": "Rule: names + reach",
         "sap": "QAP, true goal", "dropdtw_dtheta": "Drop-DTW, true goal",
         "dropdtw_once": "Drop-DTW + used-once rule, true goal", "pot": "Partial OT, true goal",
         "vlm_scene": "VLM chooser"}
for _p in POOLS:
    NAMES.update({f"sap_perc_{_p}": f"QAP, perceived ({_p})", f"sap_perc_{_p}_entry": f"QAP, perceived ({_p}), no goal: by reach cost",
                  f"sap_perc_{_p}_fix": f"QAP, perceived ({_p}), no goal: calib's choice",
                  f"sap_perc_{_p}_ceiling": f"  (true goal only where none was found, {_p})",
                  f"dropdtw_perc_{_p}": f"Drop-DTW, perceived ({_p})",
                  f"dropdtw_perc_{_p}_fix": f"Drop-DTW, perceived ({_p}), fixed",
                  f"dropdtw_perc_{_p}_fix_once": f"Drop-DTW + used-once rule, perceived ({_p}), fixed",
                  f"pot_perc_{_p}": f"Partial OT, perceived ({_p})",
                  f"pot_perc_{_p}_fix": f"Partial OT, perceived ({_p}), fixed"})

HEAD_ROWS = {"old": "QAP, no goal: drop (Week 5 rows)", "entry": "QAP, no goal: by reach cost",
             "fix": "QAP, no goal: calib's choice", "dtw": "Drop-DTW, same fix",
             "dtw_once": "Drop-DTW + used-once rule, same fix"}


# ---------------------------------------------------------------------- prices
def entry_cost(pc: PerceivedCosts, st: Dict) -> float:
    """Cost of reaching the object, whatever the goal; inf without a path or a file."""
    r = pc.nodes(st)
    return float(r[0][0, r[1]].min()) if r is not None and len(r[1]) else INF


def per_step(inst: List[Dict], f: Callable[[Dict], float]) -> Prices:
    return {x["id"]: np.array([f(st) for st in x["steps"]], float) for x in inst}


def units(r: np.ndarray, tau: float) -> np.ndarray:
    """Cost in units of its tau: realise iff <= 1. An infinite tau never drops a reachable step."""
    return np.where(np.isfinite(r), r / tau if math.isfinite(tau) and tau > 0 else 0.0, INF)


def merged(Rg: Prices, Re: Prices, tau_g: float, tau_e: float, mode: str) -> Prices:
    """Goal cost where perception found a reachable goal; the other steps by `mode`."""
    out = {}
    for k, rg in Rg.items():
        rest = dict(abstain=np.full(len(rg), INF), realise=np.ones(len(rg)), entry=units(Re[k], tau_e))[mode]
        out[k] = np.where(np.isfinite(rg), units(rg, tau_g), rest)
    return out


def feasible(inst: List[Dict], R: Prices) -> np.ndarray:
    return np.array([r for x in inst for r, st in zip(R[x["id"]], x["steps"]) if st["planner_success"]])


def macro(inst: List[Dict], P: Preds) -> float:
    return f1_scores(*flat(inst, P))["macro_f1"]


# ---------------------------------------------------------------------- Drop-DTW with the used-once rule
def dropdtw(inst: List[Dict], R: Prices, price: float, once: bool) -> Preds:
    P = run_dropdtw_dtheta(inst, R, price)
    if once:
        for x in inst:
            groups = defaultdict(list)
            for j, st in enumerate(x["steps"]):
                if st.get("cap_id") and P[x["id"]][j] != "A":
                    groups[st["cap_id"]].append(j)
            for js in groups.values():
                for j in sorted(js, key=lambda j: R[x["id"]][j])[1:]:
                    P[x["id"]][j] = "A"
    return P


def dropdtw_price(calib: List[Dict], R: Prices, once: bool) -> float:
    """The Week 4 tuning: percentiles of the finite calib costs, macro-F1 on calib."""
    fin = np.concatenate([v[np.isfinite(v)] for v in R.values()])
    grid = [float(np.percentile(fin, q)) for q in range(5, 100, 5)] if len(fin) else [INF]
    return tune(grid, lambda g: dropdtw(calib, R, g, once), calib)


# ---------------------------------------------------------------------- one perceived tier, settings from calib
class Perceived:
    def __init__(self, pool: str, I: Dict[str, List[Dict]], alpha: float):
        self.I, pc = I, PerceivedCosts(pool)
        self.Rg = {s: per_step(I[s], pc.reach) for s in I}
        self.Re = {s: per_step(I[s], lambda st: entry_cost(pc, st)) for s in I}
        fg = feasible(I["calib"], self.Rg["calib"])
        self.no_goal = float(np.mean(~np.isfinite(fg)))
        self.tau = conformal_tau(fg[np.isfinite(fg)], alpha)
        self.tau_entry = conformal_tau(feasible(I["calib"], self.Re["calib"]), alpha)
        self.calib = {m: macro(I["calib"], self.labels("calib", m)) for m in MODES}
        self.mode = max(MODES, key=lambda m: self.calib[m])

    def prices(self, s: str, mode: str) -> Prices:
        return merged(self.Rg[s], self.Re[s], self.tau, self.tau_entry, mode)

    def labels(self, s: str, mode: str) -> Preds:
        return sap_labels(self.I[s], self.prices(s, mode), 1.0)


# ---------------------------------------------------------------------- rules
_far: Dict[Tuple, float] = {}


def farthest(st: Dict) -> float:
    """Distance (table plane) from the scene's farthest object to the nearer robot base, at reset."""
    k = (st["task"], st["grade"], int(st["seed"]))
    if k not in _far:
        with np.load(scene_path(*k)) as z:
            obj, robot = z["s0_obj"][0], z["s0_robot"][0]
        xy = obj[np.abs(obj).sum(1) > 0, :2]
        d = np.linalg.norm(xy[:, None] - bases(robot)[None], axis=-1).min(1)
        _far[k] = float(d.max()) if len(d) else INF
    return _far[k]


def rule(inst: List[Dict], radius: float = INF) -> Preds:
    out = {}
    for x in inst:
        used, lab = set(), []
        for st in x["steps"]:
            c = st.get("cap_id")
            drop = c in used or (math.isfinite(radius) and farthest(st) > radius)
            if c and not drop:
                used.add(c)
            lab.append("A" if drop else scene_label(st))
        out[x["id"]] = lab
    return out


def choose_radius(calib: List[Dict]) -> float:
    """Best radius on calib; the middle of the longest stretch of equally good ones."""
    grid = np.round(np.arange(0.50, 3.01, 0.05), 2)
    f = np.array([macro(calib, rule(calib, float(r))) for r in grid])
    top = np.nonzero(f >= f.max() - 1e-12)[0]
    runs = np.split(top, np.nonzero(np.diff(top) > 1)[0] + 1)
    best = max(runs, key=len)
    return float(grid[best[len(best) // 2]])


# ---------------------------------------------------------------------- per task
def task_counts(inst: List[Dict], P: Preds, tasks: Sequence[str]) -> np.ndarray:
    """[instances, tasks, NF] with the label confusion only."""
    out = np.zeros((len(inst), len(tasks), NF))
    for i, x in enumerate(inst):
        p = P.get(x["id"])
        if p is not None:
            for st, g, l in zip(x["steps"], resolve_capacity(x, p), p):
                out[i, tasks.index(st["task"]), 3 * LAB[g] + LAB[l]] += 1
    return out


def task_boot(C: np.ndarray, B: int, seed: int = 0) -> np.ndarray:
    """Macro-F1 over resamples of the instances and, in the same draw, of the tasks (shared by all methods)."""
    n, T = C.shape[:2]
    rng = np.random.default_rng(seed)
    wi = rng.multinomial(n, np.full(n, 1 / n), size=B).astype(float)
    wt = rng.multinomial(T, np.full(T, 1 / T), size=B).astype(float)
    return metrics(np.einsum("bi,bt,itk->bk", wi, wt, C, optimize=True))["macro_f1"]


def ci(v) -> Tuple[float, float]:
    return float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))


# ---------------------------------------------------------------------- main
def fm(x: Optional[float]) -> str:
    return "–" if x is None or not math.isfinite(x) else f"{x:.3f}"


def rng_(d: Dict, sign: bool = False) -> str:
    if d["lo"] is None:
        return "–"
    return f"{d['mean']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]" if sign else f"{d['mean']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}]"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    I = {s: load_json(sub("week3") / f"instances_{s}.json") for s in ("calib", "val", "test")}
    W4 = {s: load_json(sub("week4") / f"labels_{s}.json") for s in ("val", "test")}
    L: Dict[str, Dict[str, Preds]] = {s: {k: v for k, v in W4[s]["labels"].items() if k in NAMES} for s in W4}
    md: List[str] = ["# Week 4, additions", ""]
    res: Dict = dict(alpha=a.alpha, chosen={}, splits={})

    def say(x: str = "") -> None:
        print(x, flush=True)
        md.append(x)

    # ------------------------------------------------ everything below is set on calib
    say("## 1. Settings, all chosen on the calibration split")
    R = choose_radius(I["calib"])
    say(f"- reach rule: R = {R:.2f} m (macro-F1 on calib {macro(I['calib'], rule(I['calib'], R)):.3f}; names only "
        f"{macro(I['calib'], rule(I['calib'])):.3f})")
    res["chosen"]["radius"] = R
    for s in W4:
        L[s]["rule_names"], L[s]["rule_reach"] = rule(I[s]), rule(I[s], R)
    oracle = Costs()
    true_cost = lambda st: oracle.reach(st["task"], st["grade"], st["seed"], VARIANTS["sap"])     # noqa: E731
    tau_true = float(W4["test"]["info"]["tau"]["sap"])
    T = {s: per_step(I[s], true_cost) for s in I}
    for once, key in ((False, "dropdtw_dtheta"), (True, "dropdtw_once")):
        p = dropdtw_price(I["calib"], T["calib"], once)
        for s in W4:
            P = dropdtw(I[s], T[s], p, once)
            if key in L[s] and P != L[s][key]:
                raise SystemExit(f"self-check failed: {key} on {s} differs from week4/labels_{s}.json")
            L[s][key] = P
            if once:             # one candidate per step: the alignment is the rule "cost <= 2 * price"
                same = np.mean([P[k] == v for k, v in sap_labels(I[s], T[s], 2 * p).items()])
                say(f"- Drop-DTW + used-once rule, {s}: limit 2 * price = {2 * p:.0f} (QAP: tau = {tau_true:.0f}); "
                    f"{same:.4f} of the instances get the labels of QAP with that limit")
                res["chosen"][key] = dict(price=p)
    nogoal: Dict[str, Dict[str, Prices]] = {}
    for pool in POOLS:
        if not PerceivedCosts(pool).dir.exists() or f"sap_perc_{pool}" not in L["test"]:
            say(f"- perceived ({pool}): no files, skipped")
            continue
        Q = Perceived(pool, I, a.alpha)
        nogoal[pool], mode = Q.Rg, Q.mode
        # self-check: "abstain" must be the Week 4 row
        for s in W4:
            old = Q.labels(s, "abstain")
            bad = sum(old[k] != v for k, v in L[s][f"sap_perc_{pool}"].items())
            if bad:
                raise SystemExit(f"self-check failed: {bad} instances of {s} differ from week4/labels_{s}.json "
                                 f"(sap_perc_{pool}); rerun STAGE=labels with the same --alpha")
        say(f"- perceived ({pool}): no reachable goal for {Q.no_goal:.2f} of the feasible calib steps; "
            f"tau = {Q.tau:.0f}, tau_entry = {Q.tau_entry:.0f}; macro-F1 on calib: "
            + ", ".join(f"{m} {v:.3f}" for m, v in Q.calib.items()) + f" -> **{mode}**")
        res["chosen"][pool] = dict(mode=mode, calib=Q.calib, tau=Q.tau, tau_entry=Q.tau_entry)
        fixed, raw = {s: Q.prices(s, mode) for s in I}, {s: Q.prices(s, "abstain") for s in I}
        for s in W4:
            L[s][f"sap_perc_{pool}_fix"] = sap_labels(I[s], fixed[s], 1.0)
            L[s][f"sap_perc_{pool}_entry"] = Q.labels(s, "entry")
            top = {k: np.where(np.isfinite(v), v, units(T[s][k], tau_true)) for k, v in raw[s].items()}
            L[s][f"sap_perc_{pool}_ceiling"] = sap_labels(I[s], top, 1.0)
        for tag, Z in (("", raw), ("_fix", fixed)):
            p = dropdtw_price(I["calib"], Z["calib"], False)
            f = tune([round(0.1 * i, 1) for i in range(1, 11)], lambda g: run_pot(I["calib"], Z["calib"], g), I["calib"])
            res["chosen"][pool][f"tuned{tag}"] = dict(dropdtw=p, pot=f)
            for s in W4:
                L[s][f"dropdtw_perc_{pool}{tag}"] = run_dropdtw_dtheta(I[s], Z[s], p)
                L[s][f"pot_perc_{pool}{tag}"] = run_pot(I[s], Z[s], f)
        p = dropdtw_price(I["calib"], fixed["calib"], True)
        res["chosen"][pool]["dropdtw_once"] = p
        for s in W4:
            L[s][f"dropdtw_perc_{pool}_fix_once"] = dropdtw(I[s], fixed[s], p, True)

    # every goal head of Week 5: heads[contexts][row][split] = [labels of each seed]
    heads: Dict[int, Dict[str, Dict[str, List[Preds]]]] = {}
    seeds_done: Dict[int, List[int]] = {}
    for c in (3, 2, 1):
        for sd in (0, 1, 2):
            pool = runs.context_pool(c, sd)
            if not (data_root() / "week4" / f"costs_perceived_{pool}" / "summary.json").exists():
                say(f"- goal head with {c} contexts, seed {sd}: no costs, left out (week5 STAGE=contexts)")
                continue
            Q = Perceived(pool, I, a.alpha)
            fixed = {s: Q.prices(s, Q.mode) for s in I}
            p0, p1 = (dropdtw_price(I["calib"], fixed["calib"], o) for o in (False, True))
            say(f"- goal head with {c} contexts, seed {sd}: no reachable goal for {Q.no_goal:.2f} of the feasible calib "
                f"steps; tau = {Q.tau:.0f}; macro-F1 on calib: "
                + ", ".join(f"{m} {v:.3f}" for m, v in Q.calib.items()) + f" -> **{Q.mode}**")
            res["chosen"][pool] = dict(mode=Q.mode, calib=Q.calib, tau=Q.tau, tau_entry=Q.tau_entry, no_goal=Q.no_goal)
            seeds_done.setdefault(c, []).append(sd)
            h = heads.setdefault(c, {r: {s: [] for s in W4} for r in HEAD_ROWS})
            for s in W4:
                for r, P in (("old", Q.labels(s, "abstain")), ("entry", Q.labels(s, "entry")), ("fix", Q.labels(s, Q.mode)),
                             ("dtw", dropdtw(I[s], fixed[s], p0, False)), ("dtw_once", dropdtw(I[s], fixed[s], p1, True))):
                    h[r][s].append(P)
                if (c, sd) == (3, 0) and "sap_perc_bank" in L[s]:
                    w4 = L[s]["sap_perc_bank"]
                    say(f"    {np.mean([h['old'][s][-1][k] == v for k, v in w4.items()]):.4f} of its old {s} labels equal "
                        "the Week 4 row (same goal head, so 1 or close to it)")

    policies: Dict[str, Callable] = {"planner": planner_ok}
    for name, d in POLICIES.items():
        p = sub("week4", "baselines", d) / "igsub.json"
        if p.exists():
            policies[name] = lambda st, t=load_json(p): lookup(t, scene_key(st))

    # ------------------------------------------------ reported
    for s in W4:
        inst = I[s]
        B = Boot(len(inst), a.boot)
        rows = [m for m in NAMES if m in L[s]]
        C = {m: count(inst, L[s][m]) for m in rows}
        out: Dict = dict(labels={}, policies={}, tasks={}, nogoal={})
        say(f"\n## 2. Labels, {s} ({len(inst)} instances)")
        say("Difference: the row's own QAP (true goal, or the fixed perceived one) minus the row, paired over instances.")
        say("| method | macro-F1 [95% CI] | QAP minus this | false abstention | infeasible steps dropped |")
        say("|---|---|---|---|---|")
        for m in rows:
            pool = next((p for p in POOLS if f"perc_{p}" in m), None)
            ref = f"sap_perc_{pool}_fix" if pool else "sap"
            S = B.summary([C[m]])
            d = B.diff([C[ref]], [C[m]])["macro_f1"] if m != ref else None
            k = C[m].sum(0)[:9].reshape(3, 3)
            tn = float(k[2, 2] / k[2].sum()) if k[2].sum() else math.nan
            out["labels"][m] = dict(macro_f1=S["macro_f1"], false_abstention=S["false_abstention"]["mean"],
                                    true_abstention=tn, ref=ref, diff=d)
            say(f"| {NAMES[m]} | {rng_(S['macro_f1'])} | {rng_(d, True) if d else ''} | "
                f"{fm(S['false_abstention']['mean'])} | {fm(tn)} |")

        say(f"\n## 3. Steps for which perception found no reachable goal, {s}")
        say("| pool | scene | steps | could be done | realised before | by reach cost | calib's choice |")
        say("|---|---|---|---|---|---|---|")
        for pool, Rg in nogoal.items():
            g = defaultdict(list)
            for x in inst:
                three = zip(*(L[s][f"sap_perc_{pool}{t}"][x["id"]] for t in ("", "_entry", "_fix")))
                for st, r, labs in zip(x["steps"], Rg[s][x["id"]], three):
                    if not math.isfinite(r):
                        g[st["grade"]].append((bool(st["planner_success"]), *(v != "A" for v in labs)))
            for k, v in sorted(g.items()):
                t = np.mean(v, 0)
                out["nogoal"][f"{pool}/{k}"] = dict(n=len(v), feasible=t[0], before=t[1], entry=t[2], chosen=t[3])
                say(f"| {pool} | {k} | {len(v)} | " + " | ".join(f"{q:.2f}" for q in t) + " |")

        show = [m for m in ("orca_chain", "rule_names", "rule_reach", "sap", "dropdtw_dtheta", "dropdtw_once",
                            "sap_perc_bank", "sap_perc_bank_entry", "sap_perc_bank_fix", "dropdtw_perc_bank_fix",
                            "dropdtw_perc_bank_fix_once") if m in rows]
        say(f"\n## 4. The same policy under different labels, {s}")
        say("Handled: done, or rightly dropped. Achieved: of the steps that can be done. Wasted: of the attempts.")
        say("| policy | labels | handled | achieved | wasted | false abstention | missing |")
        say("|---|---|---|---|---|---|---|")
        K = {(p, m): count(inst, L[s][m], ok) for p, ok in policies.items() for m in show}
        for (p, m), c in K.items():
            S, miss = B.summary([c]), int(c.sum(0)[-1])
            out["policies"][f"{p}/{m}"] = {k: S[k] for k in ("handled", "intents_achieved", "wasted_attempts",
                                                             "false_abstention")} | dict(missing=miss)
            say(f"| {p} | {NAMES[m]} | {rng_(S['handled'])} | {rng_(S['intents_achieved'])} | {rng_(S['wasted_attempts'])} "
                f"| {fm(S['false_abstention']['mean'])} | {miss} |")
        say("\nPaired differences (above 0 is better for handled and achieved, below 0 for wasted):")
        say("| policy | comparison | handled | achieved | wasted |")
        say("|---|---|---|---|---|")
        pairs = [("sap", "orca_chain"), ("sap", "rule_reach"), ("sap", "dropdtw_dtheta"), ("sap", "dropdtw_once")]
        pairs += [(f"sap_perc_bank_{t}", y) for t in ("entry", "fix")
                  for y in ("orca_chain", "sap_perc_bank", "rule_names", "rule_reach")]
        pairs += [("sap_perc_bank_fix", "dropdtw_perc_bank_fix_once")]
        for p in policies:
            for x, y in pairs:
                if x in show and y in show:
                    d = B.diff([K[(p, x)]], [K[(p, y)]])
                    out["policies"][f"{p}/{x} - {y}"] = {k: d[k] for k in ("handled", "intents_achieved", "wasted_attempts")}
                    say(f"| {p} | {NAMES[x]} minus {NAMES[y]} | " + " | ".join(
                        rng_(d[k], True) for k in ("handled", "intents_achieved", "wasted_attempts")) + " |")

        tasks = sorted({st["task"] for x in inst for st in x["steps"]})
        say(f"\n## 5. Label macro-F1 per task, {s}")
        say(f"The interval resamples the {len(tasks)} tasks as well as the instances: how far the result may move with "
            "other tasks. With so few tasks it is rough.")
        say("| method | " + " | ".join(tasks) + " | all | interval over tasks | QAP minus this, over tasks |")
        say("|---|" + "---|" * (len(tasks) + 3))
        TC = {m: task_counts(inst, L[s][m], tasks) for m in rows}
        TB = {m: task_boot(TC[m], a.boot) for m in rows}
        for m in rows:
            each = metrics(TC[m].sum(0))["macro_f1"]
            whole = float(metrics(TC[m].sum((0, 1)))["macro_f1"])
            lo, hi = ci(TB[m])
            ref = out["labels"][m]["ref"]
            dl, dh = ci(TB[ref] - TB[m])
            out["tasks"][m] = dict(per_task=dict(zip(tasks, map(float, each))), all=whole, lo=lo, hi=hi, diff_lo=dl, diff_hi=dh)
            say(f"| {NAMES[m]} | " + " | ".join(fm(float(v)) for v in each) + f" | {whole:.3f} | [{lo:.3f}, {hi:.3f}] | "
                + (f"[{dl:+.3f}, {dh:+.3f}]" if m != ref else "") + " |")

        say(f"\n## 6. Where QAP goes wrong: share of steps realised, per task and scene type, {s}")
        say("Consumable pairs are left out (one of the two is dropped on purpose). Cost / tau: median, realised if at most 1.")
        cols = [m for m in ("sap", "sap_perc_bank", "sap_perc_bank_entry", "sap_perc_bank_fix") if m in rows]
        say("| task | scene | steps | could be done | cost / tau, true goal | " + " | ".join(NAMES[m] for m in cols) + " |")
        say("|---|---|---|---|---|" + "---|" * len(cols))
        g = defaultdict(list)
        for x in inst:
            for j, st in enumerate(x["steps"]):
                if not st.get("cap_id"):
                    g[(st["task"], st["grade"])].append((float(st["planner_success"]), true_cost(st) / tau_true,
                                                         *(float(L[s][m][x["id"]][j] != "A") for m in cols)))
        for (t, k), v in sorted(g.items()):
            v = np.array(v)
            q = [v[:, 0].mean(), np.median(v[:, 1]), *v[:, 2:].mean(0)]
            out.setdefault("where", {})[f"{t}/{k}"] = dict(n=len(v), feasible=q[0], cost=q[1], **dict(zip(cols, q[2:])))
            say(f"| {t} | {k} | {len(v)} | " + " | ".join(f"{z:.2f}" for z in q) + " |")

        if heads:
            say(f"\n## 7. Perceived intent over the goal heads, {s}")
            say("Mean over the seeds; the interval resamples the instances, sd is over the seeds. Everything is set on calib "
                "for each goal head.")
            ex = [p for p in ("state ACT", "IG DP") if p in policies]
            say("| contexts | labels | macro-F1 [95% CI] | sd | each seed | false abstention | infeasible steps dropped | "
                + " | ".join(f"handled ({p})" for p in ex) + " |")
            say("|---|---|---|---|---|---|---|" + "---|" * len(ex))
            H = {(c, r): [count(inst, P) for P in h[r][s]] for c, h in heads.items() for r in HEAD_ROWS}
            for (c, r), cs in H.items():
                S = B.summary(cs)
                k = [x.sum(0)[:9].reshape(3, 3) for x in cs]
                tn = float(np.mean([m[2, 2] / m[2].sum() for m in k]))
                hd = {p: B.summary([count(inst, P, policies[p]) for P in heads[c][r][s]])["handled"] for p in ex}
                out.setdefault("heads", {})[f"c{c}/{r}"] = dict(macro_f1=S["macro_f1"], true_abstention=tn, handled=hd,
                                                                seeds=seeds_done[c],
                                                                false_abstention=S["false_abstention"]["mean"])
                say(f"| {c} | {HEAD_ROWS[r]} | {rng_(S['macro_f1'])} | {fm(S['macro_f1']['seed_std'])} | "
                    + ", ".join(f"{v:.3f}" for v in S["macro_f1"]["seeds"])
                    + f" | {fm(S['false_abstention']['mean'])} | {fm(tn)} | " + " | ".join(rng_(v) for v in hd.values()) + " |")
            say("\nPaired differences in macro-F1:")
            say("| comparison | difference [95% CI] |")
            say("|---|---|")
            cmp_ = [((c, "fix"), (c, y)) for c in heads for y in ("old", "dtw", "dtw_once")]
            cmp_ += [((c, r), (3, r)) for c in (2, 1) for r in ("old", "fix", "entry") if c in heads and 3 in heads]
            for x, y in cmp_:
                d = B.diff(H[x], H[y])["macro_f1"]
                name = f"{x[0]} contexts, {HEAD_ROWS[x[1]]} minus {y[0]} contexts, {HEAD_ROWS[y[1]]}"
                out["heads"][name] = d
                say(f"| {name} | {rng_(d, True)} |")
        res["splits"][s] = out
        new = {m: L[s][m] for m in L[s] if m not in W4[s]["labels"]}
        per_seed = {r: heads[3][r][s] for r in ("fix", "dtw", "dtw_once")} if 3 in heads else {}
        save_json(dict(info=res["chosen"], labels=new, seeds=per_seed, seed_ids=seeds_done.get(3, [])),
                  sub("week4") / f"labels_extra_{s}.json")
    (sub("week4") / "EXTRA.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    save_json(res, sub("week4") / "extra.json")
    print(f"\n-> {sub('week4') / 'EXTRA.md'}")


if __name__ == "__main__":
    main()
