"""Analyses of the main method (CPU, minutes). Run after qap.week5.ablate.

  risk_coverage      label error among the most confident steps, by posterior and by margin
  false_abstention   share of feasible steps dropped against alpha (Prop. 8: at most alpha when the
                     test steps are exchangeable with the calibration steps)
  margin_bins        label error by estimated margin (Theorem 4)
  degradation        steps handled correctly per grade: labelling methods under one executor, and
                     end-to-end baselines with their own rollouts
  timing             label accuracy per (clip timing, grade)
  frontier           faithfulness against success over lambda, on the choice pairs (a copy scene and a
                     substitute scene of one task and seed offered together) and on the multi-step labels
  distance_error     error of d_theta against the planner's path length, and success by error quintile
                     (the "embedding error" of the proposal, Appendix E)
  intent_error       share of wrong states in the perceived goal set, and success by error bin

Every rate has a 95% bootstrap interval over instances (over scenes for the scene-level analyses).
Curves are averaged over the training seeds that exist. -> week5/analyses.json

    python -m qap.week5.analyses [--boot 1000]
"""

from __future__ import annotations

import argparse
import math
from typing import Dict, List, Optional

import numpy as np

from qap.common.io import load_json, save_json
from qap.common.paths import data_root
from qap.multistep.evaluate import build_problem, load_dino, resolve_capacity, run_dropdtw
from qap.multistep.timing import is_perturbed, perturbed_duration
from qap.quasimetric.data import StoreConfig
from qap.sap.solver import INF, margins, posteriors, solve
from qap.week4.labels import PerceivedCosts, load_vlm, scene_label
from qap.week4.table import REALISE_ALL, lookup, scene_key
from qap.week5 import runs
from qap.week5.ablate import tune
from qap.week5.core import (ALPHA, EVAL_SPLITS, LAMBDAS, MAIN_EXEC, V, Data, Priced, choice_outcome, choice_pairs, choose,
                            out_dir, sap_labels)
from qap.week5.stats import Boot, ci, count

COVERAGES = [round(0.05 * i, 2) for i in range(2, 21)]
ALPHAS = (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)
TIMING = ("unchanged", "shorter", "about equal", "longer")
FRAME_SKIP = StoreConfig().frame_skip                                    # control steps per transition


def boot_mean(vals: np.ndarray, unit: np.ndarray, B: int, seed: int = 0) -> Dict:
    """Mean of per-item values, with an interval from resampling whole units (instances or scenes)."""
    vals, unit = np.asarray(vals, float), np.asarray(unit)
    ok = np.isfinite(vals)
    vals, unit = vals[ok], unit[ok]
    if len(vals) == 0:
        return dict(mean=None, lo=None, hi=None, n=0)
    _, u = np.unique(unit, return_inverse=True)
    s, n = np.bincount(u, weights=vals), np.bincount(u)
    W = np.random.default_rng(seed).multinomial(len(s), np.full(len(s), 1 / len(s)), size=B).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        b = (W @ s) / (W @ n)
    return dict(mean=float(vals.mean()), **ci(b), n=int(len(vals)))


# --------------------------------------------------------------------- per-step records of the solver
def step_records(data: Data, pr: Priced, split: str, eps: float) -> List[Dict]:
    rec = []
    for i, x in enumerate(data.inst[split]):
        prob = build_problem(x, pr.costs, V, pr.tau, 0.0)
        sol = solve(prob)
        if not math.isfinite(sol.cost) or len(sol.decisions) != len(x["steps"]):
            continue
        gt = resolve_capacity(x, sol.labels)
        for st, g, l, m, p in zip(x["steps"], gt, sol.labels, margins(prob, sol), posteriors(prob, eps)):
            rec.append(dict(inst=i, err=float(g != l), margin=m["margin"], conf=max(p.values()), grade=st["grade"]))
    return rec


def risk_coverage(recs: List[List[Dict]], B: int) -> Dict:
    """Error among the steps kept when the least confident ones are left out."""
    out = {}
    for key in ("conf", "margin"):
        curves, boots = [], []
        for rec in recs:
            s = np.array([r[key] for r in rec])
            e = np.array([r["err"] for r in rec])
            inst = np.array([r["inst"] for r in rec])
            order = np.argsort(-s, kind="stable")

            def curve(o):
                risk = np.cumsum(e[o]) / np.arange(1, len(o) + 1)
                return np.array([risk[max(0, math.ceil(c * len(o)) - 1)] for c in COVERAGES]), float(risk.mean())
            curves.append(curve(order))
            rng = np.random.default_rng(0)
            n = inst.max() + 1
            bs = []
            for _ in range(min(B, 500)):
                w = np.bincount(rng.integers(0, n, n), minlength=n)[inst]
                bs.append(np.append(*curve(np.repeat(order, w[order]))))
            boots.append(np.array(bs))
        b = np.mean(boots, 0)
        out[key] = dict(coverage=COVERAGES, risk=np.mean([c for c, _ in curves], 0).tolist(),
                        lo=np.percentile(b[:, :-1], 2.5, 0).tolist(), hi=np.percentile(b[:, :-1], 97.5, 0).tolist(),
                        aurc=float(np.mean([a for _, a in curves])), aurc_ci=ci(b[:, -1]))
    out["error_all"] = float(np.mean([r["err"] for rec in recs for r in rec]))
    return out


def margin_bins(recs: List[List[Dict]], B: int, n_bins: int = 5) -> List[Dict]:
    """Quantile bins of the margin; every training seed is binned on its own scale, then pooled."""
    pool = {k: ([], [], [], []) for k in list(range(n_bins)) + ["inf"]}
    for rec in recs:
        m = np.array([r["margin"] for r in rec])
        fin = np.isfinite(m)
        q = np.quantile(m[fin], np.linspace(0, 1, n_bins + 1)[1:-1]) if fin.any() else np.zeros(n_bins - 1)
        b = np.searchsorted(q, m, side="right")
        for r, k, f in zip(rec, b, fin):
            p = pool[int(k) if f else "inf"]
            p[0].append(r["err"])
            p[1].append(r["inst"])
            p[2].append(r["margin"])
            p[3].append(r["grade"])
    return [dict(bin="no alternative" if k == "inf" else k + 1, **boot_mean(e, u, B),
                 margin_lo=float(min(m)), margin_hi=float(max(m)),
                 grades={g: gr.count(g) for g in sorted(set(gr))})
            for k, (e, u, m, gr) in pool.items() if e]


def false_abstention(data: Data, priced: Dict[str, Priced], B: int) -> Dict:
    out = {}
    for split in EVAL_SPLITS:
        inst, scenes = data.inst[split], [m for m in data.scene_list(split) if m["planner_success"]]
        boot = Boot(len(inst), B)
        rows = []
        for a in ALPHAS:
            C = [count(inst, sap_labels(inst, pr.steps(split), pr.tau_at(a))) for pr in priced.values()]
            s = boot.summary(C)
            # per scene, without instances or capacities: the quantity Prop. 8 speaks about
            drop = np.concatenate([[float(pr.scene(m) > pr.tau_at(a)) for m in scenes] for pr in priced.values()])
            unit = np.tile(np.arange(len(scenes)), len(priced))
            rows.append(dict(alpha=a, tau=[pr.tau_at(a) for pr in priced.values()], scenes=boot_mean(drop, unit, B),
                             steps=s["false_abstention"], macro_f1=s["macro_f1"]))
        out[split] = rows
    return out


# --------------------------------------------------------------------- grades and timing
def method_labels(data: Data, split: str, L: Dict) -> Dict[str, List[Dict]]:
    """Labelling methods of the curves: name -> list of label sets (one per seed)."""
    inst = data.inst[split]
    out = {"QAP": list(L["main"].values())}
    if "ctx3" in L:
        out["QAP, perceived intent"] = list(L["ctx3"].values())
    dc, ds = load_dino("calib"), load_dino(split)
    if dc is not None and ds is not None:
        p = tune(list(range(5, 100, 5)), lambda q: run_dropdtw(data.inst["calib"], dc, q), data.inst["calib"])
        out["Drop-DTW (DINOv2)"] = [run_dropdtw(inst, ds, p)]
    v = load_vlm(split, inst)
    if v:
        out["VLM chooser"] = [v]
    out["Realise all (ORCA)"] = [{x["id"]: [scene_label(st) for st in x["steps"]] for x in inst}]
    return out


def grade_curves(data: Data, methods: Dict[str, List[Dict]], split: str, B: int) -> Dict:
    inst = data.inst[split]
    boot = Boot(len(inst), B)
    grades = sorted({st["grade"] for x in inst for st in x["steps"]})
    keep = ("handled", "accuracy", "intents_achieved", "wasted_attempts")

    def curve(P, ok):
        out = {}
        for g in grades:
            s = boot.summary([count(inst, p, ok, f"grade:{g}") for p in P])
            out[g] = {k: {q: s[k][q] for q in ("mean", "lo", "hi")} for k in keep}
        return out
    res = dict(grades=grades, labelling={}, end_to_end={})
    for e in ("planner", MAIN_EXEC):
        if e in data.execs and any(data.execs[e](st) is not None for x in inst for st in x["steps"]):
            res["labelling"][e] = {n: curve(P, data.execs[e]) for n, P in methods.items()}
    if MAIN_EXEC in res["labelling"]:
        res["end_to_end"]["QAP + " + MAIN_EXEC] = res["labelling"][MAIN_EXEC]["QAP"]
    every = methods["Realise all (ORCA)"]
    for name, title in REALISE_ALL.items():
        p = data_root() / "week4" / "baselines" / name / "igsub.json"
        if name in ("state_act", "state_dp") or not p.exists():
            continue
        tab = load_json(p)
        ok = lambda st, t=tab: lookup(t, scene_key(st))                                    # noqa: E731
        if any(ok(st) is not None for x in inst for st in x["steps"]):
            res["end_to_end"][title] = curve(every, ok)
    return res


def timing_bin(t: Dict) -> str:
    """How the perturbation changes the clip's length (each of 3 segments is played at 0.5x, 1x or 2x)."""
    if not is_perturbed(t):
        return TIMING[0]
    r = perturbed_duration(1.0, t)
    return TIMING[1] if r < 0.9 else TIMING[3] if r > 1.1 else TIMING[2]


def timing_grid(data: Data, methods: Dict[str, List[Dict]], split: str, B: int) -> Dict:
    inst = data.inst[split]
    out = {}
    for name, P in methods.items():
        cells: Dict = {}
        for p in P:
            for i, x in enumerate(inst):
                if x["id"] not in p:
                    continue
                for st, g, l in zip(x["steps"], resolve_capacity(x, p[x["id"]]), p[x["id"]]):
                    c = cells.setdefault(timing_bin(st["human"]["timing"]), {}).setdefault(st["grade"], ([], []))
                    c[0].append(float(g == l))
                    c[1].append(i)
        out[name] = {t: {g: boot_mean(v, u, B) for g, (v, u) in sorted(cells[t].items())} for t in TIMING if t in cells}
    return out


# --------------------------------------------------------------------- lambda
def frontier(data: Data, priced: Dict[str, Priced], split: str, B: int) -> Dict:
    ex = data.execs.get(MAIN_EXEC)
    points = [("sweep", f) for f in LAMBDAS] + [("lam_hat", None), ("inf", INF)]
    res = dict(choice=[], multistep=[])
    inst = data.inst[split]
    boot = Boot(len(inst), B)
    for kind, f in points:
        faith, succ, lsucc, unit, chosen, lams, C = [], [], [], [], [], [], []
        for pr in priced.values():
            scale = pr.tau if math.isfinite(pr.tau) else 1.0
            lam = pr.lam_hat() if kind == "lam_hat" else INF if kind == "inf" else f * scale
            lams.append(lam)
            for c in choice_pairs(pr, split):
                j = choose(c, lam, pr.tau)
                fa_, su_ = choice_outcome(c, lam, pr.tau)
                chosen.append(j)
                unit.append(f"{c['task']}/{c['seed']}")       # G0 and G1 share the substitute scene
                faith.append(np.nan if fa_ is None else fa_)
                succ.append(np.nan if su_ is None else su_)
                if ex:
                    a, b = ex(c["scene_c"]), ex(c["scene_s"])        # only pairs with both rollouts
                    lsucc.append(np.nan if a is None or b is None or not (c["ok_c"] or c["ok_s"])
                                 else float([a, b, False][j]))
            C.append(count(inst, sap_labels(inst, pr.steps(split), pr.tau, lam), ex or data.execs["planner"]))
        ch = np.bincount(chosen, minlength=3) / max(1, len(chosen))
        tag = dict(kind=kind, factor=f if kind == "sweep" else None, lam=lams)
        res["choice"].append(dict(**tag, faithfulness=boot_mean(faith, unit, B), success=boot_mean(succ, unit, B),
                                  success_learned=boot_mean(lsucc, unit, B) if ex else None,
                                  chosen=dict(copy=float(ch[0]), substitute=float(ch[1]), abstain=float(ch[2]))))
        s = boot.summary(C)
        res["multistep"].append(dict(**tag, **{k: {q: s[k][q] for q in ("mean", "lo", "hi")} for k in
                                              ("copy_share", "faithfulness", "intents_achieved", "wasted_attempts",
                                               "handled")}))
    return res


# --------------------------------------------------------------------- embedding errors
def distance_error(data: Data, priced: Dict[str, Priced], split: str, B: int, n_bins: int = 5) -> Dict:
    """Per feasible scene: |log(d_theta / planner path)| after removing one global scale, fitted on the
    calibration scenes. The planner's run is not optimal, so this is an error against a proxy of d*."""
    ex = data.execs.get(MAIN_EXEC)

    def rows(pr, sp):
        out = []
        for m in data.scene_list(sp):
            r, T = pr.scene(m), max(1.0, (m["attempt_len"] - 1) / FRAME_SKIP)
            if m["planner_success"] and math.isfinite(r) and r > 0:
                out.append((math.log(r / T), m, r))
        return out
    recs = []
    for pr in priced.values():
        cal = [a for a, _, _ in rows(pr, "calib")]
        c = float(np.median(cal)) if cal else 0.0
        for a, m, r in rows(pr, split):
            o = ex(m) if ex else None
            recs.append(dict(err=abs(a - c), signed=a - c, task=m["task"], grade=m["grade"],
                             scene=f"{m['task']}/{m['grade']}/{m['seed']}", kept=float(r <= pr.tau),
                             learned=np.nan if o is None else float(o)))
    if not recs:
        return {}
    e = np.array([r["err"] for r in recs])
    b = np.searchsorted(np.quantile(e, np.linspace(0, 1, n_bins + 1)[1:-1]), e, side="right")
    unit = np.array([r["scene"] for r in recs])
    get = lambda k: np.array([r[k] for r in recs])                                         # noqa: E731
    bins = [dict(bin=k + 1, err=float(np.median(e[b == k])), kept=boot_mean(get("kept")[b == k], unit[b == k], B),
                 learned=boot_mean(get("learned")[b == k], unit[b == k], B)) for k in range(n_bins) if (b == k).any()]
    task_grade = {}
    for r in recs:
        task_grade.setdefault(f"{r['task']}/{r['grade']}", []).append(r)
    points = [dict(scene_group=k, err=float(np.median([r["err"] for r in v])), n=len(v),
                   signed=float(np.median([r["signed"] for r in v])), kept=float(np.mean([r["kept"] for r in v])),
                   learned=float(np.nanmean([r["learned"] for r in v])) if any(np.isfinite(r["learned"]) for r in v) else None)
              for k, v in sorted(task_grade.items())]
    return dict(bins=bins, points=points, n=len(recs), median_error=float(np.median(e)),
                spearman_kept=spearman(e, get("kept")), spearman_learned=spearman(e, get("learned")))


def intent_error(data: Data, split: str, L: Dict, B: int) -> Dict:
    """Perceived tier: 1 - precision of the goal set (share of its states that are not success states)."""
    if "ctx3" not in L:
        return {}
    ex, recs = data.execs.get(MAIN_EXEC), []
    for seed, P in L["ctx3"].items():
        pc = PerceivedCosts(runs.context_pool(3, int(seed.lstrip("s"))))
        prec: Dict[str, Optional[float]] = {}
        from qap.week4.perceived import step_key
        for i, x in enumerate(data.inst[split]):
            for st, g, l in zip(x["steps"], resolve_capacity(x, P[x["id"]]), P[x["id"]]):
                if not st["planner_success"]:
                    continue                      # only steps with a true goal set
                k = step_key(st)
                if k not in prec:
                    p = pc.dir / f"{k}.npz"
                    if p.exists():
                        with np.load(p) as z:
                            prec[k] = float(z["precision"])
                    else:
                        prec[k] = None
                if prec[k] is None:
                    continue
                o = ex(st) if ex else None
                recs.append(dict(inst=i, err=1.0 if np.isnan(prec[k]) else 1.0 - prec[k], right=float(g == l),
                                 learned=np.nan if o is None else float(l != "A" and o)))
    if not recs:
        return {}
    e = np.array([r["err"] for r in recs])
    u = np.array([r["inst"] for r in recs])
    edges = ((-1.0, 0.05, "0-5%"), (0.05, 0.5, "5-50%"), (0.5, 0.95, "50-95%"), (0.95, 2.0, "95-100% or empty"))
    bins = []
    for lo, hi, name in edges:
        s = (e > lo) & (e <= hi)
        if s.any():
            bins.append(dict(bin=name, right=boot_mean(np.array([r["right"] for r in recs])[s], u[s], B),
                             learned=boot_mean(np.array([r["learned"] for r in recs])[s], u[s], B)))
    return dict(bins=bins, n=len(recs), spearman_right=spearman(e, np.array([r["right"] for r in recs])),
                spearman_learned=spearman(e, np.array([r["learned"] for r in recs])))


def spearman(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    from scipy.stats import spearmanr

    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5 or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return None
    return float(spearmanr(a[ok], b[ok])[0])


# --------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--eps", type=float, default=None, help="posterior temperature in transitions (default: 1 in the "
                    "units of d_theta, where a path's weight is a product of reach likelihoods; proposal, Sec. 4.3)")
    a = ap.parse_args()
    data = Data()
    seeds = runs.main_seeds()
    if not seeds:
        raise SystemExit("no costs of the main model: run STAGE=costs first")
    priced = {m: Priced(data, m) for m in seeds}
    f3 = lambda d: "n/a" if d is None or d["mean"] is None else f"{d['mean']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}]"   # noqa: E731
    eps = a.eps or 1.0 / float(load_json(runs.costs_path(runs.MAIN) / "config.json")["unit"])
    print(f"posterior temperature {eps:.1f} transitions")
    res = dict(boot=a.boot, eps=eps, main_seeds=seeds, splits={})
    fa = false_abstention(data, priced, a.boot)
    for split in EVAL_SPLITS:
        lp = out_dir() / f"labels_{split}.json"
        if not lp.exists():
            raise SystemExit(f"missing {lp}: run qap.week5.ablate first")
        L = load_json(lp)
        recs = [step_records(data, pr, split, eps) for pr in priced.values()]
        recs = [r for r in recs if r]
        methods = method_labels(data, split, L)
        r = dict(false_abstention=fa[split], degradation=grade_curves(data, methods, split, a.boot),
                 timing=timing_grid(data, methods, split, a.boot), frontier=frontier(data, priced, split, a.boot),
                 distance_error=distance_error(data, priced, split, a.boot), intent_error=intent_error(data, split, L, a.boot))
        if recs:
            r.update(risk_coverage=risk_coverage(recs, a.boot), margin_bins=margin_bins(recs, a.boot))
        res["splits"][split] = r
        print(f"\n== {split} ==")
        for row in r["false_abstention"]:
            if row["alpha"] in (0.05, ALPHA, 0.2):
                print(f"  false abstention at alpha = {row['alpha']}: scenes {f3(row['scenes'])}, steps {f3(row['steps'])}")
        for b in r.get("margin_bins", []):
            print(f"  margin bin {b['bin']}: error {f3(b)} (n = {b['n']})")
        if recs:
            rc = r["risk_coverage"]
            print(f"  risk-coverage: AURC {rc['conf']['aurc']:.3f} by posterior, {rc['margin']['aurc']:.3f} by margin; "
                  f"error at full coverage {rc['error_all']:.3f}")
        for c in r["frontier"]["choice"]:
            if c["kind"] != "sweep" or c["factor"] == 0:
                print(f"  choice pairs, lambda {c['kind'] if c['kind'] != 'sweep' else 0}: faithful {f3(c['faithfulness'])}, "
                      f"success {f3(c['success'])}")
        # the rule of lam_hat on the multi-step instances: does it keep the main method's lam = 0?
        ms = [c for c in r["frontier"]["multistep"] if c["kind"] == "sweep"]
        hm = [2 * f * s / (f + s) if f + s > 0 else 0.0 for f, s in
              ((c["faithfulness"]["mean"], c["intents_achieved"]["mean"]) for c in ms)]
        k = next(i for i, h in enumerate(hm) if h >= max(hm) - 1e-12)
        r["frontier"]["multistep_choice"] = dict(factor=ms[k]["factor"], score=hm[k], score_at_0=hm[0])
        print(f"  multi-step lambda with the best faithfulness-success balance: {ms[k]['factor']} x tau "
              f"({hm[k]:.4f}; lambda = 0 gives {hm[0]:.4f})")
        de = r["distance_error"]
        if de:
            print(f"  distance error: median {de['median_error']:.3f} (log units), Spearman with kept {de['spearman_kept']}, "
                  f"with {MAIN_EXEC} success {de['spearman_learned']}")
        ie = r["intent_error"]
        if ie:
            print(f"  perceived goal error: Spearman with correct label {ie['spearman_right']}")
    save_json(res, out_dir() / "analyses.json")
    print(f"\n-> {out_dir() / 'analyses.json'}")


if __name__ == "__main__":
    main()
