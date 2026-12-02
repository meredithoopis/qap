"""Week 3 evaluation: labels and end-to-end execution on IG-Sub multi-step (CPU).

Methods (all use oracle intent: the goal set G_j of every step is given, see costs.py):
  sap            SAP on the kNN graph, pessimistic d_theta, conformal tau, capacities   (QAP)
  sap_direct     d_theta directly instead of graph shortest paths
  sap_mean       ensemble mean instead of mean + 1 std
  sap_nocap      no capacity bookkeeping
  sap_xgoal      goal nodes from the other grades of the same layout only (leak check)
  sap_tau_tuned  tau = a percentile of calibration reach costs tuned for macro-F1, not conformal
  orca           ordered coverage, no drop moves: every step is realised
  dropdtw        Drop-DTW (Dvornik et al., 2021): human frames vs robot scene images, DINOv2
                 cosine costs, percentile drop prices tuned on calib     (needs --dino output)
  vlm            Qwen2.5-VL chooser, its own copy / substitute / abstain   (needs --vlm output)
  vlm_scene      the same answers, but a realised step takes the scene's category, like every
                 other method (copy vs substitute is fixed by the scene here, see below)

Labels: C / S / A. A realised step's label is C if the scene's affordance has the
demonstrated category, else S. Each scene offers one affordance for its step, so SAP, ORCA and
Drop-DTW can only err on realise vs drop, while raw `vlm` can also pick the wrong one of C / S.
Fair comparisons therefore use `vlm_scene`, and every method is also scored on the binary
realise-vs-abstain decision (realise_f1). Ground truth: planner certificates (compose.py); for a
consumable pair whose scenes are both feasible, the assignment closest to the prediction is
used (resolve_capacity).

Reported per split (val = go/no-go, test):
  accuracy, macro-F1 (bootstrap 95% CI over instances), per-class F1, realise-vs-abstain F1
  go / no-go: paired bootstrap 95% CI of macro-F1(m) - macro-F1(b) above 0 for both
              m in {sap, sap_xgoal} and b in {dropdtw, vlm_scene}. sap_xgoal has no goal node
              from the scene's own planner attempt, so a go cannot come from that leak alone.
  false-abstention rate on feasible steps vs alpha (Proposition 8)
  error rate by margin bin (Theorem 4) and risk-coverage of the soft posteriors
  executor (planner outcomes): fraction of feasible intents achieved, wasted attempts,
  faithfulness (C steps executed with the demonstrated object), instances fully achieved
  breakdowns by grade, position, number of substituted steps, consumable, timing
  lambda sweep for sap

    python -m qap.multistep.evaluate [--alpha 0.1 --lam 0 --eps 2]
Output: $QAP_DATA_ROOT/week3/eval/results_<split>.json and summary.json
"""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from typing import Callable, Dict, List, Optional

import numpy as np

from qap.common.io import load_json, save_json
from qap.common.paths import FROZEN_DIR, sub
from qap.multistep.compose import scene_index, split_scenes
from qap.multistep.costs import costs_dir
from qap.multistep.stepbank import SEED0
from qap.sap import orca
from qap.sap.conformal import conformal_tau
from qap.sap.drop_dtw import drop_dtw, percentile_drop, step_labels_from_match
from qap.sap.solver import INF, LABELS, Option, Problem, Step, margins, posteriors, solve

VARIANTS = {
    "sap": dict(mode="knn", stat="pess", xgoal=False, cap=True),
    "sap_direct": dict(mode="direct", stat="pess", xgoal=False, cap=True),
    "sap_mean": dict(mode="knn", stat="mean", xgoal=False, cap=True),
    "sap_nocap": dict(mode="knn", stat="pess", xgoal=False, cap=False),
    "sap_xgoal": dict(mode="knn", stat="pess", xgoal=True, cap=True),
    "sap_tau_tuned": dict(mode="knn", stat="pess", xgoal=False, cap=True, tuned=True),
}


# --------------------------------------------------------------------- costs
class Costs:
    def __init__(self):
        self.cache: Dict = {}

    def get(self, task: str, grade: str, seed: int) -> Optional[Dict]:
        key = (task, grade, seed)
        if key not in self.cache:
            p = costs_dir() / task / grade / f"s{seed}.npz"
            if p.exists():
                with np.load(p) as z:
                    self.cache[key] = {k: z[k] for k in z.files}
            else:
                self.cache[key] = None
        return self.cache[key]

    def nodes(self, task, grade, seed, v: Dict):
        cf = self.get(task, grade, seed)
        if cf is None:
            return None
        D = cf[f"D_{v['mode']}_{v['stat']}"].astype(np.float64)
        n_w, n_g = int(cf["n_w"]), int(cf["n_g"])
        W = np.arange(1, 1 + n_w)
        G = np.arange(1 + n_w, 1 + n_w + n_g)
        if v["xgoal"]:
            G = G[cf["g_grade"] != grade]
        return D, W, G

    def reach(self, task, grade, seed, v: Dict) -> float:
        r = self.nodes(task, grade, seed, v)
        if r is None:
            return INF
        D, W, G = r
        if len(W) == 0 or len(G) == 0:
            return INF
        return float((D[0, W][:, None] + D[np.ix_(W, G)]).min())


def build_problem(x: Dict, costs: Costs, v: Dict, tau: float, lam: float) -> Optional[Problem]:
    blocks, steps = [], []
    off = 0
    for j, st in enumerate(x["steps"]):
        r = costs.nodes(st["task"], st["grade"], st["seed"], v)
        if r is None:
            D, W, G = np.zeros((1, 1)), np.zeros(0, int), np.zeros(0, int)
        else:
            D, W, G = r
        blocks.append(D)
        cap = 1.0 if (v["cap"] and st.get("cap_id")) else INF
        name = st.get("cap_id") or f"a{j}"
        steps.append(Step(st["kappa"], goals=off + G, tau=tau, start=off,
                          options=[Option(name, st["category"], off + W, cap)]))
        off += D.shape[0]
    Dall = np.full((off, off), INF)
    o = 0
    for D in blocks:
        n = D.shape[0]
        Dall[o:o + n, o:o + n] = D
        o += n
    return Problem(Dall, 0, steps, lam=lam, use_capacity=v["cap"])


# --------------------------------------------------------------------- ground truth and metrics
def resolve_capacity(x: Dict, pred: List[str]) -> List[str]:
    gt = [st["gt"] for st in x["steps"]]
    pair = [j for j, st in enumerate(x["steps"]) if st.get("cap_id")]
    feas = [j for j in pair if gt[j] != "A"]
    if len(feas) >= 2:
        realised = [j for j in feas if pred[j] != "A"]
        keep = realised[0] if len(realised) == 1 else feas[0]
        for j in feas:
            if j != keep:
                gt[j] = "A"
    return gt


def realise(labels: List[str]) -> List[str]:
    """C / S -> R (realised), A stays A."""
    return ["A" if x == "A" else "R" for x in labels]


def f1_scores(gt: List[str], pred: List[str], classes=LABELS) -> Dict:
    g, p = np.asarray(gt), np.asarray(pred)
    out = {}
    f1s = []
    for c in classes:
        tp = int(((g == c) & (p == c)).sum())
        fp = int(((g != c) & (p == c)).sum())
        fn = int(((g == c) & (p != c)).sum())
        if tp + fp + fn == 0:
            continue
        f = 2 * tp / (2 * tp + fp + fn)
        out[f"f1_{c}"] = f
        f1s.append(f)
    out["macro_f1"] = float(np.mean(f1s)) if f1s else float("nan")
    out["accuracy"] = float((g == p).mean()) if len(g) else float("nan")
    out["n"] = int(len(g))
    return out


def flat(inst: List[Dict], preds: Dict[str, List[str]], ids=None):
    gt, pr = [], []
    for k, x in enumerate(inst):
        if ids is not None and k not in ids:
            continue
        p = preds.get(x["id"])
        if p is None:
            continue
        gt += resolve_capacity(x, p)
        pr += p
    return gt, pr


def score(gt: List[str], pred: List[str], metric: str = "macro_f1") -> float:
    if metric == "realise_f1":
        return f1_scores(realise(gt), realise(pred), classes=("R", "A"))["macro_f1"]
    return f1_scores(gt, pred)[metric]


def bootstrap(inst, preds_a, preds_b=None, n=1000, seed=0, metric: str = "macro_f1"):
    """95% CI of a metric (or of the paired difference a - b) over instances."""
    rng = np.random.default_rng(seed)
    common = [k for k, x in enumerate(inst) if x["id"] in preds_a and (preds_b is None or x["id"] in preds_b)]
    if not common:
        return dict(lo=float("nan"), hi=float("nan"), mean=float("nan"))
    vals = []
    for _ in range(n):
        ids = rng.choice(common, size=len(common), replace=True)
        sel = [inst[k] for k in ids]
        a = score(*flat(sel, preds_a), metric)
        if preds_b is not None:
            a -= score(*flat(sel, preds_b), metric)
        vals.append(a)
    v = np.asarray(vals)
    return dict(lo=float(np.nanpercentile(v, 2.5)), hi=float(np.nanpercentile(v, 97.5)), mean=float(np.nanmean(v)))


def executor(inst: List[Dict], preds: Dict[str, List[str]]) -> Dict:
    """Execute every realised step with the scene's motion planner (recorded attempt outcome)."""
    feas = ach = real = wasted = c_gt = c_kept = fa = full = n_inst = 0
    for x in inst:
        p = preds.get(x["id"])
        if p is None:
            continue
        n_inst += 1
        gt = resolve_capacity(x, p)
        used = set()
        ok_all = True
        for st, g, l in zip(x["steps"], gt, p):
            feas += g != "A"
            realised = l != "A"
            consumed = st.get("cap_id") in used
            success = realised and st["planner_success"] and not consumed
            if realised and st.get("cap_id"):
                used.add(st["cap_id"])
            real += realised
            ach += success
            wasted += realised and not success
            fa += (l == "A") and g != "A"
            c_gt += g == "C"
            c_kept += (g == "C") and (l == "C") and success
            if g != "A" and not success:
                ok_all = False
        full += ok_all
    nan = float("nan")
    return dict(intents_achieved=ach / feas if feas else nan, wasted_attempts=wasted / real if real else nan,
                false_abstention=fa / feas if feas else nan, faithfulness=c_kept / c_gt if c_gt else nan,
                instances_fully_achieved=full / n_inst if n_inst else nan)


def breakdown(inst: List[Dict], preds: Dict[str, List[str]]) -> Dict:
    groups: Dict[str, Dict[str, List]] = defaultdict(lambda: defaultdict(lambda: ([], [])))
    for x in inst:
        p = preds.get(x["id"])
        if p is None:
            continue
        gt = resolve_capacity(x, p)
        for st, g, l in zip(x["steps"], gt, p):
            for key, val in (("grade", st["grade"]), ("position", st["position"]), ("n_sub", str(x["n_sub"])),
                             ("consumable", str(x["consumable"])), ("timing", str(x["timing_perturbed"]))):
                groups[key][val][0].append(g)
                groups[key][val][1].append(l)
    return {k: {v: f1_scores(*gp) for v, gp in sorted(d.items())} for k, d in groups.items()}


# --------------------------------------------------------------------- methods
def run_sap(inst, costs, v, tau, lam, eps: Optional[float] = None, with_margins=False):
    preds, extra = {}, dict(margins=[], posts=[])
    for x in inst:
        prob = build_problem(x, costs, v, tau, lam)
        sol = solve(prob)
        if not math.isfinite(sol.cost) or len(sol.decisions) != len(x["steps"]):
            preds[x["id"]] = ["A"] * len(x["steps"])
            continue
        preds[x["id"]] = sol.labels
        if with_margins:
            gt = resolve_capacity(x, sol.labels)
            for m, g, l in zip(margins(prob, sol), gt, sol.labels):
                extra["margins"].append(dict(margin=m["margin"], err=g != l, grade=None))
            if eps:
                for pst, g, l in zip(posteriors(prob, eps), gt, sol.labels):
                    extra["posts"].append(dict(conf=max(pst.values()), err=g != l, p=pst))
    return preds, extra


def run_orca(inst, costs, v):
    preds, cover = {}, dict(after_infeasible=[], no_infeasible=[])
    R = {x["id"]: np.array([costs.reach(st["task"], st["grade"], st["seed"], v) for st in x["steps"]]) for x in inst}
    fin = np.concatenate([r[np.isfinite(r)] for r in R.values()]) if R else np.zeros(0)
    scale = float(np.median(fin)) if len(fin) else 1.0       # P = exp(-r / median r)
    for x in inst:
        preds[x["id"]] = ["C" if st["category"] == st["kappa"] else "S" for st in x["steps"]]
        r = R[x["id"]]
        P = np.diag(orca.match_prob_from_cost(np.where(np.isfinite(r), r, 1e9), max(scale, 1e-6)))
        C = orca.step_scores(P)
        bad = [j for j, st in enumerate(x["steps"]) if st["gt"] == "A"]
        if bad:
            cover["after_infeasible"] += C[bad[0] + 1:].tolist()
        else:
            cover["no_infeasible"] += C.tolist()
    return preds, {k: float(np.mean(v_)) if v_ else float("nan") for k, v_ in cover.items()}


def load_dino(split: str) -> Optional[Dict[str, np.ndarray]]:
    p = sub("week3", "visual") / f"dino_{split}.npz"
    if not p.exists():
        return None
    with np.load(p) as z:
        return {k: z[k].astype(np.float32) for k in z.files}


def run_dropdtw(inst, feats, p: float):
    preds = {}
    for x in inst:
        X, sx, Z, sz = [], [], [], []
        ok = True
        for j, st in enumerate(x["steps"]):
            h = feats.get(f"h__{x['id']}__{j}")
            r = feats.get(f"r__{st['task']}__{st['grade']}__{st['seed']}")
            if h is None or r is None:
                ok = False
                break
            X.append(h)
            sx += [j] * len(h)
            Z.append(r)
            sz += [j] * len(r)
        if not ok:
            continue
        X, Z = np.concatenate(X), np.concatenate(Z)
        C = 1.0 - X @ Z.T
        d = percentile_drop(C, p)
        _, match = drop_dtw(C, dx=d, dz=d)
        real = step_labels_from_match(match, np.asarray(sx), len(x["steps"]), step_of_z=np.asarray(sz))
        preds[x["id"]] = [("C" if st["category"] == st["kappa"] else "S") if real[j] else "A"
                          for j, st in enumerate(x["steps"])]
    return preds


def tune(grid, fn: Callable[[float], Dict[str, List[str]]], inst) -> float:
    best, arg = -1.0, grid[0]
    for g in grid:
        f = f1_scores(*flat(inst, fn(g)))["macro_f1"]
        if f > best:
            best, arg = f, g
    return arg


# --------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--lam", type=float, default=0.0)
    ap.add_argument("--lams", type=float, nargs="+", default=[0.0, 1.0, 2.0, 5.0, 10.0])
    ap.add_argument("--eps", type=float, default=2.0, help="soft-label temperature (transitions)")
    ap.add_argument("--seeds", type=int, default=24)
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()

    out_dir = sub("week3", "eval")
    inst = {s: (load_json(sub("week3") / f"instances_{s}.json") if (sub("week3") / f"instances_{s}.json").exists() else [])
            for s in ("calib", "val", "test")}
    if not inst["calib"]:
        raise SystemExit("no instances: run STAGE=compose first")
    costs = Costs()
    sp = load_json(FROZEN_DIR / "splits.json")["splits"]
    calib_scenes = split_scenes(scene_index(), sp["calibration"], SEED0, SEED0 + args.seeds // 2)

    # conformal tau per variant from feasible calibration scenes (Prop. 8)
    taus, tau_info = {}, {}
    for name, v in VARIANTS.items():
        scores, feas = [], []
        for t, by in calib_scenes.items():
            for g, seeds in by.items():
                for s, m in seeds.items():
                    r = costs.reach(t, g, s, v)
                    scores.append(r)
                    feas.append(bool(m["planner_success"]))
        scores, feas = np.asarray(scores), np.asarray(feas)
        if v.get("tuned"):
            fin = scores[np.isfinite(scores)]
            grid = [float(np.percentile(fin, q)) for q in range(5, 100, 5)] if len(fin) else [INF]
            taus[name] = tune(grid, lambda tau: run_sap(inst["calib"], costs, v, tau, args.lam)[0], inst["calib"])
        else:
            taus[name] = conformal_tau(scores[feas], args.alpha)
        tau_info[name] = dict(tau=taus[name], n_feasible=int(feas.sum()), n=int(len(feas)),
                              finite_frac=float(np.isfinite(scores).mean()) if len(scores) else float("nan"))
        print(f"tau[{name}] = {taus[name]:.2f}  (from {feas.sum()} feasible / {len(feas)} calibration scenes, "
              f"{tau_info[name]['finite_frac']:.2f} with a finite reach cost)")
        if not math.isfinite(taus[name]):
            print(f"  WARNING: tau[{name}] is infinite: too many feasible calibration scenes have no graph path "
                  f"(raise --k / --dmax-q in STAGE=costs, or compare sap_direct)")

    dino = {s: load_dino(s) for s in inst}
    p_drop = None
    if dino["calib"] is not None:
        p_drop = tune(list(range(5, 100, 5)), lambda p: run_dropdtw(inst["calib"], dino["calib"], p), inst["calib"])
        print(f"Drop-DTW percentile tuned on calib: {p_drop}")
    vlm = {}
    for s in inst:
        p = sub("week3", "visual") / f"vlm_{s}.json"
        vlm[s] = {k: v["labels"] for k, v in load_json(p).items()} if p.exists() else None

    summary = dict(alpha=args.alpha, lam=args.lam, eps=args.eps, tau=tau_info, dropdtw_percentile=p_drop, splits={})
    for split in ("val", "test"):
        I = inst[split]
        if not I:
            continue
        preds, extras = {}, {}
        for name, v in VARIANTS.items():
            preds[name], ex = run_sap(I, costs, v, taus[name], args.lam, eps=args.eps if name == "sap" else None,
                                      with_margins=name == "sap")
            if name == "sap":
                extras = ex
        preds["orca"], orca_cov = run_orca(I, costs, VARIANTS["sap"])
        if dino.get(split) is not None and p_drop is not None:
            preds["dropdtw"] = run_dropdtw(I, dino[split], p_drop)
        if vlm.get(split) is not None:
            preds["vlm"] = vlm[split]
            preds["vlm_scene"] = {x["id"]: [("C" if st["category"] == st["kappa"] else "S") if l != "A" else "A"
                                            for st, l in zip(x["steps"], vlm[split][x["id"]])]
                                  for x in I if x["id"] in vlm[split]}

        res = dict(n_instances=len(I), methods={}, orca_coverage=orca_cov)
        for name, P in preds.items():
            m = f1_scores(*flat(I, P))
            m["macro_f1_ci"] = bootstrap(I, P, n=args.boot)
            m["realise_f1"] = score(*flat(I, P), "realise_f1")
            m["realise_f1_ci"] = bootstrap(I, P, n=args.boot, metric="realise_f1")
            m["coverage"] = len(P) / len(I)
            m["executor"] = executor(I, P)
            res["methods"][name] = m
        # go / no-go (proposal Week 3): SAP clearly above Drop-DTW and the VLM chooser, with and
        # without the scene's own goal nodes; realise-vs-abstain differences reported alongside
        gng = {}
        for m_ in ("sap", "sap_xgoal"):
            for b in ("dropdtw", "vlm_scene"):
                key = f"{m_}_vs_{b}"
                if b in preds:
                    d = bootstrap(I, preds[m_], preds[b], n=args.boot)
                    d2 = bootstrap(I, preds[m_], preds[b], n=args.boot, metric="realise_f1")
                    gng[key] = dict(diff=d, above=bool(d["lo"] > 0), realise_diff=d2)
                else:
                    gng[key] = dict(available=False)
        if "vlm" in preds:      # diagnostic only: the VLM's own C / S choices
            gng["sap_vs_vlm_raw"] = dict(diff=bootstrap(I, preds["sap"], preds["vlm"], n=args.boot), diagnostic=True)
        decisive = [g for k, g in gng.items() if not g.get("diagnostic")]
        res["go_no_go"] = dict(vs=gng, go=bool(decisive) and all(g.get("above", False) for g in decisive),
                               missing=[k for k, g in gng.items() if g.get("available") is False])
        # Theorem 4: errors by margin
        M = extras.get("margins", [])
        if M:
            mg = np.array([e["margin"] for e in M])
            er = np.array([e["err"] for e in M])
            fin = np.isfinite(mg)
            bins = np.quantile(mg[fin], [0, .2, .4, .6, .8, 1]) if fin.any() else []
            rows = []
            for lo, hi in zip(bins[:-1], bins[1:]):
                sel = fin & (mg >= lo) & (mg <= hi)
                rows.append(dict(lo=float(lo), hi=float(hi), n=int(sel.sum()), error=float(er[sel].mean()) if sel.any() else None))
            rows.append(dict(lo="inf", hi="inf", n=int((~fin).sum()), error=float(er[~fin].mean()) if (~fin).any() else None))
            res["margin_bins"] = rows
        Pst = extras.get("posts", [])
        if Pst:
            conf = np.array([e["conf"] for e in Pst])
            er = np.array([e["err"] for e in Pst], float)
            order = np.argsort(-conf)
            risk = np.cumsum(er[order]) / np.arange(1, len(er) + 1)
            res["risk_coverage"] = {f"{c:.1f}": float(risk[max(0, int(math.ceil(c * len(er))) - 1)]) for c in (0.5, 0.8, 0.9, 1.0)}
            res["aurc"] = float(risk.mean())
        res["breakdown"] = {k: breakdown(I, preds[k]) for k in ("sap", "sap_xgoal", "dropdtw", "vlm_scene", "vlm", "orca")
                            if k in preds}
        res["lambda_sweep"] = {}
        for lam in args.lams:
            P, _ = run_sap(I, costs, VARIANTS["sap"], taus["sap"], lam)
            res["lambda_sweep"][str(lam)] = dict(**f1_scores(*flat(I, P)), executor=executor(I, P))
        save_json(res, out_dir / f"results_{split}.json")
        summary["splits"][split] = {k: dict(macro_f1=v["macro_f1"], ci=v["macro_f1_ci"], accuracy=v["accuracy"],
                                            realise_f1=v["realise_f1"], **v["executor"])
                                    for k, v in res["methods"].items()}
        summary["splits"][split]["go_no_go"] = res["go_no_go"]
        print(f"\n== {split}: {len(I)} instances ==")
        print(f"{'method':14s} {'macroF1':>8s} {'95% CI':>15s} {'realF1':>7s} {'acc':>6s} {'achieved':>9s} "
              f"{'wasted':>7s} {'falseA':>7s} {'faithful':>8s}")
        for k, v in res["methods"].items():
            e = v["executor"]
            print(f"{k:14s} {v['macro_f1']:8.3f} [{v['macro_f1_ci']['lo']:.3f}, {v['macro_f1_ci']['hi']:.3f}] "
                  f"{v['realise_f1']:7.3f} {v['accuracy']:6.3f} {e['intents_achieved']:9.3f} {e['wasted_attempts']:7.3f} "
                  f"{e['false_abstention']:7.3f} {e['faithfulness']:8.3f}")
        print("go/no-go (macro-F1 difference, 95% CI; realise-vs-abstain F1 difference in brackets):")
        for k, g in res["go_no_go"]["vs"].items():
            if g.get("available") is False:
                print(f"  {k:26s} not available")
                continue
            d, d2 = g["diff"], g.get("realise_diff")
            extra = f"  [realise {d2['lo']:+.3f}, {d2['hi']:+.3f}]" if d2 else ""
            tag = "diagnostic" if g.get("diagnostic") else ("above" if g["above"] else "NOT above")
            print(f"  {k:26s} [{d['lo']:+.3f}, {d['hi']:+.3f}]{extra}  {tag}")
        print(f"  GO = {res['go_no_go']['go']}" + (f"  (missing: {res['go_no_go']['missing']})" if res['go_no_go']['missing'] else ""))
    save_json(summary, out_dir / "summary.json")
    print(f"\nresults in {out_dir}")


if __name__ == "__main__":
    main()
