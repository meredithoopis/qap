"""Ablation table of the paper (CPU, minutes): labels of every variant, scored under every executor.

One factor changes per row; everything else is the main method (TMD + IQE, 5 members, kNN graph with
k = 30, conformal tau at alpha = 0.1, capacities on, lambda = 0, oracle intent). Tuned quantities use
the calibration instances only (lam_hat: val, so its val row is in-sample). Rows whose cost runs do not exist yet are listed as missing, so the
table can be made now and again when a training ends.

  drops         realise every step; or drop only what the graph or the capacity makes impossible
  tau           percentile prices (over all calibration costs, or per instance as in Drop-DTW), tuned
  order         partial OT (unordered, same costs); Drop-DTW on the same costs (ordered, no capacities)
  lambda        lam_hat (chosen on the val choice pairs, see core.Priced.lam_hat) and infinity (never substitute)
  capacity      consumables unlimited
  cost          DINOv2 cosine instead of d_theta (human clip, or robot reference scenes)
  asymmetry     d_theta symmetrised (mean / min of both directions); retrained symmetric models
  model         QRL, MRN; each as a 5-member ensemble and as single members
  ensemble      K = 1 and K = 3 (members of the main model)
  play          test-time graph with 0 / 25 / 50% of the play states; models trained on 0 / 25%
  contexts      perceived intent with a goal head trained on 1, 2 or 3 IG levels
  graph         mean instead of pessimistic price; no graph; no goal nodes from the scene itself

Seeds. Rows on the main distance use its training seeds (tmd_iqe, _s1, _s2: as many as are trained).
"K=1" rows use the 5 members of one ensemble as 5 initialisation seeds (they share the batch order).
Context rows use 3 goal-head seeds. Every row says how many seeds it has.

-> week5/ablations.json, week5/labels_{val,test}.json

    python -m qap.week5.ablate [--boot 1000]
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from qap.common.io import load_json, save_json
from qap.common.paths import data_root
from qap.multistep.evaluate import VARIANTS, f1_scores, flat, run_sap
from qap.week4.labels import PerceivedCosts, run_dropdtw_dtheta, run_pot
from qap.week5 import runs
from qap.week5.core import (ALPHA, EVAL_SPLITS, INF, MAIN_EXEC, Data, Priced, out_dir, sap_labels, tau_from_steps,
                            visual_steps)
from qap.week5.stats import Boot, check_against_week4, count, groups_of

PCTS = list(range(5, 100, 5))
GROUP_ORDER = ("grade:G0", "grade:G1", "grade:G2", "grade:G3", "grade:G4", "rev:reversible", "rev:event",
               "rev:irreversible", "paired:no", "paired:yes", "timing:no", "timing:yes")


@dataclass
class Row:
    id: str
    group: str
    title: str
    ref: Optional[str]                       # row it is compared with (paired difference)
    preds: Dict[str, Dict[str, Dict]] = field(default_factory=dict)    # split -> seed -> {instance: labels}
    info: Dict = field(default_factory=dict)
    perceived: bool = False                  # labels from the human clip: only scene-level executors apply


class Table:
    def __init__(self, data: Data):
        self.data, self.rows, self.missing = data, {}, []

    def add(self, id_: str, group: str, title: str, ref: Optional[str], perceived: bool = False) -> Row:
        self.rows[id_] = Row(id_, group, title, ref, perceived=perceived)
        return self.rows[id_]

    def put(self, row: Row, seed: str, make, **info) -> None:
        """make(split) -> labels of that split."""
        for s in EVAL_SPLITS:
            row.preds.setdefault(s, {})[seed] = make(s)
        row.info[seed] = info


def tune(grid, fn, inst):
    """Grid value with the best macro-F1 on the calibration instances (first one on ties)."""
    f = [f1_scores(*flat(inst, fn(g)))["macro_f1"] for g in grid]
    return grid[int(np.argmax(f))]


def check_closed_form(data: Data, pr: Priced, lam: float) -> None:
    """The closed-form labels must be the solver's (instances with tied consumable costs aside)."""
    for split in EVAL_SPLITS:
        inst, R = data.inst[split], pr.steps(split)
        for v, l in (("sap", 0.0), ("sap", lam), ("sap", INF), ("sap_nocap", 0.0)):
            ref, _ = run_sap(inst, pr.costs, VARIANTS[v], pr.tau, l)
            got = sap_labels(inst, R, pr.tau, l, VARIANTS[v]["cap"])
            for x in inst:
                pair = [R[x["id"]][j] for j, st in enumerate(x["steps"]) if st.get("cap_id")]
                tie = len(pair) > 1 and np.isfinite(pair).all() and np.ptp(pair) < 1e-6
                if ref[x["id"]] != got[x["id"]] and not tie:
                    raise SystemExit(f"closed form differs from the solver: {split} {x['id']} {v} lam={l}: "
                                     f"{got[x['id']]} vs {ref[x['id']]}")
    print("self-check: closed-form labels = solver labels on val and test", flush=True)


# --------------------------------------------------------------------- rows
def main_rows(T: Table, seeds: List[str]) -> Dict[str, Priced]:
    """Rows that need nothing but the main distance (one entry per training seed)."""
    d = T.data
    rows = {k: T.add(k, g, t, ref) for k, g, t, ref in (
        ("main", "main", "QAP (main)", None),
        ("drops_off", "drops", "no drops: realise every step", "main"),
        ("drops_forced", "drops", "drop only when impossible (tau = inf)", "main"),
        ("tau_pct", "tau", "percentile of calibration costs, tuned", "main"),
        ("tau_pct_inst", "tau", "percentile per instance (Drop-DTW rule), tuned", "main"),
        ("unordered", "order", "unordered: partial OT", "main"),
        ("dropdtw", "order", "ordered, no capacities: Drop-DTW", "main"),
        ("lam_hat", "lambda", "lambda = lam_hat (from the val choice pairs)", "main"),
        ("lam_inf", "lambda", "lambda = inf (never substitute)", "main"),
        ("no_capacity", "capacity", "no capacities", "main"),
        ("mean_price", "graph", "mean price (no pessimism)", "main"),
        ("no_graph", "graph", "d_theta directly, no graph", "main"),
        ("xgoal", "graph", "no goal nodes from the scene's own grade", "main"))}
    cal = d.inst["calib"]
    priced = {}
    for m in seeds:
        pr = priced[m] = Priced(d, m)
        Rc = pr.steps("calib")
        R = {s: pr.steps(s) for s in EVAL_SPLITS}
        lam = pr.lam_hat()
        fin = pr.cal_scores[np.isfinite(pr.cal_scores)]
        print(f"{m}: tau = {pr.tau:.2f}, lam_hat = {lam:.2f} transitions, "
              f"{np.isfinite(pr.cal_scores).mean():.2f} of the calibration scenes have a finite cost", flush=True)
        if m == seeds[0]:
            check_closed_form(d, pr, lam)
        sap = lambda s, tau=pr.tau, **k: sap_labels(d.inst[s], R[s], tau, **k)                 # noqa: E731
        T.put(rows["main"], m, sap, tau=pr.tau)
        T.put(rows["drops_off"], m, lambda s: sap_labels(d.inst[s], {k: np.zeros_like(v) for k, v in R[s].items()}, 1.0, cap=False))
        T.put(rows["drops_forced"], m, lambda s: sap(s, tau=1e9))
        q = tune(PCTS, lambda p: sap_labels(cal, Rc, float(np.percentile(fin, p))), cal)
        T.put(rows["tau_pct"], m, lambda s: sap(s, tau=float(np.percentile(fin, q))), percentile=q,
              tau=float(np.percentile(fin, q)))
        qi = tune(PCTS, lambda p: sap_labels(cal, Rc, inst_tau(Rc, p)), cal)
        T.put(rows["tau_pct_inst"], m, lambda s: sap(s, tau=inst_tau(R[s], qi)), percentile=qi)
        frac = tune([round(0.1 * i, 1) for i in range(1, 11)], lambda f: run_pot(cal, Rc, f), cal)
        T.put(rows["unordered"], m, lambda s: run_pot(d.inst[s], R[s], frac), mass_fraction=frac)
        prices = [float(np.percentile(fin, p)) for p in PCTS]
        price = tune(prices, lambda p: run_dropdtw_dtheta(cal, Rc, p), cal)
        T.put(rows["dropdtw"], m, lambda s: run_dropdtw_dtheta(d.inst[s], R[s], price), drop_price=price)
        T.put(rows["lam_hat"], m, lambda s: sap(s, lam=lam), lam=lam)
        T.put(rows["lam_inf"], m, lambda s: sap(s, lam=INF))
        T.put(rows["no_capacity"], m, lambda s: sap(s, cap=False))
        for rid, name in (("mean_price", "sap_mean"), ("no_graph", "sap_direct"), ("xgoal", "sap_xgoal")):
            p2 = Priced(d, m, VARIANTS[name])
            T.put(rows[rid], m, lambda s, p=p2: sap_labels(d.inst[s], p.steps(s), p.tau), tau=p2.tau)
    return priced


def inst_tau(R: Dict[str, np.ndarray], p: float) -> Dict[str, float]:
    """p-th percentile of each instance's own finite step costs (Drop-DTW's drop price)."""
    return {k: float(np.percentile(v[np.isfinite(v)], p)) if np.isfinite(v).any() else 0.0 for k, v in R.items()}


def tagged(T: Table, id_: str, group: str, title: str, ref: str, tags: List[str], need: str) -> None:
    """A row from other cost runs, each with its own conformal tau."""
    have = [t for t in tags if runs.have_costs(t)]
    if not have:
        T.missing.append(dict(row=id_, title=title, need=need))
        return
    row = T.add(id_, group, title, ref)
    for t in have:
        pr = Priced(T.data, t)
        T.put(row, t, lambda s, p=pr: sap_labels(T.data.inst[s], p.steps(s), p.tau), tau=pr.tau)


def other_rows(T: Table) -> None:
    d, seeds = T.data, runs.main_seeds()
    M, mt = runs.MAIN, runs.member_tag
    for ref, title in (("human", "DINOv2 cosine to the human clip"), ("robot", "DINOv2 cosine to robot reference scenes")):
        R = {s: visual_steps(d, s, ref) for s in ("calib",) + EVAL_SPLITS}
        if any(v is None for v in R.values()):
            T.missing.append(dict(row=f"visual_{ref}", title=title, need="week3 STAGE=visual (dino_*.npz)"))
            continue
        tau = tau_from_steps(d.inst["calib"], R["calib"])
        T.put(T.add(f"visual_{ref}", "cost", title, "main"), "-",
              lambda s, R=R, tau=tau: sap_labels(d.inst[s], R[s], tau), tau=tau)
    for how, title in (("avg", "main model symmetrised (mean of both directions)"),
                       ("min", "main model symmetrised (cheaper direction)")):
        tagged(T, f"sym_{how}", "asymmetry", title, "main", [f"{m}_sym{how}" for m in seeds], "STAGE=costs")
    tagged(T, "k1", "ensemble", "K = 1 (single members)", "main", [mt(M, i) for i in range(runs.K)], "STAGE=costs")
    tagged(T, "k3", "ensemble", "K = 3", "main", [t for t in runs.cost_runs() if t.startswith(f"{M}_k3_")], "STAGE=costs")
    for f in runs.GRAPH_PLAY:
        tagged(T, f"graph_play{int(100 * f):02d}", "play", f"test-time graph with {100 * f:.0f}% of the play states", "main",
               [f"{m}_graph{int(100 * f):02d}" for m in seeds], "STAGE=costs")
    group = dict(hilp_l2="asymmetry", tmd_l2="asymmetry", tmd_iqe_p00="play", tmd_iqe_p25="play")
    for run in runs.VARIANT_MODELS:
        g, title = group.get(run, "model"), runs.MODELS[run].title
        need = f"STAGE=train,RUNS={run}, then STAGE=costs"
        tagged(T, run, g, f"{title}, K = 5", "main", [run], need)
        tagged(T, f"{run}_k1", g, f"{title}, single members", "k1", [mt(run, i) for i in range(runs.K)], need)
    for c in (3, 2, 1):
        have = [(s, PerceivedCosts(runs.context_pool(c, s))) for s in (0, 1, 2)
                if (data_root() / "week4" / f"costs_perceived_{runs.context_pool(c, s)}" / "summary.json").exists()]
        title = f"perceived intent, {c} context{'s' if c > 1 else ''} per task"
        if not have:
            T.missing.append(dict(row=f"ctx{c}", title=title, need="STAGE=contexts"))
            continue
        row = T.add(f"ctx{c}", "contexts", title, "ctx3" if c < 3 else None, perceived=True)
        for s, pc in have:
            R = {sp: {x["id"]: np.array([pc.reach(st) for st in x["steps"]]) for x in d.inst[sp]}
                 for sp in ("calib",) + EVAL_SPLITS}
            # as in Week 4: calibrated on the steps with a finite perceived cost, the others abstain
            tau = tau_from_steps(d.inst["calib"], R["calib"], finite_only=True)
            T.put(row, f"s{s}", lambda sp, R=R, tau=tau: sap_labels(d.inst[sp], R[sp], tau), tau=tau)


# --------------------------------------------------------------------- scoring
def score(T: Table, B: int) -> Dict:
    res = {}
    for split in EVAL_SPLITS:
        inst = T.data.inst[split]
        boot = Boot(len(inst), B)
        present = {g for x in inst for st in x["steps"] for g in groups_of(x, st)}
        groups = [g for g in GROUP_ORDER if g in present]
        # an executor without rollouts on this split is left out
        execs = {e: ok for e, ok in T.data.execs.items()
                 if any(ok(st) is not None for x in inst for st in x["steps"])}
        C: Dict[str, Dict[str, List[np.ndarray]]] = {}
        for rid, row in T.rows.items():
            C[rid] = {}
            P = list(row.preds[split].values())
            for e, ok in execs.items():
                if row.perceived and e in ("gcact", "AWR"):
                    continue                          # their rollouts followed the oracle goals
                C[rid][e] = [count(inst, p, ok) for p in P]
                if e in ("planner", MAIN_EXEC):
                    for g in groups:
                        C[rid][f"{e}|{g}"] = [count(inst, p, ok, g) for p in P]
        out = {}
        for rid, row in T.rows.items():
            ref = C.get(row.ref) if row.ref else None
            r = dict(group=row.group, title=row.title, ref=row.ref if ref else None, seeds=list(row.preds[split]),
                     info=row.info, exec={}, diff={}, by_group={}, diff_by_group={})
            for key, cs in C[rid].items():
                e, _, g = key.partition("|")
                summ = boot.summary(cs)
                diff = boot.diff(cs, ref[key]) if ref and key in ref else None
                if g:
                    r["by_group"].setdefault(e, {})[g] = {**summ, "n_steps": int(cs[0][:, :9].sum())}
                    if diff:
                        r["diff_by_group"].setdefault(e, {})[g] = diff
                else:
                    r["exec"][e] = {**summ, "missing": int(cs[0][:, -1].sum())}
                    if diff:
                        r["diff"][e] = diff
            out[rid] = r
        first = next(iter(T.rows["main"].preds[split].values()))
        for e, ok in T.data.execs.items():
            if e in execs:
                check_against_week4(inst, first, ok, f"{split}, {e}")
        print(f"self-check: {split} scores = the Week 3 / Week 4 code ({', '.join(execs)})", flush=True)
        res[split] = dict(n_instances=len(inst), n_steps=sum(len(x["steps"]) for x in inst), executors=list(execs), rows=out)
    return res


def agreement_with_week4(T: Table) -> None:
    """The main row should repeat the labels of the Week 4 table."""
    for split in EVAL_SPLITS:
        p = data_root() / "week4" / f"labels_{split}.json"
        old = load_json(p)["labels"].get("sap") if p.exists() else None
        new = T.rows["main"].preds[split].get(runs.MAIN)
        if not old or not new:
            continue
        same = [a == b for k in new if k in old for a, b in zip(old[k], new[k])]
        print(f"{split}: {np.mean(same):.4f} of the main labels equal week4/labels_{split}.json"
              + ("" if all(same) else "  <- expected 1.0: the Week 4 costs came from another checkpoint or graph setting"))


def show(res: Dict, missing: List[Dict]) -> None:
    f = lambda m: " nan " if m["mean"] is None or not np.isfinite(m["mean"]) else f"{m['mean']:.3f}"       # noqa: E731
    for split, r in res.items():
        print(f"\n== {split}: {r['n_instances']} instances; executor columns: {MAIN_EXEC} ==")
        print(f"{'row':20s} {'seeds':>5s} {'macroF1':>8s} {'diff to ref [95% CI]':>28s} {'handled':>8s} {'achieved':>9s} "
              f"{'wasted':>7s} {'falseA':>7s} {'falseS':>7s}")
        for rid, row in r["rows"].items():
            e = row["exec"].get(MAIN_EXEC) or row["exec"]["planner"]
            p = row["exec"]["planner"]
            d = row["diff"].get("planner", {}).get("macro_f1")
            ds = f"{d['mean']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]" if d and d["lo"] is not None else ""
            print(f"{rid:20s} {len(row['seeds']):5d} {f(p['macro_f1']):>8s} {ds:>28s} {f(e['handled']):>8s} "
                  f"{f(e['intents_achieved']):>9s} {f(e['wasted_attempts']):>7s} {f(p['false_abstention']):>7s} "
                  f"{f(p['false_substitution']):>7s}")
    if missing:
        print("\nrows without data yet:")
        for m in missing:
            print(f"  {m['row']:18s} {m['title']:44s} needs {m['need']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    t0 = time.time()
    data = Data()
    seeds = runs.main_seeds()
    if runs.MAIN not in seeds:
        raise SystemExit(f"no costs of the main model ({runs.costs_path(runs.MAIN)}): run STAGE=costs first")
    if MAIN_EXEC not in data.execs:
        print(f"WARNING: no {MAIN_EXEC} rollouts (week4 STAGE=state_eval,KIND=act): only the planner is scored")
    T = Table(data)
    main_rows(T, seeds)
    other_rows(T)
    agreement_with_week4(T)
    print(f"{len(T.rows)} rows labelled in {(time.time() - t0) / 60:.1f} min", flush=True)
    res = score(T, a.boot)
    save_json(dict(alpha=ALPHA, boot=a.boot, main_seeds=seeds, missing=T.missing, splits=res), out_dir() / "ablations.json")
    for s in EVAL_SPLITS:
        save_json({k: r.preds[s] for k, r in T.rows.items()}, out_dir() / f"labels_{s}.json")
    show(res, T.missing)
    print(f"\n-> {out_dir() / 'ablations.json'}  ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
