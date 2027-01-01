"""Price both boxes with the current distance model and compare QAP with simple rules (GPU for the prices, minutes).

Prices. One graph per scene, as in Week 3: reset state, entry states W (the food being touched), goal states and the
scene's own play states. The reach cost of a box is min over w, g of d(s0, w) + d(w, g), with g = food inside THAT box.
The goal states of a box come from other seeds, from the condition in which that box is open and the other box is as
in this scene. So no scene uses its own attempts as goals, and the goals never tell whether the box is usable.

Decision. SAP for one step with two options: copy at cost r_hinged, substitute at r_plastic + lambda, abstain at tau.
lambda = inf means "copy whenever it is reachable within tau, else substitute, else abstain".

The first --calib seeds set tau and lambda; every reported number is on the other seeds.
-> pilot/RESULTS.md, pilot/results.json

    python -m qap.pilot.score --ckpt $QAP_DATA_ROOT/runs/tmd_iqe_k5/ckpt.pt
"""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from qap.common.io import load_json, save_json
from qap.common.paths import data_root, sub
from qap.multistep.evaluate import f1_scores
from qap.pilot.record import CONDITIONS, LEFT_BASE, OPTIONS, root, scene_file
from qap.sap.conformal import conformal_tau

INF = math.inf
KEYS = ("robot", "obj", "events")
MODES = ("graph", "graph_mean", "direct")
ALPHA = 0.1


def load_all() -> Dict[Tuple[str, int], Dict]:
    out = {}
    for c in CONDITIONS:
        for j in sorted((root() / "scenes" / c).glob("s*.json")) if (root() / "scenes" / c).exists() else []:
            m = load_json(j)
            with np.load(scene_file(c, m["seed"])) as z:
                out[(c, m["seed"])] = dict(meta=m, **{k: z[k] for k in z.files})
    return out


def part(sc: Dict, prefix: str, idx=None) -> Dict[str, np.ndarray]:
    d = {k: sc[f"{prefix}_{k}"] for k in KEYS}
    d["cat"] = np.repeat(sc["cat"][None], len(d["robot"]), 0)
    return d if idx is None else {k: v[np.asarray(idx, int)] for k, v in d.items()}


def donor_condition(cond: str, option: str) -> str:
    """The condition in which `option` is open and the other box is as in `cond`."""
    return "o" + cond[1] if option == "demo" else cond[0] + "o"


def price(ens, unit, device, scenes, cond: str, seed: int, pool: List[int], a) -> Optional[Dict]:
    from qap.sap.graph import compact_matrix, pairwise

    sc = scenes[(cond, seed)]
    near = sorted((s for s in pool if s != seed and s % 2 == seed % 2), key=lambda s: (abs(s - seed), s))
    goals = {}
    for o in OPTIONS:
        got = []
        for s in near:
            d = scenes.get((donor_condition(cond, o), s))
            if d is not None and len(d[f"goal_{o}_robot"]):
                got.append(part(d, f"goal_{o}"))
            if len(got) == a.donors:
                break
        if not got:
            return None
        goals[o] = {k: np.concatenate([g[k] for g in got]) for k in got[0]}
    rng = np.random.default_rng(seed)
    touch = sc["play_onset_idx"][: a.wmax]
    W = [part(sc, f"entry_{o}") for o in OPTIONS] + [part(sc, "play", touch)]
    n_w = sum(len(w["robot"]) for w in W)
    n_g = {o: len(goals[o]["robot"]) for o in OPTIONS}
    core = 1 + n_w + sum(n_g.values())
    n_p = len(sc["play_robot"])
    take = np.sort(rng.choice(n_p, min(n_p, a.nmax - core), replace=False)) if n_p else np.zeros(0, int)
    parts = [part(sc, "s0"), *W, goals["demo"], goals["sub"], part(sc, "play", take)]
    S = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    pess, mean = pairwise(ens, S, device, unit)
    nodes = np.arange(core)
    w = np.arange(1, 1 + n_w)
    g = dict(demo=np.arange(1 + n_w, 1 + n_w + n_g["demo"]), sub=np.arange(1 + n_w + n_g["demo"], core))
    D = dict(graph=compact_matrix(pess, nodes, "knn", k=a.k), graph_mean=compact_matrix(mean, nodes, "knn", k=a.k),
             direct=compact_matrix(pess, nodes, "direct"))
    out = {m: {o: float((d[0, w][:, None] + d[np.ix_(w, g[o])]).min()) if n_w else INF for o in OPTIONS}
           for m, d in D.items()}
    return dict(out, n_w=n_w, n_nodes=len(S["robot"]))


# ---------------------------------------------------------------------- decisions
def decide(r: Dict[str, float], tau: float, lam: float) -> str:
    if math.isinf(lam):
        return "C" if r["demo"] <= tau else "S" if r["sub"] <= tau else "A"
    cost = [r["demo"], r["sub"] + lam, tau]
    if not math.isfinite(min(cost)):
        return "A"
    return "CSA"[int(np.argmin(cost))]


def handled(sc: Dict, label: str) -> bool:
    """The chosen box works in the planner's attempt, or the step was rightly dropped."""
    ok = sc["meta"]["ok"]
    return ok["demo"] if label == "C" else ok["sub"] if label == "S" else sc["meta"]["gt"] == "A"


def boot(seeds: List[int], stat: Callable[[List[int]], float], n: int = 1000) -> Tuple[float, float]:
    rng = np.random.default_rng(0)
    v = [stat([seeds[i] for i in rng.integers(len(seeds), size=len(seeds))]) for _ in range(n)]
    return float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))


def auc(pos: List[float], neg: List[float]) -> float:
    """P(a usable box costs less than an unusable one); ties count half."""
    if not pos or not neg:
        return float("nan")
    a, b = np.asarray(pos)[:, None], np.asarray(neg)[None]
    return float(((a < b) + 0.5 * (a == b)).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--calib", type=int, default=12, help="number of seeds that set tau and lambda")
    ap.add_argument("--k", type=int, default=30)
    ap.add_argument("--nmax", type=int, default=1200)
    ap.add_argument("--wmax", type=int, default=24)
    ap.add_argument("--donors", type=int, default=3, help="other seeds that give the goal states of a box")
    a = ap.parse_args()
    import torch

    from qap.sap.graph import load_distance

    scenes = load_all()
    seeds = sorted({s for _, s in scenes})
    full = [s for s in seeds if all((c, s) in scenes for c in CONDITIONS)]
    if len(full) < a.calib + 8:
        raise SystemExit(f"only {len(full)} seeds have all four conditions: run STAGE=record again")
    cal, test = full[: a.calib], full[a.calib:]
    print(f"{len(scenes)} scenes; {len(cal)} calibration seeds, {len(test)} test seeds ({4 * len(test)} test scenes)")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ens, unit = load_distance(a.ckpt or data_root() / "runs" / "tmd_iqe_k5" / "ckpt.pt", dev)
    R: Dict[Tuple[str, int], Dict] = {}
    for pool in (cal, test):                                # goals never cross the calibration / test split
        for s in pool:
            for c in CONDITIONS:
                r = price(ens, unit, dev, scenes, c, s, pool, a)
                if r is not None:
                    R[(c, s)] = r
    lost = [(c, s) for s in full for c in CONDITIONS if (c, s) not in R]
    if lost:
        print(f"WARNING: {len(lost)} scenes have no goal states from other seeds and are left out: {lost[:6]}")
    for split in (cal, test):
        split[:] = [s for s in split if all((c, s) in R for c in CONDITIONS)]
    if not cal or not test:
        raise SystemExit("no seed has goal states for every condition: see the success rates of the attempts")

    keys = lambda ss: [(c, s) for s in ss for c in CONDITIONS]                  # noqa: E731
    gt = {k: scenes[k]["meta"]["gt"] for k in R}
    L: List[str] = ["# Multi-object pilot: PutBox with two boxes", ""]

    def say(x: str = "") -> None:
        print(x)
        L.append(x)

    # 1. are the scenes what they should be?
    say("## 1. Does the planner agree with the intended answers?")
    say("| hinged, plastic | intended | agrees | food got into hinged | into plastic |")
    say("|---|---|---|---|---|")
    word = dict(o="open", s="shut")
    for c in CONDITIONS:
        m = [scenes[(c, s)]["meta"] for s in test]
        say(f"| {word[c[0]]}, {word[c[1]]} | {m[0]['expected']} | {np.mean([x['gt'] == x['expected'] for x in m]):.2f} "
            f"| {np.mean([x['ok']['demo'] for x in m]):.2f} | {np.mean([x['ok']['sub'] for x in m]):.2f} |")
    agree = float(np.mean([gt[k] == scenes[k]["meta"]["expected"] for k in keys(test)]))

    # 2. does the distance see that a box is shut? (no threshold involved)
    say("\n## 2. Does the distance model see which box is shut?")
    say("AUC = chance that a usable box gets a lower price than an unusable one (0.5 = blind, 1 = perfect).")
    say("| price | hinged: AUC | median usable / unusable | plastic: AUC | median usable / unusable | no path |")
    say("|---|---|---|---|---|---|")
    A = {}
    for m in MODES:
        cells = []
        for o in OPTIONS:
            pos = [R[k][m][o] for k in keys(test) if scenes[k]["meta"]["ok"][o]]
            neg = [R[k][m][o] for k in keys(test) if not scenes[k]["meta"]["ok"][o]]
            A[(m, o)] = auc(pos, neg)
            med = lambda v: f"{np.median(v):.0f}" if v else "–"                 # noqa: E731
            cells += [f"{A[(m, o)]:.2f}", f"{med(pos)} / {med(neg)}"]
        none = np.mean([not math.isfinite(R[k][m][o]) for k in keys(test) for o in OPTIONS])
        say(f"| {m} | {' | '.join(cells)} | {none:.2f} |")

    # 3. decisions
    def taus(m: str) -> float:
        sc = [min(R[k][m][o] for o in OPTIONS if scenes[k]["meta"]["ok"][o]) for k in keys(cal) if gt[k] != "A"]
        return conformal_tau(sc, ALPHA)

    def f1(P: Dict, ss: List[int]) -> float:
        ks = keys(ss)
        return f1_scores([gt[k] for k in ks], [P[k] for k in ks])["macro_f1"]

    def qap(m: str, tau: float, lam: float) -> Dict:
        return {k: decide(R[k][m], tau, lam) for k in R}

    def best_lam(m: str, tau: float) -> float:
        diff = [abs(R[k][m]["demo"] - R[k][m]["sub"]) for k in keys(cal)]
        diff = [d for d in diff if math.isfinite(d)]
        grid = [0.0, *np.percentile(diff, range(10, 101, 10)).tolist(), INF] if diff else [0.0, INF]
        return max(grid, key=lambda l: (f1(qap(m, tau, l), cal), -l))           # noqa: E741

    P: Dict[str, Dict] = {}
    info = {}
    tau = taus("graph")
    lam = best_lam("graph", tau)
    info["graph"] = dict(tau=tau, lam=lam)
    MAIN = "QAP (tau and lambda from the calibration seeds)"
    P[MAIN] = qap("graph", tau, lam)
    P["QAP, lambda = 0"] = qap("graph", tau, 0.0)
    P["QAP, lambda = inf"] = qap("graph", tau, INF)
    old = data_root() / "week4" / "labels_test.json"
    if old.exists():
        t0 = float(load_json(old)["info"]["tau"]["sap"])
        info["week4_tau"] = t0
        P["QAP, unchanged Week 4 tau, lambda = inf"] = qap("graph", t0, INF)
    for m in ("graph_mean", "direct"):
        t, l_ = taus(m), 0.0
        l_ = best_lam(m, t)
        info[m] = dict(tau=t, lam=l_)
        P[f"QAP with price '{m}'"] = qap(m, t, l_)

    def reach_rule(k) -> str:
        m = scenes[k]["meta"]
        near = lambda p: np.linalg.norm(np.asarray(p) - LEFT_BASE) <= 0.855     # noqa: E731  (Panda's reach)
        return "C" if near(m["pos_demo"]) else "S" if near(m["pos_sub"]) else "A"

    def nearest(k) -> str:
        m = scenes[k]["meta"]
        food = scenes[k]["s0_obj"][0, [n not in ("062_plasticbox", "008_tray") and not n.startswith("box1")
                                       for n in m["obj_names"]].index(True), :2]
        return "C" if np.linalg.norm(food - m["pos_demo"]) <= np.linalg.norm(food - m["pos_sub"]) else "S"

    RULE = "Rule: object in reach"
    P[RULE] = {k: reach_rule(k) for k in R}
    P["Rule: nearest box"] = {k: nearest(k) for k in R}
    P["Rule told what a shut lid means (reference)"] = {k: scenes[k]["meta"]["expected"] for k in R}

    say("\n## 3. Decisions on the test seeds")
    say("| method | macro-F1 [95% CI] | QAP minus this [95% CI] | handled | " + " | ".join(
        f"{word[c[0]]}, {word[c[1]]} ({scenes[(c, test[0])]['meta']['expected']})" for c in CONDITIONS) + " |")
    say("|---|---|---|---|" + "---|" * len(CONDITIONS))
    rows = {}
    for name, p in P.items():
        ci = boot(test, lambda ss: f1(p, ss))
        d = f1(P[MAIN], test) - f1(p, test)
        dci = boot(test, lambda ss: f1(P[MAIN], ss) - f1(p, ss)) if name != MAIN else None
        by = [float(np.mean([p[(c, s)] == gt[(c, s)] for s in test])) for c in CONDITIONS]
        h = float(np.mean([handled(scenes[k], p[k]) for k in keys(test)]))
        rows[name] = dict(macro_f1=f1(p, test), ci=ci, diff=d, diff_ci=dci, handled=h, by_condition=dict(zip(CONDITIONS, by)))
        say(f"| {name} | {rows[name]['macro_f1']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] | "
            + (f"{d:+.3f} [{dci[0]:+.3f}, {dci[1]:+.3f}]" if dci else "") + f" | {h:.3f} | "
            + " | ".join(f"{x:.2f}" for x in by) + " |")
    say("\nThe last four columns are the share of right answers per condition. `handled` = the chosen box worked, or the "
        "step was rightly dropped. The reference rule is written by hand for these two boxes.")
    say("\nWhat QAP answers (rows: condition; C copy, S substitute, A abstain):")
    for c in CONDITIONS:
        cnt = defaultdict(int)
        for s in test:
            cnt[P[MAIN][(c, s)]] += 1
        say(f"  {word[c[0]]}, {word[c[1]]}: " + ", ".join(f"{x} {cnt[x]}" for x in "CSA"))
    say(f"\nsettings: {info}")

    # 4. verdict, fixed before the first run
    main_, rule = rows[MAIN], rows[RULE]
    checks = [("planner agrees with the intended answers in at least 90% of the scenes", agree >= 0.90, f"{agree:.2f}"),
              ("the reach rule fails (macro-F1 at most 0.50)", rule["macro_f1"] <= 0.50, f"{rule['macro_f1']:.3f}"),
              ("QAP beats the reach rule (interval of the difference above 0)", rule["diff_ci"][0] > 0,
               f"{rule['diff']:+.3f}, from {rule['diff_ci'][0]:+.3f}"),
              ("QAP is good in itself (macro-F1 at least 0.70)", main_["macro_f1"] >= 0.70, f"{main_['macro_f1']:.3f}")]
    say("\n## 4. Verdict (limits fixed before the first run)")
    for t, okay, v in checks:
        say(f"- {'PASS' if okay else 'FAIL'}: {t} ({v})")
    say(f"\n**{'GO: extend it to test tasks' if all(c[1] for c in checks) else 'NOT YET: read parts 1 and 2 first'}**")
    (sub("pilot") / "RESULTS.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    save_json(dict(rows=rows, info={k: str(v) for k, v in info.items()}, agree=agree,
                   auc={f"{m}/{o}": v for (m, o), v in A.items()},
                   prices={f"{c}/s{s}": r for (c, s), r in R.items()}), sub("pilot") / "results.json")
    print(f"\n-> {sub('pilot') / 'RESULTS.md'}")


if __name__ == "__main__":
    main()
