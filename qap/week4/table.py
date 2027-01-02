"""Week 4 main results table (CPU; reads only, runs nothing).

  A. Multi-step (val, test). Per labelling method: macro-F1 (bootstrap 95% CI), realise-vs-abstain
     F1, and end-to-end outcomes with two executors:
       planner  the scene's recorded planner attempt (Week 3 reference)
       learned  a learned executor's rollout (week4/exec/<tier>[_<tag>].json; perceived-intent
                methods use their own tier's rollout for the step's clip, the others the oracle
                tier), one row per executor: awr (Week 2 AWR) and gcact (qap.week4.gc_act);
                state ACT / DP: their per-scene rollouts (conditioned on a planner demonstration
                of the task, not on the method's subgoals) under the method's labels
     Realise-all baselines (IG ACT / DP / XSkill, state ACT / DP) never abstain: their labels are
     ORCA's (every step realised with the scene's category) and their outcomes their own rollouts
     in the step's scene (week4/baselines/<name>/igsub.json).
     Outcome metrics: intents achieved (/ feasible steps), wasted attempts (/ realised), false
     abstention (/ feasible), faithfulness (C steps achieved as C), instances fully achieved;
     "missing" = realised steps without a recorded rollout (excluded from every rate, reported;
     an executor with no rollout at all on a split gets no row, e.g. AWR run on calib only).
  B. IG-Sub per grade G0-G4: success rate per scene (the scenes of the val / test instances);
     G4 abstention = fraction of G4 steps QAP labels A (the others never abstain).
  C. Official IG lists (seen / unseen): mean success_once over env ids.
-> week4/RESULTS.md, week4/results.json

    python -m qap.week4.table [--splits val test] [--boot 1000]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

from qap.common.io import load_json, save_json
from qap.common.paths import sub

GRADES = ("G0", "G1", "G2", "G3", "G4")
PERC_TIER = {"sap_perc_bank": "perceived_bank", "sap_perc_play": "perceived_play"}
TIERS = ("oracle", "perceived_bank", "perceived_play")
EXECUTORS = {"awr": "", "gcact": "gcact"}        # executor name -> output tag
# demo-conditioned executors: one rollout per scene (week4/baselines/<name>/igsub.json), scored
# under every labelling method's labels like the oracle-tier executors above
STATE_EXECUTORS = {"state ACT": "state_act", "state DP": "state_dp"}


def exec_file(tier: str, ex: str) -> Path:
    tag = EXECUTORS[ex]
    return sub("week4", "exec") / (f"{tier}_{tag}.json" if tag else f"{tier}.json")


def official_file(ex: str) -> Path:
    tag = EXECUTORS[ex]
    return sub("week4", "baselines", f"qap_oracle_{tag}" if tag else "qap_oracle") / "official.json"
REALISE_ALL = {"ig_act": "IG ACT/DINOv2", "ig_dp": "IG DP/DINOv2", "ig_xskill": "IG XSkill",
               "ig_rhyme": "RHyME (IG data, XSkill encoder)",
               "state_act": "state ACT", "state_dp": "state DP",
               "zilot_oracle": "ZILOT (oracle goals)", "zilot_naive": "ZILOT (naive goals)"}
NAMES = {"sap": "QAP (oracle intent)", "sap_perc_bank": "QAP (perceived, bank)",
         "sap_perc_play": "QAP (perceived, play)", "orca_chain": "ORCA chain (no drops)",
         "dropdtw_dtheta": "Drop-DTW (d_theta, percentile)", "pot": "Partial OT (unordered)",
         "vlm_scene": "VLM chooser", "oracle": "Oracle labels",
         "rule_names": "Rule: names", "rule_reach": "Rule: names + reach",
         "dropdtw_once": "Drop-DTW + used-once rule"}
# perceived intent over the goal-head seeds (3 contexts per task), from qap.week4.extra
SEED_ROWS = {"fix": "QAP (perceived, bank, fixed)", "dtw": "Drop-DTW (perceived, bank, same fix)",
             "dtw_once": "Drop-DTW + used-once rule (perceived, bank, same fix)"}


def scene_key(st: Dict) -> str:
    return f"{st['task']}/{st['grade']}/s{st['seed']}"


_clip_cache: Dict[str, str] = {}


def clip_key(st: Dict) -> str:
    from qap.perception.common import clip_of_step

    k = f"{st['human']['hid']}/{st['human']['ep_seed']}"
    if k not in _clip_cache:
        _clip_cache[k] = clip_of_step(st)
    return f"{scene_key(st)}__{_clip_cache[k]}"


def outcomes(inst: List[Dict], preds: Dict[str, List[str]], ok: Callable[[Dict], Optional[bool]]) -> Dict:
    """Week 3's executor metrics with a pluggable per-step outcome (None = no rollout recorded)."""
    from qap.multistep.evaluate import resolve_capacity

    feas = ach = real = wasted = c_gt = c_kept = fa = full = n_inst = missing = rolled = 0
    for x in inst:
        p = preds.get(x["id"])
        if p is None:
            continue
        gt = resolve_capacity(x, p)
        used, ok_all, has_missing = set(), True, False
        for st, g, l in zip(x["steps"], gt, p):
            realised = l != "A"
            consumed = st.get("cap_id") in used
            o = ok(st) if realised else False
            if realised and o is None:       # no rollout recorded: excluded from every rate
                missing += 1
                has_missing = True
                if st.get("cap_id"):
                    used.add(st["cap_id"])
                continue
            rolled += realised
            success = realised and bool(o) and not consumed
            if realised and st.get("cap_id"):
                used.add(st["cap_id"])
            feas += g != "A"
            real += realised
            ach += success
            wasted += realised and not success
            fa += (l == "A") and g != "A"
            c_gt += g == "C"
            c_kept += (g == "C") and (l == "C") and success
            if g != "A" and not success:
                ok_all = False
        if not has_missing:                  # "fully achieved" only over instances with every rollout
            n_inst += 1
            full += ok_all
    nan = float("nan")
    return dict(intents_achieved=ach / feas if feas else nan, wasted_attempts=wasted / real if real else nan,
                false_abstention=fa / feas if feas else nan, faithfulness=c_kept / c_gt if c_gt else nan,
                instances_fully_achieved=full / n_inst if n_inst else nan, missing=missing, rolled=rolled)


def lookup(table: Dict, key: str) -> Optional[bool]:
    v = table.get(key)
    return None if v is None or "success" not in v else bool(v["success"])


def seed_row(inst: List[Dict], P: List[Dict], title: str, st_tabs: Dict[str, Dict], boot: int) -> Dict:
    """One row from the labels of several seeds: means over the seeds, interval over the instances. Only executors with
    one rollout per scene: gcact / AWR followed the goals of seed 0."""
    from qap.multistep.evaluate import executor, f1_scores, flat, realise
    from qap.week5.stats import Boot, count

    def mean(ds: List[Dict]) -> Dict:
        return {k: float(np.mean([d[k] for d in ds])) for k in ds[0]} | dict(missing=sum(d.get("missing", 0) for d in ds))

    F = Boot(len(inst), boot).summary([count(inst, p) for p in P])["macro_f1"]
    lab = [flat(inst, p) for p in P]
    sd = f" ± {F['seed_std']:.3f}" if F["seed_std"] is not None else ""
    return dict(name=f"{title}, {len(P)} seeds{sd}", macro_f1=F["mean"], macro_f1_seeds=F["seeds"],
                macro_f1_ci=dict(lo=F["lo"], hi=F["hi"]) if F["lo"] is not None else None,
                realise_f1=float(np.mean([f1_scores(realise(g), realise(p), classes=("R", "A"))["macro_f1"] for g, p in lab])),
                planner=mean([executor(inst, p) for p in P]),
                learned={t: mean([outcomes(inst, p, lambda st, t_=tab: lookup(t_, scene_key(st))) for p in P])
                         for t, tab in st_tabs.items()})


def multistep(split: str, boot: int) -> Optional[Dict]:
    from qap.multistep.evaluate import bootstrap, executor, f1_scores, flat, realise

    ip, lp = sub("week3") / f"instances_{split}.json", sub("week4") / f"labels_{split}.json"
    if not ip.exists() or not lp.exists():
        return None
    inst, L = load_json(ip), load_json(lp)["labels"]
    xp = sub("week4") / f"labels_extra_{split}.json"          # qap.week4.extra
    extra = load_json(xp) if xp.exists() else {}
    L.update({k: v for k, v in extra.get("labels", {}).items() if k in ("rule_names", "rule_reach", "dropdtw_once")})
    ex = {(t, e): (load_json(exec_file(t, e)) if exec_file(t, e).exists() else {}) for t in TIERS for e in EXECUTORS}
    st_tabs = {}
    for title, name in STATE_EXECUTORS.items():
        p = sub("week4", "baselines", name) / "igsub.json"
        if p.exists():
            st_tabs[title] = load_json(p)
    rows = {}
    for m, preds in L.items():
        gt, pr = flat(inst, preds)
        f = f1_scores(gt, pr)
        tier = PERC_TIER.get(m, "oracle")
        key = clip_key if tier != "oracle" else scene_key
        learned = {}
        for e in EXECUTORS:
            tab = ex[(tier, e)]
            if tab:
                o = outcomes(inst, preds, lambda st, t=tab, kf=key: lookup(t, kf(st)))
                if o["rolled"] or not o["missing"]:  # skip an executor with no rollout on this split
                    learned[e] = o
        for title, tab in st_tabs.items():           # same per-scene rollout for every tier and clip
            o = outcomes(inst, preds, lambda st, t=tab: lookup(t, scene_key(st)))
            if o["rolled"] or not o["missing"]:
                learned[title] = o
        rows[m] = dict(name=NAMES.get(m, m), macro_f1=f["macro_f1"], accuracy=f["accuracy"],
                       macro_f1_ci=bootstrap(inst, preds, n=boot) if boot else None,
                       realise_f1=f1_scores(realise(gt), realise(pr), classes=("R", "A"))["macro_f1"],
                       planner=executor(inst, preds), learned=learned)
    for r, title in SEED_ROWS.items():
        P = extra.get("seeds", {}).get(r)
        if P:
            rows[f"{r}_seeds"] = seed_row(inst, P, title, st_tabs, boot)
    base = L.get("orca_chain")
    if base is not None:
        for name, title in REALISE_ALL.items():
            p = sub("week4", "baselines", name) / "igsub.json"
            if not p.exists():
                continue
            tab = load_json(p)
            gt, pr = flat(inst, base)
            rows[name] = dict(name=title, macro_f1=f1_scores(gt, pr)["macro_f1"],
                              realise_f1=f1_scores(realise(gt), realise(pr), classes=("R", "A"))["macro_f1"],
                              planner=None, learned={"own": outcomes(inst, base, lambda st, t=tab: lookup(t, scene_key(st)))})
    return dict(n_instances=len(inst), n_steps=sum(len(x["steps"]) for x in inst), rows=rows)


def per_grade(splits: List[str]) -> Dict:
    from qap.week4.state_bc import igsub_scenes

    scenes = {f"{tg}/s{s}" for tg, seeds in igsub_scenes(tuple(splits)).items() for s in seeds}
    planner = {}
    for s in splits:
        p = sub("week3") / f"instances_{s}.json"
        for x in (load_json(p) if p.exists() else []):
            for st in x["steps"]:
                planner[scene_key(st)] = dict(success=bool(st["planner_success"]))
    sources = {"planner (reference)": planner}
    for t in TIERS:
        for e in EXECUTORS:
            p = exec_file(t, e)
            if not p.exists():
                continue
            agg = defaultdict(list)
            for k, v in load_json(p).items():
                if "success" in v:
                    agg[k.split("__")[0]].append(bool(v["success"]))
            sources[f"QAP {e} ({t})"] = {k: dict(success=float(np.mean(v))) for k, v in agg.items()}
    for name, title in REALISE_ALL.items():
        p = sub("week4", "baselines", name) / "igsub.json"
        if p.exists():
            sources[title] = load_json(p)
    out = {}
    for src, tab in sources.items():
        row = {}
        for g in GRADES:
            v = [float(tab[k]["success"]) for k in scenes if k.split("/")[1] == g and k in tab and "success" in tab[k]]
            n_all = sum(1 for k in scenes if k.split("/")[1] == g)
            row[g] = dict(success=float(np.mean(v)) if v else None, n=len(v), n_scenes=n_all)
        out[src] = row
    # G4 abstention of the labelling methods
    abst = {}
    for s in splits:
        ip, lp = sub("week3") / f"instances_{s}.json", sub("week4") / f"labels_{s}.json"
        if not ip.exists() or not lp.exists():
            continue
        inst, L = load_json(ip), load_json(lp)["labels"]
        for m, preds in L.items():
            for x in inst:
                for st, l in zip(x["steps"], preds.get(x["id"], [])):
                    if st["grade"] == "G4":
                        abst.setdefault(m, []).append(l == "A")
    return dict(success=out, g4_abstention={m: float(np.mean(v)) for m, v in abst.items()})


def ig_official(name: str) -> Dict[str, float]:
    """env id -> success_once_mean from IG's eval logs (latest entry per env id)."""
    d = sub("week4", "baselines", name, "official")
    out = {}
    for p in sorted(d.glob("*.json"), key=lambda q: q.stat().st_mtime):
        try:
            data = json.load(open(p, encoding="utf-8"))
        except Exception:
            continue
        for r in (data if isinstance(data, list) else data.get("results", [])):
            if isinstance(r, dict) and r.get("status") == "success" and "success_once_mean" in r:
                out[r["env_id"]] = float(r["success_once_mean"])
    return out


def official(lists: List[str]) -> Dict:
    from qap.week4.state_bc import official_envs

    envs = official_envs(lists)
    split_of = {e: sp for sp, _, _, e in envs}
    sources = {}
    for ex in EXECUTORS:
        p = official_file(ex)
        if not p.exists():
            continue
        sources[f"QAP {ex} (oracle goal)"] = {e: v["success"] for e, v in load_json(p).items()
                                             if v.get("success") is not None}
        sources.setdefault("planner (reference)", {e: v["planner_success"] for e, v in load_json(p).items()
                                                   if v.get("planner_success") is not None})
    for name in ("ig_act", "ig_dp", "ig_xskill", "ig_rhyme"):
        r = ig_official(name)
        if r:
            sources[REALISE_ALL[name]] = r
    for name in ("state_act", "state_dp", "zilot_oracle"):
        q = sub("week4", "baselines", name) / "official.json"
        if q.exists():
            sources[REALISE_ALL[name]] = {e: v["success"] for e, v in load_json(q).items() if "success" in v}
    out = {}
    for src, tab in sources.items():
        row = {}
        for sp in sorted(set(split_of.values())):
            v = [tab[e] for e in tab if split_of.get(e) == sp]
            row[sp] = dict(success=float(np.mean(v)) if v else None, n=len(v),
                           n_env=sum(1 for e in split_of if split_of[e] == sp))
        out[src] = row
    return out


def _f(x, nd=3) -> str:
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def markdown(res: Dict) -> str:
    L = ["# Week 4 results", ""]
    for split, r in res["multistep"].items():
        if r is None:
            continue
        L += [f"## A. Multi-step, {split} ({r['n_instances']} instances, {r['n_steps']} steps)", "",
              "| method | macro-F1 [95% CI] | realise-F1 | executor | achieved | wasted | false abst. | faithful | fully | missing |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for m, row in r["rows"].items():
            ci = row.get("macro_f1_ci")
            f1 = _f(row["macro_f1"]) + (f" [{_f(ci['lo'])}, {_f(ci['hi'])}]" if ci else "")
            execs = ([("planner", row["planner"])] if row.get("planner") else []) \
                + [(f"learned: {k}", v) for k, v in (row.get("learned") or {}).items()]
            for exn, e in execs:
                L.append(f"| {row['name']} | {f1} | {_f(row['realise_f1'])} | {exn} | {_f(e['intents_achieved'])} | "
                         f"{_f(e['wasted_attempts'])} | {_f(e['false_abstention'])} | {_f(e['faithfulness'])} | "
                         f"{_f(e['instances_fully_achieved'])} | {e.get('missing', '')} |")
        if any(m.endswith("_seeds") for m in r["rows"]):
            L += ["", "Rows with seeds: mean over the goal heads trained with 3 contexts per task, ± sd over the seeds; the "
                  "interval is over the instances. A step for which perception finds no goal is settled by the mode chosen "
                  "on calib (`week4/EXTRA.md`, part 1). The other two perceived QAP rows use seed 0 alone and drop every "
                  "such step."]
        L.append("")
    pg = res["per_grade"]
    L += ["## B. IG-Sub success per grade (val + test scenes)", "",
          "| source | " + " | ".join(GRADES) + " |", "|---|" + "---|" * len(GRADES)]
    for src, row in pg["success"].items():
        L.append(f"| {src} | " + " | ".join(f"{_f(row[g]['success'])} ({row[g]['n']}/{row[g]['n_scenes']})"
                                            for g in GRADES) + " |")
    L += ["", "G4 abstention (fraction of G4 steps labelled A): "
          + ", ".join(f"{NAMES.get(m, m)} {_f(v)}" for m, v in pg["g4_abstention"].items())
          + "; IG / state baselines 0 (they never abstain).", ""]
    off = res["official"]
    if off:
        sps = sorted({sp for row in off.values() for sp in row})
        L += ["## C. Official IG lists (mean success_once over env ids)", "",
              "| source | " + " | ".join(sps) + " |", "|---|" + "---|" * len(sps)]
        for src, row in off.items():
            L.append(f"| {src} | " + " | ".join(f"{_f(row[s]['success'])} ({row[s]['n']}/{row[s]['n_env']})"
                                                for s in sps) + " |")
        L.append("")
    cal = res.get("executor_choice_calib") or {}
    if any(k.startswith("QAP ") for k in cal):
        L += ["## D. Executor choice: oracle-tier success on the calibration scenes (choose here, not on val / test)", "",
              "| executor | " + " | ".join(GRADES) + " |", "|---|" + "---|" * len(GRADES)]
        for src, row in cal.items():
            L.append(f"| {src} | " + " | ".join(f"{_f(row[g]['success'])} ({row[g]['n']}/{row[g]['n_scenes']})"
                                                for g in GRADES) + " |")
        L += ["", "state ACT / DP are conditioned on a planner demonstration of the task (robot side), "
              "QAP's own executors on its chosen subgoals (w, g).", ""]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--lists", nargs="+", default=["seen_5tasks_env_list.txt", "unseen_5tasks_env_list.txt"])
    args = ap.parse_args()
    res = dict(multistep={s: multistep(s, args.boot) for s in args.splits},
               per_grade=per_grade(args.splits), official=official(args.lists))
    # executor choice: oracle-tier success on the calibration scenes only (never on val / test)
    cal = per_grade(["calib"])["success"]
    res["executor_choice_calib"] = {k: v for k, v in cal.items()
                                    if k == "planner (reference)" or k in STATE_EXECUTORS
                                    or (k.startswith("QAP ") and k.endswith("(oracle)"))}
    save_json(res, sub("week4") / "results.json")
    md = markdown(res)
    Path(sub("week4") / "RESULTS.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"-> {sub('week4')}/RESULTS.md, results.json")


if __name__ == "__main__":
    main()
