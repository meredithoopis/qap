"""Tables and figures of Week 5 (CPU, seconds): reads week5/{ablations,analyses,ranking}.json.

-> week5/ABLATIONS.md         every row on val and test, breakdowns, checks of the frozen predictions
   week5/ablation_table_test.tex  the paper's ablation table (test split)
   week5/figures/*.{png,pdf}  one file per analysis (test split)

    python -m qap.week5.report [--split test]
"""

from __future__ import annotations

import argparse
import math
from typing import Dict, List, Optional

from qap.common.io import load_json
from qap.week5 import runs
from qap.week5.core import ALPHA, MAIN_EXEC, out_dir

GROUPS = {"main": "Main method", "asymmetry": "Asymmetry", "cost": "Functional vs. visual cost", "drops": "Drops",
          "tau": "Drop price", "order": "Order", "lambda": "Fidelity price", "capacity": "Capacities",
          "model": "Objective and head", "ensemble": "Ensemble size", "contexts": "Contexts per task",
          "play": "Play budget", "graph": "Graph and price"}


# --------------------------------------------------------------------- formatting
def num(d: Optional[Dict], nd: int = 3, sign: bool = False, ci: bool = False) -> str:
    if not d or d.get("mean") is None or not math.isfinite(d["mean"]):
        return "–"
    s = f"{d['mean']:{'+' if sign else ''}.{nd}f}"
    if ci and d.get("lo") is not None:
        s += f" [{d['lo']:{'+' if sign else ''}.{nd}f}, {d['hi']:{'+' if sign else ''}.{nd}f}]"
    return s


def seeds_txt(row: Dict) -> str:
    sd = row["exec"]["planner"]["macro_f1"].get("seed_std")
    return f"{len(row['seeds'])}" + (f" (± {sd:.3f})" if sd is not None else "")


def ordered(rows: Dict) -> List:
    keys = list(GROUPS)
    return sorted(rows.items(), key=lambda kv: keys.index(kv[1]["group"]) if kv[1]["group"] in keys else 99)


# --------------------------------------------------------------------- markdown
def ablation_md(split: str, r: Dict) -> List[str]:
    L = [f"## Ablations, {split} ({r['n_instances']} instances, {r['n_steps']} steps)", "",
         "| | variant | seeds (± sd of F1) | macro-F1 [95% CI] | difference to its reference | "
         f"handled ({MAIN_EXEC}) | achieved | goal fraction | wasted | false abst. | false subst. |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    last = None
    for rid, row in ordered(r["rows"]):
        p = row["exec"]["planner"]
        e = row["exec"].get(MAIN_EXEC, p)
        d = row["diff"].get("planner", {}).get("macro_f1")
        ref = "" if row["ref"] in (None, "main") else f" vs `{row['ref']}`"
        g = GROUPS.get(row["group"], row["group"])
        L.append(f"| {'**' + g + '**' if g != last else ''} | {row['title']} (`{rid}`) | {seeds_txt(row)} | "
                 f"{num(p['macro_f1'], ci=True)} | {num(d, sign=True, ci=True) + ref if d else ''} | {num(e['handled'])} | "
                 f"{num(e['intents_achieved'])} | {num(e['goal_fraction'])} | {num(e['wasted_attempts'])} | {num(p['false_abstention'])} | "
                 f"{num(p['false_substitution'])} |")
        last = g
    return L + [""]


def group_md(split: str, r: Dict) -> List[str]:
    gs = [g for g in ("grade:G0", "grade:G1", "grade:G3", "grade:G4", "rev:reversible", "rev:event", "rev:irreversible",
                      "paired:no", "paired:yes") if g in r["rows"]["main"]["by_group"]["planner"]]
    L = [f"## Label accuracy by step group, {split}", "",
         "Reversibility groups leave out the steps that share a consumable (`paired`). Differences to the reference "
         "row in brackets; * marks a 95% interval that excludes 0.", "",
         "| variant | " + " | ".join(g.split(":")[1] if not g.startswith("paired") else g.replace(":", " ") for g in gs) + " |",
         "|---|" + "---|" * len(gs)]
    for rid, row in ordered(r["rows"]):
        cells = []
        for g in gs:
            m = row["by_group"]["planner"].get(g, {}).get("accuracy")
            d = row["diff_by_group"].get("planner", {}).get(g, {}).get("accuracy")
            c = num(m)
            if d and d["lo"] is not None:
                c += f" ({d['mean']:+.3f}{'*' if d['lo'] > 0 or d['hi'] < 0 else ''})"
            cells.append(c)
        L.append(f"| `{rid}` | " + " | ".join(cells) + " |")
    n = r["rows"]["main"]["by_group"]["planner"]
    return L + ["| steps | " + " | ".join(str(n[g]["n_steps"]) for g in gs) + " |", ""]


def executor_md(split: str, r: Dict) -> List[str]:
    L = [f"## Executor, {split}: the main method's labels executed by", "",
         "| executor | achieved | goal fraction | wasted | handled | fully achieved | steps without rollout |", "|---|---|---|---|---|---|---|"]
    for e, m in r["rows"]["main"]["exec"].items():
        L.append(f"| {e} | {num(m['intents_achieved'], ci=True)} | {num(m['goal_fraction'], ci=True)} | {num(m['wasted_attempts'], ci=True)} | "
                 f"{num(m['handled'], ci=True)} | {num(m['instances_fully_achieved'], ci=True)} | {m['missing']} |")
    return L + [""]


def ranking_md(rk: Dict) -> List[str]:
    res = rk["results"]
    cols = list(next(iter(res.values())))
    L = ["## Ranking quality of the distances (PR-AUC against planner feasibility)", "",
         "5-member price, 95% bootstrap interval, then the mean ± sd of the five members alone. `undo`: successful "
         "irreversible runs against the same runs reversed; a symmetric distance gets chance level there (ROC-AUC 0.5).", "",
         "| model | " + " | ".join(cols) + " | undo, ROC-AUC |", "|---|" + "---|" * (len(cols) + 1)]
    for name, r in res.items():
        cells = []
        for c in cols:
            v = r[c]
            mem = v["members"]
            sd = f"; {sum(mem) / len(mem):.3f} ± {v['member_std']:.3f}" if v["member_std"] is not None else ""
            cells.append(f"{v['pr_auc']:.3f} [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}]{sd}")
        L.append(f"| {runs.MODELS[name].title if name in runs.MODELS else name} | " + " | ".join(cells)
                 + f" | {r['undo']['roc_auc']:.3f} |" if "undo" in r else
                 f"| {runs.MODELS[name].title if name in runs.MODELS else name} | " + " | ".join(cells) + " | – |")
    vis = (rk.get("visual_cosine_week2") or {}).get("has_img:held_out")
    if vis:
        L += ["", f"DINOv2 cosine (Week 2, held-out triples with images only): PR-AUC {vis['pr_auc']:.3f}."]
    return L + [""]


def sig(d: Optional[Dict]) -> Optional[int]:
    """-1 / 0 / +1: the interval lies below, contains, or lies above 0 (None: not available)."""
    if not d or d.get("lo") is None:
        return None
    return 1 if d["lo"] > 0 else -1 if d["hi"] < 0 else 0


def predictions_md(split: str, r: Dict, an: Optional[Dict]) -> List[str]:
    """The frozen predictions of qap/data/hypotheses.md next to the numbers that decide them."""
    R = r["rows"]
    e = MAIN_EXEC if MAIN_EXEC in R["main"]["exec"] else "planner"

    def g(rid, group, metric="accuracy", ex="planner"):
        return R.get(rid, {}).get("diff_by_group", {}).get(ex, {}).get(group, {}).get(metric)

    def d(rid, metric, ex="planner"):
        return R.get(rid, {}).get("diff", {}).get(ex, {}).get(metric)
    txt = lambda x: num(x, sign=True, ci=True)                                             # noqa: E731
    L = [f"## Frozen predictions, {split}", "",
         "Differences are variant minus reference, with 95% intervals. The verdict is mechanical (does the interval "
         "exclude 0 on the predicted side); read it with the numbers. Rows without data are left out.", "",
         "| prediction | numbers | verdict |", "|---|---|---|"]

    def add(name, cells, verdict):
        if all(c is None for _, c in cells):
            return
        L.append(f"| {name} | " + "; ".join(f"{k}: {txt(c)}" for k, c in cells) + f" | {verdict} |")

    for rid in ("hilp_l2", "tmd_l2", "sym_avg"):
        a, b = g(rid, "rev:irreversible"), g(rid, "rev:reversible")
        add(f"symmetric cost is worse on irreversible steps only (`{rid}`)", [("irreversible", a), ("reversible", b)],
            "holds" if sig(a) == -1 and sig(b) == 0 else "does not hold")
    for rid in ("visual_human", "visual_robot"):
        a, b = g(rid, "grade:G0"), g(rid, "grade:G3")
        add(f"visual cost degrades with grade (`{rid}`)", [("G0", a), ("G1", g(rid, "grade:G1")), ("G3", b)],
            "holds" if sig(b) == -1 and a and b["mean"] < a["mean"] else "does not hold")
    k = [(x, g("drops_off", f"grade:{x}", "handled", e)) for x in ("G0", "G1", "G3", "G4")]
    v = dict(k)
    add(f"drops: no gain at G0–G1, gain at G3–G4 (steps handled, {e}; negative = drops help)", k,
        "holds" if all(sig(v[x]) != -1 for x in ("G0", "G1")) and sig(v["G3"]) == -1 and sig(v["G4"]) == -1
        else "holds in part" if sig(v["G3"]) == -1 or sig(v["G4"]) == -1 else "does not hold")
    for rid in ("tau_pct", "tau_pct_inst"):
        a = d(rid, "false_abstention")
        add(f"percentile price gives more false drops (`{rid}`)", [("false abstention", a)], "holds" if sig(a) == 1 else "does not hold")
    a, b = g("unordered", "paired:yes"), g("unordered", "paired:no")
    add("unordered alignment errs on coupled steps", [("coupled", a), ("others", b)], "holds" if sig(a) == -1 else "does not hold")
    a, b = g("no_capacity", "paired:yes"), g("no_capacity", "paired:no")
    add("no capacities: errors on consumables", [("consumable pairs", a), ("others", b)], "holds" if sig(a) == -1 else "does not hold")
    a = d("k1", "false_substitution")
    add("K = 1 has more false substitutions than K = 5", [("false substitution", a)], "holds" if sig(a) == 1 else "does not hold")
    for rid in ("ctx1", "ctx2"):
        a = d(rid, "accuracy")
        add(f"fewer contexts, lower label accuracy (`{rid}` vs 3)", [("accuracy", a)], "holds" if sig(a) == -1 else "does not hold")
    if an:
        row = next((x for x in an["false_abstention"] if x["alpha"] == ALPHA), None)
        if row and row["scenes"]["mean"] is not None:
            s = row["scenes"]
            ok = s["mean"] <= ALPHA
            L.append(f"| false abstention is at most alpha = {ALPHA} | {num(s, ci=True)} per feasible scene | "
                     f"{'holds' if ok else 'violated' if s['lo'] > ALPHA else 'above alpha, interval contains it'} |")
        mb = [b for b in an.get("margin_bins", []) if b["bin"] != "no alternative"]
        if len(mb) > 1:
            lo, hi = mb[0], mb[-1]
            L.append(f"| label errors lie at low margins | lowest fifth {num(lo, ci=True)}; highest fifth {num(hi, ci=True)} | "
                     f"{'holds' if lo['lo'] > hi['hi'] else 'does not hold'} |")
    return L + [""]


# --------------------------------------------------------------------- latex
def latex(r: Dict) -> str:
    esc = lambda s: (s.replace("%", r"\%").replace("_", r"\_").replace("alpha", r"$\alpha$")                # noqa: E731
                     .replace("lambda = lam\\_hat", r"$\lambda=\hat\lambda$").replace("lambda = inf", r"$\lambda=\infty$")
                     .replace("(tau = inf)", r"($\tau=\infty$)").replace("d\\_theta", r"$d_\theta$").replace("l2", r"$\ell_2$"))
    L = [r"% generated by qap.week5.report; needs booktabs", r"\begin{tabular}{llccccc}", r"\toprule",
         r"& Variant & Seeds & Macro-F1 & $\Delta$ [95\% CI] & Handled & Wasted \\", r"\midrule"]
    last = None
    for rid, row in ordered(r["rows"]):
        g = GROUPS.get(row["group"], row["group"])
        if last is not None and g != last:
            L.append(r"\addlinespace")
        p, e = row["exec"]["planner"], row["exec"].get(MAIN_EXEC, row["exec"]["planner"])
        d = row["diff"].get("planner", {}).get("macro_f1")
        dag = r"$^\dagger$" if row["ref"] not in (None, "main") else ""
        L.append(f"{esc(g) if g != last else ''} & {esc(row['title'])} & {len(row['seeds'])} & {num(p['macro_f1'])} & "
                 f"{num(d, sign=True, ci=True) + dag if d else '--'} & {num(e['handled'])} & {num(e['wasted_attempts'])} \\\\"
                 .replace("–", "--"))
        last = g
    return "\n".join(L + [r"\bottomrule", r"\end{tabular}",
                          r"% dagger: difference to another row than the main method (single members: K = 1 of the main "
                          r"model; contexts: 3 contexts)", ""])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", help="split of the figures and the LaTeX table")
    a = ap.parse_args()
    o = out_dir()
    if not (o / "ablations.json").exists():
        raise SystemExit("week5/ablations.json is missing: run STAGE=ablate")
    ab = load_json(o / "ablations.json")
    an = load_json(o / "analyses.json") if (o / "analyses.json").exists() else None
    rk = load_json(o / "ranking.json") if (o / "ranking.json").exists() else None
    L = ["# Week 5: ablations and analyses", "",
         f"alpha = {ab['alpha']}, {ab['boot']} bootstrap resamples of the instances, main training seeds: "
         f"{', '.join(ab['main_seeds'])}. Intervals cover the instances; `±` is the sd over seeds. Unless a column says "
         "otherwise, outcomes use the planner as executor; labels do not depend on the executor.", ""]
    if len(ab["main_seeds"]) < 3:
        L += [f"**Only {len(ab['main_seeds'])} of 3 training seeds of the main model so far.**", ""]
    for s in ("test", "val"):
        r = ab["splits"][s]
        L += predictions_md(s, r, (an or {}).get("splits", {}).get(s)) + ablation_md(s, r) + group_md(s, r) + executor_md(s, r)
    if rk:
        L += ranking_md(rk)
    if ab["missing"]:
        L += ["## Rows without data yet", "", "| row | what | needs |", "|---|---|---|"]
        L += [f"| `{m['row']}` | {m['title']} | {m['need']} |" for m in ab["missing"]] + [""]
    (o / "ABLATIONS.md").write_text("\n".join(L), encoding="utf-8")
    (o / f"ablation_table_{a.split}.tex").write_text(latex(ab["splits"][a.split]), encoding="utf-8")
    print(f"-> {o / 'ABLATIONS.md'}\n-> {o / f'ablation_table_{a.split}.tex'}")
    from qap.week5.figures import draw_all

    draw_all(ab["splits"][a.split], (an or {}).get("splits", {}), rk, a.split, o / "figures")


if __name__ == "__main__":
    main()
