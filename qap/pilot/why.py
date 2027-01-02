"""Why does the model see one shut box and not the other? (GPU, minutes; reads the recorded scenes only)

Exploratory: written after the first pilot result. It changes single input features of a shut scene to their value in
the matching open scene (same seed) and prices the box again. Goal states stay as they are. A feature matters if the
price falls towards the open scene's price.

    hinged   lid      lid angle, its open flag and the 'closed' event
    plastic  fixed    only the flag that says the tray cannot move
             place    only the tray's pose
             both

Also: the best macro-F1 any (tau, lambda) could reach on the test seeds, so that we know whether thresholds are to blame.

    python -m qap.pilot.why --ckpt $QAP_DATA_ROOT/runs/tmd_iqe_k5/ckpt.pt
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, List

import numpy as np

from qap.common.io import load_json, save_json
from qap.common.paths import data_root, sub
from qap.multistep.evaluate import f1_scores
from qap.pilot.record import CONDITIONS
from qap.pilot.score import auc, decide, load_all, price
from qap.state.schema import EVENT_INDEX, FLAG_INDEX

PARTS = ("s0", "entry_demo", "entry_sub", "play")           # every state of the scene itself; never the goals
POSE = slice(0, 7)
STATIC, FRAC, OPEN = (FLAG_INDEX[k] for k in ("is_static", "open_frac", "is_open"))
EDITS = dict(demo=("lid",), sub=("fixed", "place", "both"))


def index(sc: Dict, word: str) -> int:
    hit = [i for i, n in enumerate(sc["meta"]["obj_names"]) if word in n]
    if len(hit) != 1:
        raise SystemExit(f"expected one object with '{word}' in its name: {sc['meta']['obj_names']}")
    return hit[0]


def edited(shut: Dict, opened: Dict, edit: str) -> Dict:
    """A copy of the shut scene in which some features have the open scene's reset values."""
    out = dict(shut)
    j = index(shut, "box1" if edit == "lid" else "tray")
    ref = opened["s0_obj"][0, index(opened, "box1" if edit == "lid" else "tray")]
    for p in PARTS:
        obj = shut[f"{p}_obj"].copy()
        if edit == "lid":
            obj[:, j, [FRAC, OPEN]] = ref[[FRAC, OPEN]]
            ev = shut[f"{p}_events"].copy()
            ev[:, EVENT_INDEX["closed"]] = opened["s0_events"][0, EVENT_INDEX["closed"]]
            out[f"{p}_events"] = ev
        if edit in ("fixed", "both"):
            obj[:, j, STATIC] = ref[STATIC]
        if edit in ("place", "both"):
            obj[:, j, POSE] = ref[POSE]
        out[f"{p}_obj"] = obj
    return out


def ceiling(prices: Dict, gt: Dict, keys: List, mode: str) -> Dict:
    """Best macro-F1 over all (tau, lambda), chosen ON these keys: an upper bound, not a result."""
    R = {k: {o: (math.inf if v is None else float(v)) for o, v in prices[k][mode].items()} for k in keys}
    fin = sorted({v for r in R.values() for v in r.values() if math.isfinite(v)})
    taus = [*np.quantile(fin, np.linspace(0, 1, 41)), math.inf]
    lams = [0.0, *np.quantile(np.abs([r["demo"] - r["sub"] for r in R.values()
                                      if all(map(math.isfinite, r.values()))] or [0.0]), np.linspace(0.05, 1, 20)), math.inf]
    best = max(((f1_scores([gt[k] for k in keys], [decide(R[k], t, x) for k in keys])["macro_f1"], t, x)
                for t in taus for x in lams), key=lambda b: b[0])
    return dict(macro_f1=best[0], tau=best[1], lam=best[2])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--k", type=int, default=30)
    ap.add_argument("--nmax", type=int, default=1200)
    ap.add_argument("--wmax", type=int, default=24)
    ap.add_argument("--donors", type=int, default=3)
    ap.add_argument("--calib", type=int, default=12)
    a = ap.parse_args()
    import torch

    from qap.sap.graph import load_distance

    scenes = load_all()
    seeds = [s for s in sorted({s for _, s in scenes}) if all((c, s) in scenes for c in CONDITIONS)]
    if not seeds:
        raise SystemExit("no recorded scenes: run STAGE=record")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ens, unit = load_distance(a.ckpt or data_root() / "runs" / "tmd_iqe_k5" / "ckpt.pt", dev)
    L: List[str] = ["# Why: one feature at a time (exploratory)", ""]

    def say(x: str = "") -> None:
        print(x, flush=True)
        L.append(x)

    say("## 1. What the model is told at the start of a scene")
    say("| hinged, plastic | lid open_frac | lid is_open | 'closed' event | tray cannot move | tray x minus plastic box x |")
    say("|---|---|---|---|---|---|")
    for c in CONDITIONS:
        v = []
        for s in seeds:
            sc = scenes[(c, s)]
            o = sc["s0_obj"][0]
            b, t, p = index(sc, "box1"), index(sc, "tray"), index(sc, "plasticbox")
            v.append([o[b, FRAC], o[b, OPEN], sc["s0_events"][0, EVENT_INDEX["closed"]], o[t, STATIC], o[t, 0] - o[p, 0]])
        m = np.mean(v, 0)
        say(f"| {c} | " + " | ".join(f"{x:.2f}" for x in m) + " |")

    def cost(c: str, s: int, sc: Dict, o: str) -> Dict[str, float]:
        r = price(ens, unit, dev, {**scenes, (c, s): sc}, c, s, seeds, a)
        return {m: (r[m][o] if r else math.nan) for m in ("direct", "graph")}

    raw = {}
    for o, i, title in (("demo", 0, "hinged box"), ("sub", 1, "plastic box")):
        T: Dict[str, List[Dict]] = {"shut, as recorded": []}
        for s in seeds:
            for other in "os":
                shut, op = ("s" + other, "o" + other) if i == 0 else (other + "s", other + "o")
                S, O = scenes[(shut, s)], scenes[(op, s)]
                T["shut, as recorded"].append(cost(shut, s, S, o))
                for e in EDITS[o]:
                    T.setdefault(f"shut, '{e}' as if open", []).append(cost(shut, s, edited(S, O, e), o))
                T.setdefault("open scene, same seed", []).append(cost(op, s, O, o))
        raw[o] = T
        say(f"\n## 2. Price of the {title} ({len(T['shut, as recorded'])} pairs; lower = looks more usable)")
        say("AUC: chance that this row is cheaper than the shut box as recorded (0.5 = no difference).")
        say("| scene | direct: median | AUC | graph: median | AUC | graph: no path |")
        say("|---|---|---|---|---|---|")
        for name, rows in T.items():
            cells = []
            for m in ("direct", "graph"):
                v, ref = [r[m] for r in rows], [r[m] for r in T["shut, as recorded"]]
                cells += [f"{np.median(v):.0f}", f"{auc(v, ref):.2f}"]
            cells.append(f"{np.mean([math.isinf(r['graph']) for r in rows]):.2f}")
            say(f"| {name} | " + " | ".join(cells) + " |")

    res = sub("pilot") / "results.json"
    if res.exists():
        test = seeds[a.calib:]
        P = {tuple(k.split("/s")): v for k, v in load_json(res)["prices"].items()}
        keys = [(c, str(s)) for s in test for c in CONDITIONS if (c, str(s)) in P]
        gt = {k: scenes[(k[0], int(k[1]))]["meta"]["gt"] for k in keys}
        say("\n## 3. Could better thresholds save it? Best tau and lambda picked on the test seeds themselves")
        say("An upper bound, never a result to report.")
        for m in ("graph", "graph_mean", "direct"):
            b = ceiling(P, gt, keys, m)
            say(f"- {m}: macro-F1 at most {b['macro_f1']:.3f}")
    (sub("pilot") / "WHY.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    save_json(raw, sub("pilot") / "why.json")
    print(f"\n-> {sub('pilot') / 'WHY.md'}")


if __name__ == "__main__":
    main()
