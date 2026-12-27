"""Scores and bootstrap intervals for the ablation table.

Every metric of Weeks 3-4 (macro-F1, intents achieved, wasted attempts, false abstention, ...) is a
ratio of sums over instances. So one count vector per instance is enough: a bootstrap resample is
a weighted sum of those vectors, and all methods can share the same resamples (paired by
construction). ``check_against_week4`` compares the point values with the Week 3 / Week 4 code.

Seeds: a method with several seeds is scored per seed inside every resample and then averaged, so
the interval covers the instances, and ``seed_std`` reports the spread over seeds next to it.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from qap.multistep.evaluate import resolve_capacity
from qap.multistep.timing import is_perturbed
from qap.week1.inventory_spec import INVENTORY_BY_NAME

LAB = {"C": 0, "S": 1, "A": 2}
Preds = Dict[str, List[str]]
Lookup = Callable[[Dict], Optional[bool]]

# count vector: 9 confusion cells (gt x pred), then
FIELDS = ("feas", "ach", "real", "wasted", "fa", "c_gt", "c_kept", "copies_ok", "n_ok", "handled",
          "steps_rolled", "inst", "full", "gf_sum", "gf_n", "missing")
NF = 9 + len(FIELDS)
IX = {k: 9 + i for i, k in enumerate(FIELDS)}

METRICS = ("macro_f1", "accuracy", "handled", "intents_achieved", "wasted_attempts", "false_abstention",
           "false_substitution", "faithfulness", "copy_share", "goal_fraction", "instances_fully_achieved")


def groups_of(x: Dict, st: Dict) -> List[str]:
    """Step groups of the breakdown. Reversibility leaves out the consumable pairs, whose errors
    can come from the capacity rule instead of the distance (every irreversible test task is also
    a consumable task)."""
    g = [f"grade:{st['grade']}"]
    if st.get("cap_id"):
        g.append("paired:yes")
    else:
        g.append("paired:no")
        inv = INVENTORY_BY_NAME.get(st["task"])
        g.append(f"rev:{inv.reversibility if inv else '?'}")
    g.append("timing:yes" if is_perturbed(st["human"]["timing"]) else "timing:no")
    return g


def planner_ok(st: Dict) -> bool:
    return bool(st["planner_success"])


def count(inst: List[Dict], preds: Preds, ok: Lookup = planner_ok, group: Optional[str] = None) -> np.ndarray:
    """[n_instances, NF]; rows of instances without a prediction are zero.
    `ok` is the recorded outcome of a scene (None: no rollout; the step then only counts for the labels)."""
    out = np.zeros((len(inst), NF))
    for i, x in enumerate(inst):
        p = preds.get(x["id"])
        if p is None:
            continue
        gt = resolve_capacity(x, p)
        used, ok_all, miss = set(), True, False
        run = best = n_feas = 0                             # longest in-order run of achieved intents
        r = out[i]
        for st, g, l in zip(x["steps"], gt, p):
            realised = l != "A"
            consumed = st.get("cap_id") in used
            if realised and st.get("cap_id"):
                used.add(st["cap_id"])
            o = ok(st) if realised else False
            mine = group is None or group in groups_of(x, st)
            if mine:
                r[3 * LAB[g] + LAB[l]] += 1
            if realised and o is None:
                miss = True
                r[IX["missing"]] += mine
                continue
            success = bool(realised and o and not consumed)
            if g != "A" and not success:
                ok_all = False
            if g != "A":                                    # infeasible steps neither count nor break the run
                n_feas += 1
                run = run + 1 if success else 0
                best = max(best, run)
            if not mine:
                continue
            r[IX["feas"]] += g != "A"
            r[IX["ach"]] += success
            r[IX["real"]] += realised
            r[IX["wasted"]] += realised and not success
            r[IX["fa"]] += l == "A" and g != "A"
            r[IX["c_gt"]] += g == "C"
            r[IX["c_kept"]] += g == "C" and l == "C" and success
            r[IX["n_ok"]] += success
            r[IX["copies_ok"]] += success and l == "C"
            r[IX["handled"]] += success or (l == "A" and g == "A")
            r[IX["steps_rolled"]] += 1
        if not miss:
            r[IX["inst"]] = 1
            r[IX["full"]] = ok_all
            if n_feas:
                r[IX["gf_sum"]], r[IX["gf_n"]] = best / n_feas, 1
    return out


def _div(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.divide(a, b, out=np.full(np.broadcast(a, b).shape, np.nan), where=b > 0)


def metrics(S: np.ndarray) -> Dict[str, np.ndarray]:
    """Metrics from summed counts [..., NF]."""
    C = S[..., :9].reshape(S.shape[:-1] + (3, 3))
    tp = np.diagonal(C, axis1=-2, axis2=-1)
    row, col = C.sum(-1), C.sum(-2)
    f1 = _div(2 * tp, row + col)                         # nan where a class never occurs (skipped, as in Week 3)
    n_cls = np.isfinite(f1).sum(-1)
    f = lambda k: S[..., IX[k]]                          # noqa: E731
    return dict(macro_f1=_div(np.nansum(f1, -1), n_cls), accuracy=_div(tp.sum(-1), C.sum((-1, -2))),
                handled=_div(f("handled"), f("steps_rolled")), intents_achieved=_div(f("ach"), f("feas")),
                wasted_attempts=_div(f("wasted"), f("real")), false_abstention=_div(f("fa"), f("feas")),
                # share of the infeasible steps that were "substituted" (label S, truth A)
                false_substitution=_div(C[..., 2, 1], row[..., 2]),
                faithfulness=_div(f("c_kept"), f("c_gt")), copy_share=_div(f("copies_ok"), f("n_ok")),
                goal_fraction=_div(f("gf_sum"), f("gf_n")), instances_fully_achieved=_div(f("full"), f("inst")))


class Boot:
    """Shared instance resamples: weights [B, n] (B = 0: point values only)."""

    def __init__(self, n: int, B: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.W = rng.multinomial(n, np.full(n, 1.0 / n), size=B).astype(float) if B and n else np.zeros((0, n))

    def _seed_mean(self, counts: Sequence[np.ndarray], keep=None):
        point, boot = [], []
        for c in counts:
            c = c if keep is None else c * keep[:, None]
            point.append(metrics(c.sum(0)))
            boot.append(metrics(self.W @ c))
        mean = lambda ms: {k: np.mean([m[k] for m in ms], 0) for k in METRICS}     # noqa: E731
        return point, mean(point), mean(boot)

    def summary(self, counts: Sequence[np.ndarray]) -> Dict[str, Dict]:
        """metric -> mean over seeds, its 95% interval over instances, and the spread over seeds."""
        per, m, b = self._seed_mean(counts)
        out = {}
        for k in METRICS:
            v = [float(p[k]) for p in per]
            out[k] = dict(mean=float(m[k]), **ci(b[k]), seeds=v,
                          seed_std=float(np.std(v, ddof=1)) if len(v) > 1 else None)
        return out

    def diff(self, a: Sequence[np.ndarray], b: Sequence[np.ndarray]) -> Dict[str, Dict]:
        """Paired difference a - b of the seed means, over the instances both methods labelled."""
        cov = lambda cs: np.all([c[:, :9].sum(1) > 0 for c in cs], 0)              # noqa: E731
        keep = (cov(a) & cov(b)).astype(float)
        _, ma, ba = self._seed_mean(a, keep)
        _, mb, bb = self._seed_mean(b, keep)
        return {k: dict(mean=float(ma[k] - mb[k]), **ci(ba[k] - bb[k])) for k in METRICS}


def ci(v: np.ndarray) -> Dict[str, Optional[float]]:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return dict(lo=None, hi=None)
    return dict(lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5)))


def check_against_week4(inst: List[Dict], preds: Preds, ok: Lookup, name: str) -> None:
    """Point values must equal the Week 3 / Week 4 implementations."""
    from qap.multistep.evaluate import executor, f1_scores, flat
    from qap.week4.table import outcomes

    mine = metrics(count(inst, preds, ok).sum(0))
    ref = dict(outcomes(inst, preds, ok))
    f = f1_scores(*flat(inst, preds))
    ref.update(macro_f1=f["macro_f1"], accuracy=f["accuracy"])
    if ok is planner_ok:
        ref.update(executor(inst, preds))
    for k in ("macro_f1", "accuracy", "intents_achieved", "wasted_attempts", "false_abstention", "faithfulness",
              "instances_fully_achieved"):
        a, b = float(mine[k]), float(ref[k])
        if not (np.isclose(a, b, atol=1e-9) or (np.isnan(a) and np.isnan(b))):
            raise SystemExit(f"self-check failed for {name}: {k} = {a} here, {b} in the Week 4 code")
