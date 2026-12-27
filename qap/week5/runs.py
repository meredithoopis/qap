"""Week 5 registry: which distance models exist, how each is trained, and which cost runs use it.

Everything else in qap/week5 (and qap/scripts/week5.sbatch) reads this file, so a new ablation
model is added here once.

    python -m qap.week5.runs status            what is trained / computed, what is missing
    python -m qap.week5.runs train-flags RUN   training flags of one model (used by the script)
    python -m qap.week5.runs costs             one line of qap.multistep.costs arguments per missing cost run

A model is trained when runs/<run>_k5/ckpt.pt exists and state.pt does not (train.py removes
state.pt at the end), so a half-trained model is never priced by accident.
Cost runs go to week3/costs_w5_<tag>/; config.json is written last and marks a complete one.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from qap.common.paths import data_root

MAIN = "tmd_iqe"
K = 5
STEPS_TMD = 140_000            # the main model was stopped at step 140k; its ablations match that
STEPS_QRL = 200_000            # the QRL + IQE run of Week 2


@dataclass(frozen=True)
class Model:
    objective: str
    head: str
    steps: int
    seed: int = 0
    play_frac: float = 1.0
    title: str = ""


MODELS: Dict[str, Model] = {
    "tmd_iqe": Model("tmd", "iqe", STEPS_TMD, title="TMD + IQE (main)"),
    "tmd_iqe_s1": Model("tmd", "iqe", STEPS_TMD, seed=1, title="TMD + IQE, training seed 1"),
    "tmd_iqe_s2": Model("tmd", "iqe", STEPS_TMD, seed=2, title="TMD + IQE, training seed 2"),
    "qrl_iqe": Model("qrl", "iqe", STEPS_QRL, title="QRL + IQE"),
    "hilp_l2": Model("hilp", "l2", STEPS_TMD, title="HILP l2 (symmetric)"),
    "tmd_l2": Model("tmd", "l2", STEPS_TMD, title="TMD + l2 head (symmetric)"),
    "tmd_mrn": Model("tmd", "mrn", STEPS_TMD, title="TMD + MRN"),
    "qrl_mrn": Model("qrl", "mrn", STEPS_QRL, title="QRL + MRN"),
    "tmd_iqe_p00": Model("tmd", "iqe", STEPS_TMD, play_frac=0.0, title="TMD + IQE, no play data"),
    "tmd_iqe_p25": Model("tmd", "iqe", STEPS_TMD, play_frac=0.25, title="TMD + IQE, 25% of the play data"),
}
MAIN_SEEDS = ("tmd_iqe", "tmd_iqe_s1", "tmd_iqe_s2")          # training seeds of the main method
VARIANT_MODELS = tuple(m for m in MODELS if m not in MAIN_SEEDS)
K3_SUBSETS = ((0, 1, 2), (1, 2, 3), (2, 3, 4))
GRAPH_PLAY = (0.0, 0.25, 0.5)                                 # test-time play budgets (1.0 = main)


def model_dir(run: str) -> Path:
    return data_root() / "runs" / f"{run}_k{K}"


def trained(run: str) -> bool:
    d = model_dir(run)
    return (d / "ckpt.pt").exists() and not (d / "state.pt").exists()


def member_tag(run: str, i: int) -> str:
    return f"{run}_m{i}"


def cost_runs() -> Dict[str, Dict]:
    """tag -> dict(run, flags) of every cost run Week 5 uses."""
    out: Dict[str, Dict] = {}
    for run in MODELS:
        # the main seeds keep every matrix (mean-only and direct prices are ablations of their own)
        out[run] = dict(run=run, flags="" if run in MAIN_SEEDS else "--light")
    for run in ("tmd_iqe",) + VARIANT_MODELS:                 # single members = 5 initialisation seeds
        for i in range(K):
            out[member_tag(run, i)] = dict(run=run, flags=f"--light --members {i}")
    for sub_ in K3_SUBSETS:
        out[f"{MAIN}_k3_" + "".join(map(str, sub_))] = dict(
            run=MAIN, flags="--light --members " + " ".join(map(str, sub_)))
    for run in MAIN_SEEDS:
        for how in ("avg", "min"):
            out[f"{run}_sym{how}"] = dict(run=run, flags=f"--light --sym {how}")
        for f in GRAPH_PLAY:
            out[f"{run}_graph{int(100 * f):02d}"] = dict(run=run, flags=f"--light --play-frac {f}")
    return out


def costs_path(tag: str) -> Path:
    return data_root() / "week3" / f"costs_w5_{tag}"           # no mkdir: a missing run must stay missing


def have_costs(tag: str) -> bool:
    return (costs_path(tag) / "config.json").exists()


def main_seeds() -> List[str]:
    return [m for m in MAIN_SEEDS if have_costs(m)]


def ckpt_step(run: str) -> Optional[int]:
    import torch

    p = model_dir(run) / "ckpt.pt"
    if not p.exists():
        return None
    return int((torch.load(p, map_location="cpu", weights_only=False).get("extra") or {}).get("step", -1))


def status() -> None:
    print(f"{'model':14s} {'training':34s} {'cost runs':>10s}   what it is")
    cr = cost_runs()
    for run, m in MODELS.items():
        step = ckpt_step(run)
        if step is None:
            tr = "not trained"
        elif trained(run):
            tr = f"done (step {step})"
        else:
            tr = f"UNFINISHED at step {step} of {m.steps}: rerun STAGE=train"
        tags = [t for t, c in cr.items() if c["run"] == run]
        print(f"{run:14s} {tr:34s} {sum(have_costs(t) for t in tags):4d}/{len(tags):<4d}   {m.title}")
    root = data_root()
    print("\ngoal heads (contexts x seeds):")
    for c in (1, 2, 3):
        for s in (0, 1, 2):
            n = goal_head_name(c, s)
            print(f"  {n:16s} checkpoint {'yes' if (root / 'runs' / n / 'ckpt.pt').exists() else 'no ':3s} "
                  f"perceived costs {'yes' if (root / 'week4' / f'costs_perceived_{context_pool(c, s)}' / 'summary.json').exists() else 'no'}")
    print("\ninputs from earlier weeks:")
    for rel in ("week3/instances_calib.json", "week3/instances_val.json", "week3/instances_test.json",
                "week3/visual/dino_calib.npz", "week3/visual/dino_test.npz", "week4/labels_val.json",
                "week4/labels_test.json", "week4/baselines/state_act/igsub.json", "week4/exec/oracle_gcact.json",
                "week4/costs_perceived_bank/summary.json", "labels/prauc_results.json",
                "week4/baselines/ig_act/igsub.json", "week4/baselines/ig_dp/igsub.json",
                "week4/baselines/ig_xskill/igsub.json", "week4/baselines/ig_rhyme/igsub.json",
                "week4/baselines/zilot_oracle/igsub.json"):
        print(f"  {'ok     ' if (root / rel).exists() else 'MISSING'} {rel}")


def goal_head_name(contexts: int, seed: int) -> str:
    return f"goal_head_c{contexts}" + (f"_s{seed}" if seed else "")


def context_pool(contexts: int, seed: int) -> str:
    """Pool name of the perceived costs (qap.week4.perceived --pool bank --tag c<n>_s<s>)."""
    return f"bank_c{contexts}_s{seed}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["status", "train-flags", "costs"])
    ap.add_argument("run", nargs="?")
    ap.add_argument("--only", nargs="*", default=None, help="costs: models to include (default: every trained one)")
    a = ap.parse_args()
    if a.what == "status":
        status()
    elif a.what == "train-flags":
        if a.run not in MODELS:
            raise SystemExit(f"unknown model {a.run!r}: one of {' '.join(MODELS)}")
        m = MODELS[a.run]
        print(f"--objective {m.objective} --head {m.head} --ensemble {K} --steps {m.steps} --seed {m.seed} "
              f"--play-frac {m.play_frac} --run-name {a.run}_k{K}")
    else:
        for tag, c in cost_runs().items():
            if (a.only and c["run"] not in a.only) or not trained(c["run"]) or have_costs(tag):
                continue
            print(f"--ckpt {model_dir(c['run']) / 'ckpt.pt'} --k 30 --dmax inf --tag w5_{tag} {c['flags']}".rstrip())


if __name__ == "__main__":
    main()
