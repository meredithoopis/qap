# QAP — Weeks 1–3 run guide

Week 4 (perceived intent, learned executor, baselines, main table) has its own guide:
[WEEK4_RUN_GUIDE.md](WEEK4_RUN_GUIDE.md) (jobs: `qap/scripts/week4.sbatch`, code: `qap/perception/`, `qap/week4/`).

This folder adds the Week 1–3 work from the execution plan, built on top of the
Imitator Game (IG) repo. It does not change any IG file. Everything below is meant to run on
the Linux GPU server, from the repository root.

```
qap/
  common/       task table (built from IG configs), env factory (L0-L3 flags), episode I/O
  state/        object-centric state extractor + gym recorder (contacts -> entry states W_a)
  week1/        inventory, IG Table-11 reference, screening/freeze, shortcut filter, repro check
  collect/      IG planner episodes as states (45-task corpus), robot play generator
  quasimetric/  object-token transformer, IQE / MRN / L2 heads, QRL / TMD / HILP / distill, DINOv2 cosine
  scenes/       IG-Sub graded scenes G0-G4: specs, builder, validate / episodes / planner feasibility
  feasibility/  (state, affordance, goal) triple labelling with the planner, PR-AUC (SoRB protocol)
  policy/       AWR goal-conditioned policy from -d_theta, oracle-goal reaching evaluation
  sap/          SAP solver (layered search, soft labels, margins), test-time graph, conformal tau,
                ORCA and Drop-DTW baselines, 2D grid worlds and the Proposition 6 figure
  intent/       goal head g_phi (invariance + VICReg + predicates), segmentation vs IG phases
  multistep/    IG-Sub multi-step: step bank, graph costs, composed instances, timing
                perturbations, human clips, DINOv2 / VLM chooser, evaluation
  scripts/      Slurm jobs: shortcut.sbatch, collect.sbatch (Week 1), week2.sbatch (Week 2),
                week3.sbatch (Week 3), week4.sbatch (Week 4, see WEEK4_RUN_GUIDE.md);
                smoke_test.sh, check_dataset.py; week1.sh / week2.sh (non-Slurm launchers, unused here)
  data/         frozen deliverables (hypotheses.md now; inventory, frozen task list, splits after Week 1)
  tests/        CPU tests: distance heads, SAP on 2D grids
```

Large outputs go under `$QAP_DATA_ROOT` (default `./qap_runs`, already in `.gitignore`).

---

## 0. Server setup (Week 1, item 1)

```bash
cd The-Imitator-Game
uv sync                      # creates .venv (Python 3.12, from pyproject.toml) and installs everything
source .venv/bin/activate    # repeat in every new shell / tmux pane
which python                 # should print .../The-Imitator-Game/.venv/bin/python
# lerobot patch from the IG README (path computed, the README's python3.11 is wrong for 3.12)
LEROBOT_DIR=$(python -c "import lerobot, os; print(os.path.dirname(lerobot.__file__))")
curl -sSL https://raw.githubusercontent.com/huggingface/lerobot/0e81a275fcdbf03d74f78aa69eaa28c172a9f256/src/lerobot/datasets/lerobot_dataset.py \
  -o "$LEROBOT_DIR/datasets/lerobot_dataset.py"
# Vulkan: see the ManiSkill install docs (needed for any rendering, e.g. --images)

# assets -> ~/.maniskill/data
mkdir -p ~/.maniskill/data
hf download imitator-game/IG-10K-Assets --repo-type dataset --local-dir ~/.maniskill/data
for f in ~/.maniskill/data/*.tar.zst; do tar --use-compress-program=unzstd -xf "$f" -C ~/.maniskill/data; done
rm ~/.maniskill/data/*.tar.zst

# simulated IG-10K (human clips + sim robot episodes) -> demos/
hf download imitator-game/IG-10K-Dataset --repo-type dataset --local-dir demos
# The download is NOT laid out as demos/demo_data + demos/imitator_data (IG README). It gives:
#   demos/imitator_human_v1/       human_H<N>/              <- --human-root (shortcut filter default)
#   demos/imitator_sim_v1_zed2i/   L<k>_TwoRobot<Task>-v1/  <- --sim-root   (shortcut filter default)
#   demos/imitator_robot_v1/, demos/imitator_human_v1_levels/   (not used in Weeks 1-2)
ls demos/imitator_human_v1 | head -3; ls demos/imitator_sim_v1_zed2i | head -3

export PYTHONPATH=$PWD:$PYTHONPATH
export QAP_DATA_ROOT=$PWD/qap_runs

# completeness / layout check of the 50 human + 200 sim datasets (read-only; add --deep to
# compare parquet rows with meta/info.json, --robot for the real-robot folders)
python -m qap.scripts.check_dataset
```

Check the simulator and planner work:

```bash
# first: numpy/scipy must import together (pyproject caps scipy<1.16 because numpy<2)
python -c "import numpy, scipy, scipy.spatial, trimesh; print(numpy.__version__, scipy.__version__)"

# needs a level flag (--L0..--L3) or --traj-name, otherwise two_robot_run hits an unbound
# variable; -o none skips camera rendering. Output goes to a throwaway temp folder only:
#   $TMPCHK/TwoRobotPlaceFoodScale-v1/motionplanning/l0_TwoRobotPlaceFoodScale-v1.{h5,json}
TMPCHK=$(mktemp -d /tmp/ig_check.XXXXXX)
python -m mani_skill.examples.motionplanning.dual.two_robot_run -e TwoRobotPlaceFoodScale-v1 -n 1 --only-count-success --L0 -o none --record-dir "$TMPCHK"
ls -lh "$TMPCHK"/TwoRobotPlaceFoodScale-v1/motionplanning/
rm -rf "$TMPCHK"
```

### Smoke test (strongly recommended before the big jobs)

Runs every QAP stage on one task with tiny sizes, in a separate output folder
(`qap_runs_smoke`). It takes about 15–30 minutes. Any API mismatch with your installed
ManiSkill/SAPIEN shows up here, not after hours of collection.

```bash
bash qap/scripts/smoke_test.sh              # TASK=PlaceFoodScale by default
```

---

## Week 1

### 1.1 Task inventory

There are two parts. The static part needs no simulator. The runtime part instantiates every
scene once.

```bash
python -m qap.week1.inventory                                  # -> qap/data/task_inventory.{csv,md}
python -m qap.week1.runtime_inventory --procs 32               # all 50 tasks x L0-L3, CPU
python -m qap.week1.inventory --runtime $QAP_DATA_ROOT/inventory/runtime_inventory.json
```

For each task the inventory gives: demonstrated object, L3 substitute, role, motion primitive
at L0 vs L3, motion/grasp change, intent preserved, reversibility, substitute assets, substitute
coverage in other tasks (by asset id statically and by category at runtime), predicate
availability (evaluate() keys at L0/L3), IG Table-11 success, corpus membership.

The curated columns are in `qap/week1/inventory_spec.py`. I wrote them from the L0/L3 task
descriptions in `task_desc/sim_desc.json` and from the env sources. Please review them once.

**Review the object categories once.** `runtime_inventory` writes
`qap/data/category_overrides.draft.json` with an automatic category for every actor name. Some
IG actor names say nothing about the object (`food`, `cube`, `fruit_a`, numeric PartNet ids), and
these are listed under `_review_needed`. Fix them, save the file as
`qap/data/category_overrides.json`, and re-run `runtime_inventory`. The second run regenerates
`qap/data/category_vocab.json` (the frozen category ids) from the reviewed names. Do this
**before** collecting data. Episodes store category *names*, so you can rebuild the vocabulary
later, but freezing it early is cleaner.

### 1.2 Screening rule, frozen task list, splits, hypotheses

```bash
python -m qap.week1.screen_tasks --dry-run     # inspect
python -m qap.week1.screen_tasks               # writes qap/data/frozen_tasks.json + qap/data/splits.json
```

The plan's rule is: retain an L3 task if its primitive changes and IG's per-task L3 success is
below L0. The script applies it as four checks. Every exclusion is logged with its reason.

- R1: the motion primitive changes (a pure grasp change does not count, `--count-grasp-change` to include it)
- R2: mean(DP, ACT) success at L0 − at L3 is at least 10 points (`--min-gap`). One episode out
  of ten is 10 points, so a 5-point gap is noise.
- R3: the L3 variant keeps the demonstrated intent (`--no-intent-check` to disable)
- R4: an L3 env exists

With the defaults the expected result is **13 tasks**, inside the 10–15 target:

| task | L0 → L3 primitive | reversibility | IG mean L0 → L3 |
|---|---|---|---|
| PlaceBookBookcase | insert upright → unblock + place in box | reversible | 100 → 60 |
| PlaceClothBasket | drop in basket → unblock + insert in box | reversible | 100 → 50 |
| PlaceMagazineFolder | open folder + insert → stack | reversible | 90 → 70 |
| PlaceCommodityRack | place on shelf → hang on rack | reversible | 70 → 15 |
| PlacePlateRack | insert in rack → stack bowl on plate | reversible | 95 → 80 |
| PourKetchupFries | squeeze bottle → press pump | irreversible | 75 → 45 |
| TransFood | scoop with spoon → pour bowl | irreversible | 55 → 25 |
| PlaceFoodScale | place on scale → pan + counterweight | reversible | 50 → 0 |
| ScanPillBottle | handheld scanner → bring to desk scanner | event | 95 → 5 |
| PlacePillBox | drop pill → tip bottle to dispense | irreversible | 90 → 50 |
| PutCubeOnScale | place on scale → pan + counterweight | reversible | 100 → 65 |
| OpenLiquidCap | unscrew → lift lid | reversible | 75 → 25 |
| PutBox | hinged lid → sliding lid | reversible | 100 → 55 |

Near misses: ScanMilkBox and PlaceMugRack (5-point gap) and PressStapler (intent changes at
L3, stapling → filing).

The split is by task, and I wrote it out by hand in `screen_tasks.PROPOSED_SPLIT` so you can
review it:

- **test**: PourKetchupFries, PlacePillBox, ScanPillBottle, PlaceFoodScale, PlaceBookBookcase.
  Two irreversible tasks are here for H3.
- **calibration**: TransFood, PutBox, PlaceMagazineFolder. Used only for τ (conformal) and λ.
- **train**: PlaceClothBasket, PlaceCommodityRack, PlacePlateRack, PutCubeOnScale, OpenLiquidCap.

If you change a rule flag and the retained set changes, the script falls back to a
deterministic stratified split.

Both files carry a hash. After they are written the script refuses to overwrite them
(`--force` only before anything has been evaluated). H1–H5 and the ablation predictions are in
`qap/data/hypotheses.md`.

The per-task IG numbers come from Table 11 (Appendix H, page 32) of arXiv:2608.22301. I
transcribed them into `qap/week1/ig_reference.py`. Every row's mean matches the paper's Mean
column, and the row alignment agrees with the paper's own narrative. Spot-check a few rows
against the PDF before freezing.

### Running on the cluster

The long Week-1 jobs run as Slurm batch jobs (no `nohup`), submitted from the repository root.
The QOS allows one running job per user, and a 32-CPU job is refused (`QOSMaxCpuPerJobLimit`),
so the jobs below use 16 CPUs and run one after another. Check the node first:

```bash
squeue -u $USER
scontrol show node worker-0 | grep -E "Gres|AllocTRES"     # free CPUs / GPUs
```

### 1.3 Shortcut filter (DP on L0–L2 per retained task)

```bash
python -m qap.week1.shortcut_filter prepare                    # tasks.txt + per-task scripts (seconds)
# one array task per line of tasks.txt (test -> calibration -> train); %1 = one at a time
sbatch --array=1-8%1 --cpus-per-task=16 --mem=64G --time=0 --nodelist=worker-0 qap/scripts/shortcut.sbatch
# logs: shortcut_<job>_<i>.out ; when all array tasks have finished:
python -m qap.week1.shortcut_filter summarize                  # KEEP if DP L3 success < 50%
python -m qap.week1.screen_tasks --apply-shortcut-results $QAP_DATA_ROOT/shortcut/summary.json --allow-missing-train
```

- `--array=1-8` covers the 8 held-out tasks (5 test + 3 calibration). The 5 train tasks
  (lines 9–13) are optional: `--array=9-13%1` runs them. `--allow-missing-train` keeps
  unevaluated train tasks and records them as `not_evaluated`.
- Each task takes about 1–1.5 h on one H100 (≈50 min training at 100 epochs, then L0 + L3
  evaluation), so the 8 held-out tasks take roughly 8–12 h in sequence.
- Resumable: a task with `final_model.pt` skips training, and a killed task resumes from its
  newest epoch checkpoint. Delete `$QAP_DATA_ROOT/shortcut/runs` to start over.
- Each task has its own DINOv2 feature cache (`$QAP_DATA_ROOT/shortcut/te_cache/<task>`); a
  shared cache causes `CachedFrozenBackbone Cache miss` on the second task.

This uses the IG DP trainer/evaluator unchanged: video-only, DINOv2, the same flags as
`exp_scripts/diffusion_policy`. Training data per task is L0–L2 × 50 episodes, and evaluation
covers L0 (sanity) and L3. Evaluation renders with `--shader default`; IG's own runs use
`rt-fast`, which needs the OptiX denoiser and fails on drivers without `libnvoptix`
(`prepare --shader rt-fast` restores it). IG trains C45 for 10 epochs (about 80k steps); one
task's L0–L2 corpus is much smaller, so the default here is 100 epochs (`--epochs`). The filter
can only *remove* tasks. Apply its results before any QAP evaluation.

### 1.4 Robot data as object-centric states

The released IG-10K LeRobot files hold images, joint states and actions only, with no object
poses. So the 45-task corpus is re-generated with IG's own planner solutions while the new
extractor records the states:

```bash
sbatch -J qap_mp --export=ALL,WHAT=mp --cpus-per-task=16 --mem=64G --gres=gpu:1 qap/scripts/collect.sbatch
grep '^{' qap_mp_<jobid>.out | tail -3          # progress: one JSON line per finished scene
grep -c '^{' qap_mp_<jobid>.out                 # 172 when done
```

- This is 45 tasks × 4 levels × 50 successful episodes (172 scenes after the held-out
  exclusion), 15 simulator processes. Reference run: 96 min, ≈2.95M transitions, 394 MB.
- SAPIEN creates a Vulkan renderer even without images, so this job asked for a GPU. Without
  one it fails with `vk::createInstanceUnique: ErrorIncompatibleDriver`; when no GPU is free,
  use the CPU-only form shown in 1.5.
- Failed planner attempts are kept too, because they are valid robot transitions
  (`--no-failures` to drop them).
- It is resumable: resubmit the same command and seeds whose episode exists are skipped.
- **Held-out policy:** L3 scenes of calibration and test tasks are *not* collected (and graded
  G2–G4 scenes of those tasks are filtered out of training), so substitute connectivity of
  held-out tasks never enters d_θ. Use `--include-heldout` to change this.
- Benign log lines: `screw plan failed`, `env.agent ... deprecated`, `pynvml ... deprecated`.

### 1.5 Robot play (∼1M transitions)

CPU-only: `QAP_RENDER_BACKEND=none` disables the renderer and `--gres=none` overrides the
script's GPU request, so it starts even when every GPU is allocated.

```bash
sbatch -J qap_play --export=ALL,WHAT=play,QAP_RENDER_BACKEND=none --cpus-per-task=16 --mem=64G --gres=none qap/scripts/collect.sbatch
grep '^{' qap_play_<jobid>.out | tail -3        # progress: one JSON line per batch of 10 episodes
python -m qap.collect.play --count              # transitions saved so far
grep '^{' qap_play_<jobid>.out | grep -c fatal  # should be 0
```

Each play episode resets a random IG scene (any of the 50 tasks, L0–L3, same held-out
exclusion). It then runs 3–8 random primitives through the IG motion planner with the nearer
arm: pick, place, place-on-another-object, tilt (pour-like), push, press, drag an articulated
part, random reach, home. Reference run: 46 min, ≈1.5M transitions (all 400 batches finish, so
the total overshoots the 1M target). Resubmit the same command to top up.

The log is full of planner warnings (`Fail to parametrize path`, `The path is not controllable`,
`controllable set ... can't be computed`, `TOPP failed in screw planning`). They mean a random
target was unreachable and that action was skipped; they are expected. What matters is
`"errors": 0` and no `"fatal"` in the JSON lines.

**Week-1 deliverables:**

- `qap/data/frozen_tasks.json`
- `qap/data/splits.json`
- `qap/data/hypotheses.md`
- `qap/data/task_inventory.{csv,md}`
- the state extractor (`qap/state/`)
- `qap/data/category_vocab.json`

Commit these after the freeze.

---

## Week 2

Week 2 builds the learned distance d_θ that QAP uses to price "can this object still get us to
the goal?", and checks it twice before Week 3:

- **PR-AUC go/no-go:** d_θ predicts planner-certified feasibility better than DINOv2 visual cosine.
- **Goal-reaching go/no-go:** a policy driven by d_θ reaches the oracle object in most trials.

Every stage is one Slurm job of `qap/scripts/week2.sbatch` (16 CPUs, 96G; 1 GPU unless
`--gres=none`). With one running job per user they run strictly one after another, in the order
below. Each job's log is `<job-name>_<jobid>.out`. Times are from our run (15 simulator
processes, one GPU on worker-0) where measured.

| # | Stage | Job | GPU | Needs | Time |
|---|---|---|---|---|---|
| 0 | apply shortcut results | login node | – | Week 1 | seconds |
| 1 | validate graded scenes | `STAGE=validate` | yes¹ | 0 | 14 min |
| 2 | graded episodes + planner feasibility | `STAGE=graded` | yes¹ | 1 (checked) | 2.5–3.5 h (est.) |
| 3 | feasibility triples (+ images) | `STAGE=labels` | yes | 1 | 113 min |
| 4 | train QRL (main distance) | `STAGE=train,RUN=qrl_iqe` | yes | 2 | 200k steps (time not recorded) |
| 5 | train TMD (rival for selection) | `STAGE=train,RUN=tmd_iqe` | yes | 2 | ~25 h to 140k steps (0.64 s/step), stopped there |
| 6 | PR-AUC + select QRL vs TMD | `STAGE=prauc` | yes | 3, 4, 5 | ~10 min |
| 7 | *optional* MRN / HILP variants (not run) | `STAGE=train,RUN=qrl_mrn` / `hilp_l2` | yes | 2 | – |
| 8 | policy extraction (AWR) | `STAGE=awr,DIST=tmd_iqe` | yes | 6 | 517 min |
| 9 | oracle-goal reaching | `STAGE=goal` | yes¹ | 8 | – |

¹ These stages simulate on the CPU, but are submitted with a GPU so SAPIEN's renderer starts
(`QAP_RENDER_BACKEND=` keeps the CPU-only switch off even if your shell has it set).

Why this order: the graded scenes (1–2) are the yardstick for everything after them, and their
episodes are added to training, so they come first. The labels (3) need only the scenes. Only
QRL and TMD are needed for the go/no-go (6), so it runs before spending GPU time on the
comparison-only variants (7). AWR (8) uses whichever distance stage 6 selects.

To queue a stage behind the running one without watching, add
`--dependency=afterok:<previous jobid>` to `sbatch`. Do not chain past stage 1 or stage 6:
both need you to read a result first.

### 0. Apply the shortcut-filter results (login node)

```bash
python -m qap.week1.screen_tasks --apply-shortcut-results $QAP_DATA_ROOT/shortcut/summary.json --allow-missing-train
```

Every Week 2 stage reads `retained_after_shortcut` from `qap/data/frozen_tasks.json`; the job
prints a warning if this has not been done. All 8 evaluated tasks passed, so the 13 tasks stay.

### 1. Validate the graded scenes G0–G4 (CPU)

```bash
sbatch -J w2_validate --export=ALL,STAGE=validate,QAP_RENDER_BACKEND= qap/scripts/week2.sbatch
```

Each retained task is built at five difficulty grades, from "copy the demo" to "abstain":

| Grade | Scene | Solver | Correct decision |
|---|---|---|---|
| G0 | IG L0 | L0 | C (copy) |
| G1 | IG L2 (new instance) | L0 | C |
| G2 | L0 with an asset swap | L0 | S (substitute) |
| G3 | IG L3 | L3 | S |
| G4 | IG L3 with the substitute parked out of reach | L3 | A (abstain) |

No task file is edited. G2 patches the loader calls of the task module, and G4 parks actors
after every reset (it resolves `@l3_only` from `runtime_inventory.json`).

G2 exists only where the assets allow a different category with the same affordance.
`qap/scenes/graded_specs.py` keeps 2 swaps after validation; the other 11 tasks have no G2:

- PlaceClothBasket: basket → plastic box (5/5)
- PlaceCommodityRack: shelf → tray (5/5)
- dropped: PourKetchupFries squeeze → spray bottle (0/5), TransFood spoon → spatula (0/5),
  PlacePillBox box → bowl (asset does not build)

G4 normally hides the actors present at L3 but not at L0 (`@l3_only`). For TransFood,
ScanPillBottle and PlacePillBox the names coincide, so `G4_HIDE` names the task attribute
instead (`attr:bowl_src`, `attr:scanner`, `attr:pill`). G4 trials never succeed and run into the
per-trial limit, which `week2.sbatch` sets to 120 s (`QAP_TRIAL_TIMEOUT`).

Run graded stages **with a GPU** (omit `--gres=none`): the CPU-only renderer switch has not
built an IG scene successfully yet.

`validate` runs 5 trials per (task, grade) and writes `$QAP_DATA_ROOT/graded/validation.json`.
**Read the table before stage 2:** G0–G3 should mostly succeed and G4 must fail. Remove or fix
G2 entries that do not build or never succeed, then re-validate.

### 2. Graded episodes and planner feasibility (CPU)

```bash
sbatch -J w2_graded --export=ALL,STAGE=graded,QAP_RENDER_BACKEND= qap/scripts/week2.sbatch
```

- `episodes`: 50 robot episodes per (task, grade) →
  `$QAP_DATA_ROOT/episodes/graded/<task>/<grade>/`. They show the distance what substitution
  looks like (G2/G3). G2–G4 of calibration and test tasks are filtered out of training.
- `feasibility`: 10 planner trials per (task, grade, step, affordance ∈ {copy, substitute}) →
  `$QAP_DATA_ROOT/labels/planner_feasibility.json`, with the ground-truth label C/S/A and
  status `n/a` when a solver cannot run in that scene at all.
- Not resumable: before re-running, delete `$QAP_DATA_ROOT/episodes/graded` (otherwise the
  episodes are added twice).

### 3. Feasibility triples for PR-AUC (GPU)

```bash
sbatch -J w2_labels --export=ALL,STAGE=labels qap/scripts/week2.sbatch
```

Test cases (s, a, g) certified by the IG planner, 20 seeds per (task, grade) starting at seed
5000 (disjoint from every training seed). Four sources:

- `planner`: reset → solver. `w` is the first gripper-contact onset, `g` the final state.
  Successes are positives.
- `planner_mid`: the solver restarted from a restored mid-episode state.
- `reverse_irr`: g → s after a latched irreversible event. Label 0.
- `g4_vs_g3`: a G4 start with the G3 goal of the same seed. Label 0.

`--images` stores 224×224 zed2i frames for the DINOv2 baseline, so this stage needs the
renderer and therefore a GPU. Output: `$QAP_DATA_ROOT/labels/triples/`.

### 4–5. Train the distance d_θ: QRL, then TMD (GPU)

```bash
sbatch -J w2_qrl --export=ALL,STAGE=train,RUN=qrl_iqe qap/scripts/week2.sbatch
# after QRL has finished:
sbatch -J w2_tmd --export=ALL,STAGE=train,RUN=tmd_iqe qap/scripts/week2.sbatch
# TMD had plateaued (nce_acc ~0.96) and was stopped just after step 140000; ckpt.pt is the
# step-140k checkpoint (saved every 10k):
scancel <tmd_jobid>
```

Progress and expected end, from the training log (every 200 steps):

```bash
tail -1 qap_runs/runs/qrl_iqe_k5/log.jsonl | python3 -c "import json,sys,datetime as d; r=json.loads(sys.stdin.read()); s=r['sec']/r['step']; left=(200000-r['step'])*s; print(f\"step {r['step']}/200000, {1000*s:.0f} ms/step, {left/3600:.1f} h left, ends ~{d.datetime.now()+d.timedelta(seconds=left):%a %H:%M}\")"
```

- **Data:** robot data only: `episodes/mp` + `episodes/play` + `episodes/graded`, held-out
  scenes excluded.
- **Encoder:** CLS + 2 robot tokens + ≤16 object tokens (pose, half extents, 14 discrete
  flags, category embedding) + 1 latched event token. 4 pre-LN layers, d = 256. Head: IQE
  (64 × 32 components).
- **Units:** frame skip 5 (one unit of distance is 5 control steps). QRL constraint:
  E[relu(d(s,s') − 1)²] ≤ ε² (ε = 0.25). Objective: −softplus(200 − d) with β = 0.01; tune
  `--softplus-offset` if distances saturate.
- **Ensemble:** 5 members trained in lockstep on shared batches. Pessimistic price = mean + 1·std.
- **Length:** 200k steps at batch 512. Since Week 5, training resumes: resubmit the same command and it
  continues from `state.pt` (saved every 10k steps). Runs from before that have no `state.pt`; they are
  never overwritten unless `--overwrite` is given.
- **Output:** `$QAP_DATA_ROOT/runs/<run>_k5/{ckpt.pt,log.jsonl,config.json}`.
- **TMD:** `objectives.TMD` is a state-only port of `impls/agents/tmd.py` (tmd-release):
  InfoNCE with logits −d/√dim, softmax over states per goal, and the LINEX backup
  γ·e^{d−d'} − d (linear above t = 3, diagonal mix 0.5, ζ = 0.05). Its distances are in units
  of −log γ ≈ 0.0202 per transition (QRL: 1); the checkpoint stores this as `step_cost`.

### 6. PR-AUC and the first go/no-go (GPU)

```bash
sbatch -J w2_prauc --export=ALL,STAGE=prauc qap/scripts/week2.sbatch
```

Scores every trained distance (whichever `runs/*_k5/ckpt.pt` exist) and the DINOv2 visual
cosine on the triples. The score is −[d(s,w) + d(w,g)] with the pessimistic price. It reports
PR-AUC and ROC-AUC with bootstrap CIs by split, grade, source and reversibility, and writes
`$QAP_DATA_ROOT/labels/prauc_results.json`.

- **Selection:** QRL vs TMD on the calibration split → `summary.selection.chosen`.
- **Go/no-go:** the 95% CI of PR-AUC(selected) − PR-AUC(visual cosine) must exclude 0 on the
  calibration and test triples that have both images (`planner_mid` triples have no start
  image, so visual cosine is not comparable there).
- **Our result:** TMD selected (calibration 0.85 vs QRL 0.75); go/no-go passed, TMD 0.94 vs
  visual cosine 0.53 on 822 triples, difference CI [0.37, 0.45].
- **If it fails**, train the distillation fallback and re-run this stage:
  `sbatch -J w2_distill --export=ALL,STAGE=train,RUN=distill_iqe qap/scripts/week2.sbatch`
  (trains on `episodes/mp` + `episodes/graded`).

### 7. Optional: comparison variants (GPU, not run)

```bash
sbatch -J w2_mrn  --export=ALL,STAGE=train,RUN=qrl_mrn qap/scripts/week2.sbatch
sbatch -J w2_hilp --export=ALL,STAGE=train,RUN=hilp_l2 qap/scripts/week2.sbatch
```

Same encoder with a different head (MRN) or objective (HILP), for the comparison table only.
Re-run stage 6 afterwards to add them to `prauc_results.json`.

### 8. Policy extraction with AWR (GPU)

```bash
sbatch -J w2_awr --export=ALL,STAGE=awr,DIST=tmd_iqe qap/scripts/week2.sbatch    # TMD was selected in stage 6
grep "units per transition" w2_awr_<jobid>.out                                    # must say 0.0202 for TMD
```

A = (d(s_t, g) − d(s_{t+k}, g)) / step_cost − 1 and weight = min(e^{βA}, 100). Hindsight goals are future
states of the same episode, plus 10% random goals. The policy predicts joint deltas and the
gripper command for both arms. 200k steps at batch 1024 → `$QAP_DATA_ROOT/runs/awr_main/policy.pt`.

### 9. Oracle-goal reaching, the second go/no-go (GPU renderer)

```bash
# queued behind the running AWR job; starts when it succeeds
sbatch -J w2_goal --dependency=afterok:<awr_jobid> --export=ALL,STAGE=goal,QAP_RENDER_BACKEND= qap/scripts/week2.sbatch
```

For each task × {G0, G1, G3} × 10 seeds (from 9000), the planner first solves the seed once to
get the oracle entry state w (first contact) and goal g. The policy then starts from the same
initial state with w as its subgoal, then g. Output:
`$QAP_DATA_ROOT/labels/goal_reaching_awr_main.json`.

**Go/no-go:** `summary.go_no_go_majority`: `reach_w` above 0.5 (a majority of trials touch the
oracle object). `reach_g` (task success) is reported as well.

**Our result:** passed, `reach_w` 0.76 over 379 trials (G0 0.82, G1 0.86, G3 0.59), but
`reach_g` only 0.04: the policy reaches the right object yet rarely completes the task, so
Week 3 uses the planner as the executor.

---

## Week 3

Week 3 turns the distance into labels. SAP decides for every demonstrated step whether the
robot copies it (C), substitutes another object (S) or abstains (A). Week 3 then runs the first
end-to-end pipeline: oracle intent + SAP + the planner as executor. It also trains the goal head
g_φ that Week 4 needs to read intent from human video.

- **Go/no-go:** label macro-F1 on the multi-step validation split clearly above Drop-DTW
  (percentile drops) and the VLM chooser. "Clearly" means the 95% CI of the paired difference
  excludes 0, for both `sap` and `sap_xgoal` (stage 6 explains why). If it fails, read the
  margin table (Theorem 4) before changing anything.

Every stage is one Slurm job of `qap/scripts/week3.sbatch` (16 CPUs, 96G, 1 GPU). They run one
after another in the order below; the goal head (7) does not depend on the others and can go
anywhere in the queue. Times are estimates until we have run them.

| # | Stage | Job | GPU | Needs | Time (est.) |
|---|---|---|---|---|---|
| 0 | download Qwen2.5-VL-7B | login node | – | – | ~10 min |
| 1 | SAP unit tests + Prop. 6 figure | `STAGE=tests` | no¹ | – | < 5 min |
| 2 | step bank (attempt + play + image per scene) | `STAGE=stepbank` | yes² | Week 2 stage 1 | 2 h 20 min (measured) |
| 3 | test-time graphs and reach costs | `STAGE=costs` | yes | 2, Week 2 stage 5 | 2 min (measured) |
| 4 | compose multi-step instances | `STAGE=compose` | no¹ | 2 | < 1 min |
| 5 | DINOv2 features + VLM chooser | `STAGE=visual` | yes | 0, 4 | 78 min (measured, first run) |
| 6 | evaluation + go/no-go | `STAGE=eval` | no¹ | 3, 4 (5 for the baselines) | < 1 min (measured) |
| 6b | graph sweep (costs + eval per setting) | `STAGE=sweep` | yes | 2, 4, 5 | ~15 min |
| 7 | goal head g_φ + segmentation | `STAGE=goalhead` | yes | Week 1 corpus | 9 min (measured); rerun with the saved checkpoint ~3 min |

¹ CPU work. The script still asks for a GPU because of the shared `#SBATCH` header; add
`--gres=none` to `sbatch` if a GPU is hard to get.
² The planner runs on the CPU (15 processes); the GPU is for the renderer, which takes the
reset-state images.

Chain 2 → 3 → 4 → 5 → 6 with `--dependency=afterok:<previous jobid>` if you want, but read the
step-bank summary (end of stage 2's log) before stage 3.

### 0. Download the VLM (login node)

```bash
source .venv/bin/activate
python -c "import transformers; print(transformers.__version__)"     # needs >= 4.49 for Qwen2.5-VL
pip install -U "transformers>=4.49" accelerate                        # only if older
huggingface-cli download Qwen/Qwen2.5-VL-7B-Instruct                   # ~16 GB into ~/.cache/huggingface
```

Compute nodes may have no internet. The job reads the model from the Hugging Face cache. If
your cache is not in `~/.cache/huggingface`, export `HF_HOME` before `sbatch`. DINOv2 comes from
the `torch.hub` cache that Week 2 stage 6 already filled.

### 1. SAP unit tests and the Proposition 6 figure

```bash
sbatch -J w3_tests --export=ALL,STAGE=tests qap/scripts/week3.sbatch
```

`qap/tests/test_sap.py` checks SAP on 2D grid worlds. Distances there are exact (BFS), and
one-way doors make them asymmetric.

- The layered DP, Dijkstra on the product graph and brute-force enumeration give the same cost
  on 40 random problems with walls, one-way doors, consumables and scene cuts.
- λ moves a step from S to C, and a low τ moves it to A.
- A capacity-1 affordance shared by two steps is realised once.
- The soft forward–backward posteriors equal exhaustive path enumeration, and become the hard
  labels as ε → 0.
- Theorem 4 margins on a hand-checked example, and the conformal quantile level.
- Drop-DTW drops an unmatched frame.
- ORCA's coverage collapses after a missing step, while SAP labels the same scene C, A, C.

The figure goes to `$QAP_DATA_ROOT/week3/figures/prop6_orca_collapse.{png,pdf,json}`. All tests
must pass (`N passed` in the log). If pytest is missing: `pip install pytest`.

### 2. Step bank (GPU renderer)

```bash
sbatch -J w3_bank --export=ALL,STAGE=stepbank qap/scripts/week3.sbatch
```

One robot scene per (task, grade, seed), recorded once and reused by every method:

- **Scope:** the 8 calibration and test tasks, every grade G0–G4 that `graded_specs.py` defines
  (these tasks have no G2), seeds 7000–7023.
- **Attempt:** the scene's IG planner, run once from the reset state, outcome-blind. Its success
  is the ground-truth certificate (C for G0/G1, S for G2/G3, otherwise A). It is also the
  executor's outcome.
- **Play:** 2 scripted play episodes of ≤ 600 steps from the same reset state. This is the
  exploration budget of the test-time graph.
- **Image:** the zed2i image of the reset state, for DINOv2 and the VLM.
- **Output:** `$QAP_DATA_ROOT/week3/stepbank/<task>/<grade>/s<seed>.{npz,json}`. The npz holds
  play states every 5 frames, the reset state, the contact-onset (entry) states and the success
  states. The attempt's other frames are not kept as graph nodes, because they would hand the
  graph the planner's own path.

Resumable: scenes already on disk in the current format are skipped. Scenes saved before the
`entry_objidx` fix (their `entry_obj` held object indices instead of the entry object states, which
crashed stage 3) are redone in place. The last log line sums scenes, planner successes
and errors. G4 should have 0 successes; G0, G1 and G3 should look like Week 2's `validate`.

### 3. Test-time graphs and reach costs (GPU)

```bash
sbatch -J w3_costs --export=ALL,STAGE=costs qap/scripts/week3.sbatch    # DIST=tmd_iqe, the Week 2 choice
grep "units per transition" w3_costs_<jobid>.out                         # must say 0.0202 for TMD
```

For every scene, the graph has these nodes:

- **Start:** the reset state s0.
- **Entry states W:** attempt and play states at the first contact with the affordance object.
  The object index is the most common one over the grade's successful attempts. For G4, W is
  imported from the G3 scene of the same seed, because the substitute is parked out of reach.
- **Goal set G (oracle intent):** success states of the same task and seed at every grade.
- **Play states:** sampled until there are at most 1,200 nodes.

Edges and outputs:

- **Edges:** pessimistic d_θ (mean + 1 std over the 5 members, in transitions). Each node keeps
  its 30 nearest out- and in-neighbours, with no distance cutoff (`--k 30 --dmax inf`). This
  setting came from the graph sweep (6b): k = 10 with D_max at the 25% quantile, the first
  default, connected only 26% of the feasible calibration scenes; k = 30 without a cutoff
  connects 97%.
- **Distances among [s0, W, G]:** graph shortest paths (`knn`) or d_θ itself (`direct`), each with
  the pessimistic and the mean-only price.
- **Output:** `$QAP_DATA_ROOT/week3/costs/<task>/<grade>/s<seed>.npz` (with `--tag T`:
  `week3/costs_<T>/`, used by the sweep in 6b).
- **Connectivity:** per task and grade, the log prints on how many feasible scenes the kNN
  graph has a path s0 → W, W → G and s0 → W → G. If the last count is far below the number of
  scenes, SAP will drop those steps (τ becomes infinite in stage 6); the first two counts say
  which hop breaks.

Resumable; `--overwrite` recomputes.

### 4. Compose multi-step instances (CPU)

```bash
sbatch -J w3_compose --export=ALL,STAGE=compose qap/scripts/week3.sbatch
```

Each instance chains 3–4 steps. Each step is a human clip of one task, executed in that task's
robot scene, with a scene cut between steps.

- **Substitutions:** 0, 1 or 2 substituted steps (balanced), at random positions. Substituted
  steps take G2/G3/G4; the others take G0/G1.
- **Consumables:** at least a third of the instances repeat a consumable task (TransFood,
  PourKetchupFries, PlacePillBox). Both occurrences share one affordance with capacity 1.
- **Timing:** half of the instances perturb each clip's timing with factors 0.5, 1 or 2 on three
  random segments.
- **Splits:**

  | File | Tasks | Seeds | Used for |
  |---|---|---|---|
  | `instances_calib.json` | calibration tasks | 7000–7011 | τ; tuning the baselines |
  | `instances_val.json` | calibration tasks | 7012–7023 | go/no-go |
  | `instances_test.json` | test tasks | all | reported |

The log prints label, grade, n_sub, consumable and timing counts per split. Expect fewer S than
C, because these tasks have no G2.

### 5. DINOv2 features and the VLM chooser (GPU)

```bash
sbatch -J w3_visual --export=ALL,STAGE=visual qap/scripts/week3.sbatch
```

- **DINOv2:** CLS features of the human frames and of every robot reset image. Human frames
  are sampled at 1 per perturbed second, so slowed segments give more frames. Output:
  `week3/visual/dino_<split>.npz`.
- **VLM chooser (Qwen2.5-VL-7B-Instruct):** one query per instance. For each step it sees 4 key
  frames of the human clip, the robot scene image, the objects within reach (parked objects
  excluded), the human's goal sentence and the object the human used. It answers
  copy / substitute / abstain per step, and is told when two steps need the same single-use
  item. Output: `week3/visual/vlm_<split>.json` (answers and raw text). Resumable.
- Human clips come from `$QAP_HUMAN_ROOT` (default `demos/imitator_human_v1`).

### 6. Evaluation and the go/no-go (CPU)

```bash
sbatch -J w3_eval --export=ALL,STAGE=eval qap/scripts/week3.sbatch
```

τ is the conformal quantile (α = 0.1) of the reach costs of feasible calibration scenes
(Proposition 8). Drop-DTW's drop percentile and `sap_tau_tuned`'s threshold are tuned for
macro-F1 on `calib`. All methods get oracle intent.

| Method | What it is |
|---|---|
| `sap` | QAP: kNN graph, pessimistic d_θ, conformal τ, capacities |
| `sap_direct` / `sap_mean` / `sap_nocap` | no graph / no std term / no capacity bookkeeping |
| `sap_xgoal` | goal nodes only from the other grades of the layout (leak check, see below) |
| `sap_direct_xgoal` | `sap_direct` with the same leak check |
| `sap_tau_tuned` | τ tuned for accuracy instead of conformal |
| `orca` | ordered coverage, no drops: every step realised |
| `dropdtw` | Drop-DTW, human frames vs robot images, DINOv2 cosine, percentile drops |
| `vlm_scene` | the Qwen2.5-VL chooser's realise / abstain answers; a realised step takes the scene's category |
| `vlm` | the chooser's own copy / substitute / abstain (diagnostic) |

Each scene offers one affordance for its step, so every method except raw `vlm` gets C vs S
from the scene and can only be wrong on realise vs drop. Raw `vlm` can also pick the wrong one
of C / S, so comparing SAP with it would partly measure the setup. The go/no-go therefore uses
`vlm_scene`, and every method is also scored on the binary realise-vs-abstain decision
(`realise_f1`, the `realF1` column).

Output: `$QAP_DATA_ROOT/week3/eval/results_{val,test}.json` and `summary.json`. The log prints
one table per split (macro-F1 with 95% CI, realise-vs-abstain F1, accuracy, then the executor
columns), followed by one go/no-go line per comparison.

- **Go/no-go:** `go_no_go.go` is true when the 95% CI of macro-F1(m) − macro-F1(b) is above 0
  for all four pairs of the primary family: m ∈ {main, its xgoal}, b ∈ {`dropdtw`, `vlm_scene`}.
  - Families: graph = {`sap`, `sap_xgoal`} (pre-registered) and direct = {`sap_direct`,
    `sap_direct_xgoal`}. The primary family is the one whose main variant scores higher on
    **val** (ties: graph), and the same family is used on test. The log prints
    `primary family chosen on val` and `go by family`. Picking direct is a post-hoc choice made
    on val only; report it as such (`summary.json`: `primary`, `primary_chosen_on`).
  - Requiring `sap_xgoal` means a go cannot come only from goal nodes left by the scene's own
    planner attempt (the leak described at the end of this section).
  - The realise-vs-abstain difference is printed in brackets on each line, for information.
  - `sap_vs_vlm_raw` is printed as a diagnostic and does not count.
  - A missing baseline (no `visual` output) makes the result `GO = False` and is listed as missing.
- **Reading `sap` vs `sap_xgoal`:** close means the result holds. If `sap_xgoal` is much worse,
  SAP's score comes mostly from the leak. If only `sap_xgoal` fails, look at
  `breakdown.grade.G3` first: without its own goal nodes, G3 has no goal state that contains
  the substitute.
- **If it fails:** read `margin_bins`. Theorem 4 says errors should sit in the lowest-margin
  bins. If they do, the distance or τ is the problem (compare `sap_direct`, `sap_mean`,
  `sap_tau_tuned`). If errors are spread over large margins, the costs themselves are wrong for
  those grades (see `breakdown.grade`).
- **Executor:** each realised step is executed by the scene's planner (the recorded attempt), and
  a consumed item cannot be used twice. `intents_achieved` is the share of feasible steps
  achieved; `wasted_attempts` is the share of realised steps whose planner failed.
  `false_abstention` is the share of feasible steps dropped, and should be ≤ α = 0.1.
  `faithfulness` is the share of C steps done with the demonstrated object.
- **Also reported:** `risk_coverage` of the soft posteriors (ε = 2 transitions), `lambda_sweep`
  (λ ∈ {0, 1, 2, 5, 10}), and `orca_coverage`, which shows Proposition 6 on real costs:
  coverage after an infeasible step against instances without one.

### 6b. Graph sweep (GPU, after a failed graph go/no-go)

```bash
sbatch -J w3_sweep --export=ALL,STAGE=sweep qap/scripts/week3.sbatch
grep -E "^===|graph paths|tau\[sap|primary family|GO \(" w3_sweep_<jobid>.out
```

The first run (k = 10, D_max = 25% quantile) connected only 26% of the feasible calibration
scenes, so τ was infinite and `sap` dropped almost every step. The first sweep chose k = 30 with
no cutoff on val (97% connected, val macro-F1 0.929), which is now the stage 3 default; the
default `SWEEP` re-checks the smaller settings (k = 10 at the 25% and 50% quantiles and without a
cutoff, k = 20 without a cutoff) against it. The sweep re-runs stage 3 and
stage 6 for each setting in `SWEEP` (default `k10_q050:10:q0.5 k10_inf:10:inf k30_inf:30:inf`,
i.e. a looser cutoff, no cutoff, and no cutoff with 30 neighbours), each into its own
`week3/costs_<tag>/` and `week3/eval_<tag>/`. It also re-runs stage 6 on the default graph, so
every run has `sap_direct_xgoal`. It ends with `evaluate --compare`, a table of **val** numbers
only (finite-cost share on calib, macro-F1 of the four SAP variants, go by family) per setting.

Choose the setting on that val table, then read only that setting's test numbers in its
`eval_<tag>/summary.json`. To rerun stage 6 alone on a setting:
`sbatch -J w3_eval --gres=none --export=ALL,STAGE=eval,COSTS_TAG=<tag> qap/scripts/week3.sbatch`.

### 7. Goal head g_φ and segmentation (GPU)

```bash
sbatch -J w3_goal --export=ALL,STAGE=goalhead qap/scripts/week3.sbatch            # CONTEXTS=3 (L0-L2)
sbatch -J w3_goal1 --export=ALL,STAGE=goalhead,CONTEXTS=1 qap/scripts/week3.sbatch   # ablation, optional
```

**Model**

- **Input ψ(x):** object tokens only, with what a human video could also show. Robot tokens and
  the grasp/contact flags are removed, positions are taken relative to the object centroid, and
  events are not an input.
- **Loss:** invariance between end states of the same task in two IG levels (contexts), plus
  VICReg variance–covariance, plus a predicate loss that predicts the scene events of end,
  start and mid states from the code.
- **Training data:** successful `episodes/mp` at L0–L2, excluding calibration and test tasks.
- **Output:** `runs/goal_head_c<n>/ckpt.pt`.

**Goal-set check:** on calibration and test tasks, the prototype is the mean L0 end-state code.

- **Positives:** L1/L2 end states.
- **Negatives:** start and mid states, and other tasks' end states.
- **Thresholds:** three rules are reported.
  - ε: the 95% quantile from training tasks. Far too tight for unseen tasks (test TPR 0.29,
    FPR 0.01), because training packs its own tasks closely.
  - ε_calib: the conformal 90% quantile (`--q-cal`) of calibration-task distances, applied to
    test. Far too loose (test TPR 1.00, FPR 0.33: every own start and mid state accepted).
    Distances have a different scale for each task, so no single distance threshold works.
  - ε_ratio: the same on distance ÷ task scale. The task scale is the median distance of the
    task's L0 start states to its prototype; at deployment, the demonstration's first frame
    gives it. It did not help (job 68960): test TPR 0.70 at FPR 0.23, pooled AUROC 0.94 → 0.79.
    Task scales range from 0.004 to 1.19, and on the calibration tasks the L1/L2 end states lie
    farther from the prototype than the L0 start states, so the calibrated ratio admits most start
    states. Calibration rows for the calibration-set rules are in-sample.
  - FPR is split into own start/mid states and other tasks' end states. No rule ever accepts
    another task's end state on test: the code separates tasks; it does not reliably separate
    "goal reached" from "not yet" within a task.
- **What to report:** AUROC (0.943 test, 0.911 calibration) and the per-task table. No
  threshold transfers to unseen tasks with 3 calibration tasks; report that as a limitation.
  The test split has now been looked at three times for this head, so stop tuning
  thresholds on it.
- **Rerun without retraining:** the stage reuses `runs/goal_head_c<n>/ckpt.pt` if it exists
  (`--eval-only`, a few minutes). Pass `RETRAIN=1` to train again.
- **Output:** `week3/goalhead/goal_head_c<n>.json` with TPR and FPR for each rule, AUROC
  (raw and scaled), per task and pooled.

**Segmentation:**

- **Boundaries:** at contact onsets and at peaks of the code change (above median + k·MAD),
  merged when closer than min_gap frames.
- **Check:** against the IG sub-goal phases in `gt_desc/sim.json` ("(a) … (f)", phases where an
  arm stays still are not counted). It reports segment count error, within ±1, and how often the
  success onset falls on a boundary, next to "chance": the share of all frames within tol of a
  boundary (with many boundaries the success check passes trivially).
- **Tuning:** window, k (k = ∞ means no code peaks), min_gap and onsets on/off are chosen on
  the calibration tasks by count error, then reported on test next to the default
  (w=5, k=3, min_gap=15), the best setting that uses code peaks, onsets alone, and a
  constant-count baseline (n equal segments, n chosen on calibration). The constant baseline
  shows how much of the count score a fixed prior gets; four of five test tasks have 4 phases.
- **Results so far (job 68959):** the default over-segments (test error 3.96). The tuned setting
  w=3, k=20, min_gap=45 gets test error 0.58 and within ±1 0.96, against 2.02 for the raw onset
  count. Code peaks carry it: the same setting without onsets is almost as good. Boundary
  positions are weaker: success-onset recall 0.66 against chance 0.44. The constant-count
  baseline (6 equal segments, chosen on calibration) gets test error 2.00 and within ±1 0.00.
  Even 4 segments, picked with hindsight, would score 0.80, still worse than the tuned 0.58.
- **Output:** `week3/goalhead/segmentation_goal_head_c<n>.json`.

### What Week 3 does and does not show

- **Scene cuts:** each step's scene has one affordance for the step, so C vs S is fixed by the
  scene. Within a step, SAP's decision is realise or drop: a threshold on the reach cost, plus
  capacity across steps. The comparison with the VLM accounts for this (`vlm_scene`,
  `realise_f1`), but SAP's choice between several objects in one scene is not tested yet: that
  needs multi-object scenes (Week 4).
- **Goal nodes:** they come from planner attempts (oracle intent). A scene whose own attempt
  failed has no goal node of its own, so part of SAP's correct A labels may come from the
  planner rather than from d_θ. `sap_xgoal` removes the scene's own grade from the goal set,
  and the go/no-go requires it to pass as well. The clean fix is goal states from a second
  planner run on another seed, which needs a new step bank.
- **Executor:** outcomes are the recorded planner attempts, not new runs.
- **No human video for SAP yet:** the goal head and segmentation are checked on robot states,
  and SAP uses oracle intent, so the timing perturbation affects only Drop-DTW and the VLM.
  Reading intent from human video is Week 4.
- **Validation tasks:** `val` uses the calibration tasks with disjoint seeds, because the splits
  have no separate validation tasks.

---

## Output layout (`$QAP_DATA_ROOT`)

```
inventory/runtime_inventory.json      shortcut/{configs,eval,summary.json,run_shortcut.sh}
episodes/{mp,play,graded}/<task>/<level|grade>/*.npz|.json
runs/<name>/{ckpt.pt|policy.pt,log.jsonl,config.json}
graded/validation.json                labels/{planner_feasibility.json,triples/,prauc_results.json,goal_reaching_*.json}
week3/stepbank/<task>/<grade>/s<seed>.{npz,json}   week3/costs/<task>/<grade>/s<seed>.npz, costs/config.json
week3/instances_{calib,val,test}.json   week3/visual/{dino_<split>.npz,vlm_<split>.json}
week3/eval[_<tag>]/{results_val.json,results_test.json,summary.json}   week3/costs_<tag>/ (sweep)   week3/goalhead/*.json   week3/figures/prop6_*
logs/*.log
```
