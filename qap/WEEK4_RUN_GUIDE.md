# Week 4 run guide: perceived intent, learned executor, baselines, main table

Week 4 has two goals. The first is to replace oracle intent with intent read from the human clip
(masks, depth and FoundationPose give object tokens, and the goal head turns them into goal
states), and the planner executor with the Week 2 AWR policy, for the full QAP pipeline. The
second is to run every baseline on the same frozen splits and fill the main results table: the
official IG lists (seen / unseen) and IG-Sub G0–G4, multi-step.

The week runs in two phases.

| Phase | Contents | Status |
|---|---|---|
| 1 (this guide) | perception tier, perceived-intent QAP, AWR executor, alignment variants (ORCA chain, Drop-DTW on d_θ, unordered partial OT), VLM chooser with QAP's executor, state-based ACT / DP, IG ACT / DP / XSkill in graded scenes and on the official lists, results table | code ready, nothing run |
| 2 (next) | RHyME (IG-Sub and Franka Kitchen), ZILOT (oracle and naive goal mapping) | needs their environments first |

π0.5 is skipped. Everything runs as Slurm jobs of `qap/scripts/week4.sbatch`, one stage per
job (16 CPUs, 96G, 1 GPU, one running job per user). Submit from the repository root, as in
Week 3. Logs are written to `<job-name>_<jobid>.out`.

**The Week 3 note on the goal head is built in.** The goal head has no threshold that transfers
across tasks. The perceived tier therefore never thresholds a goal score: within one
demonstration it keeps the candidate states that are closer to the clip's END code than to its
START code, and from those the `--gmax` nearest to END (`qap/week4/perceived.py`).

---

## 0. One-time setup (before the perception stages)

The QAP chain (stages 1, 6–8) and the baselines (9–10) do not need any of this. Start them while
you do the setup.

### 0a. Masks for the human clips (IG maskgen, its own env)

The perception stages read the zed2i mask videos made by IG's maskgen (Grounded-SAM-2). Only the
human datasets of the calibration and test tasks are needed. List them:

```bash
source .venv/bin/activate && export PYTHONPATH=$PWD
python -c "import json; from qap.common.tasks import human_id; sp=json.load(open('qap/data/splits.json'))['splits']; print(','.join(sorted({human_id(t) for t in sp['calibration']+sp['test']})))"
```

Build the maskgen environment as described in `examples/baselines/lerobot_dataset/maskgen/README.md`
(`use_pyproject.sh` + `setup_maskgen_env.sh`, with the SAM 2.1 and GroundingDINO checkpoints).
Then run the two commands of `maskgen/MASK.md` with `--task-domain human --task-ids <the list>`.
The first is `mask_gen_whole.py`, which writes to a maskgen root. The second is
`postprocess_maskgen_whole_to_lerobot.py --save-label-map`, which writes a new LeRobot root.
Write that output root to `demos/imitator_human_v1_mask/` (it contains `human_H<N>/`), or point
`QAP_HUMAN_MASK_ROOT` at wherever it is. The prompts come from `maskgen/object_list_all.json`
(`"human"` namespace). Stage 3 matches the same prompts to the simulator objects.

### 0b. Camera parameters (`qap/perception/cameras.json`)

Fill in `fx, fy, cx, cy` (pixels at 1280×720) and `depth_scale` (metres per decoded depth
unit) under `"default"`. Add `"human_H<N>"` keys for datasets recorded with other settings.
Leave `T_world_cam` as `null` to place the human camera where the simulated zed2i is; give a
4×4 camera-to-world matrix if you know the real pose. Stage 4 (`clips_check`) prints the depth
encoding and the decoded value range so you can choose `depth_scale`. A table surface should
come out at about 0.6–1.0 m.

### 0c. FoundationPose (conda env)

```bash
git clone https://github.com/NVlabs/FoundationPose ~/FoundationPose
cd ~/FoundationPose
conda create -n foundationpose python=3.9 -y && conda activate foundationpose
# follow its README "Env setup option 2: conda": eigen, requirements.txt, nvdiffrast, kaolin,
# then: CMAKE_PREFIX_PATH=$CONDA_PREFIX/lib/python3.9/site-packages/pybind11/share/cmake/pybind11 bash build_all_conda.sh
# weights: download the refiner (2023-10-28-18-33-37) and scorer (2024-01-11-20-02-45) folders
# into ~/FoundationPose/weights/
```

The `pose` stage uses `FP_ENV=foundationpose` and `FP_ROOT=$HOME/FoundationPose` by default. Pass
other values with `--export=ALL,STAGE=pose,FP_ENV=...,FP_ROOT=...`. `fp_runner.py` imports only
numpy, trimesh and FoundationPose's `estimater`, so the env needs nothing from this repository.

---

## Stages

| # | Stage | Job | GPU | Needs | Time (est.) |
|---|---|---|---|---|---|
| 1 | Week 3 costs again, with node states | `STAGE=costs4` | yes | Week 3 | ~2 min |
| 2 | object maps, meshes, sim camera | `STAGE=objects` | yes | Week 3 step bank | ~5 min |
| 3 | **review the object maps** (by hand) | – | – | 2 | 15 min |
| 4 | depth / mask check | `STAGE=clips_check` | no¹ | 0a, 0b (intrinsics may still be empty) | < 1 min |
| 5 | key frames per clip | `STAGE=clips` | no¹ | 0a, 0b, 3 | ~10 min |
| 6 | FoundationPose | `STAGE=pose` | yes | 0c, 5 | ~1 h |
| 7 | perceived tokens + codes | `STAGE=tokens` | yes | 6, Week 3 goal head | ~2 min |
| 8 | perceived goal sets + costs | `STAGE=perceived` | yes | 1, 7 | ~10 min |
| 9 | labels of every method | `STAGE=labels` | no¹ | 1 (8 for the perceived rows) | ~5 min |
| 10a | train the chunking executor (gcact) | `STAGE=gc_train` | yes | Week 1–2 episodes | ~3 h |
| 10b | choose the executor on calib scenes | `STAGE=exec,SPLITS=calib,EXECUTOR=awr|gcact` | renderer | 1, 10a | ~1 h each |
| 10 | executor rollouts | `STAGE=exec,TIERS=...,EXECUTOR=...` | renderer | 1 (8 for perceived tiers) | 1–3 h per tier |
| 11 | QAP on the official lists | `STAGE=official,EXECUTOR=...` | renderer | Week 2 AWR or 10a | ~2 h |
| 12 | state ACT / DP: train, then roll out | `STAGE=state_train` / `state_eval`, `KIND=act|dp` | yes / renderer | Week 1–2 episodes | ~3 h + ~2 h each |
| 13 | IG ACT / DP / XSkill: train, IG-Sub, official | `STAGE=ig_train` / `ig_igsub` / `ig_official`, `METHOD=act|dp|xskill` | yes | IG data | training: hours to a day each |
| 14 | main table | `STAGE=table` | no¹ | any subset of the above | < 1 min |

¹ CPU work. Add `--gres=none` to `sbatch` if a GPU is hard to get.

Two orders work. You can run the QAP chain without perception first (1 → 9 → 10a → 10b → 10
`oracle` → 11 → 14), so the table has numbers early. Then run the baselines and the perception tier. Rerun 9,
10 (perceived tiers) and 14 whenever new pieces arrive. Every stage is resumable or idempotent.

### 1. Week 3 costs again (`STAGE=costs4`)

```bash
sbatch -J w4_costs --export=ALL,STAGE=costs4 qap/scripts/week4.sbatch
```

This uses the same checkpoint and graph settings as Week 3 (`k=30`, no cutoff), with
`--overwrite`. The only addition is `nodes_{robot,obj,events,cat}` in every
`week3/costs/<task>/<grade>/s<seed>.npz`; the executor needs them to turn the chosen w and g into
policy goals. The matrices are recomputed. Check that stage 9's `sap` macro-F1 still equals the
Week 3 value in `week3/eval/results_{val,test}.json` (val 0.929 for k = 30, no cutoff). A
different value means the graph changed.

### 2–3. Object maps (`STAGE=objects`), then review them

```bash
sbatch -J w4_objects --export=ALL,STAGE=objects qap/scripts/week4.sbatch
```

For each calibration and test task, this stage builds the G0 scene at the step-bank seed and
writes the following:
- `week4/perception/meshes/<task>/<slot>.obj`: the mesh of every object slot, in its body frame
  and in metres (visual mesh, else the collision mesh);
- `week4/perception/objects/<task>.json`: the slots, the human mask prompts matched to slots by
  shared words, and the simulated zed2i camera.

**Review every `objects/<task>.json`.** The log prints `prompt -> slot` for each task. Fix any
`"slot"` that is wrong (use `null` for a prompt with no simulator counterpart, such as a hand),
then set `"reviewed": true`. A reviewed map is kept when the stage runs again; meshes and camera
are refreshed.

### 4–5. Clips (`STAGE=clips_check`, then `STAGE=clips`)

```bash
sbatch -J w4_check --export=ALL,STAGE=clips_check --gres=none qap/scripts/week4.sbatch
sbatch -J w4_clips --export=ALL,STAGE=clips --gres=none qap/scripts/week4.sbatch
```

`clips_check` prints the following and writes nothing:
- the depth feature of `meta/info.json` and the decoded range of one frame;
- whether the mask dataset exists, and its label map.

`clips` writes `week4/perception/clips/<hid>_ep<k>.npz` for every (dataset, episode) used by the
calib / val / test instances. Each file holds 8 key frames from the first to the last frame:
RGB, metric depth, and mask ids mapped to the object map. Frames are downscaled by 0.5, with K
scaled to match. Each line of the log lists the objects seen in that clip. A clip that sees none
of its task's objects points to a mask or label-map problem.

### 6. FoundationPose (`STAGE=pose`)

```bash
sbatch -J w4_pose --export=ALL,STAGE=pose qap/scripts/week4.sbatch
```

Each object is registered on its own on every key frame where its mask has at least 100 pixels.
Output: `week4/perception/poses/<clip>.npz` (`pose [frames, objects, 4, 4]`, NaN where missing).
The meshes are the simulator's, not scans of the real objects (see the caveats), so expect some
poor fits on objects whose shapes differ.

### 7. Tokens (`STAGE=tokens`)

```bash
sbatch -J w4_tokens --export=ALL,STAGE=tokens qap/scripts/week4.sbatch
```

This stage rebuilds the robot-state object tokens of each key frame from the human poses (slots
without a pose keep their G0 pose) and computes the goal-head codes. Output:
`week4/perception/tokens/<clip>.npz` and `tokens_summary.json`.
**Check:** the END code should be nearest to its own task's prototype much more often than the
START code. If END is near chance, the perceived tier has no signal: fix stages 3–6 before going
on.

### 8. Perceived goal sets (`STAGE=perceived`)

```bash
sbatch -J w4_perc --export=ALL,STAGE=perceived qap/scripts/week4.sbatch
```

This stage builds one cost file per (scene, clip) for each candidate pool:
- `bank`: play states plus the success states of every grade of the seed (the oracle pool,
  unlabelled);
- `play`: play states only (strict).

Output: `week4/costs_perceived_<pool>/…` plus `summary.json`. The summary gives **precision**
by grade: the share of the chosen goals that are real success states of the scene's layout.
This is the main perception diagnostic.

### 9. Labels (`STAGE=labels`)

```bash
sbatch -J w4_labels --export=ALL,STAGE=labels --gres=none qap/scripts/week4.sbatch
```

Every method below prices steps with the same d_θ reach costs:

| method | what it is |
|---|---|
| `sap` | QAP, oracle intent (the Week 3 method) |
| `sap_perc_bank`, `sap_perc_play` | QAP, perceived intent (only when stage 8 ran) |
| `orca_chain` | ORCA ordered coverage, no drops: every step realised |
| `dropdtw_dtheta` | Drop-DTW on d_θ costs, percentile drop price tuned on calib |
| `pot` | unordered partial OT (POT `ot.partial`, else an exact LP), mass fraction tuned on calib |
| `vlm_scene` | the Week 3 Qwen2.5-VL chooser, realised steps take the scene's category |
| `oracle` | ground-truth labels: the reference for the executor |

Output: `week4/labels_{val,test}.json`. The log prints macro-F1 per method; `sap` must match Week
3 (stage 1).

### 10a–10b. A better learned executor (`STAGE=gc_train`), chosen on calibration scenes

The Week 2 AWR policy gets to the object but rarely finishes the task (see the caveats).
`qap/week4/gc_act.py` adds a second executor, **gcact**. It uses the state ACT architecture
(object-token transformer, CVAE, chunks of 16 actions), conditioned on the two subgoals (w, g)
instead of demo key states. It trains on the same successful planner episodes as AWR, with the
same held-out filter. Goals are relabelled in hindsight: g is the episode's last state half the
time, otherwise a random later state, and w is the next contact onset before g (or g itself).
At run time it conditions on (w, g) until it touches w's object, then on (g, g), and asks for a
new chunk every 8 steps and whenever the phase changes.

```bash
sbatch -J w4_gc      --export=ALL,STAGE=gc_train qap/scripts/week4.sbatch
sbatch -J w4_cal_gc  --export=ALL,STAGE=exec,TIERS=oracle,SPLITS=calib,EXECUTOR=gcact qap/scripts/week4.sbatch
sbatch -J w4_cal_awr --export=ALL,STAGE=exec,TIERS=oracle,SPLITS=calib,EXECUTOR=awr   qap/scripts/week4.sbatch
```

The log's `w_before_g` is the share of training samples whose w comes before g; it should be
well above 0. The two calibration runs only roll out the calibration scenes (calibration tasks,
seeds disjoint from val). Stage 14 compares them in its section D. **Choose the executor there**,
then use it for val / test and the official lists. Running both and reporting both is fine;
choosing the one that looks better on test is not.

### 10. Executor rollouts (`STAGE=exec`)

```bash
sbatch -J w4_exec  --export=ALL,STAGE=exec,TIERS=oracle,EXECUTOR=gcact qap/scripts/week4.sbatch
sbatch -J w4_execp --export=ALL,STAGE=exec,TIERS="perceived_bank perceived_play",EXECUTOR=gcact qap/scripts/week4.sbatch
```

(`EXECUTOR=awr` is the default.) For each scene of the val / test instances, the executor first
goes to w (the cheapest entry on the s0 → w → g path) and then to g, for at most 200 + 400 steps. Success is the task's own
predicate. Each scene is rolled out once (once per clip for the perceived tiers), and every
labelling method reuses that rollout. A method that drops a step skips its rollout. Output:
`week4/exec/<tier>.json` (AWR) or `week4/exec/<tier>_gcact.json`, resumable (rerun to retry
errors). The log ends with success and
reached-w rates by grade.

### 11. QAP on the official lists (`STAGE=official`)

```bash
sbatch -J w4_official --export=ALL,STAGE=official,EXECUTOR=gcact qap/scripts/week4.sbatch
```

This covers IG's seen / unseen lists at 10 episodes per env id (seeds 20000+, at most 500
steps). The planner first solves the same seed: its first contact state is w and its last
success state is g. This is the oracle-goal tier, because without perception QAP has no goal for
an official episode. The chosen executor then runs. Seeds the planner cannot solve count as
failures, and the planner's success is reported next to QAP's. Output:
`week4/baselines/qap_oracle/official.json` (AWR) or `qap_oracle_gcact/official.json`.

### 12. State-based ACT / DP (`STAGE=state_train`, `STAGE=state_eval`)

```bash
sbatch -J w4_st_act   --export=ALL,STAGE=state_train,KIND=act qap/scripts/week4.sbatch
sbatch -J w4_st_act_e --export=ALL,STAGE=state_eval,KIND=act  qap/scripts/week4.sbatch
# the same with KIND=dp
```

These are ACT (CVAE, chunk 16) and DP (IG's 1D UNet, DDPM 100 / DDIM 10) on the same object
tokens as QAP. They are conditioned on 4 key states of a successful L0 planner episode of the
task, the robot-side version of a demonstration. They train on the successful planner episodes
with the same held-out filter as d_θ and AWR, which leaves out the L3 / G2–G4 scenes of the
calibration and test tasks. Outputs: `runs/state_<kind>/policy.pt` and
`week4/baselines/state_<kind>/{igsub,official}.json`. These baselines remove the
"RGB vs state" confound of the IG baselines.

### 13. IG ACT / DP / XSkill (`STAGE=ig_train`, `ig_igsub`, `ig_official`)

```bash
sbatch -J w4_ig_act   --export=ALL,STAGE=ig_train,METHOD=act    qap/scripts/week4.sbatch
sbatch -J w4_ig_act_s --export=ALL,STAGE=ig_igsub,METHOD=act    qap/scripts/week4.sbatch
sbatch -J w4_ig_act_o --export=ALL,STAGE=ig_official,METHOD=act qap/scripts/week4.sbatch
# the same with METHOD=dp and METHOD=xskill
```

- **Training:** uses IG's reference flags on the 45-task corpus (`human/sim_train_config_45.json`,
  DINOv2 ViT-L/14 frozen backbone, 10 epochs, `--exp-name qap_w4_<method>`, its own feature
  cache). ACT and DP save every epoch. After a kill, the same command resumes from the newest
  `epoch_*.pt`. XSkill runs stage 1 (pretraining, skipped when a checkpoint exists) and then
  stage 2, both under `week4/baselines/ig_xskill/train/` with `WANDB_MODE=offline`.
- **IG-Sub** (`ig_igsub`): `qap/week4/ig_graded.py` runs IG's own evaluator, one episode per
  scene. Each episode is reset to the scene's seed, with the grade's asset remap and hidden
  objects: the same scene the planner and QAP's executor see. Each (task, grade) runs in its own
  process, because the remaps patch loaders process-wide. Output:
  `week4/baselines/ig_<method>/igsub.json`.
- **Official** (`ig_official`): IG's evaluator on `{seen,unseen}_5tasks_env_list.txt` with
  `human/sim_test_config_{seen,unseen}.json`, 10 episodes per env id. The only change is the
  shader (`SHADER=default`, because rt-fast needs OptiX). Output:
  `week4/baselines/ig_<method>/official/*.json`.

### 14. Table (`STAGE=table`)

```bash
sbatch -J w4_table --export=ALL,STAGE=table --gres=none qap/scripts/week4.sbatch
```

This writes `week4/RESULTS.md` and `week4/results.json`. Missing pieces are left blank.

- **A. Multi-step val / test.** Each row is a labelling method, with macro-F1 and its 95% CI,
  realise-vs-abstain F1, and two executors:
  - planner: the Week 3 reference;
  - learned: one row per executor that has rollouts (`awr`, `gcact`). The perceived rows use
    their own tier.

  The outcome columns are intents achieved, wasted attempts, false abstention, faithfulness, and
  instances fully achieved. "missing" counts realised steps without a recorded rollout.
  Realise-all baselines (IG ×3, state ×2) use ORCA's labels with their own rollouts.
- **B. IG-Sub success per grade G0–G4**, plus G4 abstention (QAP abstains; the baselines cannot).
- **C. Official seen / unseen.** QAP (oracle goal, per executor), the planner as reference, IG ×3
  and state ×2.
- **D. Executor choice.** Oracle-tier success per grade on the calibration scenes, for each
  executor run with `SPLITS=calib`, next to the planner.

---

## Caveats to keep in mind when reading the table

- **The learned executor decides parts B and C.** In Week 2, the AWR policy reached the oracle
  object in about 76% of trials but completed the task in only about 4%. Part A's labelling
  comparison does not depend on it (planner rows, macro-F1). Parts B and C do, because there QAP's
  executor competes with the baselines' own policies. gcact is the attempt to close that gap; if
  section D shows it near 0% as well, check the state ACT baseline (same architecture). If that
  is also near 0%, the problem is the data or the action space, not the policy class.
- **Planner rows are an oracle controller.** They show QAP's labels with a perfect executor and
  must not be compared with the baselines' success, which comes from learned policies.
- **Meshes are the simulator's.** FoundationPose fits the simulated object meshes to the real
  objects in the human clips. Objects whose real shape differs will get worse poses; the
  precision column of stage 8 shows the effect.
- **Camera pose assumption.** Unless `T_world_cam` is given, the human camera is assumed to sit
  where the simulated zed2i does. A misplaced camera shifts every object token.
- **Training data overlap.** The IG baselines train on the 45-task corpus, which includes the
  test tasks at L0–L2, the same as d_θ. The held-out scenes are L3 / G2–G4 for everyone. The
  state baselines and AWR use the same held-out filter.
- **IG conditioning video.** In IG-Sub, the IG baselines are conditioned on whatever human video
  IG's processor samples for the task (IG's protocol), not on the specific clip of a multi-step
  step.
- **Official tier for QAP.** QAP's official numbers use an oracle goal from the planner's own
  solution of the same seed. They measure the executor, not intent recognition.

## Phase 2 (next)

- **RHyME:** IG-Sub (via the same graded-scene shim) and Franka Kitchen.
- **ZILOT:** on object states, with an oracle goal mapping and a naive human-to-robot mapping.

Both need their own environments before adapters can be written. The table already has places
for more realise-all baselines (`REALISE_ALL` in `qap/week4/table.py`): an adapter only has to
write `week4/baselines/<name>/{igsub,official}.json` in the same format.

## Output layout (`$QAP_DATA_ROOT/week4`)

```
perception/{objects,meshes,clips,poses,tokens}/   perception/tokens_summary.json
costs_perceived_{bank,play}/<task>/<grade>/s<seed>__<clip>.npz, summary.json
labels_{val,test}.json        exec/{oracle,perceived_bank,perceived_play}[_gcact].json
baselines/qap_oracle[_gcact]/official.json        (+ $QAP_DATA_ROOT/runs/gc_act/policy.pt)
baselines/state_{act,dp}/{igsub,official}.json            (+ $QAP_DATA_ROOT/runs/state_{act,dp}/)
baselines/ig_{act,dp,xskill}/{igsub.json,official/,raw/,te_cache/}   baselines/ig_configs/
RESULTS.md, results.json
```

IG ACT / DP checkpoints go to `runs/qap_w4_<method>-<date>/checkpoints/` in the repository (IG's
trainer writes there). XSkill checkpoints go to `week4/baselines/ig_xskill/train/xskill/experiment/`.
