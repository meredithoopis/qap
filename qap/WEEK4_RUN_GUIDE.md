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

The QAP chain with oracle intent (stages 1, 9–11) and the baselines (12–13) do not need any of
this. Start them while you do the setup.

### Order and where each step runs

Login-node steps only download or edit files. Everything that compiles CUDA code or uses a GPU
is a job of `qap/scripts/setup_week4.sbatch`. Run the commands from the repository root unless a
step says otherwise.

| step | what | where | check |
|---|---|---|---|
| 0a-1 | find the GPU type and CUDA toolkits | login | `nvidia-smi` names the GPU, `ls -d /usr/local/cuda*` lists the toolkits |
| 0a-2 | clone Grounded-SAM-2, download SAM 2.1 / GroundingDINO / BERT | login | 3 files exist (below) |
| 0a-3 | build the maskgen env | `STAGE=maskgen_env` | log ends with `maskgen deps ok` |
| 0a-4 | masks for the clips the instances use | `STAGE=maskgen` | `decoder ok`, `0 failed`, one jsonl per clip |
| 0a-5 | copy datasets + add mask videos | `STAGE=maskpost` | one `global.json` per dataset |
| 0a-6 | read the masks back through QAP | week4 `STAGE=clips_check` | `masks: ... True` with labels |
| 0b | camera parameters | edit `cameras.json` (section `cam2`) | `clips_check` depth range, then `clips` |
| 0c-1 | clone FoundationPose, download weights | login | 2 weight folders exist |
| 0c-2 | build the FoundationPose env | `STAGE=fp_env` | log ends with `done fp_env` |
| 0c-3 | smoke test | `STAGE=fp_check` | `FoundationPose ok: scorer and refiner weights loaded` |

The maskgen chain (0a) and the FoundationPose chain (0c) are independent. With one running job
per user, queue them one after another with `--dependency=afterok:<jobid>`.

### 0a. Masks for the human clips (IG maskgen)

**Which camera.** The human rig (IG paper, appendix B) has one ego-centric ZED2i (RGB only:
the released data has no `zed2i_depth`) and three RealSense RGB-D cameras: `cam1` left-frontal,
`cam2` top-down and `cam3` right-frontal, 640×480. FoundationPose needs depth, so perception uses a
RealSense view, chosen with `QAP_HUMAN_CAM` (default `cam2`). The released data already has
`*_mask` videos for all four cameras; QAP reads them from `$QAP_HUMAN_MASK_ROOT` first, then from
`$QAP_HUMAN_ROOT`. The maskgen chain below made zed2i masks, which the perception tier does
not use. Keep them; 0a-6 shows whether the released RealSense masks have label maps.

The maskgen steps read zed2i mask videos made by IG's maskgen (Grounded-SAM-2). Only the
episodes that the calib / val / test instances use need masks, not whole datasets.
`STAGE=maskgen` writes that list itself (`python -m qap.perception.clips --list`).

**0a-1. GPU and CUDA (login node).** IG ships two tested stacks: `4090` (PyTorch with CUDA 12.1;
needs `/usr/local/cuda-12.1`) and `5090` (CUDA 13.0; needs `/usr/local/cuda-13.0`).

```bash
srun --gres=gpu:1 --pty nvidia-smi --query-gpu=name --format=csv,noheader   # GPU of a compute node
ls -d /usr/local/cuda*
uv --version || pip install --user uv
```

Two user-space installs into your home directory (conda, no root), each with a check:

```bash
# CUDA 12.1 toolkit, only if /usr/local/cuda-12.1 is missing (maskgen needs nvcc == torch's 12.1)
conda create -y -p $HOME/cuda-12.1 --override-channels -c nvidia/label/cuda-12.1.0 cuda-toolkit
$HOME/cuda-12.1/bin/nvcc --version | tail -2          # ... release 12.1
# FFmpeg 6 shared libraries + binary (torchcodec decodes the videos, maskpost encodes the masks)
conda create -y -p $HOME/ffmpeg-lib -c conda-forge ffmpeg=6
ls $HOME/ffmpeg-lib/lib/libavutil.so.58 && $HOME/ffmpeg-lib/bin/ffmpeg -hide_banner -encoders | grep x264rgb
```

The setup jobs look for FFmpeg in `$HOME/ffmpeg-lib`; pass `FFMPEG=<prefix>` if it is elsewhere.

Pick `MG_GPU=4090` for Ada / Ampere / Hopper cards (RTX 4090, A100, L40, **H100**) and
`MG_GPU=5090` for Blackwell. The CUDA 13.0 stack needs driver ≥ 580, so a driver that reports
"CUDA Version: 12.8" (570.x) must use `4090`. On an H100, the `maskgen_env` job adds sm_90 to
GroundingDINO's CUDA build. IG's list stops at sm_86, which would fail on Hopper with "no kernel
image is available"; set `GPU_ARCH` for other GPUs. The FoundationPose jobs build for
`TORCH_CUDA_ARCH_LIST=9.0` by default. The toolkit for that stack must exist; if it lives
somewhere else, pass `MG_CUDA=/path/to/cuda` in 0a-3. Setup stops with an error when nvcc and
PyTorch disagree.

**0a-2. Grounded-SAM-2 and the models (login node, needs internet).** IG's scripts expect the
checkout next to the repository (`../Grounded-SAM-2`). Elsewhere, export `GS2_ROOT` before
submitting the setup jobs.

```bash
REPO=$PWD                                   # run from the repository root
GS2=$(dirname "$REPO")/Grounded-SAM-2
git clone https://github.com/IDEA-Research/Grounded-SAM-2.git "$GS2"
(cd "$GS2/checkpoints" && bash download_ckpts.sh)
(cd "$GS2/gdino_checkpoints" && bash download_ckpts.sh)
"$REPO/.venv/bin/python" -c "from huggingface_hub import snapshot_download as d; d('bert-base-uncased', local_dir='$GS2/bert-base-uncased', allow_patterns=['*.json', '*.txt', '*.safetensors'])"
```

Check that all three files exist:

```bash
ls -lh ../Grounded-SAM-2/checkpoints/sam2.1_hiera_large.pt \
       ../Grounded-SAM-2/gdino_checkpoints/groundingdino_swint_ogc.pth \
       ../Grounded-SAM-2/bert-base-uncased/config.json
```

Expect about 860 MB and about 660 MB for the two checkpoints. If `huggingface_hub` is missing,
run the BERT line with `.venv/bin/python` instead.

Also check that every needed human dataset has prompts in IG's object list. The list must be
empty:

```bash
source .venv/bin/activate && export PYTHONPATH=$PWD
python -c "
import json; from qap.common.tasks import human_id
sp = json.load(open('qap/data/splits.json'))['splits']
obj = json.load(open('examples/baselines/lerobot_dataset/maskgen/object_list_all.json'))['human']
hids = sorted({human_id(t) for t in sp['calibration'] + sp['test']})
print('datasets:', hids); print('missing prompts:', [h for h in hids if h.replace('human_', '') not in obj])"
```

**0a-3. Build the maskgen env (job).** It compiles GroundingDINO's CUDA extension, so it runs on
a GPU node:

```bash
sbatch -J s4_mgenv --export=ALL,STAGE=maskgen_env,MG_GPU=4090,MG_CUDA=$HOME/cuda-12.1 qap/scripts/setup_week4.sbatch
```

*Check:* the log `s4_mgenv_<jobid>.out` contains, in order:
- `torch 2.5.1+cu121 cuda 12.1` and `nvcc … release 12.1`;
- `maskgen deps ok`;
- `maskgen env: …/examples/baselines/lerobot_dataset/maskgen/.venv/…`;
- `GroundingDINO CUDA ops ok (… GPU NVIDIA H100 …)`;
- `PyAV 13.…`;
- `done maskgen_env`.

The uv lines `Using Python … environment at:` must name `…/maskgen/.venv`, never the repository's
`.venv`. The job drops a virtualenv inherited from the submitting shell for this reason.

Failure cases:
- `nvcc CUDA version does not match`: wrong toolkit; pass `MG_CUDA`.
- `missing …/ffmpeg-lib/lib/libavutil.so`, or `torchcodec import failed`: FFmpeg is not
  installed (0a-1).
- `Failed to load custom C++ ops. Running on CPU mode Only!` followed by an `ImportError` in the
  last check: the GroundingDINO extension was not built into the maskgen env; send the log.
- Harmless: `Failed to hardlink files`, `The cache for model files in Transformers … Migrating`,
  and `SyntaxWarning: invalid escape sequence`.

**0a-4. Generate the masks (job, GPU).**

```bash
sbatch -J s4_masks --export=ALL,STAGE=maskgen qap/scripts/setup_week4.sbatch
```

The job first writes `qap_runs/week4/perception/needed_clips.txt` and prints `N clips in M human
datasets (…)`. It then makes sure the maskgen env has PyAV 13 and decodes two frames of the first
clip. On the CUDA 12.1 stack, torchcodec 0.1.1 is too old for IG's video code, so frames are decoded
with pyav, and torchvision 0.20's pyav reader fails on PyAV ≥ 14 (`open() got an unexpected
keyword argument 'metadata_errors'`). After that it runs Grounded-SAM-2 on the zed2i video of each
clip. Models are reloaded per clip, so allow roughly 1–2 min per clip; a clip that takes only
~12 s did no tracking.

*Check, near the top:*
- `decoder ok: pyav (PyAV 13.…), frames (2, 3, …)`;
- `PyAV libx264rgb encoder: yes`. 0a-5 needs it; if it prints `NO`, tell me before running 0a-5.

*Check, at the end:*
- `maskgen: N clips, 0 failed, K without boxes`;
- `episode-camera jsonl files:` is N − K.

A clip counts as done only when its `episode_XXX.jsonl` exists: `mask_gen_whole.py` exits normally
even when it skipped the camera. `NO BOXES` means GroundingDINO found none of the dataset's
prompted objects in the first frame. A few are fine; 0a-5 gives them all-zero masks. Many from
one dataset point to a bad prompt in `object_list_all.json`. The job exits with an error when any
clip FAILED.

A rerun skips episodes that already have a `.jsonl`, so resubmitting after a failure or kill only
redoes what is missing. Spot-check one clip's labels: `head -3` of any
`qap_runs/week4/maskgen_raw/human_H*/episode_*/observation.images.zed2i/episode_*.jsonl` should
show the dataset's prompts as `label`.

**0a-5. Build the masked datasets (job, CPU).**

```bash
sbatch -J s4_mpost --export=ALL,STAGE=maskpost --gres=none qap/scripts/setup_week4.sbatch
```

The job copies only the needed human datasets to `demos/imitator_human_v1_mask/` (or
`$QAP_HUMAN_MASK_ROOT`) and adds a lossless `observation.images.zed2i_mask` video per episode.
Episodes without masks get all-zero masks; no instance uses them. The source datasets are not
modified.

*Check:* the log's last lines list one `…/human_H<N>/meta/mask_labels/human_H<N>/observation.images.zed2i_mask/global.json`
per dataset. Each file maps ids to the prompts:

```bash
cat demos/imitator_human_v1_mask/human_H*/meta/mask_labels/*/observation.images.zed2i_mask/global.json
```

**0a-6. Read them back through QAP.** This is week4 stage 4; it needs no camera values yet:

```bash
sbatch -J w4_check --export=ALL,STAGE=clips_check --gres=none qap/scripts/week4.sbatch
```

For each of `cam1`, `cam2`, `cam3` and `zed2i` of the first clip, the log prints:
- the RGB shape;
- the depth feature and the decoded range per channel (or `depth: none`);
- where the masks were found and their label map.

It also writes previews to `qap_runs/week4/perception/check/<clip>_<cam>.png`: RGB, colour-mapped
depth and labelled masks side by side, for one clip of up to three datasets.

*Check:* for the camera you will use (`cam2` unless you pick another), `masks: … in …/human_H<N>;
labels {1: '…', …}` with a non-empty label map, and a `decoded depth` line. In the preview the
depth panel should show the table and objects in the same place as the RGB panel, and the masks
should sit on the objects. `labels {}` means the mask video exists but no label map was found.

### 0b. Camera parameters (`qap/perception/cameras.json`)

**Depth needs no setting.** IG stores depth as a hue video: depth over [0, 4] m maps to hue 0–300°
(`examples/baselines/lerobot_dataset/lerobot_human_dataset.py`, `decode_depth`). QAP decodes it the
same way; `cameras.json` already says so (`depth_encoding "hue"`, `depth_range [0, 4]`,
`depth_scale 1.0`). The `clips_check` log prints the decoded metric depth per camera
(`metric depth …: median … m`), which should be a table distance, roughly 0.5–1.2 m.

**Intrinsics.** Fill in `fx, fy, cx, cy` (pixels at 640×480) in the section of the camera you use
(`"cam2"` by default). IG publishes neither the RealSense model nor its calibration, and the two
usual families differ a lot at 640×480: fx ≈ 385 (D455-class, wide) or fx ≈ 610 (D415 / D435
colour). `clips_check` settles it: for every masked object it prints the size that each candidate
implies (`object 'hamburger': … px at … m -> fx 385: … cm, fx 610: … cm`). Take the fx that gives
real-world sizes, fy = fx, cx = 320, cy = 240. A 3% error in fx moves an object 30 cm off the
optical axis by about 1 cm.

For IG-10K this is already done: `cameras.json` ships fx = fy = 385, cx = 320, cy = 240 for cam1–3.
On human_H17 the ketchup bottle measures 19 × 7.5 cm at fx 385 in cam1 (7.5 cm wide in all three
views) but only 12 × 4.7 cm at fx 610, which is too small for a squeeze bottle. These are
estimates, not a calibration; the caveats section says so.

Add `"human_H<N>/cam2"` keys only for datasets recorded with another camera or resolution. Leave
`T_world_cam` as `null` unless you know the camera-to-world pose (4×4, metres, OpenCV axes).

To use another RealSense view, pass `QAP_HUMAN_CAM=cam1` (or `cam3`) to every week4 stage from
`objects` on: `--export=ALL,STAGE=…,QAP_HUMAN_CAM=cam1`.

*Check:* the JSON parses (`python -m json.tool qap/perception/cameras.json`), and `STAGE=clips`
no longer stops with `fill in [...]` and writes one `clips/<hid>_ep<k>.npz` per clip.

### 0c. FoundationPose (conda env)

**0c-1. Code and weights (login node).**

```bash
git clone https://github.com/NVlabs/FoundationPose ~/FoundationPose
```

The network weights are on Google Drive: in the FoundationPose README, follow "Download all
network weights". Only two folders are needed, and they go to `~/FoundationPose/weights/`:
`2023-10-28-18-33-37` (refiner) and `2024-01-11-20-02-45` (scorer). Download them in a browser
and `scp -r` them to the server, or on the server run `pip install --user gdown` and then
`gdown --folder <the Drive folder link>`.

*Check:*
```bash
ls ~/FoundationPose/weights/2023-10-28-18-33-37 ~/FoundationPose/weights/2024-01-11-20-02-45
```
Each folder should hold a `model_best.pth` and a `config.yml`.

Optional: the README's "Download demo data" (put it in `~/FoundationPose/demo_data/`) lets
0c-3 also run FoundationPose's own demo.

**0c-2. Build the env (job).** This follows the README's "Env setup option 2: conda (local)":
`conda env create -f environment.yml`, PyTorch for CUDA 12.4, pytorch3d and nvdiffrast compiled
with nvcc, `requirements.txt`, then `build_all_conda.sh`. Kaolin is not needed (model-based
setup).

```bash
sbatch -J s4_fpenv --export=ALL,STAGE=fp_env,FP_CUDA=/usr/local/cuda-12.4 qap/scripts/setup_week4.sbatch
```

Set `FP_CUDA` to a CUDA 12.x toolkit from 0a-1, ideally 12.4 to match the PyTorch build. The job
needs internet on the compute node (conda and pip). If compute nodes have none, run the same
commands from the `fp_env)` block of the script on the login node, with `FORCE_CUDA=1`.

*Check:* the log ends with `done fp_env`. Before that, `build_all_conda.sh` reports
`[100%] Built target mycpp` (or similar), and nothing after it prints `ERROR:` from pip.

**0c-3. Smoke test (job, GPU).**

```bash
sbatch -J s4_fpchk --export=ALL,STAGE=fp_check,FP_CUDA=/usr/local/cuda-12.4 qap/scripts/setup_week4.sbatch
```

*Check:* in order, the log prints `torch … available True`, `nvdiffrast CUDA rasteriser ok`, and
`FoundationPose ok: scorer and refiner weights loaded`. With demo data, `run_demo.py` then
tracks the mustard bottle and writes its visualisations under `debug/`. This is the same
environment the `pose` stage uses (`FP_ENV=foundationpose`, `FP_ROOT=$HOME/FoundationPose`; pass
other values with `--export=ALL,STAGE=pose,FP_ENV=…,FP_ROOT=…`).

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
| 13b | RHyME: pairing + stage 2, IG-Sub, official | same stages, `METHOD=rhyme` | yes | 13 (XSkill stage 1) | pairing a few h; stage 2 ~1 day per epoch |
| 13c | ZILOT: train, then plan with oracle / naive goals | `STAGE=zilot_train` / `zilot_eval`, `MAPPING=oracle|naive` | yes | Week 1 episodes; naive: perception tokens | ~6–10 h train; ~6 h per mapping |
| 13d | additions: rules, perceived fix, perceived baselines, per task | `STAGE=extra` | no¹ | 9 and the perceived costs | minutes |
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
  shared words, and every simulated camera (cam1–3, zed2i; the env is built with `hi_res=True`).

**Review every `objects/<task>.json`.** The log prints `prompt -> slot` for each task. Fix any
`"slot"` that is wrong (use `null` for a prompt with no simulator counterpart, such as a hand),
then set `"reviewed": true`. A reviewed map is kept when the stage runs again; meshes and camera
are refreshed. Slot names are often opaque (`103762-0`, `072_electronicscale`), so many correct
pairs score 0 and must be set by hand. Map a human object to the simulator object that plays the
same role, even if it looks different (hamburger -> `005_french-fries`, fish roe ball ->
`069_vagetable`). Two prompts may share one slot (two books, one simulated book): FoundationPose
poses both, and `tokens` keeps the one that moved most in each clip. Two static slots of one
category (TransFood's source and destination bowls) need no particular order: the mask labels'
colour words are unreliable (in H22's cam2 masks "grey small bowl" sits on the cyan bowl), so
`tokens` assigns them per clip by their distances to the moving objects (the spoon starts in the
source bowl). `STAGE=clips_peek,PEEK=human_H<N>` saves labelled start / middle / end previews
if you want to look. Review before `STAGE=clips`:
each clip copies the map, so after a later fix delete `clips/*.npz` and rerun.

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

**Missing masks.** IG's released cam2 masks miss some objects altogether (IG-10K: the bread of
H46, the scanner of H27 in about half the episodes, a bowl of H22, the hamburger of H17, the
bookshelf of H2). GroundingDINO grounds the prompts on the first frame only, so a miss there
removes the object from the episode. Segment those datasets again on cam2 with a lower box
threshold (masks go to `week4/perception/human_masks_cam2`, which `clips` reads first):

```bash
H=human_H46:human_H27:human_H22:human_H17:human_H2
sbatch -J s4_mg2 --export=ALL,STAGE=maskgen,MG_KEY=observation.images.cam2,MG_HIDS=$H,MG_BOX_TH=0.25 qap/scripts/setup_week4.sbatch
sbatch -J s4_mp2 --export=ALL,STAGE=maskpost,MG_KEY=observation.images.cam2,MG_HIDS=$H qap/scripts/setup_week4.sbatch
```

The maskgen log ends with the share of episodes in which each label was grounded. Then delete
`clips/` and `poses/` files of those datasets and run `clips` and `pose` again (both skip the
rest).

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
The perceived taus are calibrated on the feasible calibration steps with a finite perceived cost;
a step whose perceived goal set is empty (or unreachable) abstains. The first log line gives the
share of such feasible steps per pool: it is the perception tier's false-abstention floor.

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
sbatch -J w4_st_act_c --export=ALL,STAGE=state_calib,KIND=act qap/scripts/week4.sbatch   # calib scenes (table D)
# the same with KIND=dp
```

State ACT turned out to be a much stronger executor than gcact (it conditions on a whole
demonstration, gcact on two subgoal states). So the table also scores every labelling method with
the state ACT / DP rollouts as its executor: the method's labels decide which steps run, the
per-scene rollout decides whether they succeed. `state_calib` adds their calibration-scene
rollouts, so section D can choose among gcact, AWR, state ACT and state DP on calibration scenes
only. A task with no recorded planner episode (unseen official tasks) gets its demonstration from
a planner run on seeds 19000–19009, disjoint from the evaluation seeds.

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
  - IG's processor gets IG's level-prefixed id (`L3_TwoRobotX-v1`), which selects the human video
    and the normalisation statistics. Results made before 2026-12-25 used the gym id instead: G0/G1
    were normalised with the L3 statistics and G3/G4 failed. They are invalid. Rerunning `ig_igsub`
    moves them to `igsub_old.json` and redoes every scene.
  - In L2 scenes (G1) the arms are not swapped, as in all of IG's evaluators. QAP's own rollouts
    swap them. The objects are in the same places either way.
- **Official** (`ig_official`): IG's evaluator on `{seen,unseen}_5tasks_env_list.txt` with
  `human/sim_test_config_{seen,unseen}.json`, 10 episodes per env id. The only change is the
  shader (`SHADER=default`, because rt-fast needs OptiX). Output:
  `week4/baselines/ig_<method>/official/*.json`.

### 13b. RHyME (`METHOD=rhyme`)

```bash
sbatch -J w4_rhyme   --mem=256G --export=ALL,STAGE=ig_train,METHOD=rhyme,XS_WORKERS=15,XS_EPOCHS=2,XS_STEPS=<XSkill's last step> qap/scripts/week4.sbatch
sbatch -J w4_rhyme_s --export=ALL,STAGE=ig_igsub,METHOD=rhyme    qap/scripts/week4.sbatch
sbatch -J w4_rhyme_o --export=ALL,STAGE=ig_official,METHOD=rhyme qap/scripts/week4.sbatch
```

RHyME (Kedia et al.) is XSkill whose conditioning comes from automatic retrieval instead of
task-labelled pairs. It needs XSkill's stage-1 encoder, so run it after step 13 with
`METHOD=xskill` has finished stage 1.

- **Pairing** (`qap/week4/rhyme_pair.py`, the first part of `ig_train`):
  - It embeds every human training clip of the 45 tasks with the frozen stage-1 encoder, using
    30 frames spread evenly over the clip: `pairs/library.pt`.
  - It cuts each sim training episode into 4 equal chunks, with 30 evenly spread frames per chunk.
  - For each chunk it retrieves the library clip with the smallest OT distance: cost 1 − cosine,
    RHyME's Sinkhorn with eps 0.05 and 3 iterations. Task labels are not used.
  - It stitches the 4 retrieved clips into a (120, 256) "imagined" demonstration and also keeps
    the episode's own (120, 256) embedding: one `pairs/<repo>.pt` file per repo.
  - It writes `pairs/summary.json`, whose `same_task_rate` (with `chance_rate` beside it) is
    the share of chunks that retrieved a clip of the episode's own task. This is a diagnostic only.
  - It is resumable per repo. Once `summary.json` exists, the pairing step is skipped.
- **Retrieval check** (`STAGE=rhyme_probe`, GPU, ~10 min): the first pairing (2026-12-28) found the right task for only
  2.8% of the chunks (chance 2.1%). We suspected IG's frame sizes: the encoder is trained on frames resized to 144 and
  cropped to 112, but stage 2 and the evaluator resize to 224 before the same crop. The probe (4 episodes of every L0
  repo) ruled this out:

  | Nearest clip has the same task (chance 0.02) | 224 (stage 2) | 144 (encoder training) |
  |---|---|---|
  | human -> other human clips | 1.000 | 1.000 |
  | robot -> other robot episodes | 1.000 | 1.000 |
  | robot -> human (RHyME) | 0.032 | 0.026 |
  | robot -> human, domain means removed | 0.026 | 0.025 |

  - The encoder tells tasks apart within a domain but does not align the human videos with the robot's. The matching
    code and the frame size are not the cause, so RHyME keeps the first pairing (`RHYME_RSIZE` stays unset) and XSkill
    is not retrained.
  - Report the 2.8% next to RHyME's score: about 97% of its imagined demonstrations show another task.
- **Stage 2:** IG's XSkill stage 2 with `rhyme_pairs=<pairs dir>` and
  `rhyme_paired_percent=$RHYME_PCT` (default 0.5).
  - That share of episodes is conditioned on its imagined demonstration and the rest on its own
    embedding, which is RHyME's hybrid dataset.
  - Human videos are not decoded, so it loads faster than XSkill.
  - Everything else is identical to XSkill: the same encoder, data, schedule and `XS_EPOCHS`. It
    writes to `week4/baselines/ig_rhyme/train/` and resumes from `last.pt` like XSkill.
- **Evaluation time and freezes:** XSkill took 1.7 min per scene (535 scenes: ~15 h; official: 400 episodes, ~11 h).
  The first RHyME run (job 71779) froze before its first scene and sat there for 21 h. `ig_graded` now stops a scene
  after `IG_SCENE_TIMEOUT` seconds (900), prints the stack of every thread and restarts the group with the scenes that
  are left. It gives up after two groups in a row without a finished scene. Resubmitting continues from the saved
  scenes. `ig_igsub` and `ig_official` do not depend on each other.
- **Evaluation:** the same evaluator and flags as XSkill (`eval_xskill.py`). The policy sees the
  task's human video at test time. Output: `week4/baselines/ig_rhyme/{igsub.json,official/}`.
  It appears in the table as "RHyME (IG data, XSkill encoder)".
- **Table notes:**
  - Its encoder is our XSkill stage 1 (5 effective epochs, because of IG's LR-schedule bug).
  - Stage 2 of XSkill was stopped early (compute). `last.pt` (written every 2000 steps) is then
    evaluated with its EMA weights. Report the step as a share of IG's 10 epochs = 237,460 steps,
    and note that the learning rate (cosine over `XS_EPOCHS`) had not finished decaying.
  - `XS_STEPS` stops RHyME at the same step of the same schedule, so the two compare fairly.
  - The library is IG's human training clips, and chunks are subsampled to 30 frames, as IG's
    stage 2 does, rather than embedded at every frame.

### 13c. ZILOT (`STAGE=zilot_train`, `zilot_eval`)

```bash
sbatch -J w4_zilot   --export=ALL,STAGE=zilot_train               qap/scripts/week4.sbatch   # resumable
sbatch -J w4_zilot_o --export=ALL,STAGE=zilot_eval,MAPPING=oracle qap/scripts/week4.sbatch
sbatch -J w4_zilot_n --export=ALL,STAGE=zilot_eval,MAPPING=naive  qap/scripts/week4.sbatch
```

ZILOT (Rupf et al., 2024) plans with a goal-conditioned world model so that the visited states
match a goal sequence under optimal transport. The model and planner are ported from
martius-lab/zilot (MIT) into `qap/week4/zilot_model.py` with ZILOT's settings. The data,
spaces and goal mappings are in `qap/week4/zilot.py`.

- **Spaces:**
  - Observation: the flattened object-centric state, 444 dimensions.
  - Goal space: xyz and open fraction of each of the 16 slots, plus the event bits, 76 dimensions.
  - Actions: one decision every 4 control steps (125 per 500-step episode). Each is the
    joint-target change scaled into [-1, 1] by the data's 99.5th percentile, plus the gripper.
- **Training** (`zilot_train`, `ZILOT_STEPS`, default 300k versus ZILOT's 1M):
  - Reward-free, on planner, play and graded episodes, with held-out scenes excluded.
  - Hindsight goals: 60% future, 20% next state, 20% random.
  - Reward −1 per decision until the goal is reached, value scale 125.
  - Output: `runs/zilot/model.pt`, saved every 10k steps; a rerun resumes from it.
  - `log.jsonl` holds the losses. 20% of the goals are random states, mostly unreachable (value
    near −125), so `td_mean` should go well below −10. If it stays near −3, the values are too high.
  - TD targets use the data's next action instead of the learned policy's (`--td-action data`).
    With ZILOT's original target the policy left the data (97% of its actions at the limits) and V
    reached only −3.9 for goals 64 decisions ahead and −8.9 for another task's states.
    That checkpoint is set aside as `model_td_policy.pt` when training starts again.
  - `zilot_train` ends with this check; `STAGE=zilot_diag` repeats it (minutes). V should be about −d for goals d decisions
    ahead and near −125 for random states of another task.
- **Planning:** iCEM (horizon 16, population 512, 4 iterations) maximises −OT between the
  visited and predicted states and the goals. The cost is clip(−V / 125, 0, 1); Sinkhorn uses
  eps 0.02 and 500 iterations. It re-plans at every decision and stops when `evaluate()`
  reports success.
- **Goals:** 16 goal-space states, the first being the start.
  - `oracle`: the IG motion planner run on the evaluation scene itself, outcome-blind and cached
    in `zilot_oracle/goals/`. This is ZILOT's "oracle": the expert trajectory in the agent's own
    goal space.
  - `naive`: the clip's perceived object tokens used as they are. Human slots are matched to
    scene slots by category, unmatched slots keep their reset pose, and events are 0. It runs on
    IG-Sub only, because the official test clips have no perceived tokens.
  - A scene used by several instance steps uses the clip of the first step, so each baseline has
    one rollout per scene.
- **Output:** `week4/baselines/zilot_{oracle,naive}/igsub.json` (oracle also `official.json`).
  The fields are `success`, `steps`, `goal_frac` (ZILOT's share of goals reached in order;
  reached means every moving slot is within 5 cm and its open fraction within 0.25), and
  `planner_success` or `clip`. `goal_frac` is not 0 for a robot that does nothing: the goals before the planner
  first moves an object (about 0.25 in PlaceBookBookcase) already hold at the start. `obj_move` is the largest
  object motion in metres (runs after 2026-12-27). In the table the rows are "ZILOT (oracle goals)" and
  "ZILOT (naive goals)", used like the other realise-all baselines.
- **Check** (`STAGE=zilot_check`, GPU, ~30 min): model and planner against the simulator. It writes
  `runs/zilot/check.json`, never the results, and prints three tables:
  1. *Interface:* the motion planner's actions replayed `raw`, `encoded` as ZILOT sends them (open loop), and with
     `feedback` (each decision aims at the recorded target from where the arm is). Only a failing `feedback` means that
     our action space cannot do the task.
  2. *Planning:* predicted and reached OT cost of the expert's actions and of ZILOT's plans, next to standing still.
  3. *Closed loop:* whole episodes on the calibration tasks with arm sampling std 0.5 (ZILOT), 0.2 and 0.1.
- **What the first check found (2026-12-28):**
  - A bug in our port: each decision ramped the joint targets from the lagging qpos, so the arm fell behind its actions.
    They now start at the last commanded target. Training did not change, so `model.pt` stays valid. Results from
    before the fix (no `protocol: 2`) move to `<mode>_old.json` at the next `zilot_eval`.
  - Plans exploit the world model: predicted cost 1.9 decisions, reached 32.8, standing still 11.4 (from the reset).
    The expert's actions reach 6.4, so the objective itself rewards progress. These numbers include the bug above.
- **What the second check found (2026-12-28, after the fix, 300k steps):**
  - Our action space can do the tasks: `encoded` and `feedback` replays both succeed in 16/16 scenes (`encoded` was 6/16).
  - Plans still exploit the world model. From the reset: ZILOT predicts 2.1 and reaches 23.2, standing still costs 11.4,
    the expert reaches 6.4. Std 0.2 reaches 18.3 and std 0.1 reaches 11.3, which is no better than standing still.
  - Closed loop on the calibration tasks: 1/18 with std 0.5, 0/18 with 0.2 and 0/18 with 0.1, so std 0.5 (ZILOT's own) stays.
- **Training to ZILOT's 1M steps did not help** (third check, 2026-12-28; the 300k model is kept as `model_300k.pt`):
  - Closed loop on the calibration tasks: 0/18 with std 0.5, 0/18 with 0.2 and 0/18 with 0.1.
  - From the reset: ZILOT predicts 6.3 and reaches 40.8, standing still costs 16.7, the expert reaches 9.4. (Costs are in
    each model's own values, so compare them within one check only.)
- **Choice for the evaluation:** 300k steps and std 0.5, the only one of the six settings with a success on the
  calibration tasks (1/18). One success is within noise of zero; the choice gives ZILOT the benefit of the doubt.
  Run both `zilot_eval` jobs with `ZILOT_MODEL=model_300k.pt`. Results store `model_step`, and results of another model
  move to `<mode>_old.json`.
- **Sampling std:** choose it from the check on the calibration tasks only (most successes, then the lowest reached
  cost), then pass `ZILOT_ARM_STD=<std>` to both `zilot_eval` jobs. State the choice in the paper.
- **Table notes:**
  - Trained for 300k steps. Training to ZILOT's 1M was tried and gave 0/18 on the calibration tasks (300k: 1/18).
  - Values are learned with in-data TD targets, not ZILOT's policy targets, which collapsed on our data.
  - Decisions every 4 control steps.
  - The arm sampling std, if it is not ZILOT's 0.5. The test tasks were also seen in the first check
    (2 scenes each), but the std must not be chosen from them.
  - The oracle goals come from the planner, so an oracle row on a scene where the planner fails
    (for example G4) follows a failed trajectory.
  - Naive goals carry no event bits, so pouring-type steps cannot be specified by them.

### 13d. Additions (`STAGE=extra`)

```bash
sbatch -J w4_extra --gres=none --export=ALL,STAGE=extra qap/scripts/week4.sbatch
```

CPU, a few minutes. Needs the labels (step 9) and the perceived costs; trains and rolls out nothing. It writes
`week4/EXTRA.md`. Run the table (step 14) after it: the main table then also has the two rules, Drop-DTW with the
used-once rule, and the fixed perceived rows (QAP and both Drop-DTW versions) averaged over the 3 seeds of the goal head
with 3 contexts.

- **Perceived QAP, fixed.** When perception finds no reachable goal, the step is no longer dropped at once. It is priced
  by the cost of reaching the object, against a threshold of its own (same alpha): the row "by reach cost". The row
  "calib's choice" takes whichever of `abstain` (the old behaviour), `entry` (reach cost) and `realise` (always act) is
  best on calib. Report both, and the old row.
- **Rules.** `names` and `names + reach`. The reach rule measures object positions at reset; its radius is set on calib.
  It never reads the grade.
- **Drop-DTW and partial OT with perceived intent**, without and with the same fix, each tuned on calib. ORCA never
  abstains, so its row is the same for both kinds of intent.
- **Per task**, with intervals that resample the tasks as well.
- **Same policy, different labels**, with paired intervals.
- **Drop-DTW + used-once rule.** Of two realised steps that share a consumable only the cheaper one is kept, as in QAP;
  the price is tuned again on calib. Every step has one candidate match here, so this is QAP with a tuned limit
  (2 * price) instead of the conformal one. Part 1 prints the share of instances where the two agree; it must be 1.
- **All goal heads** (part 7): the perceived rows for 1, 2 and 3 contexts and 3 seeds each, every setting per goal head
  on calib. Needs the costs of week5 `STAGE=contexts` (part of `quick`); missing ones are named and left out.

Check first: no `self-check failed` (the old perceived rows must equal `labels_<split>.json`), and in part 3 the G4 rows,
steps that cannot be done: a good rule realises few of them. In the first run (2027-01-02) calib chose `realise`, which
accepted 69% of them on test (bank). That row is a default ("when unsure, act"), not a judgement; say so wherever it is
quoted. Part 6 shows per task and scene type which steps QAP drops or wrongly accepts.

### 14. Table (`STAGE=table`)

```bash
sbatch -J w4_table --export=ALL,STAGE=table --gres=none qap/scripts/week4.sbatch
```

This writes `week4/RESULTS.md` and `week4/results.json`. Missing pieces are left blank.

- **A. Multi-step val / test.** Each row is a labelling method, with macro-F1 and its 95% CI,
  realise-vs-abstain F1, and two executors:
  - planner: the Week 3 reference;
  - learned: one row per executor that has rollouts on the split (`awr`, `gcact`, `state ACT`,
    `state DP`). For `awr` / `gcact` the perceived rows use their own tier's rollouts. State ACT /
    DP have one rollout per scene, used under every method's labels; they are conditioned on a
    planner demonstration of the task, so in the perceived rows only the labels come from the
    human video.

  The outcome columns are intents achieved, wasted attempts, false abstention, faithfulness, and
  instances fully achieved. "missing" counts realised steps without a recorded rollout.
  Realise-all baselines (IG ×3, RHyME, state ×2, ZILOT ×2) use ORCA's labels with their own rollouts.
- **B. IG-Sub success per grade G0–G4**, plus G4 abstention (QAP abstains; the baselines cannot).
- **C. Official seen / unseen.** QAP (oracle goal, per executor), the planner as reference, IG ×3
  and state ×2.
- **D. Executor choice.** Success per grade on the calibration scenes, for each executor run on
  them (`SPLITS=calib` for gcact / AWR, `STAGE=state_calib` for state ACT / DP), next to the
  planner.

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
- **Estimated intrinsics.** The RealSense intrinsics (fx = fy = 385, principal point at the image
  centre) were estimated from object sizes, not taken from a calibration. A few percent of
  focal error scales object positions off the optical axis by the same few percent.
- **Meshes are the simulator's.** FoundationPose fits the simulated object meshes to the real
  objects in the human clips. Objects whose real shape differs will get worse poses; the
  precision column of stage 8 shows the effect.
- **Camera pose assumption.** Unless `T_world_cam` is given, the human camera is assumed to sit
  where the simulated camera of the same name (`$QAP_HUMAN_CAM`, default cam2) does. A misplaced
  camera shifts every object token.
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
baselines/ig_{act,dp,xskill,rhyme}/{igsub.json,official/,raw/,te_cache/}   baselines/ig_configs/
baselines/ig_rhyme/pairs/{library.pt,<repo>.pt,<repo>.json,summary.json}   baselines/ig_rhyme/train/
baselines/zilot_{oracle,naive}/{igsub,official}.json   baselines/zilot_oracle/goals/   (+ $QAP_DATA_ROOT/runs/zilot/)
RESULTS.md, results.json
```

IG ACT / DP checkpoints go to `runs/qap_w4_<method>-<date>/checkpoints/` in the repository (IG's
trainer writes there). XSkill checkpoints go to `week4/baselines/ig_xskill/train/xskill/experiment/`.
