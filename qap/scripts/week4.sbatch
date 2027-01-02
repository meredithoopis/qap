#!/bin/bash
# Week 4 as Slurm jobs, one stage per job (QOS: one running job per user, <=16 CPUs per job).
# Submit from the repository root; order and details in qap/WEEK4_RUN_GUIDE.md.
#
#   QAP chain
#     sbatch -J w4_costs     --export=ALL,STAGE=costs4      qap/scripts/week4.sbatch
#     sbatch -J w4_labels    --export=ALL,STAGE=labels      qap/scripts/week4.sbatch   # alignment variants (oracle intent)
#     sbatch -J w4_exec      --export=ALL,STAGE=exec,TIERS=oracle qap/scripts/week4.sbatch
#     sbatch -J w4_official  --export=ALL,STAGE=official    qap/scripts/week4.sbatch
#   learned executor: goal-conditioned action chunking (gcact) next to AWR, chosen on calib scenes
#     sbatch -J w4_gc        --export=ALL,STAGE=gc_train    qap/scripts/week4.sbatch
#     sbatch -J w4_exec_cal  --export=ALL,STAGE=exec,TIERS=oracle,SPLITS=calib,EXECUTOR=gcact qap/scripts/week4.sbatch
#     sbatch -J w4_exec_cal  --export=ALL,STAGE=exec,TIERS=oracle,SPLITS=calib,EXECUTOR=awr   qap/scripts/week4.sbatch
#     (then STAGE=exec / STAGE=official with EXECUTOR=gcact for val / test and the official lists)
#   perception tier (after setup: masks, cameras.json, FoundationPose env)
#     sbatch -J w4_objects   --export=ALL,STAGE=objects     qap/scripts/week4.sbatch   # then review the maps
#     sbatch -J w4_check     --export=ALL,STAGE=clips_check qap/scripts/week4.sbatch   # then fill depth_scale
#     sbatch -J w4_clips     --export=ALL,STAGE=clips       qap/scripts/week4.sbatch
#     sbatch -J w4_pose      --export=ALL,STAGE=pose        qap/scripts/week4.sbatch
#     sbatch -J w4_tokens    --export=ALL,STAGE=tokens      qap/scripts/week4.sbatch
#     sbatch -J w4_perc      --export=ALL,STAGE=perceived   qap/scripts/week4.sbatch
#     sbatch -J w4_labels    --export=ALL,STAGE=labels      qap/scripts/week4.sbatch   # again, now with sap_perc_*
#     sbatch -J w4_exec      --export=ALL,STAGE=exec,TIERS="perceived_bank perceived_play" qap/scripts/week4.sbatch
#   baselines
#     sbatch -J w4_st_act    --export=ALL,STAGE=state_train,KIND=act   qap/scripts/week4.sbatch
#     sbatch -J w4_st_act_e  --export=ALL,STAGE=state_eval,KIND=act    qap/scripts/week4.sbatch
#     sbatch -J w4_st_act_c  --export=ALL,STAGE=state_calib,KIND=act   qap/scripts/week4.sbatch   # executor choice (D)
#     (same with KIND=dp)
#     sbatch -J w4_ig_act    --export=ALL,STAGE=ig_train,METHOD=act    qap/scripts/week4.sbatch   # resumable
#     sbatch -J w4_ig_act_s  --export=ALL,STAGE=ig_igsub,METHOD=act    qap/scripts/week4.sbatch
#     sbatch -J w4_ig_act_o  --export=ALL,STAGE=ig_official,METHOD=act qap/scripts/week4.sbatch
#     (same with METHOD=dp and METHOD=xskill; METHOD=rhyme after xskill: it reuses XSkill's stage 1)
#     sbatch -J w4_zilot     --export=ALL,STAGE=zilot_train                qap/scripts/week4.sbatch   # resumable
#     sbatch -J w4_zilot_chk --export=ALL,STAGE=zilot_check                qap/scripts/week4.sbatch   # model vs simulator
#     sbatch -J w4_zilot_o   --export=ALL,STAGE=zilot_eval,MAPPING=oracle  qap/scripts/week4.sbatch   # IG-Sub + official
#     sbatch -J w4_zilot_n   --export=ALL,STAGE=zilot_eval,MAPPING=naive   qap/scripts/week4.sbatch   # IG-Sub only
#   table (CPU)
#     sbatch -J w4_extra     --export=ALL,STAGE=extra --gres=none qap/scripts/week4.sbatch   # rules, perceived fix, per task
#     sbatch -J w4_table     --export=ALL,STAGE=table --gres=none qap/scripts/week4.sbatch
#
# Log: <job-name>_<jobid>.out. Chain without watching: --dependency=afterok:<previous jobid>
#
#SBATCH --job-name=qap_week4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --time=0
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.out
##SBATCH --nodelist=worker-0

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the repository root}"
REPO=$PWD
if command -v conda >/dev/null 2>&1; then conda deactivate 2>/dev/null || true; fi
source .venv/bin/activate
unset MS_ASSET_DIR
export PYTHONPATH=$PWD:${PYTHONPATH:-}
export QAP_DATA_ROOT=${QAP_DATA_ROOT:-$PWD/qap_runs}
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
export QAP_TRIAL_TIMEOUT=${QAP_TRIAL_TIMEOUT:-120}
export QAP_HUMAN_ROOT=${QAP_HUMAN_ROOT:-$PWD/demos/imitator_human_v1}
export QAP_HUMAN_MASK_ROOT=${QAP_HUMAN_MASK_ROOT:-$PWD/demos/imitator_human_v1_mask}   # IG maskgen output
export QAP_HUMAN_CAM=${QAP_HUMAN_CAM:-cam2}   # human camera for perception: cam1|cam2|cam3 (RealSense RGB-D); zed2i has no depth
STAGE=${STAGE:?pass --export=ALL,STAGE=<stage> (see the header)}
PROCS=${PROCS:-$(( ${SLURM_CPUS_PER_TASK:-16} - 1 ))}
DIST=${DIST:-tmd_iqe}                          # Week 2 distance
TIERS=${TIERS:-oracle}                         # exec: oracle | perceived_bank | perceived_play
SPLITS=${SPLITS:-"val test"}                   # exec: instance splits (calib = choose the executor)
EXECUTOR=${EXECUTOR:-awr}                      # exec / official: awr (Week 2) | gcact (qap.week4.gc_act)
POOLS=${POOLS:-"bank play"}                    # perceived: goal-candidate pools
KIND=${KIND:-act}                              # state_*: act | dp
METHOD=${METHOD:-act}                          # ig_*: act | dp | xskill
BACKBONE=${BACKBONE:-dinov2_vitl14}
IG_EPOCHS=${IG_EPOCHS:-10}                     # IG's reference runs use 10 epochs
IG_KEEP=${IG_KEEP:-2}                          # ig_train keeps only this many newest epoch_*.pt (shared disk)
IG_WORKERS=${IG_WORKERS:-$PROCS}             # ig_train data-loader workers (ACT's default 0 = main process, ~1 it/s)
XS_WORKERS=${XS_WORKERS:-2}                    # XSkill loader workers. Stage 1: a batch is ~14 GB in float32, use 6 with --mem=256G. Stage 2 is loader-bound at ~6 GB per worker: use 15
XS_EPOCHS=${XS_EPOCHS:-10}                     # XSkill stage-2 epochs (IG default 10; one epoch = 23,746 batches)
XS_STEPS=${XS_STEPS:-null}                     # stop XSkill / RHyME stage 2 at this step (LR schedule still spans XS_EPOCHS)
ZILOT_ARM_STD=${ZILOT_ARM_STD:-0.5}            # iCEM sampling std of the arm joints (chosen on val with STAGE=zilot_check)
ZILOT_MODEL=${ZILOT_MODEL:-model.pt}            # zilot_eval: checkpoint file in runs/zilot/
SHADER=${SHADER:-default}                      # rt-fast needs OptiX
FP_ENV=${FP_ENV:-foundationpose}               # conda env of FoundationPose
FP_ROOT=${FP_ROOT:-$HOME/FoundationPose}       # FoundationPose checkout (weights/ inside)
SIM_ROOT=${SIM_ROOT:-$PWD/demos/imitator_sim_v1_zed2i}
ROBOT_ROOT=${ROBOT_ROOT:-$PWD/demos/imitator_robot_v1}
R=$QAP_DATA_ROOT/runs
W4=$QAP_DATA_ROOT/week4
LM=examples/baselines/lerobot_dataset
CFG=$LM/config/exp_configs

have_gpu() { [[ -n "${CUDA_VISIBLE_DEVICES:-}" && "${CUDA_VISIBLE_DEVICES}" != "NoDevFiles" ]]; }
have_gpu || export QAP_RENDER_BACKEND=${QAP_RENDER_BACKEND:-none}
need_gpu() {
  have_gpu || { echo "stage $STAGE needs a GPU: submit without --gres=none"; exit 1; }
  nvidia-smi -L || true
  python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" \
    || { echo "GPU $CUDA_VISIBLE_DEVICES on $(hostname) is assigned but CUDA cannot open it; resubmit (another node: --exclude=$(hostname)) or ask the admin"; exit 1; }
}
need() { [[ -e "$1" ]] || { echo "missing $1 ${2:-}"; exit 1; }; }
exec_policy() {   # POLICY and EXEC_TAG of the chosen learned executor
  case "$EXECUTOR" in
    awr)   POLICY=$R/awr_main/policy.pt; EXEC_TAG="" ;;
    gcact) POLICY=$R/gc_act/policy.pt;   EXEC_TAG="--tag gcact" ;;
    *) echo "EXECUTOR must be awr or gcact"; exit 1 ;;
  esac
  need "$POLICY" "(EXECUTOR=$EXECUTOR; gcact needs STAGE=gc_train first)"
}

# IG training: same flags as IG's reference runs (45-task corpus), resumable, own feature cache
ig_common="--human-root $QAP_HUMAN_ROOT --sim-root $SIM_ROOT \
  --task-mapping-file $LM/task_mapping.json \
  --human-task-description-file $LM/task_desc/human_desc.json \
  --sim-task-description-file $LM/task_desc/sim_desc.json \
  --input-mode video_only --task-encoder-type frozen_backbone --frozen-backbone-type $BACKBONE \
  --frozen-backbone-num-frames 10 --frozen-backbone-adapter-layers 1 --frozen-backbone-seq-patches 32 \
  --control-mode pd_joint_pos --total-epochs $IG_EPOCHS --lr 1e-4 --save-epoch-freq 1 \
  --env-id TwoRobotPourCup-v1 --max-episode-steps 500 \
  --human-dataset-file $CFG/human_train_config_45.json --sim-dataset-file $CFG/sim_train_config_45.json"
ig_ckpt() {   # newest checkpoint of $METHOD (empty if none)
  case "$METHOD" in
    act|dp) ls -td runs/qap_w4_${METHOD}-*/checkpoints/final_model.pt 2>/dev/null | head -1 || true ;;
    # stage 2 writes ema_epoch_NNNN.pt (EMA weights, what IG evaluates) after every epoch and
    # last.pt every 2000 steps; last.pt is the newest when a run was stopped mid-epoch
    # (eval_xskill.py then takes its EMA weights). Older IG versions wrote ckpt_<epoch>.pt
    xskill) ls -t "$XS"/xskill/experiment/transfer/{ema_epoch_*,ckpt_*,last}.pt 2>/dev/null | head -1 || true ;;
    rhyme)  ls -t "$RH"/xskill/experiment/transfer/{ema_epoch_*,last}.pt 2>/dev/null | head -1 || true ;;
  esac
}
need_ckpt() { [[ -n "$(ig_ckpt)" ]] || { echo "no $METHOD checkpoint: run STAGE=ig_train,METHOD=$METHOD first"; exit 1; }; }
# IG evaluation flags per method (everything but --eval-config/--output-dir/--num-episodes/--num-envs)
ig_eval_args() {   # $1 = human config, $2 = sim config
  local common="--human-root $QAP_HUMAN_ROOT --sim-root $SIM_ROOT --human-config $1 --sim-config $2 \
    --task-mapping $LM/task_mapping.json --human-task-desc $LM/task_desc/human_desc.json \
    --sim-task-desc $LM/task_desc/sim_desc.json --input-mode video_only --max-episode-steps 500 \
    --sim-backend physx_cpu"
  case "$METHOD" in
    act) echo "--checkpoint $(ig_ckpt) $common \
      --task-encoder-type frozen_backbone --frozen-backbone-type $BACKBONE --frozen-backbone-num-frames 10 \
      --pred-horizon 24 --obs-horizon 1 --action-dim 16 --state-dim 18 --control-mode pd_joint_pos \
      --obs-mode rgb --shader $SHADER" ;;
    dp)  echo "--checkpoint $(ig_ckpt) $common \
      --task-encoder-type frozen_backbone --frozen-backbone-type $BACKBONE --frozen-backbone-num-frames 10 \
      --action-dim 16 --state-dim 18 --obs-horizon 1 --pred-horizon 16 --obs-latent-dim 256 \
      --task-latent-dim 256 --num-diffusion-iters 100 --use-ddim --num-ddim-steps 10 \
      --control-mode pd_joint_pos --obs-mode rgb --shader $SHADER" ;;
    xskill|rhyme) local T=$XS/xskill/experiment/transfer
      [[ $METHOD == rhyme ]] && T=$RH/xskill/experiment/transfer
      echo "--checkpoint $(ig_ckpt) --hydra-config $T/hydra_config.yaml $common \
      --device cuda --temporal-agg --shader $SHADER" ;;
  esac
}
XS=$W4/baselines/ig_xskill/train        # XSkill hydra base_dev_dir
RH=$W4/baselines/ig_rhyme/train         # RHyME stage-2 base_dev_dir (its encoder is XSkill's stage 1)
RHYME_RSIZE=${RHYME_RSIZE:-}            # frame size of RHyME's retrieval: empty = stage 2's 224, 144 = the encoder's own
RHP=$W4/baselines/ig_rhyme/pairs${RHYME_RSIZE:+_r$RHYME_RSIZE}   # RHyME retrieval / imagined demonstrations (qap.week4.rhyme_pair)
RHYME_PCT=${RHYME_PCT:-0.5}             # RHyME paired_percent: share of episodes on imagined demos
xs2_data=("pretrain_path=$XS/xskill/experiment/pretrain"   # XSkill / RHyME stage-2 data and encoder
  "human_root=$QAP_HUMAN_ROOT" "sim_root=$SIM_ROOT" "robot_root=$ROBOT_ROOT"
  "human_dataset_file=$CFG/human_train_config_45.json" "sim_dataset_file=$CFG/sim_train_config_45.json"
  "robot_dataset_file=$CFG/robot_train_config_45.json")
xskill_env() {
  export PYTHONPATH="$REPO/examples/baselines/xskill:$PYTHONPATH"
  export WANDB_MODE=offline HF_HOME=${HF_HOME:-$REPO/.hf_home}
}

echo "$STAGE on $(hostname), job ${SLURM_JOB_ID:-}, $PROCS processes, GPU=${CUDA_VISIBLE_DEVICES:-none}, data root $QAP_DATA_ROOT  $(date)"
start=$(date +%s)

case "$STAGE" in
  costs4)     # Week 3 costs again, now also storing the node states (executor subgoals); same matrices
    need_gpu
    need "$R/${DIST}_k5/ckpt.pt"
    python -m qap.multistep.costs --ckpt "$R/${DIST}_k5/ckpt.pt" --k 30 --dmax inf --overwrite ;;
  objects)    # 4.1: object maps, meshes, simulated camera per calibration / test task
    need_gpu
    python -m qap.perception.objects --procs 4 ;;
  clips_check) # 4.2a: depth encoding and mask availability (prints only)
    python -m qap.perception.clips --check ;;
  clips_peek)  # start / middle / end previews of one human dataset (PEEK=human_H22)
    python -m qap.perception.clips --peek "${PEEK:?pass PEEK=human_H<N>}" ;;
  clips)    # 4.2b: key frames (rgb, metric depth, object masks) of every human clip used
    python -m qap.perception.clips --frames "${FRAMES:-8}" --scale "${SCALE:-0.5}" ;;
  pose)       # 4.3: FoundationPose per object and key frame (FoundationPose conda env)
    need_gpu
    need "$FP_ROOT/weights" "(FoundationPose checkout with weights, see WEEK4_RUN_GUIDE.md)"
    deactivate
    set +u                                  # conda's activation scripts read unset variables
    eval "$(conda shell.bash hook)"
    conda activate "$FP_ENV"
    cd "$FP_ROOT"
    python "$REPO/qap/perception/fp_runner.py" --perc-dir "$W4/perception" --fp-root "$FP_ROOT" ;;
  tokens)     # 4.4: perceived object tokens + goal-head codes per clip
    need_gpu
    need "$R/goal_head_c3/ckpt.pt"
    python -m qap.perception.tokens --goal-ckpt "$R/goal_head_c3/ckpt.pt" ;;
  perceived)  # 4.5: perceived goal sets and reach costs per (scene, clip)
    need_gpu
    for pool in $POOLS; do
      echo "== pool $pool"
      python -m qap.week4.perceived --ckpt "$R/${DIST}_k5/ckpt.pt" --goal-ckpt "$R/goal_head_c3/ckpt.pt" --pool "$pool"
    done ;;
  labels)     # 4.6: labels of every labelling method (CPU, minutes)
    python -m qap.week4.labels ;;
  extra)      # additions: simple rules, perceived QAP fix, perceived baselines, per-task results (CPU, minutes)
    python -m qap.week4.extra ;;
  gc_train)   # 4.7a: goal-conditioned action-chunking executor (alternative to AWR)
    need_gpu
    python -m qap.week4.gc_act --steps "${GC_STEPS:-100000}" ;;
  exec)       # 4.7: learned-executor rollouts per scene (and per clip for the perceived tiers)
    exec_policy
    for t in $TIERS; do
      echo "== tier $t, executor $EXECUTOR, splits $SPLITS"
      # shellcheck disable=SC2086
      python -m qap.week4.executor --policy "$POLICY" --tier "$t" --splits $SPLITS --procs "$PROCS" $EXEC_TAG
    done ;;
  official)   # 4.8: QAP (oracle goal, learned executor) on IG's seen / unseen lists
    exec_policy
    # shellcheck disable=SC2086
    python -m qap.week4.official --policy "$POLICY" --procs "$PROCS" $EXEC_TAG ;;
  state_train) # 4.9a: state-based ACT / DP on object tokens
    need_gpu
    python -m qap.week4.state_bc train --kind "$KIND" ;;
  state_eval) # 4.9b: their rollouts in IG-Sub scenes and on the official lists (policy on CPU per worker)
    need "$R/state_${KIND}/policy.pt"
    python -m qap.week4.state_bc rollout --kind "$KIND" --mode igsub --procs "$PROCS" --device cpu
    python -m qap.week4.state_bc rollout --kind "$KIND" --mode official --procs "$PROCS" --device cpu ;;
  state_calib) # 4.9c: their rollouts on the calibration scenes (executor choice, table section D)
    need "$R/state_${KIND}/policy.pt"
    python -m qap.week4.state_bc rollout --kind "$KIND" --mode igsub --splits calib --procs "$PROCS" --device cpu ;;
  zilot_train) # 4.12a: ZILOT's goal-conditioned TD-MPC2 on planner + play + graded episodes (resumes)
    need_gpu
    python -m qap.week4.zilot train --steps "${ZILOT_STEPS:-300000}"
    python -m qap.week4.zilot diagnose ;;
  zilot_diag)  # is ZILOT's value a time-to-goal? run before zilot_eval (minutes)
    need_gpu
    need "$R/zilot/model.pt"
    python -m qap.week4.zilot diagnose ;;
  zilot_check) # why does ZILOT not move the objects? model and planner against the simulator
    need_gpu
    need "$R/zilot/model.pt"
    python -m qap.week4.zilot_check --scenes "${ZILOT_SCENES:-2}" --closed-scenes "${ZILOT_CLOSED:-6}" --procs "${ZILOT_PROCS:-8}" ;;
  zilot_eval)  # 4.12b: ZILOT planning in IG-Sub scenes (and, oracle only, on the official lists)
    need_gpu
    need "$R/zilot/$ZILOT_MODEL"
    MAPPING=${MAPPING:-oracle}
    python -m qap.week4.zilot rollout --mapping "$MAPPING" --mode igsub --model "$ZILOT_MODEL" --arm-std "${ZILOT_ARM_STD:-0.5}" --procs "${ZILOT_PROCS:-8}" --device cuda
    if [[ $MAPPING == oracle ]]; then
      python -m qap.week4.zilot rollout --mapping oracle --mode official --model "$ZILOT_MODEL" --arm-std "${ZILOT_ARM_STD:-0.5}" --procs "${ZILOT_PROCS:-8}" --device cuda
    fi ;;
  ig_train)   # 4.10a: IG ACT / DP / XSkill on the 45-task corpus (resumes after a kill)
    need_gpu
    case "$METHOD" in
      act|dp)
        mod=examples.baselines.act.train_act_imitator
        extra="--pred-horizon 24 --batch-size 128 --no-include-depth --num-dataload-workers $IG_WORKERS"
        if [[ $METHOD == dp ]]; then
          mod=examples.baselines.diffusion_policy.train_dp_imitator
          extra="--batch-size 256 --num-dataload-workers $IG_WORKERS --unet-dims 352 704 1408 2816"
        fi
        if ls runs/qap_w4_${METHOD}-*/checkpoints/final_model.pt >/dev/null 2>&1; then
          echo "final_model.pt exists: $(ls -td runs/qap_w4_${METHOD}-*/checkpoints/final_model.pt | head -1)"
        else
          RESUME=$(ls -t runs/qap_w4_${METHOD}-*/checkpoints/epoch_*.pt 2>/dev/null | head -1 || true)
          [[ -n "$RESUME" ]] && echo "resuming from $RESUME"
          # /mnt/data is shared and nearly full, and a DP checkpoint is ~7 GB: while training runs,
          # keep only the newest IG_KEEP epoch_*.pt (2 by default, so one complete file survives a
          # crash in the middle of a save)
          ( while sleep 120; do
              ls -t runs/qap_w4_${METHOD}-*/checkpoints/epoch_*.pt 2>/dev/null | tail -n +$(( IG_KEEP + 1 )) | xargs -r rm -f || true
            done ) &
          pruner=$!
          # shellcheck disable=SC2086
          python -m $mod $ig_common $extra --exp-name qap_w4_${METHOD} \
            --te-cache-root "$W4/baselines/ig_${METHOD}/te_cache" ${RESUME:+--resume-from $RESUME}
          kill $pruner 2>/dev/null || true
        fi ;;
      xskill)
        xskill_env
        mkdir -p "$XS"
        pre=$(find "$XS/xskill/experiment/pretrain" -name "*.ckpt" 2>/dev/null | head -1 || true)
        if [[ -z "$pre" ]]; then
          python -m examples.baselines.xskill.scripts.stage1_pretrain_encoder "base_dev_dir=$XS" \
            "human_root=$QAP_HUMAN_ROOT" "sim_root=$SIM_ROOT" "robot_root=$ROBOT_ROOT" \
            num_workers="$XS_WORKERS" pin_memory=False video_backend=pyav
        fi
        # resume stage 2 from its rolling checkpoint (saved every 2000 batches and at each epoch end)
        last="$XS/xskill/experiment/transfer/last.pt"; res=()
        [[ -f "$last" ]] && { echo "resuming stage 2 from $last"; res=("resume_ckpt_path=$last"); }
        python -m examples.baselines.xskill.scripts.stage2_skill_transfer "base_dev_dir=$XS" num_workers="$XS_WORKERS" num_epochs="$XS_EPOCHS" max_train_steps="$XS_STEPS" "${res[@]}" \
          "${xs2_data[@]}" ;;
      rhyme)   # 4.10a': RHyME = XSkill stage 1 + retrieval / imagined pairing + stage 2 on the hybrid data
        xskill_env
        pre=$(find "$XS/xskill/experiment/pretrain" -name "*.ckpt" 2>/dev/null | head -1 || true)
        [[ -n "$pre" ]] || { echo "RHyME uses XSkill's stage-1 encoder: run STAGE=ig_train,METHOD=xskill first"; exit 1; }
        if [[ -f "$RHP/summary.json" ]]; then
          echo "RHyME pairs exist: $RHP/summary.json"
        else
          python -m qap.week4.rhyme_pair --out "$RHP" ${RHYME_RSIZE:+--retrieval-size $RHYME_RSIZE} --procs "$XS_WORKERS" -- "${xs2_data[@]}"
        fi
        mkdir -p "$RH"
        last="$RH/xskill/experiment/transfer/last.pt"; res=()
        [[ -f "$last" ]] && { echo "resuming RHyME stage 2 from $last"; res=("resume_ckpt_path=$last"); }
        python -m examples.baselines.xskill.scripts.stage2_skill_transfer "base_dev_dir=$RH" project_name=rhyme_skill_transfer \
          num_workers="$XS_WORKERS" num_epochs="$XS_EPOCHS" max_train_steps="$XS_STEPS" "${res[@]}" \
          "rhyme_pairs=$RHP" "rhyme_paired_percent=$RHYME_PCT" "${xs2_data[@]}" ;;
      *) echo "METHOD must be act, dp, xskill or rhyme"; exit 1 ;;
    esac ;;
  rhyme_probe) # does RHyME's retrieval find the right task? stage 2's frame size against the encoder's (minutes)
    need_gpu
    xskill_env
    RHYME_RSIZE=${RHYME_RSIZE:-144}
    mkdir -p "$W4/baselines/ig_rhyme/pairs_r$RHYME_RSIZE"
    if [[ -f "$W4/baselines/ig_rhyme/pairs/library.pt" ]]; then      # the stage-2-size library is the same
      cp -n "$W4/baselines/ig_rhyme/pairs/library.pt" "$W4/baselines/ig_rhyme/pairs_r$RHYME_RSIZE/" || true
    fi
    python -m qap.week4.rhyme_pair --probe --retrieval-size "$RHYME_RSIZE" --procs "${XS_WORKERS:-2}" \
      --out "$W4/baselines/ig_rhyme/pairs_r$RHYME_RSIZE" -- "${xs2_data[@]}" ;;
  ig_igsub)   # 4.10b: IG checkpoint in every IG-Sub scene of the val / test instances
    need_gpu
    need_ckpt
    [[ $METHOD == xskill || $METHOD == rhyme ]] && xskill_env
    python -m qap.week4.ig_graded --write-configs
    # shellcheck disable=SC2046
    python -m qap.week4.ig_graded --method "$METHOD" --shader "$SHADER" -- \
      $(ig_eval_args "$W4/baselines/ig_configs/human_igsub.json" "$W4/baselines/ig_configs/sim_igsub.json") ;;
  ig_official) # 4.10c: IG's own evaluator on the seen / unseen lists (10 episodes per env id)
    need_gpu
    need_ckpt
    [[ $METHOD == xskill || $METHOD == rhyme ]] && xskill_env
    out=$W4/baselines/ig_${METHOD}/official
    mkdir -p "$out"
    for split in seen unseen; do
      # shellcheck disable=SC2046
      python -m qap.week4.ig_graded --method "$METHOD" --official --shader "$SHADER" -- \
        --eval-config "$LM/eval/exp_list/${split}_5tasks_env_list.txt" --output-dir "$out" \
        --num-episodes 10 --num-envs 1 \
        $(ig_eval_args "$CFG/human_test_config_${split}.json" "$CFG/sim_test_config_${split}.json")
    done ;;
  ig_check)   # IG's own evaluator on CHECK_ENVS (space separated ids), to cross-check IG-Sub scores; not in the table
    need_gpu
    need_ckpt
    [[ $METHOD == xskill || $METHOD == rhyme ]] && xskill_env
    out=$W4/baselines/ig_${METHOD}/check
    mkdir -p "$out"
    printf '%s\n' ${CHECK_ENVS:-L0_TwoRobotPourKetchupFries-v1 L2_TwoRobotPourKetchupFries-v1 L0_TwoRobotTransFood-v1} > "$out/check_env_list.txt"
    python -m qap.week4.ig_graded --write-configs
    # shellcheck disable=SC2046
    python -m qap.week4.ig_graded --method "$METHOD" --official --shader "$SHADER" -- \
      --eval-config "$out/check_env_list.txt" --output-dir "$out" --num-episodes 10 --num-envs 1 \
      $(ig_eval_args "$W4/baselines/ig_configs/human_igsub.json" "$W4/baselines/ig_configs/sim_igsub.json") ;;
  table)      # 4.11: main results table (CPU, seconds)
    python -m qap.week4.table ;;
  *)
    echo "unknown STAGE=$STAGE"; exit 1 ;;
esac

echo "done $STAGE in $(( ($(date +%s) - start) / 60 )) min  $(date)"
