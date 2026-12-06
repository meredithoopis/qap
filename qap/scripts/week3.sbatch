#!/bin/bash
# Week 3 as Slurm jobs, one stage per job (QOS: one running job per user, <=16 CPUs per job).
# Submit from the repository root, in this order (see RUN_GUIDE.md, Week 3):
#
#     sbatch -J w3_tests    --export=ALL,STAGE=tests     qap/scripts/week3.sbatch
#     sbatch -J w3_bank     --export=ALL,STAGE=stepbank  qap/scripts/week3.sbatch
#     sbatch -J w3_costs    --export=ALL,STAGE=costs     qap/scripts/week3.sbatch   # DIST=tmd_iqe (default)
#     sbatch -J w3_compose  --export=ALL,STAGE=compose   qap/scripts/week3.sbatch
#     sbatch -J w3_visual   --export=ALL,STAGE=visual    qap/scripts/week3.sbatch
#     sbatch -J w3_eval     --export=ALL,STAGE=eval      qap/scripts/week3.sbatch
#   graph sweep (costs + eval per setting, then a val-only comparison):
#     sbatch -J w3_sweep    --export=ALL,STAGE=sweep     qap/scripts/week3.sbatch
#   independent of the multi-step chain:
#     sbatch -J w3_goal     --export=ALL,STAGE=goalhead  qap/scripts/week3.sbatch
#
# Log: <job-name>_<jobid>.out. Chain jobs without watching: --dependency=afterok:<previous jobid>
#
#SBATCH --job-name=qap_week3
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
if command -v conda >/dev/null 2>&1; then conda deactivate 2>/dev/null || true; fi
source .venv/bin/activate
unset MS_ASSET_DIR
export PYTHONPATH=$PWD:${PYTHONPATH:-}
export QAP_DATA_ROOT=${QAP_DATA_ROOT:-$PWD/qap_runs}
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
# Per planner trial wall-clock limit (G4 attempts run into it; see week2.sbatch).
export QAP_TRIAL_TIMEOUT=${QAP_TRIAL_TIMEOUT:-120}
export QAP_HUMAN_ROOT=${QAP_HUMAN_ROOT:-$PWD/demos/imitator_human_v1}
STAGE=${STAGE:?pass --export=ALL,STAGE=tests|stepbank|costs|compose|visual|eval|sweep|goalhead}
PROCS=${PROCS:-$(( ${SLURM_CPUS_PER_TASK:-16} - 1 ))}
DIST=${DIST:-tmd_iqe}            # distance chosen in Week 2 (stage 6)
CONTEXTS=${CONTEXTS:-3}          # goal head: number of IG levels used as contexts (1, 2 or 3)
SEEDS=${SEEDS:-24}               # step-bank seeds per (task, grade); halves split calib / val
COSTS_TAG=${COSTS_TAG:-}         # eval: read week3/costs_<tag> (a sweep setting) instead of week3/costs
# graph sweep settings, tag:k:dmax  (dmax = 'auto' with the default quantile 0.25, a quantile qX, or 'inf')
SWEEP=${SWEEP:-"k10_q025:10:q0.25 k10_q050:10:q0.5 k10_inf:10:inf k20_inf:20:inf"}   # default costs = k30, no cutoff
R=$QAP_DATA_ROOT/runs

have_gpu() { [[ -n "${CUDA_VISIBLE_DEVICES:-}" && "${CUDA_VISIBLE_DEVICES}" != "NoDevFiles" ]]; }
have_gpu || export QAP_RENDER_BACKEND=${QAP_RENDER_BACKEND:-none}
need_gpu() {
  have_gpu || { echo "stage $STAGE needs a GPU: submit without --gres=none"; exit 1; }
  # Slurm can assign a GPU the job cannot open (CUDA error 304): stop here instead of failing every worker.
  nvidia-smi -L || true
  python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" \
    || { echo "GPU $CUDA_VISIBLE_DEVICES on $(hostname) is assigned but CUDA cannot open it; resubmit (another node: --exclude=$(hostname)) or ask the admin"; exit 1; }
}

echo "$STAGE on $(hostname), job ${SLURM_JOB_ID:-}, $PROCS processes, GPU=${CUDA_VISIBLE_DEVICES:-none}, data root $QAP_DATA_ROOT  $(date)"
start=$(date +%s)

case "$STAGE" in
  tests)      # 3.1: SAP unit tests on 2D grids + the Proposition 6 appendix figure (CPU, minutes)
    python -m pytest qap/tests/test_sap.py -q
    python -m qap.sap.figure_prop6 ;;
  stepbank)   # 3.2: one planner attempt + 2 play episodes + reset image per (task, grade, seed)
    need_gpu
    python -m qap.multistep.stepbank --seeds "$SEEDS" --play 2 --images --procs "$PROCS" ;;
  costs)      # 3.3: test-time graph and reach costs per scene with the Week 2 distance
    need_gpu
    [[ -f "$R/${DIST}_k5/ckpt.pt" ]] || { echo "missing $R/${DIST}_k5/ckpt.pt"; exit 1; }
    python -m qap.multistep.costs --ckpt "$R/${DIST}_k5/ckpt.pt" --k 30 --dmax inf ;;   # chosen by the graph sweep (6b)
  compose)    # 3.4: multi-step instances (calib / val / test), CPU, seconds
    python -m qap.multistep.compose --seeds "$SEEDS" ;;
  visual)     # 3.5: DINOv2 features (Drop-DTW) and the Qwen2.5-VL chooser
    need_gpu
    [[ -d "$QAP_HUMAN_ROOT" ]] || { echo "missing human clips in $QAP_HUMAN_ROOT"; exit 1; }
    python -m qap.multistep.visual --dino --vlm ;;
  eval)       # 3.6: labels, go/no-go, margins, executor (CPU)
    python -m qap.multistep.evaluate --seeds "$SEEDS" --alpha 0.1 --lam 0 ${COSTS_TAG:+--costs-tag "$COSTS_TAG"} ;;
  sweep)      # 3.6b: graph settings (costs ~2 min + eval ~1 min each), compared on val only
    need_gpu
    [[ -f "$R/${DIST}_k5/ckpt.pt" ]] || { echo "missing $R/${DIST}_k5/ckpt.pt"; exit 1; }
    python -m qap.multistep.evaluate --seeds "$SEEDS" --alpha 0.1 --lam 0          # default graph, new variants
    for spec in $SWEEP; do
      IFS=: read -r tag k dm <<< "$spec"
      case "$dm" in q*) dargs=(--dmax auto --dmax-q "${dm#q}") ;; *) dargs=(--dmax "$dm") ;; esac
      echo "=== sweep $tag: k=$k ${dargs[*]}"
      python -m qap.multistep.costs --ckpt "$R/${DIST}_k5/ckpt.pt" --k "$k" "${dargs[@]}" --tag "$tag"
      python -m qap.multistep.evaluate --seeds "$SEEDS" --alpha 0.1 --lam 0 --costs-tag "$tag"
    done
    echo "=== val-only comparison"
    python -m qap.multistep.evaluate --compare ;;
  goalhead)   # 3.7: goal head g_phi + segmentation check (reuses an existing checkpoint unless RETRAIN=1)
    need_gpu
    GH_EVAL=""
    if [[ -f "$R/goal_head_c${CONTEXTS}/ckpt.pt" && "${RETRAIN:-0}" != 1 ]]; then GH_EVAL=--eval-only; fi
    python -m qap.intent.goal_head --contexts "$CONTEXTS" $GH_EVAL
    python -m qap.intent.segmentation --ckpt "$R/goal_head_c${CONTEXTS}/ckpt.pt" ;;
  *) echo "unknown STAGE=$STAGE"; exit 1 ;;
esac
echo "$STAGE finished in $(( ($(date +%s) - start) / 60 )) min  $(date)"
