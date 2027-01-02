#!/bin/bash
# Multi-object pilot (PutBox with two boxes), one stage per job. See qap/PILOT_RUN_GUIDE.md.
#
#     sbatch -J pilot_look    --export=ALL,STAGE=look    qap/scripts/pilot.sbatch   # layout + pictures: check them first
#     sbatch -J pilot_record  --export=ALL,STAGE=record  qap/scripts/pilot.sbatch   # planner attempts and play
#     sbatch -J pilot_score   --export=ALL,STAGE=score   qap/scripts/pilot.sbatch   # current distance model vs. rules
#     sbatch -J pilot_why     --export=ALL,STAGE=why     qap/scripts/pilot.sbatch   # which input features the model reacts to
#     sbatch -J pilot_reach   --export=ALL,STAGE=reach   qap/scripts/pilot.sbatch   # does the price follow the robot's reach
#
# Every stage needs a GPU: SAPIEN cannot even load the robot without a rendering device.
# Log: <job-name>_<jobid>.out
#
#SBATCH --job-name=qap_pilot
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=0
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the repository root}"
if command -v conda >/dev/null 2>&1; then conda deactivate 2>/dev/null || true; fi
source .venv/bin/activate
unset MS_ASSET_DIR
export PYTHONPATH=$PWD:${PYTHONPATH:-}
export QAP_DATA_ROOT=${QAP_DATA_ROOT:-$PWD/qap_runs}
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
export QAP_TRIAL_TIMEOUT=${QAP_TRIAL_TIMEOUT:-120}
STAGE=${STAGE:?pass --export=ALL,STAGE=look|record|score|why|reach}
PROCS=${PROCS:-$(( ${SLURM_CPUS_PER_TASK:-16} - 1 ))}
SEEDS=${SEEDS:-32}               # per condition; the first CALIB set tau and lambda
CALIB=${CALIB:-12}
DIST=${DIST:-tmd_iqe}            # the finished main model; nothing is trained here

have_gpu() { [[ -n "${CUDA_VISIBLE_DEVICES:-}" && "${CUDA_VISIBLE_DEVICES}" != "NoDevFiles" ]]; }
have_gpu || { echo "stage $STAGE needs a GPU: submit without --gres=none"; exit 1; }

echo "$STAGE on $(hostname), job ${SLURM_JOB_ID:-}, $PROCS processes, GPU=${CUDA_VISIBLE_DEVICES:-none}, data root $QAP_DATA_ROOT  $(date)"
start=$(date +%s)
case "$STAGE" in
  look)   python -m qap.pilot.record look --procs "$PROCS" ;;
  record) python -m qap.pilot.record scenes --seeds "$SEEDS" --procs "$PROCS" ;;
  score|why|reach)
    python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" \
      || { echo "GPU $CUDA_VISIBLE_DEVICES on $(hostname) cannot be opened; resubmit with --exclude=$(hostname)"; exit 1; }
    extra=(--calib "$CALIB")
    [[ $STAGE == reach ]] && extra=()                     # no thresholds are set there
    python -m "qap.pilot.$STAGE" --ckpt "$QAP_DATA_ROOT/runs/${DIST}_k5/ckpt.pt" ${extra[@]+"${extra[@]}"} ;;
  *) echo "unknown STAGE=$STAGE"; exit 1 ;;
esac
echo "$STAGE finished in $(( ($(date +%s) - start) / 60 )) min  $(date)"
