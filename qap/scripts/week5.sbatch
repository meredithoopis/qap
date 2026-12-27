#!/bin/bash
# Week 5 as Slurm jobs, one stage per job (QOS: one running job per user, <=16 CPUs, <=2 GPUs, <=256G).
# Submit from the repository root; order, times and details in qap/WEEK5_RUN_GUIDE.md.
#
#   now (needs nothing but the finished Week 2-4 outputs):
#     sbatch -J w5_status --export=ALL,STAGE=status --gres=none qap/scripts/week5.sbatch   # what exists, what is missing
#     sbatch -J w5_quick  --export=ALL,STAGE=quick              qap/scripts/week5.sbatch   # every ablation without retraining
#   retraining (resumable: submit the same line again after a stop):
#     sbatch -J w5_train  --gres=gpu:2 --mem=192G --export=ALL,STAGE=train,RUNS="hilp_l2 tmd_iqe_s1" qap/scripts/week5.sbatch
#     sbatch -J w5_train  --export=ALL,STAGE=train,RUNS=hilp_l2 qap/scripts/week5.sbatch   # one GPU
#   after every training:
#     sbatch -J w5_update --export=ALL,STAGE=update             qap/scripts/week5.sbatch   # costs + ranking + tables
#   single stages: costs | ranking | contexts (GPU), tables (CPU, --gres=none)
#
# Log: <job-name>_<jobid>.out; stages that run several processes also write week5/logs/*.log.
#
#SBATCH --job-name=qap_week5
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
STAGE=${STAGE:?pass --export=ALL,STAGE=status|quick|train|update|costs|ranking|contexts|tables}
RUNS=${RUNS:-}                         # train: models of qap/week5/runs.py, space-separated
STEPS=${STEPS:-}                       # train: other number of steps than runs.py (testing only)
COST_JOBS=${COST_JOBS:-4}              # costs: runs priced at the same time on the GPU
CTX_JOBS=${CTX_JOBS:-3}                # contexts: goal heads at the same time on the GPU
CTX_SEEDS=${CTX_SEEDS:-"0 1 2"}
BOOT=${BOOT:-1000}
SPLIT=${SPLIT:-test}                   # tables: split of the figures and the LaTeX table
R=$QAP_DATA_ROOT/runs
E=$QAP_DATA_ROOT/episodes
LOGS=$QAP_DATA_ROOT/week5/logs
mkdir -p "$LOGS"
export R LOGS

have_gpu() { [[ -n "${CUDA_VISIBLE_DEVICES:-}" && "${CUDA_VISIBLE_DEVICES}" != "NoDevFiles" ]]; }
have_gpu || export QAP_RENDER_BACKEND=${QAP_RENDER_BACKEND:-none}
need_gpu() {
  have_gpu || { echo "stage $STAGE needs a GPU: submit without --gres=none"; exit 1; }
  nvidia-smi -L || true
  python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" \
    || { echo "GPU $CUDA_VISIBLE_DEVICES on $(hostname) is assigned but CUDA cannot open it; resubmit (another node: --exclude=$(hostname)) or ask the admin"; exit 1; }
}
need() { [[ -e "$1" ]] || { echo "missing $1 ${2:-}"; exit 1; }; }

# ---------------------------------------------------------------- training
train_one() {   # run, gpu
  local run=$1 gpu=$2 flags log=$LOGS/train_$1.log
  flags=$(python -m qap.week5.runs train-flags "$run") || return 1     # unknown name: never train the defaults
  if [[ -n "$STEPS" ]]; then flags="$flags --steps $STEPS"; fi      # argparse keeps the last value
  echo "$run on GPU $gpu, log $log  $(date)"
  # shellcheck disable=SC2086
  if CUDA_VISIBLE_DEVICES=$gpu python -m qap.quasimetric.train $flags --data "${DATA[@]}" >> "$log" 2>&1; then
    echo "$run finished  $(date)"
  else
    echo "$run FAILED; last lines of $log:"; tail -5 "$log"; return 1
  fi
}

run_train() {
  need_gpu
  [[ -n "$RUNS" ]] || { echo "pass RUNS=\"<model> ...\" (see STAGE=status)"; exit 1; }
  DATA=("$E/mp" "$E/play")
  if [[ -d "$E/graded" ]]; then DATA+=("$E/graded"); fi             # held-out scenes are filtered out, as in Week 2
  local -a gpus todo pids=()
  IFS=, read -ra gpus <<< "$CUDA_VISIBLE_DEVICES"
  read -ra todo <<< "$RUNS"
  local n=${#gpus[@]} k i failed=0
  for ((k = 0; k < n; k++)); do                                     # one queue per GPU
    (
      bad=0
      for ((i = k; i < ${#todo[@]}; i += n)); do train_one "${todo[$i]}" "${gpus[$k]}" || bad=1; done
      exit $bad
    ) &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || failed=1; done
  [[ $failed == 0 ]] || { echo "a training failed (see above); the same command continues from its last checkpoint"; exit 1; }
}

# ---------------------------------------------------------------- costs of every trained model
cost_one() {    # one line of `runs costs`
  local tag
  tag=$(sed -n 's/.*--tag \([^ ]*\).*/\1/p' <<< "$1")
  # shellcheck disable=SC2086
  if python -m qap.multistep.costs $1 > "$LOGS/costs_$tag.log" 2>&1; then
    echo "  $tag done"
  else
    echo "  $tag FAILED; last lines of $LOGS/costs_$tag.log:"; tail -5 "$LOGS/costs_$tag.log"; return 1
  fi
}
export -f cost_one

run_costs() {
  need_gpu
  python -m qap.week5.runs costs > "$LOGS/costs_todo.txt"
  echo "$(wc -l < "$LOGS/costs_todo.txt") cost runs to do, $COST_JOBS at a time"
  # shellcheck disable=SC2016
  xargs -r -a "$LOGS/costs_todo.txt" -d '\n' -P "$COST_JOBS" -I{} bash -c 'cost_one "$1"' _ {}
}

# ---------------------------------------------------------------- goal heads with 1, 2, 3 contexts
context_one() { # contexts, seed
  local c=$1 s=$2 name=goal_head_c$1 log=$LOGS/contexts_c$1_s$2.log
  if [[ "$s" != 0 ]]; then name=${name}_s$s; fi
  if [[ -f "$QAP_DATA_ROOT/week4/costs_perceived_bank_c${c}_s${s}/summary.json" ]]; then echo "  c$c s$s already done"; return 0; fi
  if { [[ -f "$R/$name/ckpt.pt" ]] || python -m qap.intent.goal_head --contexts "$c" --seed "$s"; } > "$log" 2>&1 \
     && python -m qap.week4.perceived --ckpt "$R/tmd_iqe_k5/ckpt.pt" --goal-ckpt "$R/$name/ckpt.pt" --pool bank \
          --tag "c${c}_s${s}" --recode --light >> "$log" 2>&1; then
    echo "  c$c s$s done"
  else
    echo "  c$c s$s FAILED; last lines of $log:"; tail -5 "$log"; return 1
  fi
}
export -f context_one

run_contexts() {
  need_gpu
  need "$QAP_DATA_ROOT/week4/perception/tokens" "(week4 STAGE=tokens)"
  local s c
  # shellcheck disable=SC2016
  for s in $CTX_SEEDS; do for c in 3 2 1; do echo "$c $s"; done; done \
    | xargs -r -P "$CTX_JOBS" -L 1 bash -c 'context_one "$1" "$2"' _
}

run_ranking() { need_gpu; python -m qap.week5.ranking; }

run_tables() {
  python -m qap.week5.ablate --boot "$BOOT"
  python -m qap.week5.analyses --boot "$BOOT"
  python -m qap.week5.report --split "$SPLIT"
}

echo "$STAGE on $(hostname), job ${SLURM_JOB_ID:-}, GPU=${CUDA_VISIBLE_DEVICES:-none}, data root $QAP_DATA_ROOT  $(date)"
start=$(date +%s)
step() { echo "=== $1  $(date +%H:%M)"; }

case "$STAGE" in
  status)   python -m qap.week5.runs status ;;
  train)    run_train ;;
  costs)    run_costs ;;
  ranking)  run_ranking ;;
  contexts) run_contexts ;;
  tables)   run_tables ;;
  update)   step costs; run_costs; step ranking; run_ranking; step tables; run_tables ;;
  quick)    # the first table comes before the slower contexts stage, so there is something to read early
    step costs; run_costs; step ranking; run_ranking; step "tables (contexts still missing)"; run_tables
    step contexts; run_contexts; step tables; run_tables ;;
  *) echo "unknown STAGE=$STAGE"; exit 1 ;;
esac
echo "$STAGE finished in $(( ($(date +%s) - start) / 60 )) min  $(date)"
