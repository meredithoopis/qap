#!/bin/bash
# Week 4 one-time setup as Slurm jobs (see WEEK4_RUN_GUIDE.md, section 0). Submit from the repo root:
#
#     sbatch -J s4_mgenv  --export=ALL,STAGE=maskgen_env,MG_GPU=4090 qap/scripts/setup_week4.sbatch   # or 5090
#     sbatch -J s4_masks  --export=ALL,STAGE=maskgen                 qap/scripts/setup_week4.sbatch
#     sbatch -J s4_mpost  --export=ALL,STAGE=maskpost --gres=none    qap/scripts/setup_week4.sbatch
#     sbatch -J s4_fpenv  --export=ALL,STAGE=fp_env                  qap/scripts/setup_week4.sbatch
#     sbatch -J s4_fpchk  --export=ALL,STAGE=fp_check                qap/scripts/setup_week4.sbatch
#
#SBATCH --job-name=qap_setup4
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
export PYTHONUNBUFFERED=1
export QAP_DATA_ROOT=${QAP_DATA_ROOT:-$PWD/qap_runs}
export QAP_HUMAN_ROOT=${QAP_HUMAN_ROOT:-$PWD/demos/imitator_human_v1}
export QAP_HUMAN_MASK_ROOT=${QAP_HUMAN_MASK_ROOT:-$PWD/demos/imitator_human_v1_mask}
STAGE=${STAGE:?pass --export=ALL,STAGE=maskgen_env|maskgen|maskpost|fp_env|fp_check}
MG=$REPO/examples/baselines/lerobot_dataset/maskgen
GS2=${GS2_ROOT:-$(cd "$REPO/.." && pwd)/Grounded-SAM-2}     # IG's default location: next to the repo
BERT=${BERT:-$GS2/bert-base-uncased}
MASKGEN_OUT=${MASKGEN_OUT:-$QAP_DATA_ROOT/week4/maskgen_raw}  # intermediate packbits masks
LIST=$QAP_DATA_ROOT/week4/perception/needed_clips.txt
KEY=observation.images.zed2i
FP_ENV=${FP_ENV:-foundationpose}
FP_ROOT=${FP_ROOT:-$HOME/FoundationPose}
FP_CUDA=${FP_CUDA:-/usr/local/cuda}                           # CUDA toolkit with nvcc for the FP builds

need() { [[ -e "$1" ]] || { echo "missing $1 ${2:-}"; exit 1; }; }
echo "$STAGE on $(hostname), job ${SLURM_JOB_ID:-}, GPU=${CUDA_VISIBLE_DEVICES:-none}  $(date)"
start=$(date +%s)

case "$STAGE" in
  maskgen_env)   # build IG's maskgen env (uv, $MG/.venv) and its GroundingDINO CUDA extension
    need "$GS2/sam2" "(clone Grounded-SAM-2 next to the repo first)"
    command -v uv >/dev/null || { echo "uv not found: pip install --user uv (login node)"; exit 1; }
    cd "$MG"
    bash use_pyproject.sh "${MG_GPU:?pass MG_GPU=4090 (CUDA 12.1) or MG_GPU=5090 (CUDA 13.0)}"
    GS2_ROOT=$GS2 MASKGEN_CUDA_HOME=${MG_CUDA:-} bash setup_maskgen_env.sh ;;   # ends with "maskgen deps ok"

  maskgen)       # Grounded-SAM-2 masks for the zed2i video of every clip the instances use
    need "$MG/.venv/bin/activate" "(run STAGE=maskgen_env first)"
    for f in "$GS2/checkpoints/sam2.1_hiera_large.pt" "$GS2/gdino_checkpoints/groundingdino_swint_ogc.pth" "$BERT/config.json"; do
      need "$f" "(download the models, WEEK4_RUN_GUIDE.md 0a)"
    done
    source .venv/bin/activate; export PYTHONPATH=$PWD
    mkdir -p "$(dirname "$LIST")"
    python -m qap.perception.clips --list "$LIST"          # main venv: '<hid> <episode>' per clip
    deactivate
    source "$MG/.venv/bin/activate"
    n=0; fail=0; total=$(wc -l < "$LIST")
    while read -r hid ep; do
      n=$((n + 1))
      echo "[maskgen $n/$total] $hid episode $ep"
      python "$MG/mask_gen_whole.py" --dataset-root "$QAP_HUMAN_ROOT" --output-root "$MASKGEN_OUT" \
        --task-domain human --task-id "$hid" --episode-id "$ep" --video-key "$KEY" \
        --object-list "$MG/object_list_all.json" --object-group auto --gs2-root "$GS2" \
        --sam2-checkpoint "$GS2/checkpoints/sam2.1_hiera_large.pt" --sam2-config configs/sam2.1/sam2.1_hiera_l.yaml \
        --gdino-config "$GS2/grounding_dino/groundingdino/config/GroundingDINO_SwinT_OGC.py" \
        --gdino-checkpoint "$GS2/gdino_checkpoints/groundingdino_swint_ogc.pth" --bert-base-path "$BERT" \
        --box-threshold 0.35 --text-threshold 0.25 --max-boxes-per-label 3 --infer-boxes-per-label-from-prompt \
        --video-backend torchcodec --mask-storage packbits --no-save-frame-images --no-save-vis-grid < /dev/null \
        || { echo "  FAILED: $hid episode $ep"; fail=$((fail + 1)); }
    done < "$LIST"
    echo "maskgen: $n clips, $fail failed (rerun to retry: finished episodes are skipped)"
    find "$MASKGEN_OUT" -name "episode_*.jsonl" | wc -l | xargs echo "episode-camera jsonl files:" ;;

  maskpost)      # copy the needed human datasets and add the zed2i_mask videos + label maps
    need "$LIST" "(run STAGE=maskgen first)"
    source "$MG/.venv/bin/activate"
    hids=$(cut -d' ' -f1 "$LIST" | sort -u | paste -sd, -)
    resume=""; [[ -d "$QAP_HUMAN_MASK_ROOT" ]] && resume="--resume"
    # episodes without masks (not used by any instance) get all-zero mask videos
    python "$MG/postprocess_maskgen_whole_to_lerobot.py" --source-root "$QAP_HUMAN_ROOT" \
      --mask-root "$MASKGEN_OUT" --output-root "$QAP_HUMAN_MASK_ROOT" --mode batch --task-ids "$hids" \
      --copy-selected-tasks-only --video-keys "$KEY" --missing-policy zero --save-label-map $resume
    ls "$QAP_HUMAN_MASK_ROOT"/*/meta/mask_labels/*/${KEY}_mask/global.json ;;

  fp_env)        # FoundationPose conda env, following its README "Env setup option 2: conda (local)"
    need "$FP_ROOT/environment.yml" "(git clone https://github.com/NVlabs/FoundationPose $FP_ROOT first)"
    need "$FP_CUDA/bin/nvcc" "(set FP_CUDA to a CUDA 12.x toolkit)"
    set +u                                  # conda's activation scripts read unset variables
    eval "$(conda shell.bash hook)"
    cd "$FP_ROOT"
    conda env list | grep -qE "^$FP_ENV[[:space:]]" || conda env create -f environment.yml -n "$FP_ENV"
    conda activate "$FP_ENV"
    export CUDA_HOME=$FP_CUDA PATH="$FP_CUDA/bin:$PATH" FORCE_CUDA=1
    python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
    python -m pip install --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git"
    python -m pip install --no-build-isolation "git+https://github.com/NVlabs/nvdiffrast.git"
    python -m pip install -r requirements.txt
    bash build_all_conda.sh ;;

  fp_check)      # imports, CUDA rasteriser, both networks' weights; the demo if demo_data/ exists
    set +u
    eval "$(conda shell.bash hook)"
    conda activate "$FP_ENV"
    cd "$FP_ROOT"
    export CUDA_HOME=$FP_CUDA PATH="$FP_CUDA/bin:$PATH"
    python - <<'PY'
import sys
sys.path.insert(0, ".")
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
import nvdiffrast.torch as dr
dr.RasterizeCudaContext()
print("nvdiffrast CUDA rasteriser ok")
import trimesh  # noqa: F401
from estimater import FoundationPose, PoseRefinePredictor, ScorePredictor  # noqa: F401
ScorePredictor()
PoseRefinePredictor()
print("FoundationPose ok: scorer and refiner weights loaded")
PY
    if [[ -d demo_data ]]; then python run_demo.py; else echo "(no demo_data/: demo skipped)"; fi ;;

  *) echo "unknown STAGE=$STAGE"; exit 1 ;;
esac
echo "done $STAGE in $(( ($(date +%s) - start) / 60 )) min  $(date)"
