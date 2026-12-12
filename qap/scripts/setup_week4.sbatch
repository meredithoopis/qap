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
# A virtualenv active in the submitting shell leaks in through --export=ALL, and `uv pip install`
# would then install maskgen's packages into it instead of the maskgen env: drop it.
if [[ -n "${VIRTUAL_ENV:-}" ]]; then
  PATH=$(printf '%s' "$PATH" | tr ':' '\n' | grep -vxF "$VIRTUAL_ENV/bin" | paste -sd: -)
  unset VIRTUAL_ENV
fi
export UV_LINK_MODE=copy                  # cache and envs are on different filesystems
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
KEY=${MG_KEY:-observation.images.zed2i}                      # camera to segment (maskgen, maskpost)
# zed2i masks go into the copy of the datasets; any other camera into its own root, which
# qap.perception.common.mask_roots() checks first (only the datasets segmented again are there)
if [[ "$KEY" == observation.images.zed2i ]]; then MASK_OUT=$QAP_HUMAN_MASK_ROOT
else MASK_OUT=$QAP_DATA_ROOT/week4/perception/human_masks_${KEY##*.}; fi
MG_BOX_TH=${MG_BOX_TH:-0.35}                                  # GroundingDINO box threshold (IG: 0.35)
# MG_HIDS=human_H46:human_H27 limits maskgen / maskpost to these datasets (':'-separated)
FP_ENV=${FP_ENV:-foundationpose}
FP_ROOT=${FP_ROOT:-$HOME/FoundationPose}
FP_CUDA=${FP_CUDA:-/usr/local/cuda}                           # CUDA toolkit with nvcc for the FP builds

FFMPEG=${FFMPEG:-$HOME/ffmpeg-lib}                           # conda prefix with FFmpeg 6 (shared libs + binary)

need() { [[ -e "$1" ]] || { echo "missing $1 ${2:-}"; exit 1; }; }
fp_host_compiler() {   # the active env's gcc for nvcc, torch extensions and CMake; fail fast if nvcc rejects it
  local t
  CC=$(command -v "${CC:-gcc}" || command -v gcc); CXX=$(command -v "${CXX:-g++}" || command -v g++)
  export CC CXX CUDAHOSTCXX=$CXX
  echo "host compiler: $CXX ($("$CXX" -dumpfullversion 2>/dev/null || "$CXX" -dumpversion)), nvcc $(nvcc --version | grep -o 'release [0-9.]*')"
  t=$(mktemp -d)
  echo '__global__ void k() {} int main() { k<<<1, 1>>>(); return 0; }' > "$t/t.cu"
  nvcc -ccbin "$CXX" "$t/t.cu" -o "$t/t" || { echo "nvcc rejects $CXX (CUDA 12.2 needs gcc <= 12; see FP_GCC)"; exit 1; }
  rm -rf "$t"; echo "nvcc + host compiler ok"
}
use_ffmpeg() {   # torchcodec (mask generation) and the mask-video encoder need FFmpeg 4-7 shared libraries
  need "$FFMPEG/lib/libavutil.so" "(conda create -y -p $FFMPEG -c conda-forge ffmpeg=6, WEEK4_RUN_GUIDE.md 0a-1)"
  export LD_LIBRARY_PATH="$FFMPEG/lib:${LD_LIBRARY_PATH:-}" PATH="$PATH:$FFMPEG/bin"
}
# On the CUDA 12.1 stack (torch 2.5.1) torchcodec is 0.1.1, which lacks the seek_mode argument IG's
# video_utils passes, so frames are decoded with pyav through torchvision 0.20's VideoReader. That
# reader calls av.open(..., metadata_errors=...), which PyAV 14 removed, and IG's pyproject only asks
# for av>=13: keep PyAV 13 in the maskgen env (no-op when it is already there).
pin_av() {
  uv pip install --python "$MG/.venv/bin/python" "av>=13.0,<14"
}
echo "$STAGE on $(hostname), job ${SLURM_JOB_ID:-}, GPU=${CUDA_VISIBLE_DEVICES:-none}  $(date)"
start=$(date +%s)

case "$STAGE" in
  maskgen_env)   # build IG's maskgen env (uv, $MG/.venv) and its GroundingDINO CUDA extension
    need "$GS2/sam2" "(clone Grounded-SAM-2 next to the repo first)"
    command -v uv >/dev/null || { echo "uv not found: pip install --user uv (login node)"; exit 1; }
    # GroundingDINO's setup.py lists explicit -gencode flags (sm_70..sm_86 below CUDA 13), so torch adds
    # no flags for the GPU it builds on: an H100 (sm_90) would fail with "no kernel image is available".
    # Add sm_$GPU_ARCH (default 90 = H100) to that list once.
    python3 - "$GS2/grounding_dino/setup.py" "${GPU_ARCH:-90}" <<'PY'
import sys
from pathlib import Path
p, arch = Path(sys.argv[1]), sys.argv[2]
t = p.read_text(encoding="utf-8")
flag = f'"-gencode=arch=compute_{arch},code=sm_{arch}",'
anchor = '"-gencode=arch=compute_86,code=sm_86",'
if flag in t:
    print(f"GroundingDINO setup.py already builds sm_{arch}")
elif anchor not in t:
    sys.exit(f"cannot find {anchor} in {p}: add {flag} to its nvcc flags by hand")
else:
    p.write_text(t.replace(anchor, anchor + "\n            " + flag), encoding="utf-8")
    print(f"patched {p}: + sm_{arch}")
PY
    use_ffmpeg
    cd "$MG"
    bash use_pyproject.sh "${MG_GPU:?pass MG_GPU=4090 (CUDA 12.1) or MG_GPU=5090 (CUDA 13.0)}"
    GS2_ROOT=$GS2 MASKGEN_CUDA_HOME=${MG_CUDA:-} MASKGEN_FFMPEG_LIB_DIR=$FFMPEG/lib \
      bash setup_maskgen_env.sh                  # ends with "maskgen deps ok"
    [[ "$MG_GPU" == 5090 ]] || pin_av
    # IG's smoke test does not notice when GroundingDINO's CUDA ops fail to load (it then warns
    # "Running on CPU mode Only!" and the GPU path fails later): check them on this GPU.
    "$MG/.venv/bin/python" - <<'PY'
import av
import torch
import sam2  # noqa: F401
from groundingdino import _C  # noqa: F401
print("maskgen env:", torch.__file__)
print(f"GroundingDINO CUDA ops ok (torch {torch.__version__}, GPU {torch.cuda.get_device_name(0)})")
print(f"PyAV {av.__version__}")
PY
    ;;

  maskgen)       # Grounded-SAM-2 masks for the zed2i video of every clip the instances use
    need "$MG/.venv/bin/activate" "(run STAGE=maskgen_env first)"
    for f in "$GS2/checkpoints/sam2.1_hiera_large.pt" "$GS2/gdino_checkpoints/groundingdino_swint_ogc.pth" "$BERT/config.json"; do
      need "$f" "(download the models, WEEK4_RUN_GUIDE.md 0a)"
    done
    source .venv/bin/activate; export PYTHONPATH=$PWD
    mkdir -p "$(dirname "$LIST")"
    python -m qap.perception.clips --list "$LIST"          # main venv: '<hid> <episode>' per clip
    deactivate
    RUN=$LIST
    if [[ -n "${MG_HIDS:-}" ]]; then
      RUN=$LIST.${KEY##*.}.sel
      grep -E "^(${MG_HIDS//:/|}) " "$LIST" > "$RUN" || { echo "no clip of $MG_HIDS in $LIST"; exit 1; }
    fi
    echo "maskgen: $KEY, box threshold $MG_BOX_TH, $(wc -l < "$RUN") clips${MG_HIDS:+ of $MG_HIDS}"
    BACKEND=${MG_BACKEND:-pyav}          # torchcodec only works on the CUDA 13.0 (5090) stack
    [[ "$BACKEND" == pyav ]] && pin_av
    source "$MG/.venv/bin/activate"
    use_ffmpeg
    # mask_gen_whole.py catches decoding errors, skips the camera and still exits 0: decode two frames
    # of the first clip here so a broken decoder stops the job now, not after every clip has failed.
    read -r hid0 _ < "$RUN"
    vid0=$(find "$QAP_HUMAN_ROOT/$hid0/videos/$KEY" -name "*.mp4" | sort | head -1)
    need "$vid0" "(no $KEY video for $hid0 under $QAP_HUMAN_ROOT)"
    python - "$REPO/examples/baselines/lerobot_dataset" "$vid0" "$BACKEND" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import av
from video_utils import decode_video_frames
f = decode_video_frames(sys.argv[2], [0.0, 0.5], tolerance_s=0.2, backend=sys.argv[3])
print(f"decoder ok: {sys.argv[3]} (PyAV {av.__version__}), frames {tuple(f.shape)} from {sys.argv[2]}")
# STAGE=maskpost writes the mask videos with PyAV's own FFmpeg and the libx264rgb encoder
print("PyAV libx264rgb encoder:", "yes" if "libx264rgb" in av.codecs_available else "NO (STAGE=maskpost will fail)")
PY
    n=0; fail=0; noboxes=""; total=$(wc -l < "$RUN")
    runlog=$(mktemp)
    while read -r hid ep; do
      n=$((n + 1))
      e3=$(printf '%03d' "$ep")
      echo "[maskgen $n/$total] $hid episode $ep"
      python "$MG/mask_gen_whole.py" --dataset-root "$QAP_HUMAN_ROOT" --output-root "$MASKGEN_OUT" \
        --task-domain human --task-id "$hid" --episode-id "$ep" --video-key "$KEY" \
        --object-list "$MG/object_list_all.json" --object-group auto --gs2-root "$GS2" \
        --sam2-checkpoint "$GS2/checkpoints/sam2.1_hiera_large.pt" --sam2-config configs/sam2.1/sam2.1_hiera_l.yaml \
        --gdino-config "$GS2/grounding_dino/groundingdino/config/GroundingDINO_SwinT_OGC.py" \
        --gdino-checkpoint "$GS2/gdino_checkpoints/groundingdino_swint_ogc.pth" --bert-base-path "$BERT" \
        --box-threshold "$MG_BOX_TH" --text-threshold 0.25 --max-boxes-per-label 3 --infer-boxes-per-label-from-prompt \
        --video-backend "$BACKEND" --mask-storage packbits --no-save-frame-images --no-save-vis-grid \
        < /dev/null 2>&1 | tee "$runlog" || true
      # success = the episode index exists (the script exits 0 even when it skipped the camera)
      if [[ -s "$MASKGEN_OUT/$hid/episode_$e3/$KEY/episode_$e3.jsonl" ]]; then
        :
      elif grep -q "no boxes found" "$runlog"; then
        echo "  NO BOXES: $hid episode $ep (GroundingDINO found none of the prompted objects)"
        noboxes="$noboxes $hid:$ep"
      else
        echo "  FAILED: $hid episode $ep"; fail=$((fail + 1))
      fi
    done < "$RUN"
    rm -f "$runlog"
    python3 "$REPO/qap/perception/maskgen_summary.py" "$MASKGEN_OUT" "$KEY" $(cut -d' ' -f1 "$RUN" | sort -u)
    echo "maskgen: $n clips, $fail failed, $(wc -w <<< "$noboxes") without boxes${noboxes:+ (}${noboxes# }${noboxes:+)}"
    echo "  (rerun to retry: episodes that already have a .jsonl are skipped)"
    find "$MASKGEN_OUT" -name "episode_*.jsonl" -size +0 | wc -l | xargs echo "episode-camera jsonl files:"
    (( fail == 0 )) || { echo "maskgen: $fail clips failed, see the [mask_gen_whole] error lines above"; exit 1; } ;;

  maskpost)      # copy the needed human datasets and add the zed2i_mask videos + label maps
    need "$LIST" "(run STAGE=maskgen first)"
    source "$MG/.venv/bin/activate"
    use_ffmpeg
    hids=$(cut -d' ' -f1 "$LIST" | sort -u | paste -sd, -)
    [[ -n "${MG_HIDS:-}" ]] && hids=${MG_HIDS//:/,}
    resume=""; [[ -d "$MASK_OUT" ]] && resume="--resume"
    echo "maskpost: $KEY masks of $hids -> $MASK_OUT"
    # episodes without masks (not used by any instance) get all-zero mask videos.
    # --no-skip-existing-mask-videos: the copied datasets already hold IG's released *_mask videos;
    # by default the script keeps an existing video and only rewrites global.json, so the old masks
    # would be read with the new label ids
    python "$MG/postprocess_maskgen_whole_to_lerobot.py" --source-root "$QAP_HUMAN_ROOT" \
      --mask-root "$MASKGEN_OUT" --output-root "$MASK_OUT" --mode batch --task-ids "$hids" \
      --copy-selected-tasks-only --video-keys "$KEY" --missing-policy zero --save-label-map \
      --no-skip-existing-mask-videos $resume
    ls "$MASK_OUT"/*/meta/mask_labels/*/${KEY}_mask/global.json
    for g in "$MASK_OUT"/*/meta/mask_labels/*/${KEY}_mask/global.json; do echo "$g: $(tr -d '\n ' < "$g")"; done ;;

  fp_env)        # FoundationPose conda env, following its README "Env setup option 2: conda (local)"
    need "$FP_ROOT/environment.yml" "(git clone https://github.com/NVlabs/FoundationPose $FP_ROOT first)"
    need "$FP_CUDA/bin/nvcc" "(set FP_CUDA to a CUDA 12.x toolkit)"
    set +u                                  # conda's activation scripts read unset variables
    eval "$(conda shell.bash hook)"
    cd "$FP_ROOT"
    conda env list | grep -qE "^$FP_ENV[[:space:]]" || conda env create -f environment.yml -n "$FP_ENV"
    conda activate "$FP_ENV"
    # environment.yml is unpinned and now pulls gcc 15 and Eigen 5; nvcc 12.x accepts gcc <= 12
    # (FP_GCC to change) and FoundationPose's C++ code is written against Eigen 3.4
    conda install -y -n "$FP_ENV" -c conda-forge "gcc_impl_linux-64=${FP_GCC:-12}.*" \
      "gxx_impl_linux-64=${FP_GCC:-12}.*" "eigen=3.4.*"
    conda deactivate; conda activate "$FP_ENV"         # re-run the compiler activation scripts
    # FORCE_CUDA + an explicit arch list: build the CUDA kernels for this GPU even if detection fails
    export CUDA_HOME=$FP_CUDA PATH="$FP_CUDA/bin:$PATH" FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-9.0}
    export CMAKE_POLICY_VERSION_MINIMUM=3.5           # CMake 4 rejects old cmake_minimum_required lines
    fp_host_compiler
    python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
    python -m pip install --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git"
    python -m pip install --no-build-isolation "git+https://github.com/NVlabs/nvdiffrast.git"
    python -m pip install -r requirements.txt
    # recent warp-lang wheels on PyPI are CUDA 13 builds (driver >= 580) and fall back to CPU on
    # older drivers; FoundationPose runs its depth filters as Warp CUDA kernels. 1.11 = CUDA 12.8
    python -m pip install "warp-lang<1.12"
    bash build_all_conda.sh ;;

  fp_check)      # imports, CUDA rasteriser, both networks' weights; the demo if demo_data/ exists
    set +u
    eval "$(conda shell.bash hook)"
    conda activate "$FP_ENV"
    cd "$FP_ROOT"
    export CUDA_HOME=$FP_CUDA PATH="$FP_CUDA/bin:$PATH" TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-9.0}
    python - <<'PY'
import sys
sys.path.insert(0, ".")
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
import nvdiffrast.torch as dr
dr.RasterizeCudaContext()
print("nvdiffrast CUDA rasteriser ok")
import trimesh  # noqa: F401
import warp as wp
wp.init()
if not wp.is_cuda_available():
    sys.exit(f"Warp {wp.config.version} has no CUDA device (driver too old for this build): "
             "pip install 'warp-lang<1.12' in the FoundationPose env")
print(f"Warp {wp.config.version} CUDA ok")
from estimater import FoundationPose, PoseRefinePredictor, ScorePredictor  # noqa: F401
try:
    from Utils import bilateral_filter_depth, erode_depth
    d = torch.rand(480, 640).numpy().astype("float32")
    bilateral_filter_depth(erode_depth(d, radius=2, device="cuda"), radius=2, device="cuda")
    print("FoundationPose depth filters (Warp, CUDA) ok")
except ImportError as e:
    print(f"(depth filter check skipped: {e})")
ScorePredictor()
PoseRefinePredictor()
print("FoundationPose ok: scorer and refiner weights loaded")
PY
    if [[ -d demo_data ]]; then python run_demo.py; else echo "(no demo_data/: demo skipped)"; fi ;;

  *) echo "unknown STAGE=$STAGE"; exit 1 ;;
esac
echo "done $STAGE in $(( ($(date +%s) - start) / 60 )) min  $(date)"
