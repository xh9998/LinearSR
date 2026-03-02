#!/bin/bash
# Local inference template script (no private/default internal paths).
# Fill in your own checkpoints, dependency models, and dataset paths.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# --------- Required model/data paths (replace with your own) ---------
CKPT1="${CKPT1:-/path/to/checkpoints/expert_1.pth}"
CKPT2="${CKPT2:-/path/to/checkpoints/expert_2.pth}"
CKPT3="${CKPT3:-/path/to/checkpoints/expert_3.pth}"
CKPT4="${CKPT4:-/path/to/checkpoints/expert_4.pth}"

RAM_WEIGHTS="${RAM_WEIGHTS:-/path/to/tagger/ram_swin_large_14m.pth}"
RAM_COND="${RAM_COND:-/path/to/tagger/DAPE.pth}"

INPUT_DIR="${INPUT_DIR:-/path/to/lr_images}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/outputs_local_test}"
CONFIG="${CONFIG:-${REPO_ROOT}/configs/linearsr_moe4.yaml}"
TIME_TXT="${TIME_TXT:-${OUTPUT_DIR}/inference_time.txt}"
PROMPTS_TXT="${PROMPTS_TXT:-${OUTPUT_DIR}/generated_prompts.txt}"

TEXT_ENCODER_NAME="${TEXT_ENCODER_NAME:-gemma-2-2b-it}"
TEXT_ENCODER_PATH="${TEXT_ENCODER_PATH:-/path/to/text_encoder/google--gemma-2-2b-it}"
VAE_PRETRAINED="${VAE_PRETRAINED:-/path/to/vae/dc-ae-f32c32-sana-1.0}"
LOCAL_FILES_ONLY="${LOCAL_FILES_ONLY:-true}"

mkdir -p "${OUTPUT_DIR}"

CMD=(
  python "${REPO_ROOT}/inference/infer.py"
  --input-dir "${INPUT_DIR}"
  --output-dir "${OUTPUT_DIR}"
  --model-1 "${CKPT1}"
  --model-2 "${CKPT2}"
  --model-3 "${CKPT3}"
  --model-4 "${CKPT4}"
  --config "${CONFIG}"
  --boundaries "0.23,0.875,0.939"
  --guidance-scale 4.5
  --pag-guidance-scale 0.0
  --num-steps 20
  --noise-level 50
  --seed 42
  --ram-weights "${RAM_WEIGHTS}"
  --ram-condition "${RAM_COND}"
  --time-txt "${TIME_TXT}"
  --save-prompts "${PROMPTS_TXT}"
  --no-skip-existing
  --enable-tag
)

if [[ -n "${TEXT_ENCODER_NAME}" ]]; then
  CMD+=(--text-encoder-name "${TEXT_ENCODER_NAME}")
fi
if [[ -n "${TEXT_ENCODER_PATH}" ]]; then
  CMD+=(--text-encoder-path "${TEXT_ENCODER_PATH}")
fi
if [[ -n "${VAE_PRETRAINED}" ]]; then
  CMD+=(--vae-pretrained "${VAE_PRETRAINED}")
fi
if [[ "${LOCAL_FILES_ONLY}" == "true" ]]; then
  CMD+=(--local-files-only)
fi

"${CMD[@]}"

echo "Inference done. Output dir: ${OUTPUT_DIR}"
