#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -lt 1 ]]; then
  echo "Usage: DEVICE=cuda:0 $0 <model_tag> [model_tag ...]" >&2
  exit 1
fi

DEVICE="${DEVICE:-cuda:0}"
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
RUN_SCRIPT="${RUN_SCRIPT:-scripts/run_instruction_noise_finetune.sh}"

for model_tag in "$@"; do
  echo "[$(date '+%F %T')] starting ${model_tag} on ${DEVICE}"
  (
    cd "$ROOT_DIR"
    MODEL_TAG="$model_tag" DEVICE="$DEVICE" bash "$RUN_SCRIPT"
  )
  echo "[$(date '+%F %T')] finished ${model_tag} on ${DEVICE}"
done
