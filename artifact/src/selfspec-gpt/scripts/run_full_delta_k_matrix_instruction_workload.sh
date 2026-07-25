#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PROMPTS="${PROMPTS:-out/instruction_workloads/mt_bench_firstturn_chat_n80.jsonl}"
PREPARE_IF_MISSING="${PREPARE_IF_MISSING:-1}"

if [[ ! -f "$PROMPTS" && "$PREPARE_IF_MISSING" == "1" ]]; then
  bash scripts/prepare_default_instruction_prompts.sh
fi

if [[ ! -f "$PROMPTS" ]]; then
  echo "Missing prompts file: $PROMPTS" >&2
  exit 1
fi

export PROMPTS
exec bash scripts/run_full_delta_k_matrix_best_models.sh
