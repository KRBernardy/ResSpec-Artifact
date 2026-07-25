#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python}"
SOURCE_PATH="${SOURCE_PATH:-}"
SOURCE_URL="${SOURCE_URL:-https://raw.githubusercontent.com/lm-sys/FastChat/main/fastchat/llm_judge/data/mt_bench/question.jsonl}"
CACHE_PATH="${CACHE_PATH:-out/instruction_workloads/raw/mt_bench_question.jsonl}"
OUT_JSONL="${OUT_JSONL:-out/instruction_workloads/mt_bench_firstturn_chat_n80.jsonl}"
OUT_META="${OUT_META:-out/instruction_workloads/mt_bench_firstturn_chat_n80.meta.json}"
LIMIT="${LIMIT:-80}"
SEED="${SEED:-1234}"
SYSTEM_PROMPT="${SYSTEM_PROMPT:-You are a helpful assistant.}"
SHUFFLE="${SHUFFLE:-1}"
DEDUPE="${DEDUPE:-1}"

extra_args=()
if [[ "$SHUFFLE" == "1" ]]; then
  extra_args+=(--shuffle)
fi
if [[ "$DEDUPE" == "1" ]]; then
  extra_args+=(--dedupe)
fi

source_args=()
if [[ -n "$SOURCE_PATH" ]]; then
  source_args+=(--source "$SOURCE_PATH")
else
  source_args+=(--source_url "$SOURCE_URL" --cache_path "$CACHE_PATH")
fi

"$PYTHON_BIN" scripts/build_instruction_chat_prompt_set.py \
  --preset mt_bench \
  "${source_args[@]}" \
  --out_jsonl "$OUT_JSONL" \
  --out_meta "$OUT_META" \
  --limit "$LIMIT" \
  --seed "$SEED" \
  --system_prompt "$SYSTEM_PROMPT" \
  "${extra_args[@]}"

echo "[done] instruction/chat prompt set ready at $OUT_JSONL"
