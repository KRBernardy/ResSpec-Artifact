#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda:0}"
DRAFT_DEVICE="${DRAFT_DEVICE:-$DEVICE}"
ATTENTION_BACKEND="${ATTENTION_BACKEND:-flex}"

VERIFY_ADC_BITS="${VERIFY_ADC_BITS:-12}"
DRAFT_ADC_BITS="${DRAFT_ADC_BITS:-6}"
VERIFY_DELTA_READOUT="${VERIFY_DELTA_READOUT:-1}"
DRAFT_DELTA_READOUT="${DRAFT_DELTA_READOUT:-1}"
VERIFY_DELTA_DAC_BITS="${VERIFY_DELTA_DAC_BITS:-8}"
DRAFT_DELTA_DAC_BITS="${DRAFT_DELTA_DAC_BITS:-8}"

MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-32}"
TEMPERATURE="${TEMPERATURE:-0}"
TOP_K="${TOP_K:-200}"
NUM_SAMPLES="${NUM_SAMPLES:-1}"
SEED="${SEED:-1234}"
LIMIT="${LIMIT:-100}"
PROMPT_LENGTHS="${PROMPT_LENGTHS:-64 256 512 1024 2048 4096}"
PROMPT_SOURCE="${PROMPT_SOURCE:-out/wikitext103_test_prompts_full.txt}"
PROMPT_MIN_TOKENS="${PROMPT_MIN_TOKENS:-4096}"
PROMPT_TARGET_COUNT="${PROMPT_TARGET_COUNT:-100}"
PROMPT_ADVANCE_FRACTION="${PROMPT_ADVANCE_FRACTION:-0.5}"
TASKS="${TASKS:-qwen0p6b llama3p2_1b qwen3_1p7b}"

STAMP="$(date -u +%Y%m%d_%H%M%SZ)"
STUDY_ROOT="${STUDY_ROOT:-out/prompt_length_study_${STAMP}}"
PROMPT_FILE="${PROMPT_FILE:-$STUDY_ROOT/prompts_longctx_min${PROMPT_MIN_TOKENS}_n${PROMPT_TARGET_COUNT}.txt}"
PROMPT_META="${PROMPT_META:-$STUDY_ROOT/prompts_longctx_min${PROMPT_MIN_TOKENS}_n${PROMPT_TARGET_COUNT}.meta.json}"

resolve_checkpoint() {
  local model_tag="$1"
  case "$model_tag" in
    qwen0p6b)
      echo "checkpoints/Qwen/Qwen3-0.6B/model_wikitext_noise_ft_rel10_write_teacher_klmix_awp_qkvout_step50.pth"
      ;;
    llama3p2_1b)
      echo "checkpoints/meta-llama/Llama-3.2-1B/model_wikitext_noise_ft_rel10_adc8_12_selftarget_qkvout_step50.pth"
      ;;
    qwen3_1p7b)
      echo "checkpoints/Qwen/Qwen3-1.7B/model_wikitext_noise_ft_rel10_write_cons_step400.pth"
      ;;
    *)
      echo "Unknown model_tag: $model_tag" >&2
      return 1
      ;;
  esac
}

resolve_speculate_k() {
  local model_tag="$1"
  case "$model_tag" in
    qwen0p6b)
      echo "${QWEN0P6B_K:-2}"
      ;;
    llama3p2_1b)
      echo "${LLAMA3P2_1B_K:-3}"
      ;;
    qwen3_1p7b)
      echo "${QWEN3_1P7B_K:-9}"
      ;;
    *)
      echo "Unknown model_tag: $model_tag" >&2
      return 1
      ;;
  esac
}

ensure_prompt_file() {
  if [[ -f "$PROMPT_FILE" ]]; then
    echo "[reuse] prompt file: $PROMPT_FILE"
    return 0
  fi

  mkdir -p "$STUDY_ROOT"
  local checkpoints=()
  for model_tag in $TASKS; do
    checkpoints+=("$(resolve_checkpoint "$model_tag")")
  done

  echo "[build] long-context prompts from $PROMPT_SOURCE"
  "$PYTHON_BIN" scripts/build_long_context_prompt_set.py \
    --source "$PROMPT_SOURCE" \
    --checkpoint_paths "${checkpoints[@]}" \
    --out_txt "$PROMPT_FILE" \
    --out_meta "$PROMPT_META" \
    --min_tokens "$PROMPT_MIN_TOKENS" \
    --target_count "$PROMPT_TARGET_COUNT" \
    --advance_fraction "$PROMPT_ADVANCE_FRACTION"
}

run_model() {
  local model_tag="$1"
  local checkpoint_path
  checkpoint_path="$(resolve_checkpoint "$model_tag")"
  local speculate_k
  speculate_k="$(resolve_speculate_k "$model_tag")"
  local out_dir="$STUDY_ROOT/${model_tag}_draftadc${DRAFT_ADC_BITS}_verifyadc${VERIFY_ADC_BITS}_k${speculate_k}_delta"
  local extra_args=()

  if [[ "$VERIFY_DELTA_READOUT" == "1" ]]; then
    extra_args+=(--verify_delta_readout --verify_delta_dac_bits "$VERIFY_DELTA_DAC_BITS")
  fi
  if [[ "$DRAFT_DELTA_READOUT" == "1" ]]; then
    extra_args+=(--draft_delta_readout --draft_delta_dac_bits "$DRAFT_DELTA_DAC_BITS")
  fi

  echo "[run] model=$model_tag speculate_k=$speculate_k out_dir=$out_dir"
  "$PYTHON_BIN" scripts/dataset_selfspec_stats.py \
    --checkpoint_path "$checkpoint_path" \
    --draft_checkpoint_path "$checkpoint_path" \
    --device "$DEVICE" \
    --draft_device "$DRAFT_DEVICE" \
    --attention_backend "$ATTENTION_BACKEND" \
    --prompts "$PROMPT_FILE" \
    --limit "$LIMIT" \
    --prompt_lengths $PROMPT_LENGTHS \
    --max_new_tokens "$MAX_NEW_TOKENS" \
    --temperature "$TEMPERATURE" \
    --top_k "$TOP_K" \
    --num_samples "$NUM_SAMPLES" \
    --seed "$SEED" \
    --speculate_k "$speculate_k" \
    --draft_noise_std 0.1 0.1 0.1 \
    --verify_adc_bits "$VERIFY_ADC_BITS" \
    --draft_adc_bits "$DRAFT_ADC_BITS" \
    "${extra_args[@]}" \
    --out_dir "$out_dir"
}

ensure_prompt_file

for model_tag in $TASKS; do
  run_model "$model_tag"
done

echo "[done] prompt-length study outputs are in $STUDY_ROOT"
