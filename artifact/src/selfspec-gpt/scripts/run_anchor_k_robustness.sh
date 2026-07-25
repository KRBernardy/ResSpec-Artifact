#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda:1}"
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
PROMPT_LENGTHS="${PROMPT_LENGTHS:-64 1024 4096}"
PROMPTS="${PROMPTS:-out/prompt_length_study_20260329_080139Z/prompts_longctx_min4096_n100.txt}"
TASKS="${TASKS:-qwen0p6b llama3p2_1b qwen3_1p7b}"

STAMP="$(date -u +%Y%m%d_%H%M%SZ)"
OUT_ROOT="${OUT_ROOT:-out/anchor_k_robustness_delta_adc6_verify12_${STAMP}}"

if [[ ! -f "$PROMPTS" ]]; then
  echo "Missing prompts file: $PROMPTS" >&2
  exit 1
fi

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

resolve_k_values() {
  local model_tag="$1"
  case "$model_tag" in
    qwen0p6b)
      echo "${QWEN0P6B_K_VALUES:-1 2 3}"
      ;;
    llama3p2_1b)
      echo "${LLAMA3P2_1B_K_VALUES:-2 3 4}"
      ;;
    qwen3_1p7b)
      echo "${QWEN3_1P7B_K_VALUES:-8 9 10}"
      ;;
    *)
      echo "Unknown model_tag: $model_tag" >&2
      return 1
      ;;
  esac
}

run_one() {
  local model_tag="$1"
  local prompt_length="$2"
  local checkpoint_path
  checkpoint_path="$(resolve_checkpoint "$model_tag")"
  local k_values
  k_values="$(resolve_k_values "$model_tag")"
  local extra_args=()
  local k_tag
  k_tag="${k_values// /to}"
  local out_json="${OUT_ROOT}/${model_tag}_L${prompt_length}_k${k_tag}_draftadc${DRAFT_ADC_BITS}_verifyadc${VERIFY_ADC_BITS}_delta.json"

  if [[ -f "$out_json" ]]; then
    echo "[skip] $out_json"
    return 0
  fi

  if [[ "$VERIFY_DELTA_READOUT" == "1" ]]; then
    extra_args+=(--verify_delta_readout --verify_delta_dac_bits "$VERIFY_DELTA_DAC_BITS")
  fi
  if [[ "$DRAFT_DELTA_READOUT" == "1" ]]; then
    extra_args+=(--draft_delta_readout --draft_delta_dac_bits "$DRAFT_DELTA_DAC_BITS")
  fi

  read -r -a k_array <<< "$k_values"
  mkdir -p "$OUT_ROOT"
  echo "[run] model=$model_tag prompt_length=$prompt_length k_values=${k_values}"
  "$PYTHON_BIN" scripts/sweep_speculate_k.py \
    --checkpoint_path "$checkpoint_path" \
    --draft_checkpoint_path "$checkpoint_path" \
    --device "$DEVICE" \
    --draft_device "$DRAFT_DEVICE" \
    --attention_backend "$ATTENTION_BACKEND" \
    --prompts "$PROMPTS" \
    --limit "$LIMIT" \
    --prompt_length "$prompt_length" \
    --max_new_tokens "$MAX_NEW_TOKENS" \
    --temperature "$TEMPERATURE" \
    --top_k "$TOP_K" \
    --num_samples "$NUM_SAMPLES" \
    --seed "$SEED" \
    --k_values "${k_array[@]}" \
    --draft_noise_std 0.1 0.1 0.1 \
    --verify_adc_bits "$VERIFY_ADC_BITS" \
    --draft_adc_bits "$DRAFT_ADC_BITS" \
    "${extra_args[@]}" \
    --out_json "$out_json"
}

for model_tag in $TASKS; do
  for prompt_length in $PROMPT_LENGTHS; do
    run_one "$model_tag" "$prompt_length"
  done
done

echo "[done] anchor-k robustness outputs are in $OUT_ROOT"
