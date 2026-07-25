#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

DEVICE="${DEVICE:-cuda:0}"
DRAFT_DEVICE="${DRAFT_DEVICE:-$DEVICE}"
ATTENTION_BACKEND="${ATTENTION_BACKEND:-sdpa}"
PROMPTS="${PROMPTS:-out/instruction_workloads/mt_bench_firstturn_chat_n80.jsonl}"
LIMIT="${LIMIT:-80}"
PROMPT_LENGTH="${PROMPT_LENGTH:-48}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-32}"
NUM_SAMPLES="${NUM_SAMPLES:-1}"
SEED="${SEED:-1234}"
VERIFY_ADC_BITS="${VERIFY_ADC_BITS:-8}"
VERIFY_DELTA_DAC_BITS="${VERIFY_DELTA_DAC_BITS:-8}"
DRAFT_DELTA_DAC_BITS="${DRAFT_DELTA_DAC_BITS:-8}"
K_VALUES="${K_VALUES:-2 3 4 5 6 7 8 9 10 11 12}"
TASKS="${TASKS:-}"

if [[ ! -f "$PROMPTS" ]]; then
  echo "Missing prompts file: $PROMPTS" >&2
  exit 1
fi

resolve_checkpoint() {
  local model_tag="$1"
  case "$model_tag" in
    qwen0p6b)
      echo "checkpoints/Qwen/Qwen3-0.6B/model_instruction_noise_attnqk8pv4_rolloutmix_qkvout_step300.pth"
      ;;
    llama3p2_1b)
      echo "checkpoints/meta-llama/Llama-3.2-1B/model_instruction_noise_attnqk8pv4_rolloutmix_qkvout_step300.pth"
      ;;
    qwen3_1p7b)
      echo "checkpoints/Qwen/Qwen3-1.7B/model_instruction_dolly_noise_attnqk8pv4_rolloutmix_qkvout_step300.pth"
      ;;
    *)
      echo "Unknown model_tag: $model_tag" >&2
      return 1
      ;;
  esac
}

run_sweep() {
  local model_tag="$1"
  local draft_adc_bits="$2"
  local checkpoint_path="$3"
  local out_json="out/mt_bench_hwtrue_instruction_k_sweep_${model_tag}_delta_draftadc${draft_adc_bits}_verifyadc${VERIFY_ADC_BITS}_deltadac${VERIFY_DELTA_DAC_BITS}_draftdeltadac${DRAFT_DELTA_DAC_BITS}_attnqk8pv4_s${LIMIT}_l${PROMPT_LENGTH}.json"

  if [[ -f "$out_json" ]]; then
    echo "[skip] ${out_json} already exists"
    return 0
  fi

  echo "[run] workload=mt_bench variant=instruction_hwtrue model=${model_tag} draft_adc_bits=${draft_adc_bits} verify_adc_bits=${VERIFY_ADC_BITS} prompt_length=${PROMPT_LENGTH}"
  python scripts/sweep_speculate_k.py \
    --checkpoint_path "$checkpoint_path" \
    --draft_checkpoint_path "$checkpoint_path" \
    --device "$DEVICE" \
    --draft_device "$DRAFT_DEVICE" \
    --attention_backend "$ATTENTION_BACKEND" \
    --prompts "$PROMPTS" \
    --limit "$LIMIT" \
    --prompt_length "$PROMPT_LENGTH" \
    --max_new_tokens "$MAX_NEW_TOKENS" \
    --temperature 0 \
    --top_k 200 \
    --num_samples "$NUM_SAMPLES" \
    --seed "$SEED" \
    --k_values $K_VALUES \
    --draft_noise_std 0.1 0.1 0.1 \
    --verify_adc_bits "$VERIFY_ADC_BITS" \
    --verify_delta_readout \
    --verify_delta_dac_bits "$VERIFY_DELTA_DAC_BITS" \
    --draft_adc_bits "$draft_adc_bits" \
    --draft_delta_readout \
    --draft_delta_dac_bits "$DRAFT_DELTA_DAC_BITS" \
    --draft_attention_quant_bits 4 \
    --draft_attention_quantize_scores \
    --draft_attention_quantize_pv \
    --draft_attention_q_bits 0 \
    --draft_attention_k_bits 0 \
    --draft_attention_v_bits 0 \
    --draft_attention_score_bits 8 \
    --draft_attention_pv_bits 4 \
    --draft_attention_output_bits 0 \
    --out_json "$out_json"
}

ALL_TASKS=(
  "qwen3_1p7b:2"
  "qwen3_1p7b:3"
  "qwen3_1p7b:4"
  "qwen3_1p7b:5"
  "qwen3_1p7b:6"
  "llama3p2_1b:2"
  "llama3p2_1b:3"
  "llama3p2_1b:4"
  "llama3p2_1b:5"
  "llama3p2_1b:6"
  "qwen0p6b:2"
  "qwen0p6b:3"
  "qwen0p6b:4"
  "qwen0p6b:5"
  "qwen0p6b:6"
)

if [[ -n "$TASKS" ]]; then
  read -r -a TASK_LIST <<< "$TASKS"
else
  TASK_LIST=("${ALL_TASKS[@]}")
fi

for task in "${TASK_LIST[@]}"; do
  model_tag="${task%%:*}"
  draft_adc_bits="${task##*:}"
  checkpoint_path="$(resolve_checkpoint "$model_tag")"
  run_sweep "$model_tag" "$draft_adc_bits" "$checkpoint_path"
done

echo "[done] MT-Bench hardware-style instruction ADC-by-k matrix queue finished"
