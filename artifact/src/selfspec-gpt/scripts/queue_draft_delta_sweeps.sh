#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 4 ]]; then
  echo "Usage: $0 <wait_pid|0> <device> <mode_tag> <model_tag:adc_bits> [model_tag:adc_bits ...]" >&2
  exit 1
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

WAIT_PID="$1"
DEVICE="$2"
MODE_TAG="$3"
shift 3
JOB_SPECS=("$@")

PROMPTS="${PROMPTS:-out/wikitext103_test_prompts_300.txt}"
LIMIT="${LIMIT:-100}"
PROMPT_LENGTH="${PROMPT_LENGTH:-64}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-32}"
NUM_SAMPLES="${NUM_SAMPLES:-1}"
SEED="${SEED:-1234}"
K_VALUES="${K_VALUES:-1 2 3 4 5 6 7 8 9 10}"
VERIFY_ADC_BITS="${VERIFY_ADC_BITS:-12}"
DRAFT_DELTA_DAC_BITS="${DRAFT_DELTA_DAC_BITS:-8}"
EXACT_CHUNK_WIDTH="${EXACT_CHUNK_WIDTH:-0}"
ATTENTION_BACKEND="${ATTENTION_BACKEND:-flex}"

mkdir -p out/launch_logs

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

run_one() {
  local job_spec="$1"
  local model_tag="${job_spec%%:*}"
  local draft_adc_bits="${job_spec##*:}"
  local checkpoint_path
  checkpoint_path="$(resolve_checkpoint "$model_tag")"
  local out_json="out/k_sweep_${model_tag}_draftdelta_${MODE_TAG}adc${draft_adc_bits}_verify12_draftdac8_k1to10_s100.json"
  local log_file="out/launch_logs/k_sweep_${model_tag}_draftdelta_${MODE_TAG}adc${draft_adc_bits}_verify12_draftdac8_k1to10_s100.log"
  local extra_args=()

  if [[ -f "$out_json" ]]; then
    echo "[skip] ${out_json} already exists"
    return 0
  fi

  if [[ "${EXACT_CHUNK_WIDTH}" -gt 0 ]]; then
    extra_args+=(--draft_exact_adc_chunk_width "$EXACT_CHUNK_WIDTH")
  fi

  echo "[start] model=${model_tag} adc=${draft_adc_bits} mode=${MODE_TAG} device=${DEVICE}"
  python scripts/sweep_speculate_k.py \
    --checkpoint_path "$checkpoint_path" \
    --draft_checkpoint_path "$checkpoint_path" \
    --device "$DEVICE" \
    --draft_device "$DEVICE" \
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
    --draft_adc_bits "$draft_adc_bits" \
    --draft_delta_readout \
    --draft_delta_dac_bits "$DRAFT_DELTA_DAC_BITS" \
    "${extra_args[@]}" \
    --out_json "$out_json" 2>&1 | tee "$log_file"
}

if [[ "$WAIT_PID" != "0" ]]; then
  echo "[queue] waiting for pid ${WAIT_PID} on ${DEVICE} before ${MODE_TAG} queue"
  while kill -0 "$WAIT_PID" 2>/dev/null; do
    sleep 60
  done
else
  echo "[queue] starting immediately on ${DEVICE} for ${MODE_TAG} queue"
fi

for job_spec in "${JOB_SPECS[@]}"; do
  run_one "$job_spec"
done

echo "[done] ${MODE_TAG} queue finished on ${DEVICE}"
