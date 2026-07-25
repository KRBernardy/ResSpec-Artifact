#!/usr/bin/env bash
set -euo pipefail

MODEL_TAG="${1:-${MODEL_TAG:-qwen3_1p7b}}"
WORKLOAD="${2:-${WORKLOAD:-instruction}}"
DEVICE="${DEVICE:-cuda:0}"
STEPS="${STEPS:-300}"
SEQ_LEN="${SEQ_LEN:-128}"
LR="${LR:-5e-6}"
ATTN_BACKEND="${ATTN_BACKEND:-sdpa}"
ROLLOUT_RATIO="${ROLLOUT_RATIO:-1.0}"
ROLLOUT_PROMPT_LEN="${ROLLOUT_PROMPT_LEN:-64}"
ROLLOUT_TOP_K="${ROLLOUT_TOP_K:-1}"
ROLLOUT_NOISY_CE_WEIGHT="${ROLLOUT_NOISY_CE_WEIGHT:-0.2}"
ATTN_BITS="${ATTN_BITS:-4}"
ATTN_SCORE_BITS="${ATTN_SCORE_BITS:-8}"
ATTN_PV_BITS="${ATTN_PV_BITS:-4}"

resolve_base_checkpoint() {
  local workload="$1"
  local model_tag="$2"
  case "$workload" in
    instruction)
      case "$model_tag" in
        qwen0p6b) echo "checkpoints/Qwen/Qwen3-0.6B/model_instruction_dolly_noise_ft_rel10_step200.pth" ;;
        llama3p2_1b) echo "checkpoints/meta-llama/Llama-3.2-1B/model_instruction_dolly_noise_ft_rel10_step200.pth" ;;
        qwen3_1p7b) echo "checkpoints/Qwen/Qwen3-1.7B/model_instruction_dolly_noise_ft_rel10_step200.pth" ;;
        *) echo "Unknown model tag: $model_tag" >&2; return 1 ;;
      esac
      ;;
    wikitext)
      case "$model_tag" in
        qwen0p6b) echo "checkpoints/Qwen/Qwen3-0.6B/model_wikitext_noise_ft_rel10_write_teacher_klmix_awp_qkvout_step50.pth" ;;
        llama3p2_1b) echo "checkpoints/meta-llama/Llama-3.2-1B/model_wikitext_noise_ft_rel10_adc8_12_selftarget_qkvout_step50.pth" ;;
        qwen3_1p7b) echo "checkpoints/Qwen/Qwen3-1.7B/model_wikitext_noise_ft_rel10_write_cons_step400.pth" ;;
        *) echo "Unknown model tag: $model_tag" >&2; return 1 ;;
      esac
      ;;
    *)
      echo "Unknown workload: $workload" >&2
      return 1
      ;;
  esac
}

resolve_base_dir() {
  local model_tag="$1"
  case "$model_tag" in
    qwen0p6b) echo "checkpoints/Qwen/Qwen3-0.6B" ;;
    llama3p2_1b) echo "checkpoints/meta-llama/Llama-3.2-1B" ;;
    qwen3_1p7b) echo "checkpoints/Qwen/Qwen3-1.7B" ;;
    *) echo "Unknown model tag: $model_tag" >&2; return 1 ;;
  esac
}

resolve_output_path() {
  local workload="$1"
  local model_tag="$2"
  local base_dir
  base_dir="$(resolve_base_dir "$model_tag")"
  echo "${base_dir}/model_${workload}_noise_attnqk${ATTN_SCORE_BITS}pv${ATTN_PV_BITS}_rolloutmix_qkvout_step${STEPS}.pth"
}

resolve_save_dir() {
  local workload="$1"
  local model_tag="$2"
  echo "out/ft_${model_tag}_${workload}_noise_attnqk${ATTN_SCORE_BITS}pv${ATTN_PV_BITS}_rolloutmix_qkvout_step${STEPS}"
}

declare -a TRAIN_PARQUET_ARGS=()
declare -a VAL_PARQUET_ARGS=()
case "$WORKLOAD" in
  instruction)
    TRAIN_PARQUET_ARGS=("${TRAIN_PARQUET:-datasets/instruction_tuning/databricks_dolly_15k/train.parquet}")
    VAL_PARQUET_ARGS=("${VAL_PARQUET:-datasets/instruction_tuning/databricks_dolly_15k/validation.parquet}")
    ;;
  wikitext)
    TRAIN_PARQUET_ARGS=(
      "datasets/Salesforce__wikitext/wikitext-103-raw-v1/train-00000-of-00002.parquet"
      "datasets/Salesforce__wikitext/wikitext-103-raw-v1/train-00001-of-00002.parquet"
    )
    VAL_PARQUET_ARGS=("datasets/Salesforce__wikitext/wikitext-103-raw-v1/validation-00000-of-00001.parquet")
    ;;
  *)
    echo "Unknown workload: $WORKLOAD" >&2
    exit 1
    ;;
esac

CHECKPOINT_PATH="${CHECKPOINT_PATH:-$(resolve_base_checkpoint "$WORKLOAD" "$MODEL_TAG")}"
TEACHER_CHECKPOINT_PATH="${TEACHER_CHECKPOINT_PATH:-$CHECKPOINT_PATH}"
OUTPUT_PATH="${OUTPUT_PATH:-$(resolve_output_path "$WORKLOAD" "$MODEL_TAG")}"
SAVE_DIR="${SAVE_DIR:-$(resolve_save_dir "$WORKLOAD" "$MODEL_TAG")}"

cd "$(dirname "$0")/.."

python scripts/finetune_noise_wikitext.py \
  --checkpoint_path "$CHECKPOINT_PATH" \
  --teacher_checkpoint_path "$TEACHER_CHECKPOINT_PATH" \
  --teacher_device "$DEVICE" \
  --output_path "$OUTPUT_PATH" \
  --save_dir "$SAVE_DIR" \
  --device "$DEVICE" \
  --attention_backend "$ATTN_BACKEND" \
  --train_parquet "${TRAIN_PARQUET_ARGS[@]}" \
  --val_parquet "${VAL_PARQUET_ARGS[@]}" \
  --text_key text \
  --seq_len "$SEQ_LEN" \
  --batch_size 1 \
  --grad_accum_steps 4 \
  --max_steps "$STEPS" \
  --eval_interval 25 \
  --eval_steps 20 \
  --log_interval 1 \
  --lr "$LR" \
  --warmup_steps 20 \
  --weight_decay 0.01 \
  --noisy_ce_weight 0.05 \
  --distill_kl_weight 1.0 \
  --distill_temperature 2.0 \
  --write_noise_std 0 0 0 \
  --read_noise_std 0.0 \
  --prob_clean 0.0 \
  --prob_write 1.0 \
  --prob_read 0.0 \
  --prob_both 0.0 \
  --student_attention_quant_bits "$ATTN_BITS" \
  --student_attention_q_bits 0 \
  --student_attention_k_bits 0 \
  --student_attention_v_bits 0 \
  --student_attention_score_bits "$ATTN_SCORE_BITS" \
  --student_attention_pv_bits "$ATTN_PV_BITS" \
  --student_attention_output_bits 0 \
  --student_attention_quantize_scores \
  --student_attention_quantize_pv \
  --teacher_attention_quant_bits 0 \
  --train_buckets qkv out \
  --student_rollout_ratio "$ROLLOUT_RATIO" \
  --student_rollout_prompt_len "$ROLLOUT_PROMPT_LEN" \
  --student_rollout_top_k "$ROLLOUT_TOP_K" \
  --student_rollout_noisy_ce_weight "$ROLLOUT_NOISY_CE_WEIGHT"
