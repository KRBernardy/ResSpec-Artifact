#!/usr/bin/env bash
set -euo pipefail

MODEL_TAG="${1:-${MODEL_TAG:-qwen3_1p7b}}"
DEVICE="${DEVICE:-cuda:0}"
TRAIN_PARQUET="${TRAIN_PARQUET:-datasets/instruction_tuning/databricks_dolly_15k/train.parquet}"
VAL_PARQUET="${VAL_PARQUET:-datasets/instruction_tuning/databricks_dolly_15k/validation.parquet}"
STEPS="${STEPS:-150}"
SEQ_LEN="${SEQ_LEN:-128}"
LR="${LR:-1e-5}"
ATTN_BACKEND="${ATTN_BACKEND:-sdpa}"
ATTN_BITS="${ATTN_BITS:-4}"
ATTN_Q_BITS="${ATTN_Q_BITS:-0}"
ATTN_K_BITS="${ATTN_K_BITS:-0}"
ATTN_V_BITS="${ATTN_V_BITS:-0}"
ATTN_SCORE_BITS="${ATTN_SCORE_BITS:-8}"
ATTN_PV_BITS="${ATTN_PV_BITS:-4}"
ATTN_OUTPUT_BITS="${ATTN_OUTPUT_BITS:-0}"
ATTN_QUANTIZE_QKV="${ATTN_QUANTIZE_QKV:-0}"
ATTN_QUANTIZE_SCORES="${ATTN_QUANTIZE_SCORES:-1}"
ATTN_QUANTIZE_PV="${ATTN_QUANTIZE_PV:-1}"
ROLLOUT_RATIO="${ROLLOUT_RATIO:-0.5}"
ROLLOUT_PROMPT_LEN="${ROLLOUT_PROMPT_LEN:-64}"
ROLLOUT_TOP_K="${ROLLOUT_TOP_K:-1}"
ROLLOUT_NOISY_CE_WEIGHT="${ROLLOUT_NOISY_CE_WEIGHT:-0.0}"

resolve_input_checkpoint() {
  local model_tag="$1"
  case "$model_tag" in
    qwen0p6b)
      echo "checkpoints/Qwen/Qwen3-0.6B/model_instruction_dolly_noise_ft_rel10_step200.pth"
      ;;
    llama3p2_1b)
      echo "checkpoints/meta-llama/Llama-3.2-1B/model_instruction_dolly_noise_ft_rel10_step200.pth"
      ;;
    qwen3_1p7b)
      echo "checkpoints/Qwen/Qwen3-1.7B/model_instruction_dolly_noise_ft_rel10_step200.pth"
      ;;
    *)
      echo "Unknown model tag: $model_tag" >&2
      return 1
      ;;
  esac
}

resolve_output_path() {
  local model_tag="$1"
  local base_dir
  case "$model_tag" in
    qwen0p6b) base_dir="checkpoints/Qwen/Qwen3-0.6B" ;;
    llama3p2_1b) base_dir="checkpoints/meta-llama/Llama-3.2-1B" ;;
    qwen3_1p7b) base_dir="checkpoints/Qwen/Qwen3-1.7B" ;;
    *) echo "Unknown model tag: $model_tag" >&2; return 1 ;;
  esac
  echo "${base_dir}/model_instruction_dolly_noise_attnqk${ATTN_SCORE_BITS}pv${ATTN_PV_BITS}_rolloutmix_qkvout_step${STEPS}.pth"
}

resolve_save_dir() {
  local model_tag="$1"
  echo "out/ft_${model_tag}_instruction_dolly_noise_attnqk${ATTN_SCORE_BITS}pv${ATTN_PV_BITS}_rolloutmix_qkvout_step${STEPS}"
}

CHECKPOINT_PATH="${CHECKPOINT_PATH:-$(resolve_input_checkpoint "$MODEL_TAG")}"
TEACHER_CHECKPOINT_PATH="${TEACHER_CHECKPOINT_PATH:-$CHECKPOINT_PATH}"
OUTPUT_PATH="${OUTPUT_PATH:-$(resolve_output_path "$MODEL_TAG")}"
SAVE_DIR="${SAVE_DIR:-$(resolve_save_dir "$MODEL_TAG")}"

cd "$(dirname "$0")/.."

extra_args=()
if [[ "$ATTN_QUANTIZE_QKV" == "1" ]]; then
  extra_args+=(--student_attention_quantize_qkv)
fi
if [[ "$ATTN_QUANTIZE_SCORES" == "1" ]]; then
  extra_args+=(--student_attention_quantize_scores)
fi
if [[ "$ATTN_QUANTIZE_PV" == "1" ]]; then
  extra_args+=(--student_attention_quantize_pv)
fi

python scripts/finetune_noise_wikitext.py \
  --checkpoint_path "$CHECKPOINT_PATH" \
  --teacher_checkpoint_path "$TEACHER_CHECKPOINT_PATH" \
  --teacher_device "$DEVICE" \
  --output_path "$OUTPUT_PATH" \
  --save_dir "$SAVE_DIR" \
  --device "$DEVICE" \
  --attention_backend "$ATTN_BACKEND" \
  --train_parquet "$TRAIN_PARQUET" \
  --val_parquet "$VAL_PARQUET" \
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
  --student_attention_q_bits "$ATTN_Q_BITS" \
  --student_attention_k_bits "$ATTN_K_BITS" \
  --student_attention_v_bits "$ATTN_V_BITS" \
  --student_attention_score_bits "$ATTN_SCORE_BITS" \
  --student_attention_pv_bits "$ATTN_PV_BITS" \
  --student_attention_output_bits "$ATTN_OUTPUT_BITS" \
  --teacher_attention_quant_bits 0 \
  --train_buckets qkv out \
  --student_rollout_ratio "$ROLLOUT_RATIO" \
  --student_rollout_prompt_len "$ROLLOUT_PROMPT_LEN" \
  --student_rollout_top_k "$ROLLOUT_TOP_K" \
  --student_rollout_noisy_ce_weight "$ROLLOUT_NOISY_CE_WEIGHT" \
  "${extra_args[@]}"
