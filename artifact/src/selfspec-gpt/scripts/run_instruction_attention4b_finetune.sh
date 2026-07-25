#!/usr/bin/env bash
set -euo pipefail

MODEL_TAG="${1:-${MODEL_TAG:-qwen3_1p7b}}"
DEVICE="${DEVICE:-cuda:0}"
TRAIN_PARQUET="${TRAIN_PARQUET:-datasets/instruction_tuning/databricks_dolly_15k/train.parquet}"
VAL_PARQUET="${VAL_PARQUET:-datasets/instruction_tuning/databricks_dolly_15k/validation.parquet}"
STEPS="${STEPS:-100}"
SEQ_LEN="${SEQ_LEN:-256}"
LR="${LR:-1e-5}"
ATTN_BACKEND="${ATTN_BACKEND:-sdpa}"
ATTN_BITS="${ATTN_BITS:-4}"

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
  echo "${base_dir}/model_instruction_dolly_noise_attn${ATTN_BITS}b_qkvout_step${STEPS}.pth"
}

resolve_save_dir() {
  local model_tag="$1"
  echo "out/ft_${model_tag}_instruction_dolly_noise_attn${ATTN_BITS}b_qkvout_step${STEPS}"
}

CHECKPOINT_PATH="${CHECKPOINT_PATH:-$(resolve_input_checkpoint "$MODEL_TAG")}"
TEACHER_CHECKPOINT_PATH="${TEACHER_CHECKPOINT_PATH:-$CHECKPOINT_PATH}"
OUTPUT_PATH="${OUTPUT_PATH:-$(resolve_output_path "$MODEL_TAG")}"
SAVE_DIR="${SAVE_DIR:-$(resolve_save_dir "$MODEL_TAG")}"

cd "$(dirname "$0")/.."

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
  --grad_accum_steps 8 \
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
  --teacher_attention_quant_bits 0 \
  --train_buckets qkv out
