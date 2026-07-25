#!/usr/bin/env bash
set -euo pipefail

MODEL_TAG="${1:-${MODEL_TAG:-qwen3_1p7b}}"
DEVICE="${DEVICE:-cuda:0}"
TRAIN_PARQUET="${TRAIN_PARQUET:-datasets/instruction_tuning/databricks_dolly_15k/train.parquet}"
VAL_PARQUET="${VAL_PARQUET:-datasets/instruction_tuning/databricks_dolly_15k/validation.parquet}"
STEPS="${STEPS:-200}"
SEQ_LEN="${SEQ_LEN:-256}"
LR="${LR:-1e-5}"
ATTN_BACKEND="${ATTN_BACKEND:-flex}"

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
      echo "Unknown model tag: $model_tag" >&2
      return 1
      ;;
  esac
}

resolve_output() {
  local model_tag="$1"
  local base_dir
  case "$model_tag" in
    qwen0p6b) base_dir="checkpoints/Qwen/Qwen3-0.6B" ;;
    llama3p2_1b) base_dir="checkpoints/meta-llama/Llama-3.2-1B" ;;
    qwen3_1p7b) base_dir="checkpoints/Qwen/Qwen3-1.7B" ;;
    *) echo "Unknown model tag: $model_tag" >&2; return 1 ;;
  esac
  echo "${base_dir}/model_instruction_dolly_noise_ft_rel10_step${STEPS}.pth"
}

resolve_save_dir() {
  local model_tag="$1"
  echo "out/ft_${model_tag}_instruction_dolly_noise_step${STEPS}"
}

CHECKPOINT_PATH="$(resolve_checkpoint "$MODEL_TAG")"
OUTPUT_PATH="$(resolve_output "$MODEL_TAG")"
SAVE_DIR="$(resolve_save_dir "$MODEL_TAG")"

cd "$(dirname "$0")/.."

python scripts/finetune_noise_wikitext.py \
  --checkpoint_path "$CHECKPOINT_PATH" \
  --teacher_checkpoint_path "$CHECKPOINT_PATH" \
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
  --write_noise_std 0.1 0.1 0.1 \
  --read_noise_std 0.0 \
  --prob_clean 0.2 \
  --prob_write 0.8 \
  --prob_read 0.0 \
  --prob_both 0.0
