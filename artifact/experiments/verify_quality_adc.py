#!/usr/bin/env python3
"""Reproduce the verifier-ADC WikiText quality probe."""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F


MODEL_SPECS = (
    (
        "qwen0p6b",
        "Qwen3-0.6B",
        "checkpoints/Qwen/Qwen3-0.6B/model_wikitext_noise_ft_rel10_write_teacher_klmix_awp_qkvout_step50.pth",
    ),
    (
        "llama3p2_1b",
        "Llama-3.2-1B",
        "checkpoints/meta-llama/Llama-3.2-1B/model_wikitext_noise_ft_rel10_write_cons_step400.pth",
    ),
    (
        "qwen3_1p7b",
        "Qwen3-1.7B",
        "checkpoints/Qwen/Qwen3-1.7B/model_wikitext_noise_ft_rel10_write_cons_step400.pth",
    ),
)
MODES = (
    ("fp", 0, False, 0),
    ("verify8_delta_dac8", 8, True, 8),
    ("verify9_delta_dac8", 9, True, 8),
    ("verify10_delta_dac8", 10, True, 8),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulator-root", type=Path, required=True)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--seq-len", type=int, default=96)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sys.path.insert(0, str(args.simulator_root.resolve()))
    from generate import _load_model, encode_tokens, model_forward  # noqa: PLC0415
    from model import set_attention_backend, set_read_noise_std  # noqa: PLC0415
    from quantize import (  # noqa: PLC0415
        reset_post_matmul_output_quant_state,
        set_post_matmul_output_quant_bits,
        set_post_matmul_output_quant_delta_dac_bits,
        set_post_matmul_output_quant_delta_mode,
    )
    from tokenizer import get_tokenizer, resolve_tokenizer_path  # noqa: PLC0415

    prompts_path = args.asset_root / "prompts/wikitext103_test_prompts_300.txt"
    set_attention_backend("sdpa")
    set_read_noise_std(0.0)
    torch.manual_seed(1234)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    def examples_for(tokenizer):
        examples = []
        for line in prompts_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            tokens = encode_tokens(tokenizer, line, bos=True, device="cpu")
            if int(tokens.numel()) < args.seq_len + 1:
                continue
            examples.append((tokens[: args.seq_len].long(), tokens[1 : args.seq_len + 1].long()))
            if len(examples) >= args.limit:
                break
        if len(examples) != args.limit:
            raise RuntimeError(f"needed {args.limit} examples, found {len(examples)}")
        return examples

    @torch.inference_mode()
    def evaluate(checkpoint: Path, mode, examples, fp_top1=None):
        name, bits, delta, dac_bits = mode
        model = _load_model(checkpoint, args.device, torch.bfloat16, use_tp=False)
        if bits:
            set_post_matmul_output_quant_bits(model, bits)
            set_post_matmul_output_quant_delta_mode(model, delta_readout=delta)
            set_post_matmul_output_quant_delta_dac_bits(model, bits=dac_bits)
        with torch.device(args.device):
            model.setup_caches(max_batch_size=1, max_seq_length=args.seq_len)
        input_pos = torch.arange(args.seq_len, device=args.device, dtype=torch.int64)
        total_loss = 0.0
        total_tokens = 0
        target_hits = 0
        top1_chunks = []
        for index, (x_cpu, y_cpu) in enumerate(examples, start=1):
            reset_post_matmul_output_quant_state(model)
            x = x_cpu.to(args.device).view(1, -1)
            y = y_cpu.to(args.device).view(1, -1)
            logits = model_forward(model, x, input_pos).float()
            total_loss += float(
                F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum").item()
            )
            top1 = logits.argmax(dim=-1).reshape(-1)
            total_tokens += int(y.numel())
            target_hits += int((top1 == y.reshape(-1)).sum().item())
            top1_chunks.append(top1.cpu())
            if index % 25 == 0:
                print(f"{checkpoint.name} {name} {index}/{len(examples)}", flush=True)
        top1_all = torch.cat(top1_chunks)
        loss = total_loss / total_tokens
        record = {
            "mode": name,
            "verify_adc_bits": bits,
            "verify_delta_readout": delta,
            "verify_delta_dac_bits": dac_bits,
            "loss": loss,
            "ppl": math.exp(min(loss, 80.0)),
            "target_top1_accuracy": target_hits / total_tokens,
            "total_tokens": total_tokens,
            "texts_evaluated": len(examples),
        }
        if fp_top1 is not None:
            record["top1_agreement_vs_fp"] = float((top1_all == fp_top1).float().mean().item())
        del model
        torch.cuda.empty_cache()
        gc.collect()
        return record, top1_all

    output = {
        "run_id": "verify_quality_adc_sensitivity",
        "prompts": str(prompts_path),
        "limit": args.limit,
        "seq_len": args.seq_len,
        "device": args.device,
        "attention_backend": "sdpa",
        "models": [],
    }
    for model_id, display_name, relative_checkpoint in MODEL_SPECS:
        checkpoint = args.asset_root / relative_checkpoint
        tokenizer_path = resolve_tokenizer_path(checkpoint.parent)
        examples = examples_for(get_tokenizer(tokenizer_path, checkpoint))
        records = []
        predictions = {}
        fp_record, fp_top1 = evaluate(checkpoint, MODES[0], examples)
        records.append(fp_record)
        predictions["fp"] = fp_top1
        for mode in MODES[1:]:
            record, top1 = evaluate(checkpoint, mode, examples, fp_top1)
            records.append(record)
            predictions[mode[0]] = top1
        adc10 = predictions["verify10_delta_dac8"]
        for record in records:
            record["top1_agreement_vs_verify10_delta_dac8"] = float(
                (predictions[record["mode"]] == adc10).float().mean().item()
            )
        output["models"].append(
            {
                "model_id": model_id,
                "display_name": display_name,
                "checkpoint_path": str(checkpoint),
                "tokenizer_path": str(tokenizer_path),
                "examples": len(examples),
                "modes": records,
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_name(args.output.name + ".partial")
    partial.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    partial.replace(args.output)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
