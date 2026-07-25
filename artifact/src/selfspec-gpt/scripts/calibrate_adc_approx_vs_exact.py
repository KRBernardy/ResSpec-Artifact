#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import generate as g
from model import set_attention_backend, set_read_noise_std
from scripts.dataset_selfspec_stats import _aggregate_for_length, load_prompts
from tokenizer import get_tokenizer, resolve_tokenizer_path


def _coerce_draft_noise_stds(draft_noise_std: Sequence[float]) -> Tuple[float, float, float]:
    vals = [float(x) for x in draft_noise_std]
    if len(vals) == 1:
        return vals[0], vals[0], vals[0]
    if len(vals) == 3:
        return vals[0], vals[1], vals[2]
    raise ValueError("--draft_noise_std must have 1 or 3 values (FFN QKV OUT)")


def _configure_exact_chunkwise_adc(model: torch.nn.Module, *, chunk_width: int) -> None:
    chunk_width = int(chunk_width)
    if chunk_width < 1:
        raise ValueError("--chunk_width must be >= 1")

    for child in model.modules():
        if not hasattr(child, "output_quant_bits"):
            continue
        in_features = getattr(child, "in_features", None)
        if in_features is None:
            continue
        psum_splits = max(1, (int(in_features) + chunk_width - 1) // chunk_width)
        child.output_quant_psum_splits = psum_splits
        child.output_quant_psum_training_only = False


def _load_quantized_pair(
    *,
    checkpoint_path: Path,
    device: str,
    draft_device: str,
    precision: torch.dtype,
    verify_adc_bits: int,
    draft_adc_bits: int,
    quant_mode: str,
    chunk_width: int,
    draft_noise_std: Sequence[float],
    draft_noise_seed: int,
) -> tuple[g.Transformer, g.Transformer]:
    from quantize import set_post_matmul_output_quant_bits

    target = g._load_model(checkpoint_path, device, precision, use_tp=False)
    draft = g._load_model(checkpoint_path, draft_device, precision, use_tp=False)

    if int(verify_adc_bits) > 0:
        set_post_matmul_output_quant_bits(target, int(verify_adc_bits))
    if int(draft_adc_bits) > 0:
        set_post_matmul_output_quant_bits(draft, int(draft_adc_bits))

    if quant_mode == "exact":
        if int(verify_adc_bits) > 0:
            _configure_exact_chunkwise_adc(target, chunk_width=int(chunk_width))
        if int(draft_adc_bits) > 0:
            _configure_exact_chunkwise_adc(draft, chunk_width=int(chunk_width))
    elif quant_mode != "approx":
        raise ValueError(f"Unsupported quant_mode: {quant_mode}")

    ffn_std, qkv_std, out_std = _coerce_draft_noise_stds(draft_noise_std)
    per_layer_stds = [(ffn_std, qkv_std, out_std) for _ in range(len(draft.layers))]
    if out_std > 0 or any((ffn > 0 or qkv > 0 or out > 0) for ffn, qkv, out in per_layer_stds):
        g.add_gaussian_noise_to_draft_weights_(
            draft,
            per_layer_stds=per_layer_stds,
            output_std=float(out_std),
            seed=int(draft_noise_seed),
        )

    target.eval()
    draft.eval()
    return target, draft


def _summarize_counts(counts: Sequence[int], *, k: int, meta: Dict[str, Any]) -> Dict[str, Any]:
    total_bursts = int(sum(int(x) for x in counts))
    mean_accepted = float(sum(i * int(c) for i, c in enumerate(counts)) / max(total_bursts, 1))
    acceptance_ratio = float(mean_accepted / float(max(int(k), 1)))
    return {
        "counts": [int(x) for x in counts],
        "total_bursts": total_bursts,
        "mean_accepted": mean_accepted,
        "acceptance_ratio": acceptance_ratio,
        "expected_committed_tokens_per_burst": float(mean_accepted + 1.0),
        "meta": meta,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare cheap ADC approximation vs exact per-chunk quantize-then-sum on a small calibration subset.")
    parser.add_argument("--checkpoint_path", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--prompt_field", type=str, default="prompt")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--prompt_lengths", type=int, nargs="+", default=[64, 1024, 4096])
    parser.add_argument("--k_values", type=int, nargs="+", default=[5, 9])
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--draft_device", type=str, default=None)
    parser.add_argument("--attention_backend", type=str, choices=["flex", "sdpa"], default="flex")
    parser.add_argument("--read_noise_std", type=float, default=0.0)
    parser.add_argument("--verify_adc_bits", type=int, default=12)
    parser.add_argument("--draft_adc_bits", type=int, required=True)
    parser.add_argument("--chunk_width", type=int, default=128)
    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_k", type=int, default=200)
    parser.add_argument("--num_samples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--draft_noise_std", type=float, nargs="+", default=[0.1, 0.1, 0.1])
    parser.add_argument("--draft_noise_seed", type=int, default=1234)
    parser.add_argument("--out_json", type=Path, required=True)
    args = parser.parse_args()

    draft_device = args.draft_device or args.device
    if not args.checkpoint_path.is_file():
        raise FileNotFoundError(str(args.checkpoint_path))
    if not args.prompts.is_file():
        raise FileNotFoundError(str(args.prompts))

    prompts = load_prompts(args.prompts, prompt_field=args.prompt_field)
    if args.limit is not None:
        prompts = prompts[: int(args.limit)]
    if len(prompts) == 0:
        raise ValueError("No prompts to process.")

    tokenizer_path = resolve_tokenizer_path(args.checkpoint_path.parent)
    if not tokenizer_path.is_file():
        raise FileNotFoundError(str(tokenizer_path))
    tokenizer = get_tokenizer(tokenizer_path, args.checkpoint_path)

    set_attention_backend(args.attention_backend)
    set_read_noise_std(float(args.read_noise_std))
    precision = torch.bfloat16

    results: Dict[str, Any] = {
        "model": str(args.checkpoint_path),
        "prompts": str(args.prompts),
        "limit": int(args.limit),
        "prompt_lengths": [int(x) for x in args.prompt_lengths],
        "k_values": [int(x) for x in args.k_values],
        "verify_adc_bits": int(args.verify_adc_bits),
        "draft_adc_bits": int(args.draft_adc_bits),
        "chunk_width": int(args.chunk_width),
        "attention_backend": str(args.attention_backend),
        "device": str(args.device),
        "draft_device": str(draft_device),
        "draft_noise_std": [float(x) for x in args.draft_noise_std],
        "draft_noise_seed": int(args.draft_noise_seed),
        "max_new_tokens": int(args.max_new_tokens),
        "modes": {},
        "delta_exact_minus_approx": {},
    }

    mode_records: Dict[str, Dict[str, Any]] = {}
    for quant_mode in ["approx", "exact"]:
        print(f"[load] mode={quant_mode} draft_adc_bits={int(args.draft_adc_bits)} verify_adc_bits={int(args.verify_adc_bits)}")
        mode_t0 = time.perf_counter()
        model, draft_model = _load_quantized_pair(
            checkpoint_path=args.checkpoint_path,
            device=args.device,
            draft_device=draft_device,
            precision=precision,
            verify_adc_bits=int(args.verify_adc_bits),
            draft_adc_bits=int(args.draft_adc_bits),
            quant_mode=quant_mode,
            chunk_width=int(args.chunk_width),
            draft_noise_std=args.draft_noise_std,
            draft_noise_seed=int(args.draft_noise_seed),
        )

        mode_result: Dict[str, Any] = {}
        for prompt_length in [int(x) for x in args.prompt_lengths]:
            length_key = str(prompt_length)
            mode_result[length_key] = {}
            for k in [int(x) for x in args.k_values]:
                print(f"[run] mode={quant_mode} L={prompt_length} k={k}")
                run_t0 = time.perf_counter()
                counts, meta = _aggregate_for_length(
                    prompts=prompts,
                    prompt_length=int(prompt_length),
                    tokenizer=tokenizer,
                    device=args.device,
                    model=model,
                    draft_model=draft_model,
                    max_new_tokens=int(args.max_new_tokens),
                    temperature=float(args.temperature),
                    top_k=int(args.top_k),
                    speculate_k=int(k),
                    num_samples=int(args.num_samples),
                    seed=int(args.seed),
                )
                rec = _summarize_counts(counts, k=int(k), meta=meta)
                rec["runtime_seconds"] = float(time.perf_counter() - run_t0)
                mode_result[length_key][str(k)] = rec

        mode_records[quant_mode] = mode_result
        mode_records[quant_mode]["_mode_runtime_seconds"] = float(time.perf_counter() - mode_t0)

        del model
        del draft_model
        if torch.cuda.is_available() and str(args.device).startswith("cuda"):
            torch.cuda.empty_cache()

    results["modes"] = mode_records

    for prompt_length in [str(int(x)) for x in args.prompt_lengths]:
        results["delta_exact_minus_approx"][prompt_length] = {}
        for k in [str(int(x)) for x in args.k_values]:
            approx_rec = mode_records["approx"][prompt_length][k]
            exact_rec = mode_records["exact"][prompt_length][k]
            results["delta_exact_minus_approx"][prompt_length][k] = {
                "mean_accepted": float(exact_rec["mean_accepted"] - approx_rec["mean_accepted"]),
                "acceptance_ratio": float(exact_rec["acceptance_ratio"] - approx_rec["acceptance_ratio"]),
                "expected_committed_tokens_per_burst": float(
                    exact_rec["expected_committed_tokens_per_burst"]
                    - approx_rec["expected_committed_tokens_per_burst"]
                ),
                "runtime_seconds": float(exact_rec["runtime_seconds"] - approx_rec["runtime_seconds"]),
                "total_bursts": int(exact_rec["total_bursts"] - approx_rec["total_bursts"]),
            }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[done] wrote {args.out_json}")


if __name__ == "__main__":
    main()
