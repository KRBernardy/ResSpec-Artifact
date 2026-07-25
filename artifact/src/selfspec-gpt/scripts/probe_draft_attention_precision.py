#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import types
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import generate as g
import model as m
from draft_noise import resolve_level_based_draft_noise_stds
from scripts.dataset_selfspec_stats import _aggregate_for_length, load_prompts
from tokenizer import get_tokenizer, resolve_tokenizer_path

DEFAULT_CUDA_DEVICE = (
    "cuda:1"
    if torch.cuda.is_available() and torch.cuda.device_count() > 1
    else ("cuda:0" if torch.cuda.is_available() else "cpu")
)


def _coerce_draft_noise_stds(draft_noise_std: Sequence[float]) -> Tuple[float, float, float]:
    if draft_noise_std is None or len(draft_noise_std) == 0:
        return 0.0, 0.0, 0.0
    vals = [float(x) for x in draft_noise_std]
    if len(vals) == 1:
        return vals[0], vals[0], vals[0]
    if len(vals) == 3:
        return vals[0], vals[1], vals[2]
    raise ValueError("--draft_noise_std must have 1 or 3 values (FFN QKV OUT)")


def _default_out_path(run_id: Optional[str]) -> Path:
    if run_id:
        return Path("out") / f"{run_id}.json"
    rid = datetime.now(timezone.utc).strftime("probe_draft_attention_precision_%Y%m%d_%H%M%SZ")
    return Path("out") / f"{rid}.json"


def _resolve_precision(name: str) -> torch.dtype:
    key = str(name).strip().lower()
    if key in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if key in {"fp16", "float16", "half"}:
        return torch.float16
    raise ValueError(f"Unsupported precision: {name}")


def _configure_exact_chunkwise_adc(model: torch.nn.Module, *, chunk_width: int) -> None:
    chunk_width = int(chunk_width)
    if chunk_width < 1:
        raise ValueError("exact ADC chunk width must be >= 1")

    for child in model.modules():
        if not hasattr(child, "output_quant_bits"):
            continue
        in_features = getattr(child, "in_features", None)
        if in_features is None:
            continue
        psum_splits = max(1, (int(in_features) + chunk_width - 1) // chunk_width)
        child.output_quant_psum_splits = psum_splits
        child.output_quant_psum_training_only = False


def _fake_quant_last_dim(x: Tensor, bits: int) -> Tensor:
    if bits <= 0:
        return x
    qmax = (1 << (bits - 1)) - 1
    if qmax <= 0:
        return torch.zeros_like(x)
    max_abs = x.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(max_abs > 0, max_abs / float(qmax), torch.ones_like(max_abs))
    xq = torch.round(x / scale).clamp(-qmax, qmax)
    return xq * scale


def _patch_draft_attention_precision(
    draft: torch.nn.Module,
    *,
    mode: str,
    int8_bits: int,
    int8_q_bits: int | None = None,
    int8_k_bits: int | None = None,
    int8_v_bits: int | None = None,
    int8_output_bits: int | None = None,
) -> None:
    if mode == "none":
        return

    def _pick_bits(override: int | None) -> int:
        if override is None:
            return max(0, int(int8_bits))
        return max(0, int(override))

    q_bits = _pick_bits(int8_q_bits)
    k_bits = _pick_bits(int8_k_bits)
    v_bits = _pick_bits(int8_v_bits)
    output_bits = _pick_bits(int8_output_bits)

    for layer in draft.layers:
        attn = layer.attention

        def patched_forward(self, x: Tensor, freqs_cis: Tensor, mask, input_pos: Optional[Tensor] = None) -> Tensor:
            bsz, seqlen, _ = x.shape
            q, k, v = m.linear_with_read_noise(self.wqkv, x).split([self.q_dim, self.kv_dim, self.kv_dim], dim=-1)

            q = q.view(bsz, seqlen, self.n_head, self.head_dim)
            k = k.view(bsz, seqlen, self.n_local_heads, self.head_dim)
            v = v.view(bsz, seqlen, self.n_local_heads, self.head_dim)

            q = self.q_norm(q)
            k = self.k_norm(k)

            q = m.apply_rotary_emb(q, freqs_cis)
            k = m.apply_rotary_emb(k, freqs_cis)

            q, k, v = map(lambda t: t.transpose(1, 2), (q, k, v))

            if mode == "fp16":
                q = q.to(torch.float16)
                k = k.to(torch.float16)
                v = v.to(torch.float16)
            elif mode == "int8":
                q = _fake_quant_last_dim(q, q_bits)
                k = _fake_quant_last_dim(k, k_bits)
                v = _fake_quant_last_dim(v, v_bits)
            else:
                raise ValueError(f"Unsupported draft attention probe mode: {mode}")

            if self.kv_cache is not None:
                cache_dtype = self.kv_cache.k_cache.dtype
                k_cache_in = k.to(dtype=cache_dtype)
                v_cache_in = v.to(dtype=cache_dtype)
                k, v = self.kv_cache.update(input_pos, k_cache_in, v_cache_in)
                k = k.to(dtype=q.dtype)
                v = v.to(dtype=q.dtype)

            if m.ATTENTION_BACKEND == "flex":
                y = m.flex_attention(q, k, v, block_mask=mask, enable_gqa=(self.n_head != self.n_local_heads))
            elif m.ATTENTION_BACKEND in {"sdpa", "sdp"}:
                if input_pos is None:
                    raise ValueError("input_pos is required for SDPA attention backend")

                kv_len = int(input_pos[-1].item()) + 1
                k = k[:, :, :kv_len]
                v = v[:, :, :kv_len]

                if self.n_head != self.n_local_heads:
                    if self.n_head % self.n_local_heads != 0:
                        raise ValueError("n_head must be a multiple of n_local_heads for GQA")
                    repeat = self.n_head // self.n_local_heads
                    k = k.repeat_interleave(repeat, dim=1)
                    v = v.repeat_interleave(repeat, dim=1)

                kv_pos = torch.arange(kv_len, device=input_pos.device).view(1, -1)
                q_pos = input_pos.view(-1, 1)
                attn_mask = kv_pos <= q_pos
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False)
            else:
                raise ValueError(f"Unknown attention backend: {m.ATTENTION_BACKEND}")

            if mode == "int8":
                y = _fake_quant_last_dim(y, output_bits)

            y = y.to(dtype=x.dtype)
            y = y.transpose(1, 2).contiguous().view(bsz, seqlen, self.q_dim)
            y = m.linear_with_read_noise(self.wo, y)
            return y

        attn.forward = types.MethodType(patched_forward, attn)


def _configure_stagewise_attention_quant(
    draft: torch.nn.Module,
    *,
    bits: int,
    quantize_qkv: bool,
    quantize_output: bool,
    quantize_scores: bool,
    quantize_pv: bool,
    q_bits: int | None,
    k_bits: int | None,
    v_bits: int | None,
    score_bits: int | None,
    pv_bits: int | None,
    output_bits: int | None,
) -> None:
    m.set_attention_compute_quant_bits(
        draft,
        int(bits),
        quantize_qkv=bool(quantize_qkv),
        quantize_output=bool(quantize_output),
        quantize_scores=bool(quantize_scores),
        quantize_pv=bool(quantize_pv),
        q_bits=q_bits,
        k_bits=k_bits,
        v_bits=v_bits,
        score_bits=score_bits,
        pv_bits=pv_bits,
        output_bits=output_bits,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Probe speculative acceptance sensitivity to lower precision in draft attention only.")
    parser.add_argument("--checkpoint_path", type=Path, required=True, help="Target model checkpoint (.pth).")
    parser.add_argument("--draft_checkpoint_path", type=Path, default=None, help="Draft model checkpoint (.pth). Defaults to --checkpoint_path.")
    parser.add_argument("--device", type=str, default=DEFAULT_CUDA_DEVICE, help="Target device.")
    parser.add_argument("--draft_device", type=str, default=None, help="Draft device (defaults to --device).")
    parser.add_argument("--prompts", type=Path, required=True, help="Prompt dataset (.txt or .jsonl).")
    parser.add_argument("--prompt_field", type=str, default="prompt", help="JSONL field name for prompt text.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--prompt_length", type=int, default=64)
    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_k", type=int, default=200)
    parser.add_argument("--num_samples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--k_values", type=int, nargs="+", default=[5, 9])
    parser.add_argument("--draft_noise_std", type=float, nargs="+", default=[0.0])
    parser.add_argument("--draft_noise_level_stds", type=float, nargs="+", default=None)
    parser.add_argument("--draft_noise_levels", type=int, nargs="+", default=None)
    parser.add_argument("--draft_noise_seed", type=int, default=1234)
    parser.add_argument("--read_noise_std", type=float, default=0.0)
    parser.add_argument("--attention_backend", type=str, choices=["flex", "sdpa"], default="sdpa")
    parser.add_argument("--precision", type=str, choices=["bf16", "fp16"], default="bf16")
    parser.add_argument("--verify_adc_bits", type=int, default=0)
    parser.add_argument("--verify_delta_readout", action="store_true")
    parser.add_argument("--verify_delta_dac_bits", type=int, default=0)
    parser.add_argument("--draft_adc_bits", type=int, default=0)
    parser.add_argument("--draft_delta_readout", action="store_true")
    parser.add_argument("--draft_delta_dac_bits", type=int, default=0)
    parser.add_argument("--verify_exact_adc_chunk_width", type=int, default=0)
    parser.add_argument("--draft_exact_adc_chunk_width", type=int, default=0)
    parser.add_argument("--modes", type=str, nargs="+", default=["none", "fp16", "int8"])
    parser.add_argument("--int8_bits", type=int, default=8)
    parser.add_argument("--int8_q_bits", type=int, default=None, help="Override int8-mode Q quantization bits; 0 disables Q quantization.")
    parser.add_argument("--int8_k_bits", type=int, default=None, help="Override int8-mode K quantization bits; 0 disables K quantization.")
    parser.add_argument("--int8_v_bits", type=int, default=None, help="Override int8-mode V quantization bits; 0 disables V quantization.")
    parser.add_argument("--int8_output_bits", type=int, default=None, help="Override int8-mode attention-output quantization bits; 0 disables output quantization.")
    parser.add_argument("--stagewise_bits", type=int, default=0, help="Base bitwidth for stage-wise draft attention quantization.")
    parser.add_argument("--stagewise_quantize_qkv", action="store_true", help="Quantize Q/K/V tensors after full-precision projection in stagewise mode.")
    parser.add_argument("--stagewise_quantize_output", action="store_true", help="Quantize attention output tensor in stagewise mode.")
    parser.add_argument("--stagewise_quantize_scores", action="store_true", help="Quantize QK^T scores in the SDPA path in stagewise mode.")
    parser.add_argument("--stagewise_quantize_pv", action="store_true", help="Quantize P@V outputs in the SDPA path in stagewise mode.")
    parser.add_argument("--stagewise_q_bits", type=int, default=None, help="Override stagewise-mode Q quantization bits.")
    parser.add_argument("--stagewise_k_bits", type=int, default=None, help="Override stagewise-mode K quantization bits.")
    parser.add_argument("--stagewise_v_bits", type=int, default=None, help="Override stagewise-mode V quantization bits.")
    parser.add_argument("--stagewise_score_bits", type=int, default=None, help="Override stagewise-mode QK^T score quantization bits.")
    parser.add_argument("--stagewise_pv_bits", type=int, default=None, help="Override stagewise-mode P@V quantization bits.")
    parser.add_argument("--stagewise_output_bits", type=int, default=None, help="Override stagewise-mode attention-output quantization bits.")
    parser.add_argument("--run_id", type=str, default=None)
    parser.add_argument("--out_json", type=Path, default=None)
    args = parser.parse_args()

    if args.draft_device is None:
        args.draft_device = args.device
    if not args.checkpoint_path.is_file():
        raise FileNotFoundError(str(args.checkpoint_path))
    draft_checkpoint_path = args.draft_checkpoint_path or args.checkpoint_path
    if not draft_checkpoint_path.is_file():
        raise FileNotFoundError(str(draft_checkpoint_path))

    prompts = load_prompts(args.prompts, prompt_field=args.prompt_field)
    if args.shuffle:
        rng = torch.Generator()
        rng.manual_seed(int(args.seed))
        order = torch.randperm(len(prompts), generator=rng).tolist()
        prompts = [prompts[i] for i in order]
    if args.limit is not None:
        prompts = prompts[: int(args.limit)]
    if len(prompts) == 0:
        raise ValueError("No prompts to process.")

    tokenizer_path = resolve_tokenizer_path(args.checkpoint_path.parent)
    if not tokenizer_path.is_file():
        raise FileNotFoundError(str(tokenizer_path))

    m.set_attention_backend(args.attention_backend)
    m.set_read_noise_std(float(args.read_noise_std))

    precision = _resolve_precision(args.precision)
    tokenizer = get_tokenizer(tokenizer_path, args.checkpoint_path)
    verify_quant_bits = g._resolve_interface_quant_bits(
        explicit_bits=int(args.verify_adc_bits),
        legacy_bits=0,
        label="verify ADC/interface",
    )
    verify_delta_dac_quant_bits = g._resolve_optional_quant_bits(
        bits=int(args.verify_delta_dac_bits),
        label="verify delta-readout DAC",
    )
    draft_quant_bits = g._resolve_interface_quant_bits(
        explicit_bits=int(args.draft_adc_bits),
        legacy_bits=0,
        label="draft ADC/interface",
    )
    draft_delta_dac_quant_bits = g._resolve_optional_quant_bits(
        bits=int(args.draft_delta_dac_bits),
        label="draft delta-readout DAC",
    )

    if verify_delta_dac_quant_bits and (not args.verify_delta_readout):
        raise ValueError("--verify_delta_dac_bits requires --verify_delta_readout.")
    if draft_delta_dac_quant_bits and (not args.draft_delta_readout):
        raise ValueError("--draft_delta_dac_bits requires --draft_delta_readout.")
    if args.draft_delta_readout and (not draft_quant_bits):
        raise ValueError("--draft_delta_readout requires --draft_adc_bits > 0.")
    if int(args.verify_exact_adc_chunk_width) > 0 and (not verify_quant_bits):
        raise ValueError("--verify_exact_adc_chunk_width requires --verify_adc_bits > 0.")
    if int(args.draft_exact_adc_chunk_width) > 0 and (not draft_quant_bits):
        raise ValueError("--draft_exact_adc_chunk_width requires --draft_adc_bits > 0.")
    for name in [
        "int8_bits",
        "int8_q_bits",
        "int8_k_bits",
        "int8_v_bits",
        "int8_output_bits",
        "stagewise_bits",
        "stagewise_q_bits",
        "stagewise_k_bits",
        "stagewise_v_bits",
        "stagewise_score_bits",
        "stagewise_pv_bits",
        "stagewise_output_bits",
    ]:
        value = getattr(args, name)
        if value is not None and int(value) < 0:
            raise ValueError(f"--{name} must be >= 0")
    if any(str(mode) == "stagewise" for mode in args.modes):
        if str(args.attention_backend) not in {"sdpa", "sdp"}:
            raise ValueError("stagewise mode requires --attention_backend sdpa.")
        if int(args.stagewise_bits) <= 0:
            raise ValueError("stagewise mode requires --stagewise_bits > 0.")

    target = g._load_model(args.checkpoint_path, args.device, precision, use_tp=False, int8_act_quant=False)
    if verify_quant_bits:
        from quantize import (
            set_post_matmul_output_quant_bits,
            set_post_matmul_output_quant_delta_dac_bits,
            set_post_matmul_output_quant_delta_mode,
        )

        set_post_matmul_output_quant_bits(target, int(verify_quant_bits))
        set_post_matmul_output_quant_delta_mode(target, delta_readout=bool(args.verify_delta_readout))
        set_post_matmul_output_quant_delta_dac_bits(target, bits=int(verify_delta_dac_quant_bits))
        if int(args.verify_exact_adc_chunk_width) > 0:
            _configure_exact_chunkwise_adc(target, chunk_width=int(args.verify_exact_adc_chunk_width))

    results: Dict[str, Any] = {
        "run_id": args.run_id,
        "model": {
            "checkpoint_path": str(args.checkpoint_path),
            "draft_checkpoint_path": str(draft_checkpoint_path),
            "tokenizer_path": str(tokenizer_path),
        },
        "dataset": {
            "prompts_path": str(args.prompts),
            "prompt_field": str(args.prompt_field),
            "limit": None if args.limit is None else int(args.limit),
            "shuffle": bool(args.shuffle),
            "loaded_prompts": len(prompts),
            "prompt_length": int(args.prompt_length),
        },
        "knobs": {
            "device": str(args.device),
            "draft_device": str(args.draft_device),
            "max_new_tokens": int(args.max_new_tokens),
            "temperature": float(args.temperature),
            "top_k": int(args.top_k),
            "num_samples": int(args.num_samples),
            "seed": int(args.seed),
            "attention_backend": str(args.attention_backend),
            "precision": str(args.precision),
            "read_noise_std": float(args.read_noise_std),
            "draft_noise_std": [float(x) for x in args.draft_noise_std] if args.draft_noise_std is not None else None,
            "draft_noise_level_stds": None if args.draft_noise_level_stds is None else [float(x) for x in args.draft_noise_level_stds],
            "draft_noise_levels": None if args.draft_noise_levels is None else [int(x) for x in args.draft_noise_levels],
            "draft_noise_seed": int(args.draft_noise_seed),
            "verify_adc_bits": int(verify_quant_bits),
            "verify_delta_readout": bool(args.verify_delta_readout),
            "verify_delta_dac_bits": int(verify_delta_dac_quant_bits),
            "draft_adc_bits": int(draft_quant_bits),
            "draft_delta_readout": bool(args.draft_delta_readout),
            "draft_delta_dac_bits": int(draft_delta_dac_quant_bits),
            "verify_exact_adc_chunk_width": int(args.verify_exact_adc_chunk_width),
            "draft_exact_adc_chunk_width": int(args.draft_exact_adc_chunk_width),
            "modes": [str(x) for x in args.modes],
            "int8_bits": int(args.int8_bits),
            "int8_q_bits": None if args.int8_q_bits is None else int(args.int8_q_bits),
            "int8_k_bits": None if args.int8_k_bits is None else int(args.int8_k_bits),
            "int8_v_bits": None if args.int8_v_bits is None else int(args.int8_v_bits),
            "int8_output_bits": None if args.int8_output_bits is None else int(args.int8_output_bits),
            "stagewise_bits": int(args.stagewise_bits),
            "stagewise_quantize_qkv": bool(args.stagewise_quantize_qkv),
            "stagewise_quantize_output": bool(args.stagewise_quantize_output),
            "stagewise_quantize_scores": bool(args.stagewise_quantize_scores),
            "stagewise_quantize_pv": bool(args.stagewise_quantize_pv),
            "stagewise_q_bits": None if args.stagewise_q_bits is None else int(args.stagewise_q_bits),
            "stagewise_k_bits": None if args.stagewise_k_bits is None else int(args.stagewise_k_bits),
            "stagewise_v_bits": None if args.stagewise_v_bits is None else int(args.stagewise_v_bits),
            "stagewise_score_bits": None if args.stagewise_score_bits is None else int(args.stagewise_score_bits),
            "stagewise_pv_bits": None if args.stagewise_pv_bits is None else int(args.stagewise_pv_bits),
            "stagewise_output_bits": None if args.stagewise_output_bits is None else int(args.stagewise_output_bits),
        },
        "results_by_mode": {},
    }

    for mode in args.modes:
        draft = g._load_model(draft_checkpoint_path, args.draft_device, precision, use_tp=False)
        if draft_quant_bits:
            from quantize import (
                set_post_matmul_output_quant_bits,
                set_post_matmul_output_quant_delta_dac_bits,
                set_post_matmul_output_quant_delta_mode,
            )

            set_post_matmul_output_quant_bits(draft, int(draft_quant_bits))
            set_post_matmul_output_quant_delta_mode(draft, delta_readout=bool(args.draft_delta_readout))
            set_post_matmul_output_quant_delta_dac_bits(draft, bits=int(draft_delta_dac_quant_bits))
            if int(args.draft_exact_adc_chunk_width) > 0:
                _configure_exact_chunkwise_adc(draft, chunk_width=int(args.draft_exact_adc_chunk_width))

        use_levels = (args.draft_noise_levels is not None) or (args.draft_noise_level_stds is not None)
        if use_levels:
            if args.draft_noise_levels is None or args.draft_noise_level_stds is None:
                raise ValueError("Level-based draft noise requires both --draft_noise_level_stds and --draft_noise_levels.")
            per_layer_stds, output_std = resolve_level_based_draft_noise_stds(
                draft_noise_level_stds=args.draft_noise_level_stds,
                draft_noise_levels=args.draft_noise_levels,
                n_layer=len(draft.layers),
            )
        else:
            ffn_std, qkv_std, out_std = _coerce_draft_noise_stds(args.draft_noise_std)
            per_layer_stds = [(ffn_std, qkv_std, out_std) for _ in range(len(draft.layers))]
            output_std = float(out_std)
        if output_std > 0 or any((ffn > 0 or qkv > 0 or out > 0) for ffn, qkv, out in per_layer_stds):
            g.add_gaussian_noise_to_draft_weights_(
                draft,
                per_layer_stds=per_layer_stds,
                output_std=output_std,
                seed=int(args.draft_noise_seed),
            )

        if str(mode) == "stagewise":
            _configure_stagewise_attention_quant(
                draft,
                bits=int(args.stagewise_bits),
                quantize_qkv=bool(args.stagewise_quantize_qkv),
                quantize_output=bool(args.stagewise_quantize_output),
                quantize_scores=bool(args.stagewise_quantize_scores),
                quantize_pv=bool(args.stagewise_quantize_pv),
                q_bits=args.stagewise_q_bits,
                k_bits=args.stagewise_k_bits,
                v_bits=args.stagewise_v_bits,
                score_bits=args.stagewise_score_bits,
                pv_bits=args.stagewise_pv_bits,
                output_bits=args.stagewise_output_bits,
            )
        else:
            _patch_draft_attention_precision(
                draft,
                mode=str(mode),
                int8_bits=int(args.int8_bits),
                int8_q_bits=args.int8_q_bits,
                int8_k_bits=args.int8_k_bits,
                int8_v_bits=args.int8_v_bits,
                int8_output_bits=args.int8_output_bits,
            )

        mode_result: Dict[str, Any] = {"results_by_k": {}}
        for k in [int(x) for x in args.k_values]:
            counts, meta = _aggregate_for_length(
                prompts=prompts,
                prompt_length=int(args.prompt_length),
                tokenizer=tokenizer,
                device=args.device,
                model=target,
                draft_model=draft,
                max_new_tokens=int(args.max_new_tokens),
                temperature=float(args.temperature),
                top_k=int(args.top_k),
                speculate_k=int(k),
                num_samples=int(args.num_samples),
                seed=int(args.seed),
            )
            total_bursts = sum(counts)
            mean_accepted = sum(i * c for i, c in enumerate(counts)) / max(total_bursts, 1)
            acceptance_ratio = mean_accepted / float(max(k, 1))
            mode_result["results_by_k"][str(k)] = {
                "counts": counts,
                "total_bursts": total_bursts,
                "mean_accepted": mean_accepted,
                "acceptance_ratio": acceptance_ratio,
                "meta": meta,
            }
        results["results_by_mode"][str(mode)] = mode_result

        del draft
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out_json = args.out_json or _default_out_path(args.run_id)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("mode\tk\tmean_accepted\tacceptance_ratio\ttotal_bursts")
    for mode in args.modes:
        recs = results["results_by_mode"][str(mode)]["results_by_k"]
        for k in [int(x) for x in args.k_values]:
            rec = recs[str(k)]
            print(f"{mode}\t{k}\t{rec['mean_accepted']:.6f}\t{rec['acceptance_ratio']:.6f}\t{rec['total_bursts']}")
    print(f"Wrote {out_json}")


if __name__ == "__main__":
    main()
