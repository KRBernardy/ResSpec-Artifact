#!/usr/bin/env python3
"""Measure absolute and adjacent-token delta magnitudes during decode."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulator-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--prompt-length", type=int, default=64)
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--num-prompts", type=int, default=8)
    parser.add_argument("--bins", type=int, default=400)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sys.path.insert(0, str(args.simulator_root.resolve()))
    import generate as g  # noqa: PLC0415

    g.set_attention_backend("sdpa")
    model = g._load_model(args.checkpoint, args.device, torch.bfloat16, False)
    with torch.device(args.device):
        model.setup_caches(
            max_batch_size=1,
            max_seq_length=args.prompt_length + args.new_tokens + 8,
        )
    tokenizer = g.get_tokenizer(g.resolve_tokenizer_path(args.checkpoint.parent), args.checkpoint)

    prompts = []
    for line in args.prompts.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        encoded = g.encode_tokens(tokenizer, line, bos=True, device=args.device)
        if encoded.numel() >= args.prompt_length:
            prompts.append(encoded[: args.prompt_length])
        if len(prompts) >= args.num_prompts:
            break
    if len(prompts) != args.num_prompts:
        raise RuntimeError(f"needed {args.num_prompts} long prompts, found {len(prompts)}")

    relevant = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear) and name != "output"
    ]
    names = [name for name, _ in relevant]
    max_abs = {name: 0.0 for name in names}
    phase = {"name": "range"}
    previous = {name: None for name in names}
    hist_abs = torch.zeros(args.bins, dtype=torch.float64)
    hist_delta = torch.zeros(args.bins, dtype=torch.float64)
    per_abs = {name: torch.zeros(args.bins, dtype=torch.float64) for name in names}
    per_delta = {name: torch.zeros(args.bins, dtype=torch.float64) for name in names}

    def make_hook(name: str):
        def hook(_module, _inputs, output):
            out = output.unsqueeze(0) if output.dim() == 2 else output
            # Prefill has a sequence dimension > 1. The paper measurement uses
            # only single-position decode outputs after that prefill.
            if out.dim() != 3 or out.size(1) != 1:
                return
            vector = out[:, 0, :].detach().float().cpu()
            if phase["name"] == "range":
                max_abs[name] = max(max_abs[name], float(vector.abs().amax().item()))
                return
            full_scale = max(max_abs[name], 1e-8)
            absolute = (vector.abs() / full_scale).clamp(0, 1).reshape(-1)
            bins = torch.clamp((absolute * (args.bins - 1)).long(), 0, args.bins - 1)
            counts = torch.bincount(bins, minlength=args.bins).to(torch.float64)
            hist_abs.add_(counts)
            per_abs[name].add_(counts)
            if previous[name] is not None:
                delta = ((vector - previous[name]).abs() / full_scale).clamp(0, 1).reshape(-1)
                bins = torch.clamp((delta * (args.bins - 1)).long(), 0, args.bins - 1)
                counts = torch.bincount(bins, minlength=args.bins).to(torch.float64)
                hist_delta.add_(counts)
                per_delta[name].add_(counts)
            previous[name] = vector

        return hook

    hooks = [module.register_forward_hook(make_hook(name)) for name, module in relevant]
    for pass_name in ("range", "histogram"):
        phase["name"] = pass_name
        for index, prompt in enumerate(prompts, start=1):
            for name in names:
                previous[name] = None
            g.generate(
                model,
                prompt,
                args.new_tokens,
                batch_size=1,
                interactive=False,
                draft_model=None,
                speculate_k=8,
                temperature=0.0,
                top_k=1,
            )
            print(f"{pass_name} {index}/{len(prompts)}", flush=True)
    for hook in hooks:
        hook.remove()

    def cdf(histogram: torch.Tensor) -> torch.Tensor:
        return torch.cumsum(histogram, dim=0) / max(histogram.sum().item(), 1.0)

    aggregate_abs = cdf(hist_abs)
    aggregate_delta = cdf(hist_delta)
    bin_centers = (torch.arange(args.bins, dtype=torch.float64) + 0.5) / args.bins

    def percentile(values: torch.Tensor, percent: int) -> float:
        index = int(
            torch.searchsorted(values, torch.tensor(percent / 100.0, dtype=torch.float64)).item()
        )
        return float((min(max(index, 0), len(values) - 1) + 0.5) / len(values))

    result = {
        "model": str(args.checkpoint),
        "measurement": "decode-step linear outputs after prompt prefill",
        "prompt_len": args.prompt_length,
        "generated_tokens_per_prompt": args.new_tokens,
        "num_prompts": len(prompts),
        "attention_backend": "sdpa",
        "normalization": "per-linear-layer global absmax over measured decode steps",
        "aggregate": {
            **{
                f"p{p}_{kind}": percentile(values, p)
                for p in (50, 90, 95)
                for kind, values in (("abs", aggregate_abs), ("delta", aggregate_delta))
            },
            "mean_abs": float((hist_abs * bin_centers).sum().item() / max(hist_abs.sum().item(), 1.0)),
            "mean_delta": float(
                (hist_delta * bin_centers).sum().item() / max(hist_delta.sum().item(), 1.0)
            ),
            "abs_count": int(hist_abs.sum().item()),
            "delta_count": int(hist_delta.sum().item()),
        },
        "cdf": {
            "bin_centers": bin_centers.tolist(),
            "absolute": aggregate_abs.tolist(),
            "delta": aggregate_delta.tolist(),
        },
        "per_module": {},
    }
    for name in names:
        if per_abs[name].sum() <= 0 or per_delta[name].sum() <= 0:
            continue
        module_abs = cdf(per_abs[name])
        module_delta = cdf(per_delta[name])
        result["per_module"][name] = {
            "fs": max_abs[name],
            "p90_abs": percentile(module_abs, 90),
            "p90_delta": percentile(module_delta, 90),
            "p95_abs": percentile(module_abs, 95),
            "p95_delta": percentile(module_delta, 95),
            "abs_count": int(per_abs[name].sum().item()),
            "delta_count": int(per_delta[name].sum().item()),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_name(args.output.name + ".partial")
    partial.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    partial.replace(args.output)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
