#!/usr/bin/env python3
"""Reevaluate clean-only and noise-resistant checkpoints for Figure 8."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


SPECS = {
    "qwen0p6b": {
        "display": "Qwen3-0.6B",
        "clean": "checkpoints/Qwen/Qwen3-0.6B/model_wikitext_clean_ft_ceonly_step50.pth",
        "noisy": "checkpoints/Qwen/Qwen3-0.6B/model_wikitext_noise_ft_rel10_write_teacher_klmix_awp_qkvout_step50.pth",
        "adc_bits": 8,
        "adc_backend": "sdpa",
        "caveat": "",
    },
    "llama3p2_1b": {
        "display": "Llama-3.2-1B",
        "clean": "checkpoints/meta-llama/Llama-3.2-1B/model_wikitext_clean_ft_ceonly_step400.pth",
        "noisy": "checkpoints/meta-llama/Llama-3.2-1B/model_wikitext_noise_ft_rel10_write_cons_step400.pth",
        "adc_bits": 8,
        "adc_backend": "flex",
        "caveat": "The archived training summary references an unavailable intermediate checkpoint.",
    },
    "qwen3_1p7b": {
        "display": "Qwen3-1.7B",
        "clean": "checkpoints/Qwen/Qwen3-1.7B/model_wikitext_clean_ft_ceonly_step400.pth",
        "noisy": "checkpoints/Qwen/Qwen3-1.7B/model_wikitext_noise_ft_rel10_write_cons_step400.pth",
        "adc_bits": 6,
        "adc_backend": "flex",
        "caveat": "The archived training summary references an unavailable intermediate checkpoint.",
    },
}


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    partial.replace(path)


def evaluate_quality(
    *, simulator_root: Path, checkpoint: Path, validation: Path, device: str
) -> dict[str, float]:
    sys.path.insert(0, str(simulator_root))
    sys.path.insert(0, str(simulator_root / "scripts"))
    import torch  # noqa: PLC0415
    import generate as g  # noqa: PLC0415
    from scripts.finetune_noise_wikitext import (  # noqa: PLC0415
        ParquetTokenStream,
        _disable_kv_cache_,
        _evaluate_clean_loss,
    )
    from tokenizer import get_tokenizer, resolve_tokenizer_path  # noqa: PLC0415

    g.set_attention_backend("sdpa")
    tokenizer_path = resolve_tokenizer_path(checkpoint.parent)
    tokenizer = get_tokenizer(tokenizer_path, checkpoint)
    model = g._load_model(checkpoint, device, torch.bfloat16, use_tp=False)
    with torch.device(device):
        model.setup_caches(max_batch_size=1, max_seq_length=192)
    _disable_kv_cache_(model)
    stream = ParquetTokenStream(parquet_paths=[validation], tokenizer=tokenizer)
    loss = _evaluate_clean_loss(
        model=model,
        val_stream=stream,
        device=device,
        batch_size=1,
        seq_len=192,
        eval_steps=20,
    )
    del model
    torch.cuda.empty_cache()
    gc.collect()
    return {"loss": loss, "ppl": math.exp(loss)}


def run_acceptance(
    *,
    python: str,
    simulator_root: Path,
    checkpoint: Path,
    prompts: Path,
    output_dir: Path,
    device: str,
    backend: str,
    verify_bits: int,
    draft_bits: int,
) -> dict[str, Any]:
    command = [
        python,
        str(simulator_root / "scripts" / "dataset_selfspec_stats.py"),
        "--checkpoint_path",
        str(checkpoint),
        "--draft_checkpoint_path",
        str(checkpoint),
        "--device",
        device,
        "--draft_device",
        device,
        "--attention_backend",
        backend,
        "--prompts",
        str(prompts),
        "--limit",
        "100",
        "--prompt_lengths",
        "64",
        "--max_new_tokens",
        "32",
        "--speculate_k",
        "5",
        "--temperature",
        "0",
        "--top_k",
        "200",
        "--num_samples",
        "1",
        "--seed",
        "1234",
        "--draft_noise_std",
        "0.1",
        "0.1",
        "0.1",
        "--verify_adc_bits",
        str(verify_bits),
        "--draft_adc_bits",
        str(draft_bits),
        "--out_dir",
        str(output_dir),
    ]
    subprocess.run(command, cwd=simulator_root, check=True)
    meta_path = output_dir / "stats_meta_Lprompt_64.json"
    return json.loads(meta_path.read_text(encoding="utf-8"))


def run_model(args: argparse.Namespace) -> int:
    spec = SPECS[args.model]
    simulator_root = args.simulator_root.resolve()
    asset_root = args.asset_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoints = {
        condition: asset_root / spec[condition]
        for condition in ("clean", "noisy")
    }
    validation = (
        asset_root
        / "datasets/Salesforce__wikitext/wikitext-103-raw-v1/validation-00000-of-00001.parquet"
    )
    prompts = asset_root / "prompts/wikitext103_test_prompts_300.txt"
    result: dict[str, Any] = {
        "model_id": args.model,
        "display_name": spec["display"],
        "comparison_caveat": spec["caveat"],
        "checkpoints": {key: str(value) for key, value in checkpoints.items()},
        "quality": {},
        "acceptance": {"write_noise_only": {}, "adc_hardware": {}},
    }
    for condition, checkpoint in checkpoints.items():
        result["quality"][condition] = evaluate_quality(
            simulator_root=simulator_root,
            checkpoint=checkpoint,
            validation=validation,
            device=args.device,
        )
        result["acceptance"]["write_noise_only"][condition] = run_acceptance(
            python=sys.executable,
            simulator_root=simulator_root,
            checkpoint=checkpoint,
            prompts=prompts,
            output_dir=output_dir / condition / "write_noise_only",
            device=args.device,
            backend="flex",
            verify_bits=0,
            draft_bits=0,
        )
        result["acceptance"]["adc_hardware"][condition] = run_acceptance(
            python=sys.executable,
            simulator_root=simulator_root,
            checkpoint=checkpoint,
            prompts=prompts,
            output_dir=output_dir / condition / "adc_hardware",
            device=args.device,
            backend=str(spec["adc_backend"]),
            verify_bits=12,
            draft_bits=int(spec["adc_bits"]),
        )
    write_json(output_dir / "result.json", result)
    return 0


def aggregate(args: argparse.Namespace) -> int:
    results = [
        json.loads((args.input_root / model_id / "result.json").read_text(encoding="utf-8"))
        for model_id in SPECS
    ]
    fieldnames = [
        "model_id",
        "display_name",
        "comparison_caveat",
        "clean_checkpoint",
        "noise_resistant_checkpoint",
        "clean_loss",
        "clean_ppl",
        "noise_resistant_loss",
        "noise_resistant_ppl",
        "ppl_delta_noise_minus_clean",
        "write_mean_accepted_clean",
        "write_mean_accepted_noise_resistant",
        "write_delta_noise_minus_clean",
        "adc_mean_accepted_clean",
        "adc_mean_accepted_noise_resistant",
        "adc_delta_noise_minus_clean",
        "clean_quality_source",
        "noise_resistant_quality_source",
        "clean_write_source",
        "noise_resistant_write_source",
        "clean_adc_source",
        "noise_resistant_adc_source",
    ]
    rows = []
    for result in results:
        quality = result["quality"]
        acceptance = result["acceptance"]
        write_clean = acceptance["write_noise_only"]["clean"]
        write_noisy = acceptance["write_noise_only"]["noisy"]
        adc_clean = acceptance["adc_hardware"]["clean"]
        adc_noisy = acceptance["adc_hardware"]["noisy"]
        rows.append(
            {
                "model_id": result["model_id"],
                "display_name": result["display_name"],
                "comparison_caveat": result["comparison_caveat"],
                "clean_checkpoint": result["checkpoints"]["clean"],
                "noise_resistant_checkpoint": result["checkpoints"]["noisy"],
                "clean_loss": quality["clean"]["loss"],
                "clean_ppl": quality["clean"]["ppl"],
                "noise_resistant_loss": quality["noisy"]["loss"],
                "noise_resistant_ppl": quality["noisy"]["ppl"],
                "ppl_delta_noise_minus_clean": quality["noisy"]["ppl"] - quality["clean"]["ppl"],
                "write_mean_accepted_clean": write_clean["stats"]["mean_accepted"],
                "write_mean_accepted_noise_resistant": write_noisy["stats"]["mean_accepted"],
                "write_delta_noise_minus_clean": write_noisy["stats"]["mean_accepted"] - write_clean["stats"]["mean_accepted"],
                "adc_mean_accepted_clean": adc_clean["stats"]["mean_accepted"],
                "adc_mean_accepted_noise_resistant": adc_noisy["stats"]["mean_accepted"],
                "adc_delta_noise_minus_clean": adc_noisy["stats"]["mean_accepted"] - adc_clean["stats"]["mean_accepted"],
                "clean_quality_source": "from-scratch validation evaluation",
                "noise_resistant_quality_source": "from-scratch validation evaluation",
                "clean_write_source": write_clean["paths"]["stats_meta"],
                "noise_resistant_write_source": write_noisy["paths"]["stats_meta"],
                "clean_adc_source": adc_clean["paths"]["stats_meta"],
                "noise_resistant_adc_source": adc_noisy["paths"]["stats_meta"],
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_name(args.output.name + ".partial")
    with partial.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    partial.replace(args.output)
    print(f"wrote {args.output}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run-model")
    run.add_argument("--model", required=True, choices=tuple(SPECS))
    run.add_argument("--simulator-root", required=True, type=Path)
    run.add_argument("--asset-root", required=True, type=Path)
    run.add_argument("--output-dir", required=True, type=Path)
    run.add_argument("--device", default="cuda:0")
    run.set_defaults(func=run_model)
    combine = subparsers.add_parser("aggregate")
    combine.add_argument("--input-root", required=True, type=Path)
    combine.add_argument("--output", required=True, type=Path)
    combine.set_defaults(func=aggregate)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
