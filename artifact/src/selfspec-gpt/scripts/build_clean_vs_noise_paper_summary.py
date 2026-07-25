#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent
SUMMARY_JSON = REPO_ROOT / "out" / "clean_wikitext_only_vs_noise_resistant_summary.json"
OUT_MD = REPO_ROOT / "out" / "paper_clean_vs_noise_resistance_section_summary.md"
OUT_MAIN_CSV = REPO_ROOT / "out" / "paper_clean_vs_noise_resistance_main_table.csv"
OUT_HIST_CSV = REPO_ROOT / "out" / "paper_clean_vs_noise_resistance_acceptance_histograms.csv"


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_repo_path(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else REPO_ROOT / path


def _fmt(x: float) -> str:
    return f"{float(x):.6f}"


def _load_meta_eval(path: Path) -> dict[str, Any]:
    payload = _read_json(path)
    stats_path = _resolve_repo_path(payload["paths"]["stats"])
    stats_payload = _read_json(stats_path)
    k = int(payload["stats"]["k"])
    hist = [int(stats_payload["histogram"].get(str(i), 0)) for i in range(k + 1)]
    probs = [float(x) for x in payload["stats"]["acceptance_probs"]]
    return {
        "source_kind": "stats_meta",
        "source_path": str(path.relative_to(REPO_ROOT)),
        "stats_path": str(stats_path.relative_to(REPO_ROOT)),
        "k": k,
        "hist": hist,
        "probs": probs,
        "mean_accepted": float(payload["stats"]["mean_accepted"]),
        "total_bursts": float(payload["stats"]["total_bursts"]),
        "aggregation": payload.get("aggregation", {}),
        "generation": payload.get("generation", {}),
        "knobs": payload.get("knobs", {}),
    }


def _load_screen_eval(path: Path, *, checkpoint_name: str) -> dict[str, Any]:
    payload = _read_json(path)
    entry = payload[checkpoint_name]
    hist = [int(x) for x in entry["counts"]]
    total = float(entry["total_bursts"])
    probs = [float(v) / total for v in hist]
    return {
        "source_kind": "screen_json",
        "source_path": str(path.relative_to(REPO_ROOT)),
        "stats_path": None,
        "k": len(hist) - 1,
        "hist": hist,
        "probs": probs,
        "mean_accepted": float(entry["mean_accepted"]),
        "total_bursts": total,
        "aggregation": entry.get("meta", {}),
        "generation": {},
        "knobs": {},
    }


def _load_eval_detail(source_path: str, *, checkpoint_name: str) -> dict[str, Any]:
    path = _resolve_repo_path(source_path)
    payload = _read_json(path)
    if isinstance(payload, dict) and "stats" in payload and "paths" in payload:
        return _load_meta_eval(path)
    return _load_screen_eval(path, checkpoint_name=checkpoint_name)


def _hist_line(label: str, values: list[int] | list[float], *, float_mode: bool) -> str:
    if float_mode:
        parts = [f"{idx}:{float(val):.6f}" for idx, val in enumerate(values)]
    else:
        parts = [f"{idx}:{int(val)}" for idx, val in enumerate(values)]
    return f"- {label}: " + ", ".join(parts)


def _build_markdown(summary: dict[str, Any], eval_details: dict[tuple[str, str, str], dict[str, Any]]) -> str:
    lines: list[str] = [
        "# Paper Summary: Clean WikiText-Only vs Noise-Resistant Checkpoints",
        "",
        "## Scope",
        "",
        "This file is the paper-facing summary for the experiment that compares:",
        "",
        "- clean-only checkpoints trained on WikiText next-token CE only",
        "- existing noise-resistant checkpoints already used elsewhere in the repo",
        "",
        "Clean-only training settings:",
        "",
        "- dataset: `datasets/Salesforce__wikitext/wikitext-103-raw-v1`",
        "- objective: plain next-token cross-entropy",
        "- no write/read noise",
        "- no ADC quantization",
        "- no teacher/self-distillation",
        "- no synthetic or on-policy prefixes",
        "",
        "Figure-ready companion files:",
        "",
        f"- `{OUT_MAIN_CSV.relative_to(REPO_ROOT)}`",
        f"- `{OUT_HIST_CSV.relative_to(REPO_ROOT)}`",
        "",
        "## Provenance Caveat",
        "",
        "- `Qwen3-0.6B` is the cleanest provenance-matched comparison in this set.",
        "- `Llama-3.2-1B` and `Qwen3-1.7B` use archived noise-resistant references whose summaries point to a missing `model_wikitext_noise_ft_joint.pth` intermediate checkpoint.",
        "",
        "## Main Table",
        "",
        "| Model | Clean Loss | Clean PPL | Noise-Resistant Loss | Noise-Resistant PPL | Write Mean Accepted Clean | Write Mean Accepted Noise-Resistant | ADC Mean Accepted Clean | ADC Mean Accepted Noise-Resistant |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for model in summary["models"]:
        write_clean = model["hardware_eval"]["write_noise_only"]["clean"]["mean_accepted"]
        write_noisy = model["hardware_eval"]["write_noise_only"]["noisy"]["mean_accepted"]
        adc_clean = model["hardware_eval"]["adc_hardware"]["clean"]["mean_accepted"]
        adc_noisy = model["hardware_eval"]["adc_hardware"]["noisy"]["mean_accepted"]
        lines.append(
            "| "
            + model["display_name"]
            + f" | {_fmt(model['clean_quality']['loss'])}"
            + f" | {_fmt(model['clean_quality']['ppl'])}"
            + f" | {_fmt(model['noise_resistant_quality']['loss'])}"
            + f" | {_fmt(model['noise_resistant_quality']['ppl'])}"
            + f" | {_fmt(write_clean)}"
            + f" | {_fmt(write_noisy)}"
            + f" | {_fmt(adc_clean)}"
            + f" | {_fmt(adc_noisy)} |"
        )

    lines.extend(
        [
            "",
            "## Per-Model Detail",
            "",
        ]
    )

    for model in summary["models"]:
        model_id = model["model_id"]
        write_clean = eval_details[(model_id, "write_noise_only", "clean")]
        write_noisy = eval_details[(model_id, "write_noise_only", "noisy")]
        adc_clean = eval_details[(model_id, "adc_hardware", "clean")]
        adc_noisy = eval_details[(model_id, "adc_hardware", "noisy")]
        lines.extend(
            [
                f"### {model['display_name']}",
                "",
                "Checkpoints:",
                f"- clean-only: `{Path(model['clean_checkpoint']).name}`",
                f"- noise-resistant: `{Path(model['noise_resistant_checkpoint']).name}`",
                "",
                "Clean quality:",
                f"- clean-only loss: {_fmt(model['clean_quality']['loss'])}",
                f"- clean-only ppl: {_fmt(model['clean_quality']['ppl'])}",
                f"- noise-resistant loss: {_fmt(model['noise_resistant_quality']['loss'])}",
                f"- noise-resistant ppl: {_fmt(model['noise_resistant_quality']['ppl'])}",
                f"- delta ppl (noise-resistant minus clean-only): {_fmt(model['quality_delta']['ppl'])}",
                "",
                "Write-noise self-speculation (`k=5`):",
                f"- clean-only mean_accepted: {_fmt(write_clean['mean_accepted'])}",
                f"- noise-resistant mean_accepted: {_fmt(write_noisy['mean_accepted'])}",
                f"- delta (noise-resistant minus clean-only): {_fmt(model['hardware_eval']['write_noise_only']['delta_mean_accepted'])}",
                f"- clean-only total_bursts: {_fmt(write_clean['total_bursts'])}",
                f"- noise-resistant total_bursts: {_fmt(write_noisy['total_bursts'])}",
                _hist_line("clean-only histogram counts", write_clean["hist"], float_mode=False),
                _hist_line("clean-only histogram probs", write_clean["probs"], float_mode=True),
                _hist_line("noise-resistant histogram counts", write_noisy["hist"], float_mode=False),
                _hist_line("noise-resistant histogram probs", write_noisy["probs"], float_mode=True),
                "",
                "ADC-limited self-speculation (`k=5`):",
                f"- clean-only mean_accepted: {_fmt(adc_clean['mean_accepted'])}",
                f"- noise-resistant mean_accepted: {_fmt(adc_noisy['mean_accepted'])}",
                f"- delta (noise-resistant minus clean-only): {_fmt(model['hardware_eval']['adc_hardware']['delta_mean_accepted'])}",
                f"- clean-only total_bursts: {_fmt(adc_clean['total_bursts'])}",
                f"- noise-resistant total_bursts: {_fmt(adc_noisy['total_bursts'])}",
                _hist_line("clean-only histogram counts", adc_clean["hist"], float_mode=False),
                _hist_line("clean-only histogram probs", adc_clean["probs"], float_mode=True),
                _hist_line("noise-resistant histogram counts", adc_noisy["hist"], float_mode=False),
                _hist_line("noise-resistant histogram probs", adc_noisy["probs"], float_mode=True),
                "",
                "Primary source files:",
                f"- clean training summary: `{Path(model['clean_quality']['source']).as_posix()}`",
                f"- noise-resistant quality file: `{Path(model['noise_resistant_quality']['source']).as_posix()}`",
                f"- clean write eval: `{write_clean['source_path']}`",
                f"- noise-resistant write eval: `{write_noisy['source_path']}`",
                f"- clean adc eval: `{adc_clean['source_path']}`",
                f"- noise-resistant adc eval: `{adc_noisy['source_path']}`",
                "",
            ]
        )
        if model.get("comparison_caveat"):
            lines.extend(
                [
                    f"Comparison caveat: {model['comparison_caveat']}",
                    "",
                ]
            )

    lines.extend(
        [
            "## Suggested Figure Panels",
            "",
            "- Figure A: clean PPL by model and condition from `paper_clean_vs_noise_resistance_main_table.csv`.",
            "- Figure B: write-noise mean accepted by model and condition from `paper_clean_vs_noise_resistance_main_table.csv`.",
            "- Figure C: ADC mean accepted by model and condition from `paper_clean_vs_noise_resistance_main_table.csv`.",
            "- Figure D: acceptance histograms for `Qwen3-1.7B` from `paper_clean_vs_noise_resistance_acceptance_histograms.csv`.",
            "",
        ]
    )

    return "\n".join(lines) + "\n"


def _write_main_csv(summary: dict[str, Any]) -> None:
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
    with OUT_MAIN_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for model in summary["models"]:
            writer.writerow(
                {
                    "model_id": model["model_id"],
                    "display_name": model["display_name"],
                    "comparison_caveat": model.get("comparison_caveat") or "",
                    "clean_checkpoint": model["clean_checkpoint"],
                    "noise_resistant_checkpoint": model["noise_resistant_checkpoint"],
                    "clean_loss": repr(float(model["clean_quality"]["loss"])),
                    "clean_ppl": repr(float(model["clean_quality"]["ppl"])),
                    "noise_resistant_loss": repr(float(model["noise_resistant_quality"]["loss"])),
                    "noise_resistant_ppl": repr(float(model["noise_resistant_quality"]["ppl"])),
                    "ppl_delta_noise_minus_clean": repr(float(model["quality_delta"]["ppl"])),
                    "write_mean_accepted_clean": repr(float(model["hardware_eval"]["write_noise_only"]["clean"]["mean_accepted"])),
                    "write_mean_accepted_noise_resistant": repr(float(model["hardware_eval"]["write_noise_only"]["noisy"]["mean_accepted"])),
                    "write_delta_noise_minus_clean": repr(float(model["hardware_eval"]["write_noise_only"]["delta_mean_accepted"])),
                    "adc_mean_accepted_clean": repr(float(model["hardware_eval"]["adc_hardware"]["clean"]["mean_accepted"])),
                    "adc_mean_accepted_noise_resistant": repr(float(model["hardware_eval"]["adc_hardware"]["noisy"]["mean_accepted"])),
                    "adc_delta_noise_minus_clean": repr(float(model["hardware_eval"]["adc_hardware"]["delta_mean_accepted"])),
                    "clean_quality_source": model["clean_quality"]["source"],
                    "noise_resistant_quality_source": model["noise_resistant_quality"]["source"],
                    "clean_write_source": model["hardware_eval"]["write_noise_only"]["clean"]["source"],
                    "noise_resistant_write_source": model["hardware_eval"]["write_noise_only"]["noisy"]["source"],
                    "clean_adc_source": model["hardware_eval"]["adc_hardware"]["clean"]["source"],
                    "noise_resistant_adc_source": model["hardware_eval"]["adc_hardware"]["noisy"]["source"],
                }
            )


def _write_hist_csv(
    summary: dict[str, Any],
    eval_details: dict[tuple[str, str, str], dict[str, Any]],
) -> None:
    fieldnames = [
        "model_id",
        "display_name",
        "eval_family",
        "condition",
        "bucket",
        "count",
        "prob",
        "mean_accepted",
        "total_bursts",
        "processed_prompts",
        "skipped_short_prompts",
        "truncated_prompts",
        "prompt_length",
        "max_new_tokens",
        "speculate_k",
        "temperature",
        "top_k",
        "attention_backend",
        "draft_noise_ffn",
        "draft_noise_qkv",
        "draft_noise_out",
        "verify_adc_bits",
        "draft_adc_bits",
        "source_kind",
        "source_path",
        "stats_path",
    ]
    with OUT_HIST_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for model in summary["models"]:
            for eval_family in ("write_noise_only", "adc_hardware"):
                for condition in ("clean", "noisy"):
                    detail = eval_details[(model["model_id"], eval_family, condition)]
                    agg = detail.get("aggregation", {}) or {}
                    gen = detail.get("generation", {}) or {}
                    knobs = detail.get("knobs", {}) or {}
                    draft_noise = knobs.get("draft_noise_std") or [None, None, None]
                    for bucket, (count, prob) in enumerate(zip(detail["hist"], detail["probs"])):
                        writer.writerow(
                            {
                                "model_id": model["model_id"],
                                "display_name": model["display_name"],
                                "eval_family": eval_family,
                                "condition": condition,
                                "bucket": bucket,
                                "count": int(count),
                                "prob": repr(float(prob)),
                                "mean_accepted": repr(float(detail["mean_accepted"])),
                                "total_bursts": repr(float(detail["total_bursts"])),
                                "processed_prompts": agg.get("processed_prompts", ""),
                                "skipped_short_prompts": agg.get("skipped_short_prompts", ""),
                                "truncated_prompts": agg.get("truncated_prompts", ""),
                                "prompt_length": gen.get("prompt_length", ""),
                                "max_new_tokens": gen.get("max_new_tokens", ""),
                                "speculate_k": gen.get("speculate_k", detail["k"]),
                                "temperature": gen.get("temperature", ""),
                                "top_k": gen.get("top_k", ""),
                                "attention_backend": knobs.get("attention_backend", ""),
                                "draft_noise_ffn": draft_noise[0],
                                "draft_noise_qkv": draft_noise[1],
                                "draft_noise_out": draft_noise[2],
                                "verify_adc_bits": knobs.get("verify_adc_bits", ""),
                                "draft_adc_bits": knobs.get("draft_adc_bits", ""),
                                "source_kind": detail["source_kind"],
                                "source_path": detail["source_path"],
                                "stats_path": detail["stats_path"] or "",
                            }
                        )


def main() -> None:
    summary = _read_json(SUMMARY_JSON)
    eval_details: dict[tuple[str, str, str], dict[str, Any]] = {}
    for model in summary["models"]:
        checkpoint_name = Path(model["noise_resistant_checkpoint"]).name
        for eval_family in ("write_noise_only", "adc_hardware"):
            eval_details[(model["model_id"], eval_family, "clean")] = _load_eval_detail(
                model["hardware_eval"][eval_family]["clean"]["source"],
                checkpoint_name=checkpoint_name,
            )
            eval_details[(model["model_id"], eval_family, "noisy")] = _load_eval_detail(
                model["hardware_eval"][eval_family]["noisy"]["source"],
                checkpoint_name=checkpoint_name,
            )

    OUT_MD.write_text(_build_markdown(summary, eval_details), encoding="utf-8")
    _write_main_csv(summary)
    _write_hist_csv(summary, eval_details)
    print(f"Wrote {OUT_MD.relative_to(REPO_ROOT)}")
    print(f"Wrote {OUT_MAIN_CSV.relative_to(REPO_ROOT)}")
    print(f"Wrote {OUT_HIST_CSV.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
