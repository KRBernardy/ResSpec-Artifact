#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON = sys.executable


@dataclass(frozen=True)
class EvalSpec:
    kind: str
    out_dir: Path
    prompts: Path
    limit: int
    prompt_length: int
    max_new_tokens: int
    speculate_k: int
    attention_backend: str
    draft_noise_std: tuple[float, float, float]
    verify_adc_bits: int = 0
    draft_adc_bits: int = 0
    noisy_source: Path | None = None


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    display_name: str
    base_checkpoint: Path
    noisy_checkpoint: Path
    noisy_quality_json: Path
    clean_checkpoint: Path
    clean_save_dir: Path
    max_steps: int
    lr: float
    seq_len: int
    batch_size: int
    grad_accum_steps: int
    evals: tuple[EvalSpec, ...]
    comparison_caveat: str | None = None


MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        model_id="qwen0p6b",
        display_name="Qwen3-0.6B",
        base_checkpoint=Path("checkpoints/Qwen/Qwen3-0.6B/model.pth"),
        noisy_checkpoint=Path("checkpoints/Qwen/Qwen3-0.6B/model_wikitext_noise_ft_rel10_write_teacher_klmix_awp_qkvout_step50.pth"),
        noisy_quality_json=Path("out/qwen0p6b_quality_screen.json"),
        clean_checkpoint=Path("checkpoints/Qwen/Qwen3-0.6B/model_wikitext_clean_ft_ceonly_step50.pth"),
        clean_save_dir=Path("out/ft_qwen0p6b_clean_ceonly_step50"),
        max_steps=50,
        lr=2e-5,
        seq_len=192,
        batch_size=1,
        grad_accum_steps=8,
        comparison_caveat=None,
        evals=(
            EvalSpec(
                kind="write_noise_only",
                out_dir=Path("out/clean_qwen0p6b_targetself_write10pct_rel_s100_flex_cuda0"),
                prompts=Path("out/wikitext103_test_prompts_300.txt"),
                limit=100,
                prompt_length=64,
                max_new_tokens=32,
                speculate_k=5,
                attention_backend="flex",
                draft_noise_std=(0.1, 0.1, 0.1),
                noisy_source=Path("out/qwen0p6b_roadmap_top_s100.json"),
            ),
            EvalSpec(
                kind="adc_hardware",
                out_dir=Path("out/clean_qwen0p6b_targetself_adc8_s100_sdpa_cuda0"),
                prompts=Path("out/wikitext103_test_prompts_300.txt"),
                limit=100,
                prompt_length=64,
                max_new_tokens=32,
                speculate_k=5,
                attention_backend="sdpa",
                draft_noise_std=(0.1, 0.1, 0.1),
                verify_adc_bits=12,
                draft_adc_bits=8,
                noisy_source=Path("out/corrected_qwen0p6b_oldtuned_targetself_adc8_s100_sdpa_cuda1/stats_meta_Lprompt_64.json"),
            ),
        ),
    ),
    ModelSpec(
        model_id="llama3p2_1b",
        display_name="Llama-3.2-1B",
        base_checkpoint=Path("checkpoints/meta-llama/Llama-3.2-1B/model.pth"),
        noisy_checkpoint=Path("checkpoints/meta-llama/Llama-3.2-1B/model_wikitext_noise_ft_rel10_write_cons_step400.pth"),
        noisy_quality_json=Path("out/llama3p2_1b_quality_screen.json"),
        clean_checkpoint=Path("checkpoints/meta-llama/Llama-3.2-1B/model_wikitext_clean_ft_ceonly_step400.pth"),
        clean_save_dir=Path("out/ft_llama3p2_1b_clean_ceonly_step400"),
        max_steps=400,
        lr=2e-5,
        seq_len=192,
        batch_size=1,
        grad_accum_steps=8,
        comparison_caveat=(
            "The noise-resistant reference summary points to a missing "
            "`model_wikitext_noise_ft_joint.pth` intermediate checkpoint, so this comparison "
            "is empirically useful but not provenance-matched from the exact same visible start point."
        ),
        evals=(
            EvalSpec(
                kind="write_noise_only",
                out_dir=Path("out/clean_llama3p2_1b_targetself_write10pct_rel_s100_flex_cuda0"),
                prompts=Path("out/wikitext103_test_prompts_300.txt"),
                limit=100,
                prompt_length=64,
                max_new_tokens=32,
                speculate_k=5,
                attention_backend="flex",
                draft_noise_std=(0.1, 0.1, 0.1),
                noisy_source=Path("out/llama3p2_1b_roadmap_screen_s100.json"),
            ),
            EvalSpec(
                kind="adc_hardware",
                out_dir=Path("out/clean_llama3p2_1b_targetself_adc8_s100_flex_cuda0"),
                prompts=Path("out/wikitext103_test_prompts_300.txt"),
                limit=100,
                prompt_length=64,
                max_new_tokens=32,
                speculate_k=5,
                attention_backend="flex",
                draft_noise_std=(0.1, 0.1, 0.1),
                verify_adc_bits=12,
                draft_adc_bits=8,
                noisy_source=Path("out/corrected_llama3p2_1b_oldtuned_targetself_adc8_s100_flex_cuda1/stats_meta_Lprompt_64.json"),
            ),
        ),
    ),
    ModelSpec(
        model_id="qwen3_1p7b",
        display_name="Qwen3-1.7B",
        base_checkpoint=Path("checkpoints/Qwen/Qwen3-1.7B/model.pth"),
        noisy_checkpoint=Path("checkpoints/Qwen/Qwen3-1.7B/model_wikitext_noise_ft_rel10_write_cons_step400.pth"),
        noisy_quality_json=Path("out/qwen3_1p7b_quality_screen.json"),
        clean_checkpoint=Path("checkpoints/Qwen/Qwen3-1.7B/model_wikitext_clean_ft_ceonly_step400.pth"),
        clean_save_dir=Path("out/ft_qwen3_1p7b_clean_ceonly_step400"),
        max_steps=400,
        lr=2e-5,
        seq_len=192,
        batch_size=1,
        grad_accum_steps=8,
        comparison_caveat=(
            "The noise-resistant reference summary points to a missing "
            "`model_wikitext_noise_ft_joint.pth` intermediate checkpoint, so this comparison "
            "is empirically useful but not provenance-matched from the exact same visible start point."
        ),
        evals=(
            EvalSpec(
                kind="write_noise_only",
                out_dir=Path("out/clean_qwen3_1p7b_targetself_write10pct_rel_s100_flex_cuda0"),
                prompts=Path("out/wikitext103_test_prompts_300.txt"),
                limit=100,
                prompt_length=64,
                max_new_tokens=32,
                speculate_k=5,
                attention_backend="flex",
                draft_noise_std=(0.1, 0.1, 0.1),
                noisy_source=Path("out/qwen3_1p7b_roadmap_screen_s100.json"),
            ),
            EvalSpec(
                kind="adc_hardware",
                out_dir=Path("out/clean_qwen3_1p7b_targetself_adc6_s100_flex_cuda0"),
                prompts=Path("out/wikitext103_test_prompts_300.txt"),
                limit=100,
                prompt_length=64,
                max_new_tokens=32,
                speculate_k=5,
                attention_backend="flex",
                draft_noise_std=(0.1, 0.1, 0.1),
                verify_adc_bits=12,
                draft_adc_bits=6,
                noisy_source=Path("out/corrected_qwen3_1p7b_oldtuned_targetself_adc6_s100_flex_cuda1/stats_meta_Lprompt_64.json"),
            ),
        ),
    ),
)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _run(cmd: Sequence[str], *, cwd: Path) -> None:
    print(f"[run] {' '.join(str(x) for x in cmd)}", flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def _resolve_stats_meta(out_dir: Path, prompt_length: int) -> Path:
    return out_dir / f"stats_meta_Lprompt_{prompt_length}.json"


def _ensure_clean_finetune(spec: ModelSpec, *, device: str, seed: int, rerun: bool) -> Path:
    summary_path = spec.clean_save_dir / "summary.json"
    if summary_path.is_file() and spec.clean_checkpoint.is_file() and not rerun:
        print(f"[skip] clean fine-tune already exists for {spec.display_name}: {summary_path}")
        return summary_path

    cmd = [
        PYTHON,
        "scripts/finetune_noise_wikitext.py",
        "--checkpoint_path",
        str(spec.base_checkpoint),
        "--output_path",
        str(spec.clean_checkpoint),
        "--save_dir",
        str(spec.clean_save_dir),
        "--device",
        str(device),
        "--attention_backend",
        "sdpa",
        "--seed",
        str(seed),
        "--lr",
        str(spec.lr),
        "--seq_len",
        str(spec.seq_len),
        "--batch_size",
        str(spec.batch_size),
        "--grad_accum_steps",
        str(spec.grad_accum_steps),
        "--max_steps",
        str(spec.max_steps),
        "--eval_interval",
        "0",
        "--eval_steps",
        "20",
        "--log_interval",
        "20",
        "--save_interval",
        "0",
        "--prob_clean",
        "1.0",
        "--prob_write",
        "0.0",
        "--prob_read",
        "0.0",
        "--prob_both",
        "0.0",
        "--write_noise_std",
        "0.0",
        "0.0",
        "0.0",
        "--read_noise_std",
        "0.0",
        "--noisy_ce_weight",
        "1.0",
        "--consistency_weight",
        "0.0",
        "--distill_kl_weight",
        "0.0",
        "--student_adc_bits",
        "0",
        "--teacher_adc_bits",
        "0",
    ]
    _run(cmd, cwd=REPO_ROOT)
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing clean summary after training: {summary_path}")
    return summary_path


def _ensure_eval(
    checkpoint_path: Path,
    spec: EvalSpec,
    *,
    device: str,
    seed: int,
    rerun: bool,
) -> Path:
    stats_meta = _resolve_stats_meta(spec.out_dir, spec.prompt_length)
    if stats_meta.is_file() and not rerun:
        print(f"[skip] eval already exists: {stats_meta}")
        return stats_meta

    cmd = [
        PYTHON,
        "scripts/dataset_selfspec_stats.py",
        "--checkpoint_path",
        str(checkpoint_path),
        "--draft_checkpoint_path",
        str(checkpoint_path),
        "--device",
        str(device),
        "--draft_device",
        str(device),
        "--attention_backend",
        spec.attention_backend,
        "--prompts",
        str(spec.prompts),
        "--limit",
        str(spec.limit),
        "--prompt_lengths",
        str(spec.prompt_length),
        "--max_new_tokens",
        str(spec.max_new_tokens),
        "--speculate_k",
        str(spec.speculate_k),
        "--temperature",
        "0",
        "--top_k",
        "200",
        "--num_samples",
        "1",
        "--seed",
        str(seed),
        "--draft_noise_std",
        str(spec.draft_noise_std[0]),
        str(spec.draft_noise_std[1]),
        str(spec.draft_noise_std[2]),
        "--verify_adc_bits",
        str(spec.verify_adc_bits),
        "--draft_adc_bits",
        str(spec.draft_adc_bits),
        "--out_dir",
        str(spec.out_dir),
    ]
    _run(cmd, cwd=REPO_ROOT)
    if not stats_meta.is_file():
        raise FileNotFoundError(f"Missing eval stats after run: {stats_meta}")
    return stats_meta


def _basename_quality(quality_json: Path, checkpoint_path: Path) -> dict[str, float]:
    payload = _read_json(quality_json)
    key = checkpoint_path.name
    if key not in payload:
        raise KeyError(f"{key} not found in {quality_json}")
    rec = payload[key]
    return {"loss": float(rec["loss"]), "ppl": float(rec["ppl"])}


def _load_acceptance(path: Path, *, checkpoint_name: str | None = None) -> dict[str, Any]:
    payload = _read_json(path)
    if "stats" in payload:
        stats = payload["stats"]
    else:
        if checkpoint_name is None:
            raise ValueError(f"checkpoint_name is required to read screen-style payloads: {path}")
        if checkpoint_name not in payload:
            raise KeyError(f"{checkpoint_name} not found in {path}")
        stats = payload[checkpoint_name]
    return {
        "source": str(path),
        "mean_accepted": float(stats["mean_accepted"]),
        "total_bursts": float(stats["total_bursts"]),
        "k": int(stats.get("k", 5)),
    }


def _build_summary(model_specs: Sequence[ModelSpec]) -> dict[str, Any]:
    models: list[dict[str, Any]] = []
    for spec in model_specs:
        clean_summary = _read_json(spec.clean_save_dir / "summary.json")
        clean_quality = {
            "loss": float(clean_summary["final_clean_val_loss"]),
            "ppl": float(clean_summary["final_clean_val_ppl"]),
            "source": str(spec.clean_save_dir / "summary.json"),
        }
        noisy_quality = {
            **_basename_quality(spec.noisy_quality_json, spec.noisy_checkpoint),
            "source": str(spec.noisy_quality_json),
        }

        evals_by_kind: dict[str, dict[str, Any]] = {}
        for eval_spec in spec.evals:
            clean_eval = _load_acceptance(_resolve_stats_meta(eval_spec.out_dir, eval_spec.prompt_length))
            if eval_spec.noisy_source is None:
                raise ValueError(f"Missing noisy_source for {spec.model_id}/{eval_spec.kind}")
            noisy_eval = _load_acceptance(eval_spec.noisy_source, checkpoint_name=spec.noisy_checkpoint.name)
            evals_by_kind[eval_spec.kind] = {
                "clean": clean_eval,
                "noisy": noisy_eval,
                "delta_mean_accepted": noisy_eval["mean_accepted"] - clean_eval["mean_accepted"],
            }

        models.append(
            {
                "model_id": spec.model_id,
                "display_name": spec.display_name,
                "base_checkpoint": str(spec.base_checkpoint),
                "clean_checkpoint": str(spec.clean_checkpoint),
                "noise_resistant_checkpoint": str(spec.noisy_checkpoint),
                "clean_quality": clean_quality,
                "noise_resistant_quality": noisy_quality,
                "quality_delta": {
                    "loss": noisy_quality["loss"] - clean_quality["loss"],
                    "ppl": noisy_quality["ppl"] - clean_quality["ppl"],
                },
                "hardware_eval": evals_by_kind,
                "clean_training_recipe": {
                    "max_steps": int(spec.max_steps),
                    "lr": float(spec.lr),
                    "seq_len": int(spec.seq_len),
                    "batch_size": int(spec.batch_size),
                    "grad_accum_steps": int(spec.grad_accum_steps),
                    "objective": "WikiText next-token CE only",
                    "noise": "disabled",
                    "teacher_distillation": "disabled",
                    "adc_quantization": "disabled",
                },
                "comparison_caveat": spec.comparison_caveat,
            }
        )

    return {
        "summary_kind": "clean_wikitext_only_vs_noise_resistant",
        "global_notes": [
            "All clean baselines in this experiment were trained with plain WikiText next-token CE only.",
            "Qwen3-0.6B is the cleanest provenance-matched comparison in this set.",
            "Llama-3.2-1B and Qwen3-1.7B use existing noise-resistant references whose archived summaries point to a missing `model_wikitext_noise_ft_joint.pth` intermediate checkpoint.",
        ],
        "models": models,
    }


def _render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Clean WikiText-Only vs Noise-Resistant Checkpoints",
        "",
        "Plain clean baselines were trained with WikiText next-token cross-entropy only:",
        "",
        "- no write/read noise",
        "- no ADC quantization",
        "- no teacher or self-distillation",
        "- no synthetic/on-policy data",
        "",
        "Existing noise-resistant checkpoints were compared using the repository's current paper-facing result files.",
        "",
        "Important caveat:",
        "",
        "- `Qwen3-0.6B` is the cleanest provenance-matched comparison here.",
        "- `Llama-3.2-1B` and `Qwen3-1.7B` use archived noise-resistant references whose summaries point to a missing `model_wikitext_noise_ft_joint.pth` intermediate checkpoint.",
        "",
        "| Model | Clean PPL | Noise-Resistant PPL | Write-Noise Mean Accepted (Clean) | Write-Noise Mean Accepted (Noise-Resistant) | ADC Mean Accepted (Clean) | ADC Mean Accepted (Noise-Resistant) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for rec in summary["models"]:
        write_eval = rec["hardware_eval"]["write_noise_only"]
        adc_eval = rec["hardware_eval"]["adc_hardware"]
        lines.append(
            "| "
            + rec["display_name"]
            + f" | {rec['clean_quality']['ppl']:.2f}"
            + f" | {rec['noise_resistant_quality']['ppl']:.2f}"
            + f" | {write_eval['clean']['mean_accepted']:.4f}"
            + f" | {write_eval['noisy']['mean_accepted']:.4f}"
            + f" | {adc_eval['clean']['mean_accepted']:.4f}"
            + f" | {adc_eval['noisy']['mean_accepted']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Readout",
            "",
            "- Lower PPL means better clean WikiText quality.",
            "- Higher `mean_accepted` means the model is more robust as a noisy draft under the self-speculative hardware-style evaluation.",
            "",
        ]
    )

    for rec in summary["models"]:
        write_eval = rec["hardware_eval"]["write_noise_only"]
        adc_eval = rec["hardware_eval"]["adc_hardware"]
        lines.extend(
            [
                f"### {rec['display_name']}",
                "",
                f"- Clean-only checkpoint: `{Path(rec['clean_checkpoint']).name}`",
                f"- Noise-resistant checkpoint: `{Path(rec['noise_resistant_checkpoint']).name}`",
                f"- Clean quality delta (noise-resistant minus clean-only PPL): {rec['quality_delta']['ppl']:.2f}",
                f"- Write-noise acceptance delta (noise-resistant minus clean-only): {write_eval['delta_mean_accepted']:.4f}",
                f"- ADC-hardware acceptance delta (noise-resistant minus clean-only): {adc_eval['delta_mean_accepted']:.4f}",
                *(
                    []
                    if not rec.get("comparison_caveat")
                    else [f"- Comparison caveat: {rec['comparison_caveat']}"]
                ),
                "",
            ]
        )

    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run clean WikiText-only baselines and compare against existing noise-resistant checkpoints.")
    parser.add_argument("--device", type=str, default="cuda:0", help="CUDA device for training and eval.")
    parser.add_argument("--seed", type=int, default=1234, help="Base random seed.")
    parser.add_argument("--rerun", action="store_true", help="Rerun training/eval even if outputs already exist.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=[spec.model_id for spec in MODELS],
        choices=[spec.model_id for spec in MODELS],
        help="Subset of models to run.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selected = [spec for spec in MODELS if spec.model_id in set(args.models)]
    if not selected:
        raise ValueError("No models selected.")

    for spec in selected:
        if not spec.base_checkpoint.is_file():
            raise FileNotFoundError(str(spec.base_checkpoint))
        if not spec.noisy_checkpoint.is_file():
            raise FileNotFoundError(str(spec.noisy_checkpoint))
        if not spec.noisy_quality_json.is_file():
            raise FileNotFoundError(str(spec.noisy_quality_json))
        for eval_spec in spec.evals:
            if not eval_spec.prompts.is_file():
                raise FileNotFoundError(str(eval_spec.prompts))
            if eval_spec.noisy_source is None or not eval_spec.noisy_source.is_file():
                raise FileNotFoundError(str(eval_spec.noisy_source))

    for spec in selected:
        print(f"[model] {spec.display_name}", flush=True)
        _ensure_clean_finetune(spec, device=str(args.device), seed=int(args.seed), rerun=bool(args.rerun))
        for eval_spec in spec.evals:
            _ensure_eval(
                spec.clean_checkpoint,
                eval_spec,
                device=str(args.device),
                seed=int(args.seed),
                rerun=bool(args.rerun),
            )

    summary = _build_summary(selected)
    summary_json = REPO_ROOT / "out" / "clean_wikitext_only_vs_noise_resistant_summary.json"
    summary_md = REPO_ROOT / "out" / "clean_wikitext_only_vs_noise_resistant_summary.md"
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary_md.write_text(_render_markdown(summary), encoding="utf-8")
    print(f"[done] wrote {summary_json}")
    print(f"[done] wrote {summary_md}")


if __name__ == "__main__":
    main()
