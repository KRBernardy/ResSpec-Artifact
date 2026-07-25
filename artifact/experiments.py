#!/usr/bin/env python3
"""Discover simulator result templates and reconstruct their exact commands.

This module deliberately does not run jobs.  ``artifact/reproduce.py`` can use
the returned :class:`ExperimentJob` objects to schedule work, while reviewers
can inspect the same inventory or emit shell commands from this file directly.

The saved main WikiText files need special handling: their acceptance results
were produced with a 12-bit absolute verifier and were later relabelled for a
10-bit delta-readout calculator projection.  The jobs below restore the actual
simulator knobs and keep the calculator projection as separate metadata.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ASSET_ROOT = REPO_ROOT / "artifact" / "assets"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "artifact-output" / "experiments"
DEFAULT_SIMULATOR_ROOT = REPO_ROOT / "artifact" / "src" / "selfspec-gpt"


CATEGORY_PATTERNS: Mapping[str, tuple[str, ...]] = {
    "main": (
        "artifact/reference/raw/main_wikitext/*.json",
        "artifact/reference/raw/main/*.json",
        "scripts/figures/data/current_workload_ppa_L64_T32/raw_sweeps/*.json",
    ),
    "mt": (
        "artifact/reference/raw/mt_bench/*.json",
        "artifact/reference/raw/mt/*.json",
        "scripts/figures/data/mt_bench_hwtrue/raw_sweeps/*.json",
    ),
    "verify_adc": (
        "artifact/reference/raw/verify_adc/*.json",
        "artifact/reference/raw/verify_adc_sensitivity/*.json",
        "scripts/figures/data/verify_adc_sensitivity_20260605/raw_sweeps/*.json",
    ),
    "prompt_length": (
        "artifact/reference/raw/prompt_length/*.json",
    ),
    "delta": (
        "artifact/reference/raw/delta_ablation/*.json",
    ),
    "no_delta": (
        "artifact/reference/raw/no_delta_ablation/*.json",
    ),
    "standalone": (
        "artifact/reference/raw/standalone/*.json",
        "scripts/figures/data/standalone_draft_qwen0p6b_for_qwen1p7b_fp_probe.json",
    ),
    "gpu_baseline": (
        "artifact/reference/raw/gpu_baseline/*.json",
        "scripts/figures/data/GPU_baseline/baseline_target_only_*.json",
    ),
}

CATEGORY_RUNTIME = {
    "main": "xlong-gpu",
    "mt": "long-gpu",
    "verify_adc": "xlong-gpu",
    "prompt_length": "xlong-gpu",
    "delta": "long-gpu",
    "no_delta": "long-gpu",
    "standalone": "quick-gpu",
    "gpu_baseline": "quick-gpu",
}

PAPER_DELTA_BITS = {4, 5, 6}
PAPER_PROMPT_LENGTHS = {64, 128, 256, 512, 1024, 2048}

KNOB_DEFAULTS: Mapping[str, Any] = {
    "draft_attention_quant_bits": 0,
    "draft_attention_quantize_qkv": False,
    "draft_attention_quantize_scores": False,
    "draft_attention_quantize_pv": False,
    "draft_attention_q_bits": None,
    "draft_attention_k_bits": None,
    "draft_attention_v_bits": None,
    "draft_attention_score_bits": None,
    "draft_attention_pv_bits": None,
    "draft_attention_output_bits": None,
    "draft_noise_std": [0.0],
    "draft_noise_level_stds": None,
    "draft_noise_levels": None,
    "draft_noise_seed": 1234,
    "read_noise_std": 0.0,
    "attention_backend": "flex",
    "verify_adc_bits": 0,
    "verify_delta_readout": False,
    "verify_delta_dac_bits": 0,
    "verify_exact_adc_chunk_width": 0,
    "draft_adc_bits": 0,
    "draft_delta_readout": False,
    "draft_delta_dac_bits": 0,
    "draft_exact_adc_chunk_width": 0,
    "post_matmul_quant_bits": 0,
    "draft_post_matmul_quant_bits": 0,
}


@dataclass(frozen=True)
class ValidationResult:
    path: Path
    errors: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.errors


@dataclass(frozen=True)
class ExperimentJob:
    category: str
    kind: str
    template_path: Path
    payload: Mapping[str, Any]
    output_name: str
    reference_output_name: str
    paper_required: bool
    runtime_tier: str
    calculator_projection: Mapping[str, Any] | None = None

    @property
    def job_id(self) -> str:
        return f"{self.category}/{Path(self.output_name).stem}"

    @property
    def expected_k_values(self) -> tuple[int, ...]:
        if self.kind != "sweep":
            return ()
        return tuple(sorted(int(value) for value in self.payload["results_by_k"]))

    def output_path(self, output_root: Path) -> Path:
        return output_root / self.category / self.output_name

    def required_assets(self, asset_root: Path) -> tuple[Path, ...]:
        if self.kind == "gpu_baseline":
            checkpoint = checkpoint_asset_path(
                asset_root, str(self.payload["checkpoint_path"])
            )
            return (
                checkpoint,
                checkpoint.parent / "config.json",
                inferred_tokenizer_path(checkpoint),
            )

        model = self.payload["model"]
        dataset = self.payload["dataset"]
        checkpoint = checkpoint_asset_path(asset_root, str(model["checkpoint_path"]))
        draft_checkpoint = checkpoint_asset_path(
            asset_root, str(model["draft_checkpoint_path"])
        )
        assets = [
            checkpoint,
            checkpoint.parent / "config.json",
            draft_checkpoint,
            draft_checkpoint.parent / "config.json",
            checkpoint_asset_path(asset_root, str(model["tokenizer_path"])),
            prompt_asset_path(asset_root, str(dataset["prompts_path"])),
        ]
        draft_metadata = model.get("draft_checkpoint_metadata_path")
        if draft_metadata is not None:
            assets.append(checkpoint_asset_path(asset_root, str(draft_metadata)))
        return tuple(dict.fromkeys(assets))

    def command(
        self,
        *,
        asset_root: Path,
        output_root: Path,
        device: str,
        simulator_root: Path = DEFAULT_SIMULATOR_ROOT,
        python_executable: str = "python",
    ) -> list[str]:
        output_path = self.output_path(output_root)
        if self.kind == "gpu_baseline":
            return build_gpu_baseline_command(
                self,
                asset_root=asset_root,
                output_path=output_path,
                device=device,
                simulator_root=simulator_root,
                python_executable=python_executable,
            )
        return build_sweep_command(
            self,
            asset_root=asset_root,
            output_path=output_path,
            device=device,
            simulator_root=simulator_root,
            python_executable=python_executable,
        )

    def as_dict(
        self, *, asset_root: Path | None = None, output_root: Path | None = None
    ) -> dict[str, Any]:
        record: dict[str, Any] = {
            "job_id": self.job_id,
            "category": self.category,
            "kind": self.kind,
            "template": str(self.template_path),
            "output_name": self.output_name,
            "reference_output_name": self.reference_output_name,
            "paper_required": self.paper_required,
            "runtime_tier": self.runtime_tier,
            "expected_k_values": list(self.expected_k_values),
            "calculator_projection": self.calculator_projection,
        }
        if asset_root is not None:
            record["required_assets"] = [
                str(path) for path in self.required_assets(asset_root)
            ]
        if output_root is not None:
            record["output_path"] = str(self.output_path(output_root))
        return record


def _path_after_component(path: str, component: str) -> tuple[str, ...] | None:
    parts = PurePosixPath(path).parts
    try:
        index = parts.index(component)
    except ValueError:
        return None
    return tuple(parts[index:])


def checkpoint_asset_path(asset_root: Path, archived_path: str) -> Path:
    """Map a historical checkpoint/tokenizer path into the packaged tree."""

    suffix = _path_after_component(archived_path, "checkpoints")
    if suffix is None:
        return asset_root / "checkpoints" / Path(archived_path).name
    return asset_root.joinpath(*suffix)


def prompt_asset_path(asset_root: Path, archived_path: str) -> Path:
    """All packaged prompt inputs use stable basenames under assets/prompts."""

    return asset_root / "prompts" / Path(archived_path).name


def inferred_tokenizer_path(checkpoint: Path) -> Path:
    name = "tokenizer.model" if "meta-llama" in checkpoint.parts else "tokenizer.json"
    return checkpoint.parent / name


def _model_slug(payload: Mapping[str, Any]) -> str:
    if "model" in payload:
        path = str(payload["model"]["checkpoint_path"])
    else:
        path = str(payload["checkpoint_path"])
    if "Qwen3-0.6B" in path:
        return "qwen0p6b"
    if "Qwen3-1.7B" in path:
        return "qwen3_1p7b"
    if "Llama-3.2-1B" in path:
        return "llama3p2_1b"
    return Path(path).parent.name.lower().replace(".", "p")


def _knob(payload: Mapping[str, Any], name: str) -> Any:
    knobs = payload.get("knobs", {})
    if name in knobs:
        return knobs[name]
    return copy.deepcopy(KNOB_DEFAULTS.get(name))


def _semantic_key(category: str, payload: Mapping[str, Any], path: Path) -> tuple[Any, ...]:
    model = _model_slug(payload)
    if category == "main":
        return model, int(_knob(payload, "draft_adc_bits"))
    if category in {"mt", "delta", "no_delta"}:
        return model, int(_knob(payload, "draft_adc_bits"))
    if category == "verify_adc":
        return (
            model,
            int(_knob(payload, "draft_adc_bits")),
            int(_knob(payload, "verify_adc_bits")),
        )
    if category == "prompt_length":
        return model, int(payload["dataset"]["prompt_length"])
    if category == "standalone":
        return model, tuple(sorted(int(key) for key in payload["results_by_k"]))
    if category == "gpu_baseline":
        return (model,)
    return (path.name,)


def _is_sweep_payload(payload: Mapping[str, Any]) -> bool:
    return all(key in payload for key in ("model", "dataset", "knobs", "results_by_k"))


def _is_gpu_baseline_payload(payload: Mapping[str, Any]) -> bool:
    return all(key in payload for key in ("checkpoint_path", "runs", "summary"))


def _paper_required(category: str, payload: Mapping[str, Any]) -> bool:
    if category in {"delta", "no_delta"}:
        return int(_knob(payload, "draft_adc_bits")) in PAPER_DELTA_BITS
    if category == "prompt_length":
        return int(payload["dataset"]["prompt_length"]) in PAPER_PROMPT_LENGTHS
    return True


def _main_simulator_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Undo the post-hoc main-result metadata relabelling."""

    corrected = copy.deepcopy(payload)
    knobs = corrected["knobs"]
    knobs.update(
        {
            "verify_adc_bits": 12,
            "verify_delta_readout": False,
            "verify_delta_dac_bits": 0,
            "verify_adc_quant_domain": "absolute",
            "verify_exact_adc_chunk_width": 0,
        }
    )
    return corrected


def _projection_for(
    category: str, payload: Mapping[str, Any], simulator_output_name: str, reference_name: str
) -> Mapping[str, Any] | None:
    if category == "main":
        return {
            "verify_adc_bits": 10,
            "verify_delta_readout": True,
            "verify_delta_dac_bits": 8,
            "calculator_input_name": reference_name.replace("verify12", "verify10"),
            "note": "Acceptance is from the historical 12-bit absolute-verifier run.",
        }
    if category == "prompt_length":
        return {
            "verify_adc_bits": 10,
            "verify_delta_readout": True,
            "verify_delta_dac_bits": 8,
            "calculator_input_name": simulator_output_name.replace(
                "verifyadc12", "verifyadc10"
            ),
            "note": "Acceptance is from the historical 12-bit absolute-verifier run.",
        }
    if category == "delta":
        return {
            "verify_adc_bits": 10,
            "verify_delta_readout": True,
            "verify_delta_dac_bits": 8,
            "calculator_input_name": simulator_output_name.replace(
                "verifyadc8", "verifyadc10"
            ),
            "note": "Acceptance is from the historical 8-bit delta-verifier run.",
        }
    if category == "no_delta":
        model = _model_slug(payload)
        bits = int(_knob(payload, "draft_adc_bits"))
        return {
            "verify_adc_bits": 10,
            "verify_delta_readout": False,
            "verify_delta_dac_bits": 0,
            "calculator_input_name": (
                f"k_sweep_{model}_nodelta_draftadc{bits}_verifyadc10_s100.json"
            ),
            "note": "Acceptance is from the historical 12-bit absolute-verifier run.",
        }
    return None


def _job_from_template(category: str, path: Path, payload: Mapping[str, Any]) -> ExperimentJob:
    kind = "gpu_baseline" if category == "gpu_baseline" else "sweep"
    reference_name = path.name
    canonical_payload = (
        _main_simulator_payload(payload)
        if category == "main"
        else copy.deepcopy(payload)
    )
    output_name = reference_name
    if category == "main":
        output_name = re.sub(r"verify(?:adc)?10", "verify12", output_name)
    projection = _projection_for(
        category, canonical_payload, output_name, reference_name
    )
    return ExperimentJob(
        category=category,
        kind=kind,
        template_path=path,
        payload=canonical_payload,
        output_name=output_name,
        reference_output_name=reference_name,
        paper_required=_paper_required(category, canonical_payload),
        runtime_tier=CATEGORY_RUNTIME[category],
        calculator_projection=projection,
    )


def discover_jobs(
    root: Path = REPO_ROOT, *, paper_only: bool = True
) -> list[ExperimentJob]:
    """Discover and de-duplicate all known raw experiment templates."""

    jobs: list[ExperimentJob] = []
    for category, patterns in CATEGORY_PATTERNS.items():
        selected: dict[tuple[Any, ...], tuple[int, Path, Mapping[str, Any]]] = {}
        for priority, pattern in enumerate(patterns):
            for path in sorted(root.glob(pattern)):
                try:
                    payload = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                    continue
                if category == "gpu_baseline":
                    if not _is_gpu_baseline_payload(payload):
                        continue
                elif not _is_sweep_payload(payload):
                    continue
                key = _semantic_key(category, payload, path)
                previous = selected.get(key)
                if previous is None or priority < previous[0]:
                    selected[key] = (priority, path, payload)

        category_jobs = [
            _job_from_template(category, path, payload)
            for _, path, payload in selected.values()
        ]
        if paper_only:
            category_jobs = [job for job in category_jobs if job.paper_required]
        jobs.extend(category_jobs)
    return sorted(jobs, key=lambda job: (job.category, job.output_name))


def _append_option(command: list[str], option: str, value: Any) -> None:
    command.extend((option, str(value)))


def _append_many(command: list[str], option: str, values: Iterable[Any]) -> None:
    command.append(option)
    command.extend(str(value) for value in values)


def build_sweep_command(
    job: ExperimentJob,
    *,
    asset_root: Path,
    output_path: Path,
    device: str,
    simulator_root: Path = DEFAULT_SIMULATOR_ROOT,
    python_executable: str = "python",
) -> list[str]:
    payload = job.payload
    model = payload["model"]
    dataset = payload["dataset"]
    knobs = payload["knobs"]
    command = [
        python_executable,
        str(simulator_root / "scripts" / "sweep_speculate_k.py"),
        "--checkpoint_path",
        str(checkpoint_asset_path(asset_root, str(model["checkpoint_path"]))),
        "--draft_checkpoint_path",
        str(checkpoint_asset_path(asset_root, str(model["draft_checkpoint_path"]))),
        "--device",
        device,
        "--draft_device",
        device,
        "--prompts",
        str(prompt_asset_path(asset_root, str(dataset["prompts_path"]))),
        "--prompt_field",
        str(dataset.get("prompt_field", "prompt")),
    ]
    if dataset.get("limit") is not None:
        _append_option(command, "--limit", int(dataset["limit"]))
    if bool(dataset.get("shuffle", False)):
        command.append("--shuffle")
    _append_option(command, "--prompt_length", int(dataset["prompt_length"]))
    _append_option(command, "--max_new_tokens", int(knobs["max_new_tokens"]))
    _append_option(command, "--temperature", float(knobs["temperature"]))
    _append_option(command, "--top_k", int(knobs["top_k"]))
    _append_option(command, "--num_samples", int(knobs["num_samples"]))
    _append_option(command, "--seed", int(knobs["seed"]))
    _append_many(command, "--k_values", job.expected_k_values)

    draft_noise_std = _knob(payload, "draft_noise_std")
    if draft_noise_std is not None:
        _append_many(command, "--draft_noise_std", draft_noise_std)
    if _knob(payload, "draft_noise_level_stds") is not None:
        _append_many(
            command, "--draft_noise_level_stds", _knob(payload, "draft_noise_level_stds")
        )
    if _knob(payload, "draft_noise_levels") is not None:
        _append_many(command, "--draft_noise_levels", _knob(payload, "draft_noise_levels"))
    _append_option(command, "--draft_noise_seed", int(_knob(payload, "draft_noise_seed")))
    _append_option(command, "--read_noise_std", float(_knob(payload, "read_noise_std")))
    _append_option(command, "--attention_backend", _knob(payload, "attention_backend"))

    attention_bits = int(_knob(payload, "draft_attention_quant_bits"))
    if attention_bits > 0:
        _append_option(command, "--draft_attention_quant_bits", attention_bits)
        for key in (
            "draft_attention_quantize_qkv",
            "draft_attention_quantize_scores",
            "draft_attention_quantize_pv",
        ):
            if bool(_knob(payload, key)):
                command.append("--" + key)
        for key in (
            "draft_attention_q_bits",
            "draft_attention_k_bits",
            "draft_attention_v_bits",
            "draft_attention_score_bits",
            "draft_attention_pv_bits",
            "draft_attention_output_bits",
        ):
            if _knob(payload, key) is not None:
                _append_option(command, "--" + key, int(_knob(payload, key)))

    for prefix in ("verify", "draft"):
        adc_bits = int(_knob(payload, f"{prefix}_adc_bits"))
        if adc_bits > 0:
            _append_option(command, f"--{prefix}_adc_bits", adc_bits)
        if bool(_knob(payload, f"{prefix}_delta_readout")):
            command.append(f"--{prefix}_delta_readout")
        delta_dac_bits = int(_knob(payload, f"{prefix}_delta_dac_bits"))
        if delta_dac_bits > 0:
            _append_option(command, f"--{prefix}_delta_dac_bits", delta_dac_bits)
        chunk_width = int(_knob(payload, f"{prefix}_exact_adc_chunk_width"))
        if chunk_width > 0:
            _append_option(command, f"--{prefix}_exact_adc_chunk_width", chunk_width)

    for legacy_key in ("post_matmul_quant_bits", "draft_post_matmul_quant_bits"):
        legacy_bits = int(_knob(payload, legacy_key))
        if legacy_bits > 0:
            _append_option(command, "--" + legacy_key, legacy_bits)
    if payload.get("run_id") is not None:
        _append_option(command, "--run_id", payload["run_id"])
    _append_option(command, "--out_json", output_path)
    return command


def build_gpu_baseline_command(
    job: ExperimentJob,
    *,
    asset_root: Path,
    output_path: Path,
    device: str,
    simulator_root: Path = DEFAULT_SIMULATOR_ROOT,
    python_executable: str = "python",
) -> list[str]:
    payload = job.payload
    prompt = payload.get("prompt", {})
    prompt_value = prompt.get("synthetic_length")
    if prompt_value is None:
        prompt_value = prompt.get("value", payload.get("prompt_length", 64))
    return [
        python_executable,
        str(simulator_root / "scripts" / "bench_target_only_power.py"),
        "--checkpoint_path",
        str(checkpoint_asset_path(asset_root, str(payload["checkpoint_path"]))),
        "--device",
        device,
        "--prompt",
        str(prompt_value),
        "--max_new_tokens",
        str(int(payload["max_new_tokens"])),
        "--num_samples",
        str(int(payload["num_samples"])),
        "--top_k",
        "200",
        "--temperature",
        "0.0",
        "--attention_backend",
        str(payload["attention_backend"]),
        "--read_noise_std",
        str(float(payload["read_noise_std"])),
        "--power_sample_interval_s",
        str(float(payload["power_sample_interval_s"])),
        "--out_json",
        str(output_path),
    ]


def _equal_config(actual: Any, expected: Any) -> bool:
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        return math.isclose(float(actual), float(expected), rel_tol=1e-12, abs_tol=1e-12)
    return actual == expected


def _validate_sweep(job: ExperimentJob, payload: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    if not _is_sweep_payload(payload):
        return ["missing one or more sweep keys: model, dataset, knobs, results_by_k"]

    expected = job.payload
    for key in ("checkpoint_path", "draft_checkpoint_path"):
        actual_name = Path(str(payload["model"].get(key, ""))).name
        expected_name = Path(str(expected["model"][key])).name
        if actual_name != expected_name:
            errors.append(f"model.{key}: expected {expected_name}, found {actual_name}")
    if Path(str(payload["dataset"].get("prompts_path", ""))).name != Path(
        str(expected["dataset"]["prompts_path"])
    ).name:
        errors.append("dataset.prompts_path does not match the template")
    for key in ("prompt_field", "limit", "shuffle", "prompt_length"):
        if payload["dataset"].get(key) != expected["dataset"].get(key):
            errors.append(
                f"dataset.{key}: expected {expected['dataset'].get(key)!r}, "
                f"found {payload['dataset'].get(key)!r}"
            )

    ignored_knobs = {"device", "draft_device", "verify_adc_quant_domain", "draft_adc_quant_domain"}
    knob_names = (set(expected["knobs"]) | set(KNOB_DEFAULTS)) - ignored_knobs
    for key in sorted(knob_names):
        expected_value = _knob(expected, key)
        actual_value = _knob(payload, key)
        if not _equal_config(actual_value, expected_value):
            errors.append(f"knobs.{key}: expected {expected_value!r}, found {actual_value!r}")

    actual_results = payload.get("results_by_k", {})
    actual_ks: tuple[int, ...]
    try:
        actual_ks = tuple(sorted(int(value) for value in actual_results))
    except (TypeError, ValueError):
        actual_ks = ()
    if actual_ks != job.expected_k_values:
        errors.append(
            f"K grid: expected {list(job.expected_k_values)}, found {list(actual_ks)}"
        )
        return errors

    for k in actual_ks:
        record = actual_results[str(k)]
        counts = record.get("counts")
        if not isinstance(counts, list) or len(counts) != k + 1:
            errors.append(f"K={k}: counts must contain {k + 1} bins")
            continue
        if any(not isinstance(value, int) or value < 0 for value in counts):
            errors.append(f"K={k}: counts must be non-negative integers")
            continue
        total = sum(counts)
        if int(record.get("total_bursts", -1)) != total or total <= 0:
            errors.append(f"K={k}: total_bursts is inconsistent with counts")
            continue
        mean = sum(index * count for index, count in enumerate(counts)) / total
        if not math.isclose(float(record.get("mean_accepted", math.nan)), mean, rel_tol=1e-12):
            errors.append(f"K={k}: mean_accepted is inconsistent with counts")
        if not math.isclose(
            float(record.get("acceptance_ratio", math.nan)), mean / k, rel_tol=1e-12
        ):
            errors.append(f"K={k}: acceptance_ratio is inconsistent with counts")
        if not math.isclose(
            float(record.get("expected_committed_tokens_per_burst", math.nan)),
            mean + 1.0,
            rel_tol=1e-12,
        ):
            errors.append(f"K={k}: committed-token expectation is inconsistent")
    return errors


def _validate_gpu_baseline(job: ExperimentJob, payload: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    if not _is_gpu_baseline_payload(payload):
        return ["missing one or more GPU baseline keys: checkpoint_path, runs, summary"]
    expected = job.payload
    if Path(str(payload["checkpoint_path"])).name != Path(
        str(expected["checkpoint_path"])
    ).name:
        errors.append("checkpoint_path does not match the template")
    runs = payload.get("runs", [])
    if len(runs) != int(expected["num_samples"]):
        errors.append(
            f"expected {int(expected['num_samples'])} timed runs, found {len(runs)}"
        )
    for index, run in enumerate(runs):
        for key in (
            "elapsed_s",
            "tokens_generated",
            "tokens_per_sec",
            "mean_power_watts",
            "energy_joules",
            "tokens_per_joule",
            "num_power_samples",
        ):
            value = run.get(key)
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)) or value <= 0:
                errors.append(f"run {index}: {key} must be finite and positive")
    summary = payload.get("summary", {})
    for key in ("tokens_per_sec_mean", "tokens_per_joule_mean", "mean_power_watts_mean"):
        value = summary.get(key)
        if (
            not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or value <= 0
        ):
            errors.append(f"summary.{key} must be finite and positive")
    return errors


def _compare_sweep_reference(
    job: ExperimentJob, payload: Mapping[str, Any], *, metric_rel_tol: float
) -> list[str]:
    errors: list[str] = []
    actual_results = payload.get("results_by_k", {})
    expected_results = job.payload["results_by_k"]
    for k in job.expected_k_values:
        actual = actual_results.get(str(k), {})
        expected = expected_results[str(k)]
        for key in (
            "mean_accepted",
            "acceptance_ratio",
            "expected_committed_tokens_per_burst",
        ):
            actual_value = actual.get(key)
            if not isinstance(actual_value, (int, float)) or not math.isclose(
                float(actual_value),
                float(expected[key]),
                rel_tol=metric_rel_tol,
                abs_tol=1e-12,
            ):
                errors.append(
                    f"K={k}: {key} differs from the saved reference "
                    f"(expected {expected[key]!r}, found {actual_value!r})"
                )
    return errors


def validate_output(
    job: ExperimentJob,
    path: Path | None = None,
    *,
    compare_reference: bool = False,
    metric_rel_tol: float = 1e-6,
) -> ValidationResult:
    """Validate schema, run knobs, K statistics, and optionally paper metrics.

    GPU timing and power are machine-dependent, so ``compare_reference`` only
    adds numerical comparisons for simulator sweep outputs.
    """

    output_path = path if path is not None else job.template_path
    if not output_path.is_file():
        return ValidationResult(output_path, ("output file is missing",))
    try:
        payload = json.loads(output_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return ValidationResult(output_path, (f"invalid JSON: {exc}",))
    if job.kind == "gpu_baseline":
        errors = _validate_gpu_baseline(job, payload)
    else:
        errors = _validate_sweep(job, payload)
        if compare_reference and not errors:
            errors.extend(
                _compare_sweep_reference(
                    job, payload, metric_rel_tol=float(metric_rel_tol)
                )
            )
    return ValidationResult(output_path, tuple(errors))


def _parse_devices(values: Sequence[str]) -> list[str]:
    devices: list[str] = []
    for value in values:
        for item in value.split(","):
            item = item.strip()
            if not item:
                continue
            if item.isdigit():
                item = f"cuda:{item}"
            devices.append(item)
    if not devices:
        raise ValueError("At least one device is required")
    return devices


def _selected_jobs(args: argparse.Namespace) -> list[ExperimentJob]:
    jobs = discover_jobs(REPO_ROOT, paper_only=not args.all_templates)
    if args.category:
        categories = set(args.category)
        jobs = [job for job in jobs if job.category in categories]
    return jobs


def _inventory(args: argparse.Namespace) -> int:
    all_jobs = discover_jobs(REPO_ROOT, paper_only=False)
    paper_jobs = [job for job in all_jobs if job.paper_required]
    asset_root = args.asset_root.resolve()
    output_root = args.output_root.resolve()
    categories: dict[str, dict[str, Any]] = {}
    for category in CATEGORY_PATTERNS:
        discovered = [job for job in all_jobs if job.category == category]
        required = [job for job in paper_jobs if job.category == category]
        valid = sum(
            validate_output(job, job.output_path(output_root)).ok for job in required
        )
        categories[category] = {
            "discovered_templates": len(discovered),
            "paper_jobs": len(required),
            "supporting_jobs": len(discovered) - len(required),
            "valid_outputs": valid,
            "runtime_tier": CATEGORY_RUNTIME[category],
        }
    missing_assets = sorted(
        {
            str(path)
            for job in paper_jobs
            for path in job.required_assets(asset_root)
            if not path.is_file()
        }
    )
    if args.json:
        print(
            json.dumps(
                {
                    "asset_root": str(asset_root),
                    "output_root": str(output_root),
                    "categories": categories,
                    "missing_assets": missing_assets,
                    "jobs": [
                        job.as_dict(asset_root=asset_root, output_root=output_root)
                        for job in all_jobs
                    ],
                },
                indent=2,
            )
        )
        return 0

    print("category       templates  paper  support  valid  runtime")
    for category, record in categories.items():
        print(
            f"{category:<14} {record['discovered_templates']:>9}  "
            f"{record['paper_jobs']:>5}  {record['supporting_jobs']:>7}  "
            f"{record['valid_outputs']:>5}  {record['runtime_tier']}"
        )
    print(f"\npaper jobs: {len(paper_jobs)}")
    print(f"missing packaged assets: {len(missing_assets)}")
    for path in missing_assets:
        print(f"  {path}")
    return 0


def _commands(args: argparse.Namespace) -> int:
    jobs = _selected_jobs(args)
    devices = _parse_devices(args.devices)
    asset_root = args.asset_root.resolve()
    output_root = args.output_root.resolve()
    simulator_root = args.simulator_root.resolve()
    records: list[dict[str, Any]] = []
    for index, job in enumerate(jobs):
        output_path = job.output_path(output_root)
        if args.only_missing and validate_output(job, output_path).ok:
            continue
        device = devices[index % len(devices)]
        command = job.command(
            asset_root=asset_root,
            output_root=output_root,
            device=device,
            simulator_root=simulator_root,
            python_executable=args.python,
        )
        records.append(
            {
                **job.as_dict(asset_root=asset_root, output_root=output_root),
                "device": device,
                "command": command,
            }
        )
    if args.format == "json":
        print(json.dumps(records, indent=2))
    else:
        for record in records:
            projection = record.get("calculator_projection")
            print(f"# {record['job_id']} [{record['runtime_tier']}] -> {record['output_path']}")
            if projection is not None:
                print(
                    "# calculator projection: "
                    f"verify={projection['verify_adc_bits']}b, "
                    f"delta={str(projection['verify_delta_readout']).lower()}, "
                    f"input={projection['calculator_input_name']}"
                )
            print(shlex.join(record["command"]))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inspect and reconstruct ResSpec simulator experiment commands."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    inventory = subparsers.add_parser(
        "inventory", help="Summarize discovered templates and assets."
    )
    inventory.add_argument("--asset-root", type=Path, default=DEFAULT_ASSET_ROOT)
    inventory.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    inventory.add_argument("--json", action="store_true")
    inventory.set_defaults(func=_inventory)

    commands = subparsers.add_parser("commands", help="Emit reconstructed simulator commands.")
    commands.add_argument("--asset-root", type=Path, default=DEFAULT_ASSET_ROOT)
    commands.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    commands.add_argument("--simulator-root", type=Path, default=DEFAULT_SIMULATOR_ROOT)
    commands.add_argument(
        "--devices",
        nargs="+",
        default=["cuda:0"],
        help="Device names or indices, separated by spaces or commas; assigned round-robin.",
    )
    commands.add_argument("--python", default=os.environ.get("RESSPEC_GPU_PYTHON", "python"))
    commands.add_argument("--category", action="append", choices=tuple(CATEGORY_PATTERNS))
    commands.add_argument("--all-templates", action="store_true")
    commands.add_argument("--only-missing", action="store_true")
    commands.add_argument("--format", choices=("shell", "json"), default="shell")
    commands.set_defaults(func=_commands)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
