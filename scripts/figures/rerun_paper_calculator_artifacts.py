#!/usr/bin/env python3
"""Regenerate paper-facing calculator artifacts from saved acceptance data.

This script is intended to run inside the selfspec-calculator repository, with
PYTHONPATH pointing at that repository's src/ directory. It consumes the
manuscript repository's scripts/figures/data tree and writes a refreshed data
tree with the same figure-facing layout.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from selfspec_calculator.batch_inputs import (
    BatchSummary,
    BatchSummaryRow,
    SimulatorSweepInput,
    _final_ppa_string,
    _summary_markdown,
    run_batch_inputs,
)
from selfspec_calculator.config import HardwareConfig, ModelConfig
from selfspec_calculator.estimator import _draft_effective_latency_ns, estimate_sweep
from selfspec_calculator.k_sweep import KSweepInput, evaluate_k_sweep
from selfspec_calculator.stats import SpeculationStats


MODEL_CONFIG_BY_ID = {
    "qwen0p6b": "examples/model_qwen3_0p6b.yaml",
    "qwen3_0p6b": "examples/model_qwen3_0p6b.yaml",
    "llama3p2_1b": "examples/model_llama3_2_1b.yaml",
    "llama3_2_1b": "examples/model_llama3_2_1b.yaml",
    "qwen3_1p7b": "examples/model_qwen3_1p7b.yaml",
}

MODEL_LABEL_BY_ID = {
    "qwen0p6b": "Qwen3-0.6B",
    "qwen3_0p6b": "Qwen3-0.6B",
    "llama3p2_1b": "Llama-3.2-1B",
    "llama3_2_1b": "Llama-3.2-1B",
    "qwen3_1p7b": "Qwen3-1.7B",
}

DELTA_PATTERN = re.compile(r"^k_sweep_(?P<model>.+?)_delta_draftadc(?P<bits>\d+)_")
NO_DELTA_LEGACY_PATTERN = re.compile(
    r"^k_sweep_(?P<model>.+?)_best_adc(?P<bits>\d+)_12_s100(?:_cuda\d+)?\.json$"
)
NO_DELTA_NORMALIZED_PATTERN = re.compile(
    r"^k_sweep_(?P<model>.+?)_nodelta_draftadc(?P<bits>\d+)_verifyadc10_s100\.json$"
)
PROMPT_BITS_PATTERN = re.compile(r"_draftadc(?P<bits>\d+)_verifyadc(?P<verify>\d+)_")

TIDY_FIELDS = [
    "model",
    "hardware",
    "draft_adc_bits",
    "verify_adc_bits",
    "draft_delta_input",
    "verify_delta_input",
    "prompt_length",
    "k_source",
    "acceptance_rate",
    "mean_accepted_tokens",
    "expected_committed_tokens_per_burst",
    "metric_family",
    "scope",
    "breakdown_level",
    "category",
    "value",
    "unit",
    "share_pct",
    "additivity",
    "note",
]

ENERGY_FIELDS = [
    "component",
    "dynamic_energy_pj",
    "leakage_energy_pj",
    "total_energy_pj",
    "total_energy_share_pct",
]

LATENCY_COMPONENT_CATEGORIES = {
    "arrays_latency_ns",
    "dac_latency_ns",
    "adc_draft_latency_ns",
    "adc_residual_latency_ns",
    "attention_engine_latency_ns",
    "sram_latency_ns",
    "hbm_latency_ns",
    "fabric_latency_ns",
    "buffers_add_latency_ns",
    "softmax_unit_latency_ns",
    "elementwise_unit_latency_ns",
    "control_latency_ns",
}

AREA_COMPONENT_CATEGORIES = {
    "arrays_mm2",
    "dac_mm2",
    "adc_draft_mm2",
    "adc_residual_mm2",
    "attention_cim_sram_mm2",
    "attention_cim_mac_mm2",
    "input_registers_mm2",
    "output_registers_mm2",
    "snh_mm2",
    "sram_mm2",
    "fabric_mm2",
    "digital_overhead_mm2",
}

ENERGY_COMPONENTS = [
    "arrays",
    "dac",
    "adc_draft",
    "adc_residual",
    "attention_cim_sram",
    "attention_engine",
    "hbm",
    "kv_cache",
    "sram",
    "buffers_add",
    "fabric",
    "input_registers",
    "output_registers",
    "control",
    "elementwise_unit",
    "mux",
    "snh",
    "softmax_unit",
    "tia",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--input-data-root", type=Path, required=True)
    parser.add_argument("--output-data-root", type=Path, required=True)
    parser.add_argument(
        "--hardware-template",
        type=Path,
        default=None,
        help="Paper hardware YAML (defaults to calculator examples).",
    )
    return parser


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def copy_raw_sweeps(src_dir: Path, dst_dir: Path) -> None:
    raw_src = src_dir / "raw_sweeps"
    if raw_src.exists():
        shutil.copytree(raw_src, dst_dir / "raw_sweeps", dirs_exist_ok=True)


def infer_model_id(name: str) -> str:
    for model_id in MODEL_CONFIG_BY_ID:
        if model_id in name:
            return model_id
    raise ValueError(f"Cannot infer model id from {name}")


def draft_bits_from_name(name: str, *, mode: str) -> int:
    if mode == "delta":
        match = DELTA_PATTERN.match(name)
    elif mode == "no_delta":
        match = NO_DELTA_NORMALIZED_PATTERN.match(name) or NO_DELTA_LEGACY_PATTERN.match(name)
    else:
        match = PROMPT_BITS_PATTERN.search(name)
    if match is None:
        raise ValueError(f"Cannot infer draft ADC bits from {name}")
    return int(match.group("bits"))


def normalized_delta_name(name: str) -> str:
    return name.replace("verifyadc8", "verifyadc10")


def normalized_no_delta_name(name: str) -> str:
    match = NO_DELTA_NORMALIZED_PATTERN.match(name) or NO_DELTA_LEGACY_PATTERN.match(name)
    if match is None:
        raise ValueError(f"Unrecognized no-delta filename: {name}")
    return (
        f"k_sweep_{match.group('model')}_nodelta_draftadc{match.group('bits')}"
        "_verifyadc10_s100.json"
    )


def normalized_prompt_name(name: str) -> str:
    return name.replace("verifyadc12", "verifyadc10")


def load_mean_only_sweep_input(payload: dict[str, Any]) -> KSweepInput:
    candidates = [
        {
            "k": int(point["k"]),
            "expected_accepted_tokens": float(point["expected_accepted_tokens"]),
        }
        for point in payload["points"]
    ]
    return KSweepInput.model_validate({"candidates": candidates})


def load_simulator_mean_sweep_input(payload: dict[str, Any]) -> KSweepInput:
    candidates = [
        {
            "k": int(k),
            "expected_accepted_tokens": float(record["mean_accepted"]),
        }
        for k, record in sorted(payload["results_by_k"].items(), key=lambda item: int(item[0]))
    ]
    return KSweepInput.model_validate({"candidates": candidates})


def configure_hardware(
    template: HardwareConfig,
    *,
    draft_bits: int,
    verify_bits: int = 10,
    delta_enabled: bool,
) -> HardwareConfig:
    hardware = template.model_copy(deep=True)
    if hardware.analog is None:
        raise ValueError("Expected knob-based HyFlexPIM hardware template")
    hardware.analog.adc.draft_bits = draft_bits
    hardware.analog.adc.residual_bits = verify_bits
    hardware.analog.delta_readout.draft.enabled = delta_enabled
    hardware.analog.delta_readout.verify.enabled = delta_enabled
    hardware.analog.delta_readout.draft.dac_bits = 8 if delta_enabled else None
    hardware.analog.delta_readout.verify.dac_bits = 8 if delta_enabled else None
    hardware.resolve_knob_specs()
    return hardware


def summarize_reports(
    *,
    reports: list[tuple[Path, Any, str, str, int, HardwareConfig, ModelConfig]],
    output_dir: Path,
) -> None:
    rows: list[BatchSummaryRow] = []
    best_rows: list[BatchSummaryRow] = []

    for output_path, report, input_name, model_id, verify_bits, hardware, model in reports:
        area_report = estimate_sweep(
            model=model,
            hardware=hardware,
            stats=SpeculationStats(k=0, histogram={0: 1.0}),
            prompt_lengths=[int(report.prompt_lengths[0])],
        )
        on_chip_area = area_report.area_breakdown_mm2.on_chip_mm2
        draft_bits = int(hardware.analog.adc.draft_bits) if hardware.analog is not None else 0
        model_label = MODEL_LABEL_BY_ID[model_id]

        point_rows: list[BatchSummaryRow] = []
        for point in sorted(report.points, key=lambda item: item.k):
            point_rows.append(
                BatchSummaryRow(
                    input_file=input_name,
                    model=model_label,
                    adc_bits=f"{draft_bits}/{verify_bits}",
                    k=int(point.k),
                    acceptance_rate=(
                        float(point.expected_accepted_tokens) / float(point.k)
                        if point.k > 0
                        else 0.0
                    ),
                    final_ppa=_final_ppa_string(
                        metrics=point.speculative,
                        on_chip_area=on_chip_area,
                    ),
                    output_file=output_path.name,
                )
            )
        rows.extend(point_rows)

        best = report.best_by_prompt_length[0].best_throughput
        best_rows.append(
            BatchSummaryRow(
                input_file=input_name,
                model=model_label,
                adc_bits=f"{draft_bits}/{verify_bits}",
                k=int(best.k),
                acceptance_rate=(
                    float(best.expected_accepted_tokens) / float(best.k)
                    if best.k > 0
                    else 0.0
                ),
                final_ppa=_final_ppa_string(
                    metrics=best.speculative,
                    on_chip_area=on_chip_area,
                ),
                output_file=output_path.name,
            )
        )

    summary = BatchSummary(rows=rows)
    best_summary = BatchSummary(rows=best_rows)
    write_json(output_dir / "summary.json", summary.model_dump(mode="json"))
    (output_dir / "summary.md").write_text(_summary_markdown(summary), encoding="utf-8")
    write_json(output_dir / "summary_best.json", best_summary.model_dump(mode="json"))
    (output_dir / "summary_best.md").write_text(
        _summary_markdown(best_summary),
        encoding="utf-8",
    )


def rerun_mean_only_dir(
    *,
    repo_root: Path,
    input_dir: Path,
    output_dir: Path,
    template: HardwareConfig,
    hardware_template_path: Path,
    mode: str,
) -> None:
    reset_dir(output_dir)
    reports: list[tuple[Path, Any, str, str, int, HardwareConfig, ModelConfig]] = []

    for source_path in sorted(input_dir.glob("*.json")):
        if source_path.name.startswith("summary"):
            continue

        payload = json.loads(source_path.read_text(encoding="utf-8"))
        model_id = infer_model_id(source_path.name)
        model_path = repo_root / MODEL_CONFIG_BY_ID[model_id]
        model = ModelConfig.from_yaml(model_path)
        draft_bits = draft_bits_from_name(source_path.name, mode=mode)
        delta_enabled = mode != "no_delta"
        hardware = configure_hardware(
            template,
            draft_bits=draft_bits,
            verify_bits=10,
            delta_enabled=delta_enabled,
        )
        if "results_by_k" in payload:
            simulator_input = SimulatorSweepInput.model_validate(payload)
            # These three historical calculator paths consumed acceptance means
            # and reconstructed deterministic geometric histograms. Preserve
            # that paper method even though raw count histograms are available.
            sweep_input = load_simulator_mean_sweep_input(payload)
            prompt_lengths = [simulator_input.prompt_length]
            stats_label = (
                f"geometric_histograms_reconstructed_from_measured_means:{source_path}; "
                f"simulator_verify_adc_bits={simulator_input.verify_adc_bits}; "
                "hardware_projection_verify_adc_bits=10"
            )
        else:
            sweep_input = load_mean_only_sweep_input(payload)
            prompt_lengths = [int(v) for v in payload["prompt_lengths"]]
            stats_label = f"saved_mean_acceptance:{source_path}; verify_adc_bits=10"

        if mode == "delta":
            output_name = normalized_delta_name(source_path.name)
        elif mode == "no_delta":
            output_name = normalized_no_delta_name(source_path.name)
        elif mode == "prompt":
            output_name = normalized_prompt_name(source_path.name)
        else:
            output_name = source_path.name

        report = evaluate_k_sweep(
            model=model,
            hardware=hardware,
            sweep_input=sweep_input,
            prompt_lengths=prompt_lengths,
            paths={
                "model": str(model_path),
                "hardware": str(hardware_template_path),
                "stats": stats_label,
            },
        )
        output_path = output_dir / output_name
        write_json(output_path, report.model_dump(mode="json"))
        reports.append((output_path, report, output_name, model_id, 10, hardware, model))

    summarize_reports(reports=reports, output_dir=output_dir)


def rerun_batch_dir(
    *,
    repo_root: Path,
    input_dir: Path,
    output_dir: Path,
    hardware_template_path: Path,
) -> None:
    reset_dir(output_dir)
    run_batch_inputs(
        inputs_dir=input_dir / "raw_sweeps",
        output_dir=output_dir,
        hardware_template_path=hardware_template_path,
        repo_root=repo_root,
        force_verify_adc_bits=10,
    )
    copy_raw_sweeps(input_dir, output_dir)


def rerun_bitslice_baselines(*, repo_root: Path, input_dir: Path, output_dir: Path) -> None:
    reset_dir(output_dir)
    for source_path in sorted(input_dir.glob("*.json")):
        payload = json.loads(source_path.read_text(encoding="utf-8"))
        paths = payload["paths"]
        model = ModelConfig.from_yaml(repo_root / paths["model"])
        hardware = HardwareConfig.from_yaml(repo_root / paths["hardware"])
        prompt_lengths = sorted({int(point["l_prompt"]) for point in payload["points"]})
        report = estimate_sweep(
            model=model,
            hardware=hardware,
            stats=SpeculationStats(k=0, histogram={0: 1.0}),
            prompt_lengths=prompt_lengths,
            paths={
                "model": paths["model"],
                "hardware": paths["hardware"],
                "stats": paths.get("stats", "examples/stats_k0.json"),
            },
        )
        write_json(output_dir / source_path.name, report.model_dump(mode="json"))


def add_tidy_row(
    rows: list[dict[str, Any]],
    *,
    common: dict[str, Any],
    metric_family: str,
    scope: str,
    breakdown_level: str,
    category: str,
    value: float,
    unit: str,
    share_pct: float,
    additivity: str,
    note: str,
) -> None:
    row = dict(common)
    row.update(
        {
            "metric_family": metric_family,
            "scope": scope,
            "breakdown_level": breakdown_level,
            "category": category,
            "value": value,
            "unit": unit,
            "share_pct": share_pct,
            "additivity": additivity,
            "note": note,
        }
    )
    rows.append(row)


def add_component_share_rows(
    rows: list[dict[str, Any]],
    *,
    common: dict[str, Any],
    scope: str,
    components: dict[str, float],
) -> None:
    values = {
        key: float(value)
        for key, value in components.items()
        if key in LATENCY_COMPONENT_CATEGORIES and float(value) > 0.0
    }
    total = sum(values.values())
    if total <= 0.0:
        raise ValueError(f"No component latency rows for scope={scope}")
    for category, value in values.items():
        add_tidy_row(
            rows,
            common=common,
            metric_family="latency",
            scope=scope,
            breakdown_level="component",
            category=category,
            value=value,
            unit="ns",
            share_pct=value * 100.0 / total,
            additivity="normalized_component_sum",
            note="Latency component share normalized within this bar.",
        )


def write_hardware_breakdown(
    *,
    repo_root: Path,
    current_output_dir: Path,
    output_data_root: Path,
    template: HardwareConfig,
) -> None:
    current_report_path = (
        current_output_dir
        / "k_sweep_qwen3_1p7b_draftdelta_exactadc6_verify10_draftdac8_k1to10_s100.json"
    )
    current_report = json.loads(current_report_path.read_text(encoding="utf-8"))
    k_point = next(point for point in current_report["points"] if int(point["k"]) == 8)
    histogram = {int(k): float(v) for k, v in k_point["synthetic_histogram"].items()}

    model = ModelConfig.from_yaml(repo_root / "examples/model_qwen3_1p7b.yaml")
    hardware = configure_hardware(
        template,
        draft_bits=6,
        verify_bits=10,
        delta_enabled=True,
    )
    report = estimate_sweep(
        model=model,
        hardware=hardware,
        stats=SpeculationStats(k=8, histogram=histogram),
        prompt_lengths=[64],
        paths={
            "model": str(repo_root / "examples/model_qwen3_1p7b.yaml"),
            "hardware": str(repo_root / "examples/hardware_hyflexpim_song_2025.yaml"),
            "stats": str(current_report_path),
        },
    )
    point = report.points[0]
    mean_accepted = float(k_point["expected_accepted_tokens"])
    committed = mean_accepted + 1.0
    burst_latency = float(point.leakage.burst_latency_ns) if point.leakage else (
        point.speculative.latency_ns_per_token * committed
    )
    draft_effective = _draft_effective_latency_ns(point.breakdown.draft, hardware)
    verify_effective = max(0.0, burst_latency - draft_effective)
    phase_total = draft_effective + verify_effective

    common = {
        "model": "qwen3-1.7b",
        "hardware": "hyflexpim_song_2025",
        "draft_adc_bits": 6,
        "verify_adc_bits": 10,
        "draft_delta_input": "enabled",
        "verify_delta_input": "enabled",
        "prompt_length": 64,
        "k_source": 8,
        "acceptance_rate": mean_accepted / 8.0,
        "mean_accepted_tokens": mean_accepted,
        "expected_committed_tokens_per_burst": committed,
    }

    tidy_rows: list[dict[str, Any]] = []
    add_tidy_row(
        tidy_rows,
        common=common,
        metric_family="latency",
        scope="effective_burst",
        breakdown_level="phase",
        category="draft_stage",
        value=draft_effective,
        unit="ns",
        share_pct=draft_effective * 100.0 / phase_total,
        additivity="additive",
        note="Effective draft phase after modeled draft/KV overlap.",
    )
    add_tidy_row(
        tidy_rows,
        common=common,
        metric_family="latency",
        scope="effective_burst",
        breakdown_level="phase",
        category="verify_stage",
        value=verify_effective,
        unit="ns",
        share_pct=verify_effective * 100.0 / phase_total,
        additivity="additive",
        note="Remaining effective burst time after draft phase.",
    )
    add_component_share_rows(
        tidy_rows,
        common=common,
        scope="one_draft_token",
        components=point.breakdown.draft.components.model_dump(mode="json"),
    )
    add_component_share_rows(
        tidy_rows,
        common=common,
        scope="one_verify_drafted_token",
        components=point.breakdown.verify_drafted.components.model_dump(mode="json"),
    )

    area_components = report.area_breakdown_mm2.on_chip_components.model_dump(mode="json")
    on_chip_total = float(report.area_breakdown_mm2.on_chip_mm2)
    add_tidy_row(
        tidy_rows,
        common=common,
        metric_family="area",
        scope="on_chip_total",
        breakdown_level="total",
        category="on_chip_total",
        value=on_chip_total,
        unit="mm2",
        share_pct=100.0,
        additivity="additive",
        note="On-chip area total.",
    )
    for category, value in area_components.items():
        value = float(value)
        if category not in AREA_COMPONENT_CATEGORIES or value <= 0.0:
            continue
        add_tidy_row(
            tidy_rows,
            common=common,
            metric_family="area",
            scope="on_chip_total",
            breakdown_level="component",
            category=category,
            value=value,
            unit="mm2",
            share_pct=value * 100.0 / on_chip_total,
            additivity="additive",
            note="Component area share of on-chip total.",
        )

    total_components = point.breakdown.total.components.model_dump(mode="json")
    leakage_power = hardware.leakage_power.model_dump(mode="json")
    energy_rows: list[dict[str, Any]] = []
    for component in ENERGY_COMPONENTS:
        dynamic = float(total_components.get(f"{component}_energy_pj", 0.0))
        leakage = float(leakage_power.get(f"{component}_nw", 0.0)) * burst_latency * 1e-6
        energy_rows.append(
            {
                "component": component,
                "dynamic_energy_pj": dynamic,
                "leakage_energy_pj": leakage,
                "total_energy_pj": dynamic + leakage,
                "total_energy_share_pct": 0.0,
            }
        )
    energy_total = sum(float(row["total_energy_pj"]) for row in energy_rows)
    for row in energy_rows:
        row["total_energy_share_pct"] = (
            float(row["total_energy_pj"]) * 100.0 / energy_total if energy_total > 0.0 else 0.0
        )

    tidy_path = output_data_root / "qwen3_1p7b_hyflexpim_6_10_k8_breakdown_tidy.csv"
    energy_path = output_data_root / "qwen3_1p7b_hyflexpim_6_10_k8_total_energy_components.csv"
    with tidy_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=TIDY_FIELDS)
        writer.writeheader()
        writer.writerows(tidy_rows)
    with energy_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=ENERGY_FIELDS)
        writer.writeheader()
        writer.writerows(energy_rows)


def main() -> None:
    args = build_parser().parse_args()
    repo_root = args.repo_root.resolve()
    input_root = args.input_data_root.resolve()
    output_root = args.output_data_root.resolve()
    reset_dir(output_root)

    hardware_template_path = (
        args.hardware_template.resolve()
        if args.hardware_template is not None
        else repo_root / "examples/hardware_hyflexpim_song_2025.yaml"
    )
    template = HardwareConfig.from_yaml(hardware_template_path)

    rerun_batch_dir(
        repo_root=repo_root,
        input_dir=input_root / "current_workload_ppa_L64_T32",
        output_dir=output_root / "current_workload_ppa_L64_T32",
        hardware_template_path=hardware_template_path,
    )
    rerun_batch_dir(
        repo_root=repo_root,
        input_dir=input_root / "mt_bench_hwtrue",
        output_dir=output_root / "mt_bench_hwtrue",
        hardware_template_path=hardware_template_path,
    )
    rerun_mean_only_dir(
        repo_root=repo_root,
        input_dir=input_root / "prompt-length-K_sweep_matrix",
        output_dir=output_root / "prompt-length-K_sweep_matrix",
        template=template,
        hardware_template_path=hardware_template_path,
        mode="prompt",
    )
    rerun_mean_only_dir(
        repo_root=repo_root,
        input_dir=input_root / "delta_vs_no-delta" / "delta_verify10",
        output_dir=output_root / "delta_vs_no-delta" / "delta_verify10",
        template=template,
        hardware_template_path=hardware_template_path,
        mode="delta",
    )
    rerun_mean_only_dir(
        repo_root=repo_root,
        input_dir=input_root / "delta_vs_no-delta" / "no_delta_verify10",
        output_dir=output_root / "delta_vs_no-delta" / "no_delta_verify10",
        template=template,
        hardware_template_path=hardware_template_path,
        mode="no_delta",
    )
    rerun_bitslice_baselines(
        repo_root=repo_root,
        input_dir=input_root / "bitslice_xformer_like_baseline",
        output_dir=output_root / "bitslice_xformer_like_baseline",
    )
    write_hardware_breakdown(
        repo_root=repo_root,
        current_output_dir=output_root / "current_workload_ppa_L64_T32",
        output_data_root=output_root,
        template=template,
    )

    print(f"Regenerated paper calculator artifacts under {output_root}")


if __name__ == "__main__":
    main()
