#!/usr/bin/env python3
"""Estimate a separate draft-model baseline from measured acceptance stats.

This script is meant to run with ``selfspec_calculator`` on ``PYTHONPATH``.
It composes existing calculator calls instead of changing the default ResSpec
model: draft tokens are charged to a separate draft model config, while
verification is charged to the target model config.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from selfspec_calculator.config import HardwareConfig, ModelConfig
from selfspec_calculator.estimator import (
    _area_breakdown_mm2,
    _draft_effective_latency_ns,
    _leakage_energy_pj,
    _total_leakage_power_nw,
    estimate_point,
)
from selfspec_calculator.stats import (
    SpeculationStats,
    expected_committed_tokens_per_burst,
    normalize_histogram,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-model", type=Path, required=True)
    parser.add_argument("--draft-model", type=Path, required=True)
    parser.add_argument("--hardware", type=Path, required=True)
    parser.add_argument("--sim-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt-length", type=int, default=None)
    return parser


def counts_to_stats(k: int, counts: list[int]) -> SpeculationStats:
    if len(counts) != k + 1:
        raise ValueError(f"counts for K={k} must have length {k + 1}, got {len(counts)}")
    return SpeculationStats(k=k, histogram={i: float(count) for i, count in enumerate(counts)})


def area_components_for_standalone(
    *,
    target_model: ModelConfig,
    draft_model: ModelConfig,
    hardware: HardwareConfig,
) -> dict[str, Any]:
    target_area = _area_breakdown_mm2(target_model, hardware)
    draft_area = _area_breakdown_mm2(draft_model, hardware)
    target_components = target_area.on_chip_components
    draft_components = draft_area.on_chip_components

    target_verify_area = target_area.on_chip_mm2 - target_components.adc_draft_mm2
    draft_engine_area = draft_area.on_chip_mm2 - draft_components.adc_residual_mm2
    standalone_area = target_verify_area + draft_engine_area

    return {
        "target_full_respec_area_mm2": target_area.on_chip_mm2,
        "target_verify_only_area_mm2": target_verify_area,
        "target_draft_adc_area_mm2": target_components.adc_draft_mm2,
        "target_draft_adc_share_of_full_respec_pct": (
            100.0 * target_components.adc_draft_mm2 / target_area.on_chip_mm2
        ),
        "draft_model_full_area_mm2": draft_area.on_chip_mm2,
        "draft_engine_area_without_residual_adc_mm2": draft_engine_area,
        "draft_engine_increment_vs_target_verify_pct": 100.0 * draft_engine_area / target_verify_area,
        "standalone_target_plus_draft_area_mm2": standalone_area,
        "standalone_area_vs_full_respec_pct": 100.0 * standalone_area / target_area.on_chip_mm2,
        "assumptions": [
            "Target verifier area removes ResSpec's target-side draft ADC.",
            "Separate draft engine uses the draft model config and removes its residual/verifier ADC path.",
            "The estimate keeps the same calibrated hardware library and SRAM-CIM attention model.",
        ],
    }


def summarize_point(
    *,
    target_model: ModelConfig,
    draft_model: ModelConfig,
    hardware: HardwareConfig,
    stats: SpeculationStats,
    prompt_length: int,
    area: dict[str, Any],
) -> dict[str, Any]:
    committed = expected_committed_tokens_per_burst(stats)
    baseline_metrics, baseline_breakdown = estimate_point(
        target_model,
        hardware,
        SpeculationStats(k=0, histogram={0: 1.0}),
        prompt_length,
    )
    target_metrics, target_breakdown = estimate_point(target_model, hardware, stats, prompt_length)
    _draft_metrics, draft_breakdown = estimate_point(draft_model, hardware, stats, prompt_length)

    target_burst_latency_ns = target_metrics.latency_ns_per_token * committed
    target_draft_latency_ns = _draft_effective_latency_ns(target_breakdown.draft, hardware)
    draft_latency_ns = _draft_effective_latency_ns(draft_breakdown.draft, hardware)
    verify_latency_ns = max(0.0, target_burst_latency_ns - target_draft_latency_ns)
    standalone_burst_latency_ns = verify_latency_ns + draft_latency_ns

    dynamic_energy_pj = (
        draft_breakdown.draft.energy_pj
        + target_breakdown.verify_drafted.energy_pj
        + target_breakdown.verify_bonus.energy_pj
    )
    full_respec_area = float(area["target_full_respec_area_mm2"])
    standalone_area = float(area["standalone_target_plus_draft_area_mm2"])
    target_verify_area = float(area["target_verify_only_area_mm2"])
    leakage_power_nw = _total_leakage_power_nw(hardware)
    standalone_leakage_power_nw = leakage_power_nw * standalone_area / full_respec_area
    baseline_leakage_power_nw = leakage_power_nw * target_verify_area / full_respec_area
    leakage_energy_pj = _leakage_energy_pj(
        leakage_power_nw=standalone_leakage_power_nw,
        burst_latency_ns=standalone_burst_latency_ns,
    )

    baseline_burst_latency_ns = baseline_metrics.latency_ns_per_token
    baseline_dynamic_energy_pj = baseline_breakdown.total.energy_pj
    baseline_leakage_energy_pj = _leakage_energy_pj(
        leakage_power_nw=baseline_leakage_power_nw,
        burst_latency_ns=baseline_burst_latency_ns,
    )
    baseline_energy_pj_per_token = baseline_dynamic_energy_pj + baseline_leakage_energy_pj
    baseline_tokens_per_joule = (
        0.0 if baseline_energy_pj_per_token == 0.0 else 1e12 / baseline_energy_pj_per_token
    )

    energy_pj_per_token = (dynamic_energy_pj + leakage_energy_pj) / committed
    latency_ns_per_token = standalone_burst_latency_ns / committed
    throughput_tokens_per_s = 0.0 if latency_ns_per_token == 0.0 else 1e9 / latency_ns_per_token
    tokens_per_joule = 0.0 if energy_pj_per_token == 0.0 else 1e12 / energy_pj_per_token

    normalized_histogram = normalize_histogram(stats.histogram)
    mean_accepted = sum(float(i) * p for i, p in normalized_histogram.items())
    return {
        "k": stats.k,
        "mean_accepted": mean_accepted,
        "acceptance_ratio": mean_accepted / float(max(stats.k, 1)),
        "expected_committed_tokens": committed,
        "standalone": {
            "latency_ns_per_token": latency_ns_per_token,
            "throughput_tokens_per_s": throughput_tokens_per_s,
            "energy_pj_per_token": energy_pj_per_token,
            "tokens_per_joule": tokens_per_joule,
            "burst_latency_ns": standalone_burst_latency_ns,
            "dynamic_energy_pj_per_burst": dynamic_energy_pj,
            "leakage_energy_pj_per_burst": leakage_energy_pj,
        },
        "target_only_baseline": {
            "latency_ns_per_token": baseline_metrics.latency_ns_per_token,
            "throughput_tokens_per_s": baseline_metrics.throughput_tokens_per_s,
            "energy_pj_per_token": baseline_energy_pj_per_token,
            "tokens_per_joule": baseline_tokens_per_joule,
        },
        "speedup_vs_target_only": throughput_tokens_per_s / baseline_metrics.throughput_tokens_per_s,
        "tokens_per_joule_ratio_vs_target_only": tokens_per_joule / baseline_tokens_per_joule,
        "notes": [
            "Verifier latency/energy are charged to the target model.",
            "Draft latency/energy are charged to the separate draft model.",
            "Leakage is area-scaled from the calibrated hardware leakage power.",
        ],
    }


def main() -> int:
    args = build_parser().parse_args()
    target_model = ModelConfig.from_yaml(args.target_model)
    draft_model = ModelConfig.from_yaml(args.draft_model)
    hardware = HardwareConfig.from_yaml(args.hardware)
    sim = json.loads(args.sim_json.read_text(encoding="utf-8"))
    prompt_length = int(args.prompt_length or sim["dataset"]["prompt_length"])

    area = area_components_for_standalone(
        target_model=target_model,
        draft_model=draft_model,
        hardware=hardware,
    )
    points = []
    for k_str, result in sorted(sim["results_by_k"].items(), key=lambda item: int(item[0])):
        k = int(k_str)
        stats = counts_to_stats(k, [int(x) for x in result["counts"]])
        points.append(
            summarize_point(
                target_model=target_model,
                draft_model=draft_model,
                hardware=hardware,
                stats=stats,
                prompt_length=prompt_length,
                area=area,
            )
        )

    best_throughput = max(points, key=lambda row: row["standalone"]["throughput_tokens_per_s"])
    best_energy = max(points, key=lambda row: row["standalone"]["tokens_per_joule"])
    payload = {
        "target_model": str(args.target_model),
        "draft_model": str(args.draft_model),
        "hardware": str(args.hardware),
        "sim_json": str(args.sim_json),
        "prompt_length": prompt_length,
        "area": area,
        "points": points,
        "best_by_throughput": best_throughput,
        "best_by_tokens_per_joule": best_energy,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")
    print(
        "best_throughput "
        f"K={best_throughput['k']} "
        f"mean={best_throughput['mean_accepted']:.4f} "
        f"speedup={best_throughput['speedup_vs_target_only']:.4f} "
        f"tokJ={best_throughput['tokens_per_joule_ratio_vs_target_only']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
