#!/usr/bin/env python3
"""Regenerate all calculator-derived ResSpec paper artifacts.

The simulator output tree is treated as immutable input. Calculator reports,
paper-table CSVs, and figure-facing data are written under ``--output-data-root``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_ROOT = ROOT / "artifact"
CALCULATOR_ROOT = ARTIFACT_ROOT / "src" / "selfspec-calculator"
CALCULATOR_SRC = CALCULATOR_ROOT / "src"
CONFIG_ROOT = ARTIFACT_ROOT / "config"
PAPER_HARDWARE = CONFIG_ROOT / "hardware_hyflexpim_song_2025.paper.yaml"
STANDALONE_HARDWARE = (
    CONFIG_ROOT / "hardware_hyflexpim_song_2025.standalone-legacy.yaml"
)
PAPER_LIBRARY = CONFIG_ROOT / "library_hyflexpim_song_2025.paper.json"
PAPER_LIBRARY_SHA256 = (
    "cbbaf3fce0bb2dbe290406ce421a145cc58a10c379b73e7c65753e660ece964c"
)
PAPER_HARDWARE_SHA256 = (
    "115dc5b862f513a3cc3feb4590f22eca7cbc88267010a34d2a42fcfadb68d567"
)
STANDALONE_HARDWARE_SHA256 = (
    "cec47846885d8c59a5c2db8fb81642ff13c9e66d8b50822d2c39f48c7fd14d5f"
)

sys.path.insert(0, str(CALCULATOR_SRC))
sys.path.insert(0, str(ROOT))

from selfspec_calculator import estimator  # noqa: E402
from selfspec_calculator.batch_inputs import (  # noqa: E402
    SimulatorSweepInput,
    run_batch_inputs,
)
from selfspec_calculator.config import HardwareConfig, ModelConfig  # noqa: E402
from selfspec_calculator.estimator import (  # noqa: E402
    _area_breakdown_mm2,
    _draft_effective_latency_ns,
    estimate_point,
    estimate_sweep,
)
from selfspec_calculator.k_sweep import KSweepInput, evaluate_k_sweep  # noqa: E402
from selfspec_calculator.stats import (  # noqa: E402
    SpeculationStats,
    expected_committed_tokens_per_burst,
    normalize_histogram,
)
from selfspec_calculator.xformer_replica import (  # noqa: E402
    build_xformer_replica_report,
    write_report_outputs as write_xformer_outputs,
)
from scripts.figures import rerun_paper_calculator_artifacts as paper_calc  # noqa: E402
from scripts.figures import standalone_draft_baseline as standalone_calc  # noqa: E402


MODEL_CONFIG_BY_ID = {
    "qwen0p6b": CALCULATOR_ROOT / "examples" / "model_qwen3_0p6b.yaml",
    "llama3p2_1b": CALCULATOR_ROOT / "examples" / "model_llama3_2_1b.yaml",
    "qwen3_1p7b": CALCULATOR_ROOT / "examples" / "model_qwen3_1p7b.yaml",
}
XFORMER_MODELS = {
    "qwen3_0p6b": MODEL_CONFIG_BY_ID["qwen0p6b"],
    "llama3_2_1b": MODEL_CONFIG_BY_ID["llama3p2_1b"],
    "qwen3_1p7b": MODEL_CONFIG_BY_ID["qwen3_1p7b"],
}
VERIFY_FILE_PATTERN = re.compile(
    r"^k_sweep_(?P<model>.+?)_draftdelta_exactadc(?P<draft>\d+)_"
    r"verifyadc(?P<verify>\d+)_.*\.json$"
)
CATEGORY_DIRS = {
    "main": "main",
    "mt_bench": "mt_bench",
    "prompt_length": "prompt_length",
    "delta": "delta_ablation",
    "no_delta": "no_delta_ablation",
    "verify_adc": "verify_adc",
    "standalone": "standalone",
    "gpu": "gpu_baseline",
    "measurements": "measurements",
    "clean_vs_noise": "clean_vs_noise",
}


class CalculatorError(RuntimeError):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sim-root",
        type=Path,
        required=True,
        help="Simulator output root containing the documented category directories.",
    )
    parser.add_argument(
        "--output-data-root",
        type=Path,
        required=True,
        help="Fresh output tree for calculator reports and paper-table data.",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def require_file(path: Path) -> Path:
    if not path.is_file():
        raise CalculatorError(f"Missing required file: {path}")
    return path


def require_dir(path: Path) -> Path:
    if not path.is_dir():
        raise CalculatorError(f"Missing required directory: {path}")
    return path


def single_match(root: Path, pattern: str) -> Path:
    matches = sorted(root.glob(pattern))
    if len(matches) != 1:
        raise CalculatorError(
            f"Expected one match for {pattern!r} under {root}, found {len(matches)}"
        )
    return matches[0]


def category_dir(sim_root: Path, category: str) -> Path:
    return require_dir(sim_root / CATEGORY_DIRS[category])


def raw_input_dir(category: Path) -> Path:
    nested = category / "raw_sweeps"
    return nested if nested.is_dir() else category


def quality_json_path(sim_root: Path) -> Path:
    candidates = sorted(
        {
            *category_dir(sim_root, "verify_adc").rglob(
                "verify_quality_adc_sensitivity*.json"
            ),
            *category_dir(sim_root, "measurements").rglob(
                "verify_quality_adc_sensitivity*.json"
            ),
        }
    )
    if len(candidates) != 1:
        raise CalculatorError(
            "Expected one verify-quality JSON under verify_adc/ or measurements/, "
            f"found {len(candidates)}"
        )
    return candidates[0]


def validate_frozen_configs() -> tuple[HardwareConfig, HardwareConfig]:
    require_file(PAPER_HARDWARE)
    require_file(STANDALONE_HARDWARE)
    require_file(PAPER_LIBRARY)
    for path, expected_hash in (
        (PAPER_HARDWARE, PAPER_HARDWARE_SHA256),
        (STANDALONE_HARDWARE, STANDALONE_HARDWARE_SHA256),
        (PAPER_LIBRARY, PAPER_LIBRARY_SHA256),
    ):
        actual_hash = sha256(path)
        if actual_hash != expected_hash:
            raise CalculatorError(
                f"Frozen config hash mismatch for {path.name}: "
                f"expected {expected_hash}, found {actual_hash}"
            )

    paper = HardwareConfig.from_yaml(PAPER_HARDWARE)
    standalone = HardwareConfig.from_yaml(STANDALONE_HARDWARE)
    if paper.soc.attention_cim_units != 16:
        raise CalculatorError("Paper hardware must use 16 attention-CIM units")
    if standalone.soc.attention_cim_units != 128:
        raise CalculatorError("Standalone legacy hardware must use 128 attention-CIM units")
    return paper, standalone


def copy_tree(source: Path, destination: Path) -> None:
    require_dir(source)
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(source, destination)


def copy_supporting_sources(sim_root: Path, output_root: Path) -> None:
    copy_tree(category_dir(sim_root, "gpu"), output_root / "GPU_baseline")
    copy_tree(
        category_dir(sim_root, "clean_vs_noise"),
        output_root / "clean_vs_noisetuned",
    )

    delta_stats = require_file(
        category_dir(sim_root, "measurements") / "qwen0p6b_decode_stats.json"
    )
    shutil.copy2(delta_stats, output_root / delta_stats.name)
    clean_table = single_match(
        category_dir(sim_root, "clean_vs_noise"),
        "paper_clean_vs_noise_resistance_main_table.csv",
    )
    shutil.copy2(clean_table, output_root / clean_table.name)


def normalized_main_filename(name: str) -> str:
    name = re.sub(r"verifyadc12", "verifyadc10", name)
    return re.sub(r"verify12", "verify10", name)


def materialize_main_calculator_inputs(source: Path, destination: Path) -> None:
    reset_dir(destination)
    for input_path in sorted(source.glob("*.json")):
        payload = json.loads(input_path.read_text(encoding="utf-8"))
        if "results_by_k" not in payload:
            continue
        knobs = payload.setdefault("knobs", {})
        knobs["verify_adc_bits"] = 10
        knobs["verify_delta_readout"] = True
        knobs["verify_delta_dac_bits"] = 8
        knobs["verify_adc_quant_domain"] = "delta"
        knobs["verify_exact_adc_chunk_width"] = 0
        write_json(destination / normalized_main_filename(input_path.name), payload)
    projected = sorted(destination.glob("*.json"))
    if len(projected) != 9:
        raise CalculatorError(
            f"Expected 9 normalized main calculator inputs, found {len(projected)}"
        )


def regenerate_primary_sweeps(
    sim_root: Path,
    output_root: Path,
    paper_hardware: HardwareConfig,
) -> None:
    for category, output_name in (
        ("main", "current_workload_ppa_L64_T32"),
        ("mt_bench", "mt_bench_hwtrue"),
    ):
        raw_inputs = raw_input_dir(category_dir(sim_root, category))
        destination = output_root / output_name
        reset_dir(destination)
        if category == "main":
            inputs = destination / "calculator_inputs"
            materialize_main_calculator_inputs(raw_inputs, inputs)
        else:
            inputs = raw_inputs
        run_batch_inputs(
            inputs_dir=inputs,
            output_dir=destination,
            hardware_template_path=PAPER_HARDWARE,
            repo_root=CALCULATOR_ROOT,
            force_verify_adc_bits=10,
        )
        shutil.copytree(raw_inputs, destination / "raw_sweeps")

    paper_calc.rerun_mean_only_dir(
        repo_root=CALCULATOR_ROOT,
        input_dir=category_dir(sim_root, "prompt_length"),
        output_dir=output_root / "prompt-length-K_sweep_matrix",
        template=paper_hardware,
        hardware_template_path=PAPER_HARDWARE,
        mode="prompt",
    )
    paper_calc.rerun_mean_only_dir(
        repo_root=CALCULATOR_ROOT,
        input_dir=category_dir(sim_root, "delta"),
        output_dir=output_root / "delta_vs_no-delta" / "delta_verify10",
        template=paper_hardware,
        hardware_template_path=PAPER_HARDWARE,
        mode="delta",
    )
    paper_calc.rerun_mean_only_dir(
        repo_root=CALCULATOR_ROOT,
        input_dir=category_dir(sim_root, "no_delta"),
        output_dir=output_root / "delta_vs_no-delta" / "no_delta_verify10",
        template=paper_hardware,
        hardware_template_path=PAPER_HARDWARE,
        mode="no_delta",
    )
    regenerate_bitslice_baselines(output_root)


def regenerate_bitslice_baselines(output_root: Path) -> None:
    destination = output_root / "bitslice_xformer_like_baseline"
    reset_dir(destination)
    hardware_path = (
        CALCULATOR_ROOT
        / "examples"
        / "hardware_traditional_bitslice_1bdac_6badc_iso_parallel.yaml"
    )
    hardware = HardwareConfig.from_yaml(hardware_path)
    names = {
        "qwen0p6b": "qwen3_0p6b_k0_L64_L48.json",
        "llama3p2_1b": "llama3_2_1b_k0_L64_L48.json",
        "qwen3_1p7b": "qwen3_1p7b_k0_L64_L48.json",
    }
    for model_id, output_name in names.items():
        model_path = MODEL_CONFIG_BY_ID[model_id]
        model = ModelConfig.from_yaml(model_path)
        report = estimate_sweep(
            model=model,
            hardware=hardware,
            stats=SpeculationStats(k=0, histogram={0: 1.0}),
            prompt_lengths=[64, 48],
            paths={
                "model": str(model_path),
                "hardware": str(hardware_path),
                "stats": str(CALCULATOR_ROOT / "examples" / "stats_k0.json"),
            },
        )
        write_json(destination / output_name, report.model_dump(mode="json"))


def regenerate_verify_grid(sim_root: Path, output_root: Path) -> Path:
    source = category_dir(sim_root, "verify_adc")
    inputs = raw_input_dir(source)
    destination = output_root / "verify_adc_sensitivity_20260605" / "calculator"
    reset_dir(destination)
    run_batch_inputs(
        inputs_dir=inputs,
        output_dir=destination,
        hardware_template_path=PAPER_HARDWARE,
        repo_root=CALCULATOR_ROOT,
        force_verify_adc_bits=None,
    )
    shutil.copytree(inputs, destination / "raw_sweeps")

    quality_file = quality_json_path(sim_root)
    quality_destination = (
        output_root
        / "verify_adc_sensitivity_20260605"
        / "verify_quality_adc_sensitivity"
    )
    quality_destination.mkdir(parents=True, exist_ok=True)
    shutil.copy2(quality_file, quality_destination / quality_file.name)
    return destination


def regenerate_xformer(output_root: Path) -> None:
    base = (
        output_root
        / "xformer_stage_decoder_calibrated"
        / "decoder_stage_level_l64"
    )
    reset_dir(base)
    for model_id, model_path in XFORMER_MODELS.items():
        model = ModelConfig.from_yaml(model_path)
        report = build_xformer_replica_report(
            model=model,
            workload="decoder",
            dataflows=["traditional"],
            sequence_lengths=None,
            sequence_block=64,
            context_lengths=[64],
            decode_tokens=32,
            calibration="table_iv_bert_base_l512",
            decoder_mode="stage_level",
            kv_policy="stream_per_layer",
        )
        write_xformer_outputs(report, base / model_id)


def configure_paper_hardware(
    template: HardwareConfig,
    *,
    draft_bits: int,
    verify_bits: int = 10,
    units: int | None = None,
) -> HardwareConfig:
    hardware = paper_calc.configure_hardware(
        template,
        draft_bits=draft_bits,
        verify_bits=verify_bits,
        delta_enabled=True,
    )
    if units is not None:
        hardware.soc.attention_cim_units = units
    return hardware


def raw_qwen1p7b_adc6_path(sim_root: Path) -> Path:
    return single_match(
        raw_input_dir(category_dir(sim_root, "main")),
        "k_sweep_qwen3_1p7b_draftdelta_exactadc6_verify*_draftdac8_*.json",
    )


def stats_from_simulator_result(k: int, result: Any) -> SpeculationStats:
    counts = result.counts if hasattr(result, "counts") else result.get("counts")
    if counts is None:
        mean = (
            result.mean_accepted
            if hasattr(result, "mean_accepted")
            else result["mean_accepted"]
        )
        return paper_calc.load_mean_only_sweep_input(
            {"points": [{"k": k, "expected_accepted_tokens": mean}]}
        ).candidates[0].to_stats()
    return SpeculationStats(
        k=k,
        histogram={index: float(count) for index, count in enumerate(counts)},
    )


def write_no_pipeline_ablation(
    sim_root: Path,
    output_root: Path,
    paper_hardware: HardwareConfig,
) -> Path:
    source_path = raw_qwen1p7b_adc6_path(sim_root)
    sim = SimulatorSweepInput.from_path(source_path)
    model = ModelConfig.from_yaml(MODEL_CONFIG_BY_ID["qwen3_1p7b"])
    hardware = configure_paper_hardware(paper_hardware, draft_bits=6)
    baseline, _ = estimate_point(
        model,
        hardware,
        SpeculationStats(k=0, histogram={0: 1.0}),
        64,
    )
    representative_stats = stats_from_simulator_result(8, sim.results_by_k["8"])
    _, representative_breakdown = estimate_point(
        model,
        hardware,
        representative_stats,
        64,
    )
    representative_td_per_token = (
        _draft_effective_latency_ns(representative_breakdown.draft, hardware) / 8.0
    )

    rows: list[dict[str, Any]] = []
    note = (
        "Schedule-only ablation: same acceptance trace and hardware; verifier "
        "positions pay full matched K=0 verifier latency instead of exposed "
        "pipeline interval."
    )
    for k_text, result in sorted(sim.results_by_k.items(), key=lambda item: int(item[0])):
        k = int(k_text)
        stats = stats_from_simulator_result(k, result)
        metrics, _ = estimate_point(model, hardware, stats, 64)
        histogram = normalize_histogram(stats.histogram)
        mean_accepted = sum(float(a) * probability for a, probability in histogram.items())
        committed = mean_accepted + 1.0
        # The paper's schedule-only ablation holds the representative exposed
        # Td fixed and removes only verify-stage overlap.
        draft_burst = float(k) * representative_td_per_token
        no_pipeline_latency = baseline.latency_ns_per_token + draft_burst / committed
        rows.append(
            {
                "model": "qwen3_1p7b",
                "draft_adc_bits": 6,
                "verify_adc_bits": 10,
                "prompt_length": 64,
                "k": k,
                "mean_accepted_tokens": mean_accepted,
                "expected_committed_tokens": committed,
                "baseline_latency_us_per_token": baseline.latency_ns_per_token / 1000.0,
                "pipelined_latency_us_per_token": metrics.latency_ns_per_token / 1000.0,
                "no_pipeline_latency_us_per_token": no_pipeline_latency / 1000.0,
                "pipelined_speedup_vs_k0": (
                    baseline.latency_ns_per_token / metrics.latency_ns_per_token
                ),
                "no_pipeline_speedup_vs_k0": (
                    baseline.latency_ns_per_token / no_pipeline_latency
                ),
                "no_pipeline_throughput_tokens_per_s": 1e9 / no_pipeline_latency,
                "note": note,
            }
        )

    output_path = (
        output_root
        / "no_pipeline_ablation"
        / "qwen3_1p7b_6_10_l64_no_pipeline.csv"
    )
    write_csv(output_path, list(rows[0]), rows)
    return output_path


def grouped_stage_latencies(stages: Any) -> dict[str, float]:
    return {
        "qkv": float(stages.qkv_latency_ns),
        "wo": float(stages.wo_latency_ns),
        "ffn": float(stages.ffn_latency_ns),
        "attention_matmul": float(stages.qk_latency_ns + stages.pv_latency_ns),
        "softmax": float(stages.softmax_latency_ns),
        "elementwise": float(stages.elementwise_latency_ns),
        "kv_misc": float(
            stages.kv_cache_latency_ns
            + stages.buffers_add_latency_ns
            + stages.control_latency_ns
        ),
    }


def append_stage_group(
    rows: list[dict[str, Any]],
    *,
    scope: str,
    values: dict[str, float],
    note: str,
) -> None:
    total = sum(values.values())
    if total <= 0.0:
        raise CalculatorError(f"Stage-latency total is zero for {scope}")
    for stage, value in values.items():
        rows.append(
            {
                "scope": scope,
                "stage": stage,
                "latency_ns": value,
                "latency_us": value / 1000.0,
                "share_pct": value * 100.0 / total,
                "note": note,
            }
        )


def pipeline_timing_terms(
    *,
    model: ModelConfig,
    hardware: HardwareConfig,
    stats: SpeculationStats,
    prompt_length: int,
) -> dict[str, float]:
    if hardware.analog is None:
        raise CalculatorError("Pipeline timing requires knob-based hardware")
    specs = hardware.resolve_knob_specs()
    histogram = normalize_histogram(stats.histogram)
    probabilities = estimator._verify_drafted_step_execution_probabilities(
        k=stats.k,
        hist=histogram,
    )
    reuse_prompt = hardware.soc.kv_prompt_reuse_per_burst and stats.k > 0
    periods: list[float] = []
    serial_latencies: list[float] = []

    for index in range(stats.k):
        context_length = prompt_length + index
        _, max_verify_step, _ = estimator._max_layer_compute_latencies_ns_knob(
            model=model,
            hardware=hardware,
            specs=specs,
            l_prompt=context_length,
        )
        verify_step = estimator._verify_drafted_token_additional_stage_knob(
            model,
            hardware,
            specs,
            context_length,
        )
        memory_latency = 0.0
        if hardware.memory is not None:
            traffic = estimator._kv_memory_step_traffic(
                model=model,
                hardware=hardware,
                prompt_tokens_from_hbm=0.0 if reuse_prompt else float(prompt_length),
                speculative_tokens_from_sram=float(index),
                speculative_tokens_to_sram=1.0,
                committed_tokens_to_hbm=0.0,
            )
            _, memory_latency = estimator._memory_cost_from_traffic(
                hardware=hardware,
                traffic=traffic,
            )
        periods.append(max(max_verify_step, memory_latency))
        serial_latencies.append(verify_step.latency_ns + memory_latency)

    _, _, max_bonus_step = estimator._max_layer_compute_latencies_ns_knob(
        model=model,
        hardware=hardware,
        specs=specs,
        l_prompt=prompt_length + stats.k,
    )
    bonus_memory_latency = 0.0
    if hardware.memory is not None:
        bonus_traffic = estimator._kv_memory_step_traffic(
            model=model,
            hardware=hardware,
            prompt_tokens_from_hbm=0.0 if reuse_prompt else float(prompt_length),
            speculative_tokens_from_sram=float(stats.k),
            speculative_tokens_to_sram=1.0,
            committed_tokens_to_hbm=0.0,
        )
        _, bonus_memory_latency = estimator._memory_cost_from_traffic(
            hardware=hardware,
            traffic=bonus_traffic,
        )

    tail_step = max(max_bonus_step, bonus_memory_latency)
    setup = min(estimator._verify_setup_breakdown(model, hardware).latency_ns, tail_step)
    bonus_probability = estimator._verify_bonus_execution_probability(
        k=stats.k,
        hist=histogram,
    )
    fill = probabilities[0] * serial_latencies[0]
    weighted_steady = sum(
        probability * period
        for probability, period in zip(probabilities[1:], periods[1:], strict=True)
    )
    tail = setup + bonus_probability * max(0.0, tail_step - setup)
    steady_period = sum(periods[1:]) / float(max(stats.k - 1, 1))
    return {
        "verify_fill_ns": fill,
        "weighted_steady_ns": weighted_steady,
        "tail_ns": tail,
        "steady_period_ns": steady_period,
    }


def write_stage_latency(
    sim_root: Path,
    output_root: Path,
    paper_hardware: HardwareConfig,
) -> Path:
    sim = SimulatorSweepInput.from_path(raw_qwen1p7b_adc6_path(sim_root))
    result = sim.results_by_k["8"]
    stats = stats_from_simulator_result(8, result)
    model = ModelConfig.from_yaml(MODEL_CONFIG_BY_ID["qwen3_1p7b"])
    hardware = configure_paper_hardware(paper_hardware, draft_bits=6)
    metrics, breakdown = estimate_point(model, hardware, stats, 64)
    baseline, baseline_breakdown = estimate_point(
        model,
        hardware,
        SpeculationStats(k=0, histogram={0: 1.0}),
        64,
    )
    committed = expected_committed_tokens_per_burst(stats)
    burst_latency = metrics.latency_ns_per_token * committed
    draft_effective = _draft_effective_latency_ns(breakdown.draft, hardware)
    verify_effective = burst_latency - draft_effective
    phase_total = draft_effective + verify_effective
    timing = pipeline_timing_terms(
        model=model,
        hardware=hardware,
        stats=stats,
        prompt_length=64,
    )
    reconstructed_verify = (
        timing["verify_fill_ns"]
        + timing["weighted_steady_ns"]
        + timing["tail_ns"]
    )
    if abs(reconstructed_verify - verify_effective) > 1e-6:
        raise CalculatorError(
            "Pipeline timing terms do not reconstruct exposed verify latency: "
            f"{reconstructed_verify} vs {verify_effective}"
        )

    rows: list[dict[str, Any]] = [
        {
            "scope": "exposed_burst",
            "stage": "draft_phase",
            "latency_ns": draft_effective,
            "latency_us": draft_effective / 1000.0,
            "share_pct": draft_effective * 100.0 / phase_total,
            "note": "Effective draft phase after modeled draft/KV overlap.",
        },
        {
            "scope": "exposed_burst",
            "stage": "verify_phase",
            "latency_ns": verify_effective,
            "latency_us": verify_effective / 1000.0,
            "share_pct": verify_effective * 100.0 / phase_total,
            "note": "Acceptance-weighted verify fill, steady intervals, and tail.",
        },
    ]
    append_stage_group(
        rows,
        scope="Td_burst_stage",
        values=grouped_stage_latencies(breakdown.draft.stages),
        note=(
            "Burst-summed raw draft-stage share; numeric Td label uses "
            "exposed_burst/draft_phase."
        ),
    )
    append_stage_group(
        rows,
        scope="Tv_k0_stage",
        values=grouped_stage_latencies(baseline_breakdown.total.stages),
        note="Matched K=0 verifier token stage share including memory traffic.",
    )
    rows.append(
        {
            "scope": "Tp_exposed",
            "stage": "kv_misc",
            "latency_ns": timing["steady_period_ns"],
            "latency_us": timing["steady_period_ns"] / 1000.0,
            "share_pct": 100.0,
            "note": (
                "Mean hardware interval across additional verify positions; "
                "memory/KV is the bottleneck."
            ),
        }
    )
    for stage, key, note in (
        ("verify_fill", "verify_fill_ns", "First verifier position serial fill latency."),
        (
            "weighted_steady_sum",
            "weighted_steady_ns",
            "Acceptance-weighted sum of exposed additional-position intervals.",
        ),
        ("tail", "tail_ns", "Expected verify bonus/tail latency."),
    ):
        value = timing[key]
        rows.append(
            {
                "scope": "Tp_detail",
                "stage": stage,
                "latency_ns": value,
                "latency_us": value / 1000.0,
                "share_pct": "",
                "note": note,
            }
        )

    if abs(baseline.latency_ns_per_token - 74893.6455151528) > 1e-6:
        raise CalculatorError("Unexpected representative K=0 latency")
    output_path = (
        output_root
        / "qwen3_1p7b_hyflexpim_6_10_k8_stage_latency.csv"
    )
    write_csv(
        output_path,
        ["scope", "stage", "latency_ns", "latency_us", "share_pct", "note"],
        rows,
    )
    return output_path


def write_hardware_breakdown(
    output_root: Path,
    paper_hardware: HardwareConfig,
) -> tuple[Path, Path]:
    temporary = output_root / ".hardware-breakdown-tmp"
    reset_dir(temporary)
    paper_calc.write_hardware_breakdown(
        repo_root=CALCULATOR_ROOT,
        current_output_dir=output_root / "current_workload_ppa_L64_T32",
        output_data_root=temporary,
        template=paper_hardware,
    )
    tidy_source = single_match(
        temporary,
        "qwen3_1p7b_hyflexpim_6_10_k8_breakdown_tidy*.csv",
    )
    energy_source = single_match(
        temporary,
        "qwen3_1p7b_hyflexpim_6_10_k8_total_energy_components*.csv",
    )
    tidy_path = output_root / "qwen3_1p7b_hyflexpim_6_10_k8_breakdown_tidy.csv"
    energy_path = (
        output_root
        / "qwen3_1p7b_hyflexpim_6_10_k8_total_energy_components.csv"
    )
    shutil.move(tidy_source, tidy_path)
    shutil.move(energy_source, energy_path)
    shutil.rmtree(temporary)
    return tidy_path, energy_path


def no_draft_area_denominator(
    model: ModelConfig,
    hardware: HardwareConfig,
) -> float:
    area = _area_breakdown_mm2(model, hardware)
    return area.on_chip_mm2 - area.on_chip_components.adc_draft_mm2


def write_mt_provisioning(
    sim_root: Path,
    tables_root: Path,
    paper_hardware: HardwareConfig,
) -> Path:
    raw_path = single_match(
        raw_input_dir(category_dir(sim_root, "mt_bench")),
        "mt_bench_hwtrue_instruction_k_sweep_qwen3_1p7b_*draftadc6_*l48.json",
    )
    sim = SimulatorSweepInput.from_path(raw_path)
    model = ModelConfig.from_yaml(MODEL_CONFIG_BY_ID["qwen3_1p7b"])
    base = configure_paper_hardware(paper_hardware, draft_bits=6, units=16)
    denominator = no_draft_area_denominator(model, base)
    rows: list[dict[str, Any]] = []
    for units in (1, 2, 4, 8, 16, 32, 64, 128):
        hardware = configure_paper_hardware(
            paper_hardware,
            draft_bits=6,
            units=units,
        )
        report = evaluate_k_sweep(
            model=model,
            hardware=hardware,
            sweep_input=sim.to_k_sweep_input(),
            prompt_lengths=[48],
            paths=None,
        )
        best = report.best_by_prompt_length[0].best_throughput
        rows.append(
            {
                "attention_cim_units": units,
                "normalized_area_vs_16unit_k0_no_draft": (
                    _area_breakdown_mm2(model, hardware).on_chip_mm2 / denominator
                ),
                "k0_latency_us_per_token": best.baseline.latency_ns_per_token / 1000.0,
                "best_k": best.k,
                "resspec_latency_us_per_token": (
                    best.speculative.latency_ns_per_token / 1000.0
                ),
                "speedup_vs_k0": best.throughput_speedup_vs_baseline,
            }
        )
    path = tables_root / "attention_cim_provisioning_mt.csv"
    write_csv(path, list(rows[0]), rows)
    return path


def write_long_context_provisioning(
    output_root: Path,
    tables_root: Path,
    paper_hardware: HardwareConfig,
) -> Path:
    source = require_file(
        output_root
        / "prompt-length-K_sweep_matrix"
        / "qwen3_1p7b_L2048_k2to3to4to5to6to7to8to9to10_"
        "draftadc6_verifyadc10_delta.json"
    )
    payload = json.loads(source.read_text(encoding="utf-8"))
    sweep = KSweepInput.model_validate(
        {
            "candidates": [
                {
                    "k": int(point["k"]),
                    "expected_accepted_tokens": float(point["expected_accepted_tokens"]),
                }
                for point in payload["points"]
            ]
        }
    )
    model = ModelConfig.from_yaml(MODEL_CONFIG_BY_ID["qwen3_1p7b"])
    base = configure_paper_hardware(paper_hardware, draft_bits=6, units=16)
    denominator = no_draft_area_denominator(model, base)
    rows: list[dict[str, Any]] = []
    for units in (8, 16, 32, 64, 128):
        hardware = configure_paper_hardware(
            paper_hardware,
            draft_bits=6,
            units=units,
        )
        report = evaluate_k_sweep(
            model=model,
            hardware=hardware,
            sweep_input=sweep,
            prompt_lengths=[2048],
            paths=None,
        )
        k9 = next(point for point in report.points if point.k == 9)
        best = report.best_by_prompt_length[0].best_throughput
        rows.append(
            {
                "attention_cim_units": units,
                "normalized_area_vs_16unit_k0_no_draft": (
                    _area_breakdown_mm2(model, hardware).on_chip_mm2 / denominator
                ),
                "k0_latency_us_per_token": k9.baseline.latency_ns_per_token / 1000.0,
                "k9_latency_us_per_token": k9.speculative.latency_ns_per_token / 1000.0,
                "k9_speedup_vs_k0": k9.throughput_speedup_vs_baseline,
                "best_k": best.k,
                "best_speedup_vs_k0": best.throughput_speedup_vs_baseline,
            }
        )
    path = tables_root / "long_context_attention_cim_sensitivity.csv"
    write_csv(path, list(rows[0]), rows)
    return path


def write_standalone_legacy(
    sim_root: Path,
    output_root: Path,
    tables_root: Path,
    standalone_hardware: HardwareConfig,
) -> tuple[Path, Path]:
    sim_path = require_file(
        single_match(
            category_dir(sim_root, "standalone"),
            "*fp_probe.json",
        )
    )
    copied_sim_path = output_root / sim_path.name
    shutil.copy2(sim_path, copied_sim_path)

    target_model = ModelConfig.from_yaml(MODEL_CONFIG_BY_ID["qwen3_1p7b"])
    draft_model = ModelConfig.from_yaml(MODEL_CONFIG_BY_ID["qwen0p6b"])
    sim = json.loads(sim_path.read_text(encoding="utf-8"))
    prompt_length = int(sim["dataset"]["prompt_length"])
    area = standalone_calc.area_components_for_standalone(
        target_model=target_model,
        draft_model=draft_model,
        hardware=standalone_hardware,
    )
    points = []
    for k_text, result in sorted(
        sim["results_by_k"].items(),
        key=lambda item: int(item[0]),
    ):
        k = int(k_text)
        stats = standalone_calc.counts_to_stats(
            k,
            [int(value) for value in result["counts"]],
        )
        points.append(
            standalone_calc.summarize_point(
                target_model=target_model,
                draft_model=draft_model,
                hardware=standalone_hardware,
                stats=stats,
                prompt_length=prompt_length,
                area=area,
            )
        )
    payload = {
        "target_model": "examples/model_qwen3_1p7b.yaml",
        "draft_model": "examples/model_qwen3_0p6b.yaml",
        "hardware": "artifact/config/hardware_hyflexpim_song_2025.standalone-legacy.yaml",
        "sim_json": copied_sim_path.name,
        "prompt_length": prompt_length,
        "area": area,
        "points": points,
        "best_by_throughput": max(
            points,
            key=lambda row: row["standalone"]["throughput_tokens_per_s"],
        ),
        "best_by_tokens_per_joule": max(
            points,
            key=lambda row: row["standalone"]["tokens_per_joule"],
        ),
        "provenance_note": (
            "Legacy paper comparison uses 128 attention-CIM units; main paper "
            "results use the separate 16-unit frozen hardware configuration."
        ),
    }
    output_path = (
        output_root / "standalone_draft_qwen0p6b_for_qwen1p7b_fp_probe_ppa.json"
    )
    write_json(output_path, payload)

    target_verify_area = float(area["target_verify_only_area_mm2"])
    standalone_area_ratio = (
        float(area["standalone_target_plus_draft_area_mm2"]) / target_verify_area
    )
    in_situ_area_ratio = float(area["target_full_respec_area_mm2"]) / target_verify_area
    table_rows = [
        {
            "design_point": "Standalone 0.6B draft",
            "k": point["k"],
            "mean_accepted": point["mean_accepted"],
            "throughput_vs_target_only": point["speedup_vs_target_only"],
            "tokens_per_joule_vs_target_only": point[
                "tokens_per_joule_ratio_vs_target_only"
            ],
            "area_vs_target_only_no_draft": standalone_area_ratio,
        }
        for point in points
    ]

    main_report = json.loads(
        require_file(
            output_root
            / "current_workload_ppa_L64_T32"
            / "k_sweep_qwen3_1p7b_draftdelta_exactadc6_verify10_"
            "draftdac8_k1to10_s100.json"
        ).read_text(encoding="utf-8")
    )
    in_situ = next(point for point in main_report["points"] if int(point["k"]) == 4)
    table_rows.append(
        {
            "design_point": "In-situ residual draft",
            "k": 4,
            "mean_accepted": in_situ["expected_accepted_tokens"],
            "throughput_vs_target_only": in_situ["throughput_speedup_vs_baseline"],
            "tokens_per_joule_vs_target_only": in_situ[
                "tokens_per_joule_speedup_vs_baseline"
            ],
            "area_vs_target_only_no_draft": in_situ_area_ratio,
        }
    )
    table_path = tables_root / "standalone_draft_legacy.csv"
    write_csv(table_path, list(table_rows[0]), table_rows)
    return output_path, table_path


def verify_summary_rows(calculator_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(calculator_dir.glob("k_sweep_*.json")):
        match = VERIFY_FILE_PATTERN.match(path.name)
        if match is None:
            raise CalculatorError(f"Unrecognized verify-grid filename: {path.name}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        best = payload["best_by_prompt_length"][0]
        throughput = best["best_throughput"]
        energy = best["best_tokens_per_joule"]
        k = int(throughput["k"])
        mean = float(throughput["expected_accepted_tokens"])
        rows.append(
            {
                "model": match.group("model"),
                "draft_adc_bits": int(match.group("draft")),
                "verify_adc_bits": int(match.group("verify")),
                "best_throughput_k": k,
                "best_throughput_acceptance_rate": mean / float(k),
                "best_throughput_mean_accepted": mean,
                "latency_us_per_token": (
                    float(throughput["speculative"]["latency_ns_per_token"]) / 1000.0
                ),
                "throughput_tokens_per_s": throughput["speculative"][
                    "throughput_tokens_per_s"
                ],
                "tokens_per_joule_at_best_throughput": throughput["speculative"][
                    "tokens_per_joule"
                ],
                "throughput_speedup_vs_baseline": throughput[
                    "throughput_speedup_vs_baseline"
                ],
                "tokens_per_joule_speedup_at_best_throughput": throughput[
                    "tokens_per_joule_speedup_vs_baseline"
                ],
                "best_tokens_per_joule_k": energy["k"],
                "best_tokens_per_joule": energy["speculative"]["tokens_per_joule"],
                "throughput_at_best_tokens_per_joule": energy["speculative"][
                    "throughput_tokens_per_s"
                ],
            }
        )
    if len(rows) != 27:
        raise CalculatorError(f"Expected 27 verify-grid reports, found {len(rows)}")
    return rows


def write_verify_tables(
    sim_root: Path,
    output_root: Path,
    tables_root: Path,
    calculator_dir: Path,
    paper_hardware: HardwareConfig,
) -> tuple[Path, Path]:
    rows = verify_summary_rows(calculator_dir)
    summary_path = (
        output_root
        / "verify_adc_sensitivity_20260605"
        / "full_calculator_summary.csv"
    )
    write_csv(summary_path, list(rows[0]), rows)

    area_ratios: dict[int, list[float]] = {8: [], 9: [], 10: []}
    for model_id, model_path in MODEL_CONFIG_BY_ID.items():
        del model_id
        model = ModelConfig.from_yaml(model_path)
        areas: dict[int, float] = {}
        for verify_bits in (8, 9, 10):
            hardware = configure_paper_hardware(
                paper_hardware,
                draft_bits=7,
                verify_bits=verify_bits,
            )
            areas[verify_bits] = _area_breakdown_mm2(model, hardware).on_chip_mm2
        for verify_bits in (8, 9, 10):
            area_ratios[verify_bits].append(areas[verify_bits] / areas[10])

    quality_path = quality_json_path(sim_root)
    quality = json.loads(quality_path.read_text(encoding="utf-8"))
    llama = next(model for model in quality["models"] if model["model_id"] == "llama3p2_1b")
    quality_by_bits = {
        int(mode["verify_adc_bits"]): mode
        for mode in llama["modes"]
        if int(mode["verify_adc_bits"]) in {8, 9, 10}
    }
    table_rows: list[dict[str, Any]] = []
    for verify_bits in (10, 9, 8):
        speeds = [
            float(row["throughput_speedup_vs_baseline"])
            for row in rows
            if int(row["verify_adc_bits"]) == verify_bits
        ]
        mode = quality_by_bits[verify_bits]
        table_rows.append(
            {
                "verify_adc_bits": verify_bits,
                "llama_ppl": mode["ppl"],
                "llama_top1_agreement_vs_verify10": mode[
                    "top1_agreement_vs_verify10_delta_dac8"
                ],
                "mean_area_vs_corresponding_verify10_at_draft7": (
                    sum(area_ratios[verify_bits]) / len(area_ratios[verify_bits])
                ),
                "min_throughput_speedup_vs_k0": min(speeds),
                "max_throughput_speedup_vs_k0": max(speeds),
            }
        )
    table_path = tables_root / "verify_adc_sensitivity.csv"
    write_csv(table_path, list(table_rows[0]), table_rows)
    return summary_path, table_path


def write_pipeline_overhang(
    sim_root: Path,
    tables_root: Path,
    paper_hardware: HardwareConfig,
) -> Path:
    sim = SimulatorSweepInput.from_path(raw_qwen1p7b_adc6_path(sim_root))
    stats = stats_from_simulator_result(4, sim.results_by_k["4"])
    histogram = normalize_histogram(stats.histogram)
    model = ModelConfig.from_yaml(MODEL_CONFIG_BY_ID["qwen3_1p7b"])
    hardware = configure_paper_hardware(paper_hardware, draft_bits=6)
    with_overhang, _ = estimate_point(model, hardware, stats, 64)

    original_step_weights = estimator._verify_drafted_step_cost_weights
    original_bonus_weight = estimator._verify_bonus_cost_weight
    try:
        estimator._verify_drafted_step_cost_weights = (  # type: ignore[assignment]
            lambda *, model, schedule, k, hist: (
                estimator._verify_drafted_step_execution_probabilities(k=k, hist=hist)
            )
        )
        estimator._verify_bonus_cost_weight = (  # type: ignore[assignment]
            lambda *, model, schedule, k, hist: (
                estimator._verify_bonus_execution_probability(k=k, hist=hist)
            )
        )
        without_overhang, _ = estimate_point(model, hardware, stats, 64)
    finally:
        estimator._verify_drafted_step_cost_weights = original_step_weights
        estimator._verify_bonus_cost_weight = original_bonus_weight

    step_overhang = estimator._verify_drafted_step_pipeline_overhang_weights(
        k=4,
        hist=histogram,
        pipeline_depth=model.n_layers,
    )
    bonus_overhang = estimator._verify_bonus_pipeline_overhang_weight(
        k=4,
        hist=histogram,
        pipeline_depth=model.n_layers,
    )
    overhang_per_burst = sum(step_overhang) + bonus_overhang
    committed = expected_committed_tokens_per_burst(stats)
    row = {
        "model": "qwen3_1p7b",
        "k": 4,
        "pipeline_depth_layers": model.n_layers,
        "equivalent_verify_steps_per_burst": overhang_per_burst,
        "equivalent_verify_steps_per_committed_token": overhang_per_burst / committed,
        "energy_without_overhang_uj_per_token": (
            without_overhang.energy_pj_per_token / 1e6
        ),
        "energy_with_overhang_uj_per_token": with_overhang.energy_pj_per_token / 1e6,
        "increase_pct_of_charged_total": (
            (with_overhang.energy_pj_per_token - without_overhang.energy_pj_per_token)
            * 100.0
            / with_overhang.energy_pj_per_token
        ),
        "latency_us_per_token": with_overhang.latency_ns_per_token / 1000.0,
    }
    path = tables_root / "pipeline_overhang.csv"
    write_csv(path, list(row), [row])
    return path


def make_manifest(
    *,
    sim_root: Path,
    output_root: Path,
    generated_paths: list[Path],
) -> None:
    payload = {
        "calculator_root": str(CALCULATOR_ROOT.relative_to(ROOT)),
        "sim_root": str(sim_root),
        "paper_hardware": str(PAPER_HARDWARE.relative_to(ROOT)),
        "paper_hardware_sha256": PAPER_HARDWARE_SHA256,
        "standalone_hardware": str(STANDALONE_HARDWARE.relative_to(ROOT)),
        "standalone_hardware_sha256": STANDALONE_HARDWARE_SHA256,
        "paper_library_sha256": PAPER_LIBRARY_SHA256,
        "generated_files": [
            str(path.relative_to(output_root)) for path in generated_paths
        ],
        "notes": [
            "Main paper calculations use 16 attention-CIM units.",
            "The standalone comparison intentionally reproduces the legacy 128-unit paper point.",
            "Generated-at timestamps and absolute provenance paths are not numerical result fields.",
        ],
    }
    write_json(output_root / "calculator_manifest.json", payload)


def main() -> int:
    args = parse_args()
    sim_root = args.sim_root.resolve()
    output_root = args.output_data_root.resolve()
    require_dir(sim_root)
    if (
        output_root == sim_root
        or output_root in sim_root.parents
        or sim_root in output_root.parents
    ):
        raise CalculatorError("Output data root must be separate from the simulator input root")
    paper_hardware, standalone_hardware = validate_frozen_configs()
    reset_dir(output_root)
    tables_root = output_root / "tables"
    tables_root.mkdir(parents=True, exist_ok=True)

    print("[calculator] copying non-calculator figure sources", flush=True)
    copy_supporting_sources(sim_root, output_root)
    print("[calculator] regenerating main calculator sweeps", flush=True)
    regenerate_primary_sweeps(sim_root, output_root, paper_hardware)
    print("[calculator] regenerating verify-ADC grid", flush=True)
    verify_dir = regenerate_verify_grid(sim_root, output_root)
    print("[calculator] regenerating X-Former decoder baseline", flush=True)
    regenerate_xformer(output_root)

    generated: list[Path] = []
    print("[calculator] regenerating hardware breakdown and timing ablations", flush=True)
    tidy_path, energy_path = write_hardware_breakdown(output_root, paper_hardware)
    generated.extend([tidy_path, energy_path])
    generated.append(write_stage_latency(sim_root, output_root, paper_hardware))
    generated.append(write_no_pipeline_ablation(sim_root, output_root, paper_hardware))
    generated.append(write_pipeline_overhang(sim_root, tables_root, paper_hardware))

    print("[calculator] regenerating paper tables", flush=True)
    generated.append(write_mt_provisioning(sim_root, tables_root, paper_hardware))
    generated.append(
        write_long_context_provisioning(output_root, tables_root, paper_hardware)
    )
    standalone_output, standalone_table = write_standalone_legacy(
        sim_root,
        output_root,
        tables_root,
        standalone_hardware,
    )
    generated.extend([standalone_output, standalone_table])
    verify_summary, verify_table = write_verify_tables(
        sim_root,
        output_root,
        tables_root,
        verify_dir,
        paper_hardware,
    )
    generated.extend([verify_summary, verify_table])

    make_manifest(
        sim_root=sim_root,
        output_root=output_root,
        generated_paths=generated,
    )
    print(f"[calculator] wrote regenerated artifacts to {output_root}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except CalculatorError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
