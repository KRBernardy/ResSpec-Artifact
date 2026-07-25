from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from math import ceil
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .config import HardwareConfig, HardwareMode, ModelConfig
from . import estimator as dec


EncoderDataflow = Literal["traditional", "sequence_blocked"]


class EncoderWorkloadOps(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model: str
    sequence_length: int = Field(..., ge=1)
    sequence_block: int | None = Field(default=None, ge=1)
    linear_macs: float = Field(..., ge=0.0)
    attention_qk_macs: float = Field(..., ge=0.0)
    attention_pv_macs: float = Field(..., ge=0.0)
    attention_softmax_ops: float = Field(..., ge=0.0)
    total_macs: float = Field(..., ge=0.0)
    total_ops_2op_per_mac_plus_softmax: float = Field(..., ge=0.0)


class EncoderMetrics(BaseModel):
    energy_pj_per_sequence: float = Field(..., ge=0.0)
    latency_ns_per_sequence: float = Field(..., ge=0.0)
    sequences_per_s: float = Field(..., ge=0.0)
    sequences_per_joule: float = Field(..., ge=0.0)
    effective_tops_per_w_2op_per_mac: float = Field(..., ge=0.0)
    effective_tops_2op_per_mac: float = Field(..., ge=0.0)


class EncoderPoint(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    sequence_length: int = Field(..., ge=1)
    sequence_block: int | None = Field(default=None, ge=1)
    dataflow: EncoderDataflow
    workload: EncoderWorkloadOps
    metrics: EncoderMetrics
    breakdown: dec.Breakdown
    notes: list[str] = Field(default_factory=list)


class EncoderReport(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    generated_at: str
    model_knobs: dict[str, Any]
    hardware_knobs: dict[str, Any]
    resolved_library: dict[str, Any] | None = None
    hardware_mode: str
    paths: dict[str, str] | None = None
    area_breakdown_mm2: dec.AreaBreakdownMm2
    points: list[EncoderPoint]
    notes: list[str] = Field(default_factory=list)


def _model_name(model: ModelConfig) -> str:
    return model.name or "unnamed-model"


def encoder_workload_ops(
    model: ModelConfig,
    *,
    sequence_length: int,
    sequence_block: int | None = None,
) -> EncoderWorkloadOps:
    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive")
    if sequence_block is not None and sequence_block <= 0:
        raise ValueError("sequence_block must be positive")

    linear_per_token = sum(dec._analog_macs_per_token(model).values())
    linear_macs = float(model.n_layers * sequence_length * linear_per_token)
    attention_qk_macs = float(model.n_layers * model.n_heads * sequence_length * sequence_length * model.d_head)
    attention_pv_macs = attention_qk_macs
    attention_softmax_ops = float(model.n_layers * model.n_heads * sequence_length * sequence_length)
    total_macs = linear_macs + attention_qk_macs + attention_pv_macs
    total_ops = 2.0 * total_macs + attention_softmax_ops
    return EncoderWorkloadOps(
        model=_model_name(model),
        sequence_length=sequence_length,
        sequence_block=sequence_block,
        linear_macs=linear_macs,
        attention_qk_macs=attention_qk_macs,
        attention_pv_macs=attention_pv_macs,
        attention_softmax_ops=attention_softmax_ops,
        total_macs=total_macs,
        total_ops_2op_per_mac_plus_softmax=total_ops,
    )


def _zero_breakdown() -> dec.Breakdown:
    return dec.Breakdown.from_stage_breakdown(
        dec.StageBreakdown(),
        components=dec.ComponentBreakdown(),
        activation_counts=dec.AnalogActivationCounts(),
        memory_traffic=dec.MemoryTraffic(),
        dpu_features=dec.DpuFeatureBreakdown(),
        channels=dec.CostChannelBreakdown(),
    )


def _breakdown_stage_only(
    *,
    stage: str,
    component: str,
    energy_pj: float,
    latency_ns: float,
    feature: str | None = None,
    ops: float = 0.0,
) -> dec.Breakdown:
    acc = dec._TokenAccumulator()
    acc.add_stage(stage, energy_pj, latency_ns)
    acc.add_component(component, energy_pj, latency_ns)
    if feature is not None:
        acc.add_dpu_feature(feature, ops=ops, energy_pj=energy_pj, latency_ns=latency_ns)
    return acc.to_breakdown()


def _parallel_sequence_latency(
    *,
    per_item_latency_ns: float,
    items: int,
    parallel_items: int,
) -> float:
    if items <= 0 or per_item_latency_ns <= 0.0:
        return 0.0
    return float(ceil(items / max(1, parallel_items))) * per_item_latency_ns


def _analog_stage_one_token_knob(
    *,
    model: ModelConfig,
    hardware: HardwareConfig,
    specs: dec.ResolvedKnobSpecs,
    stage: str,
) -> dec.Breakdown:
    assert hardware.analog is not None
    tile_groups = dec._tile_count_groups(model, hardware.analog.xbar_size)
    verify_num_slices = ceil(dec._verify_activation_bits(model, hardware) / hardware.analog.dac_bits)
    verify_buf_knobs = dec._buffers_add_knobs_for_phase(hardware=hardware, phase="verify")
    acc = dec._TokenAccumulator()
    stream = dec._add_knob_analog_stage(
        acc=acc,
        stage=stage,
        tile_groups=tile_groups[stage],
        num_slices=verify_num_slices,
        xbar_size=hardware.analog.xbar_size,
        specs=specs,
        periphery=hardware.analog.periphery,
        hardware=hardware,
        mode_name="verify_bonus",
    )
    if stream is not None:
        dec._add_streamed_buffers_add(
            acc=acc,
            buf_knobs=verify_buf_knobs,
            outputs=stream.outputs,
            executions=stream.latency_executions,
            stream_steps_per_execution=stream.stream_steps_per_execution,
            overlap_steady_state_ns=stream.steady_state_latency_ns,
            execution_groups=stream.latency_execution_groups,
        )
    return acc.to_breakdown()


def _analog_stage_one_token_legacy(
    *,
    model: ModelConfig,
    hardware: HardwareConfig,
    stage: str,
) -> dec.Breakdown:
    assert hardware.costs is not None
    macs = dec._analog_macs_per_token(model)[stage]
    energy_per_mac = hardware.costs.analog_full.energy_pj_per_mac
    latency_per_mac = hardware.costs.analog_full.latency_ns_per_mac
    latency_ns = macs * latency_per_mac
    energy_pj = macs * energy_per_mac
    return _breakdown_stage_only(stage=stage, component="arrays", energy_pj=energy_pj, latency_ns=latency_ns)


def _analog_stage_one_token(
    *,
    model: ModelConfig,
    hardware: HardwareConfig,
    specs: dec.ResolvedKnobSpecs | None,
    stage: str,
) -> dec.Breakdown:
    if hardware.mode == HardwareMode.legacy:
        return _analog_stage_one_token_legacy(model=model, hardware=hardware, stage=stage)
    assert specs is not None
    return _analog_stage_one_token_knob(model=model, hardware=hardware, specs=specs, stage=stage)


def _linear_sequence_breakdown(
    *,
    model: ModelConfig,
    hardware: HardwareConfig,
    specs: dec.ResolvedKnobSpecs | None,
    stage: str,
    tokens: int,
    latency_tokens: int,
) -> dec.Breakdown:
    one = _analog_stage_one_token(model=model, hardware=hardware, specs=specs, stage=stage)
    energy_scaled = one.scale(float(tokens))
    if tokens == latency_tokens:
        return energy_scaled
    return dec.Breakdown(
        energy_pj=energy_scaled.energy_pj,
        latency_ns=one.latency_ns * float(latency_tokens),
        stages=energy_scaled.stages.model_copy(
            update={f"{stage}_latency_ns": one.latency_ns * float(latency_tokens)}
        ),
        components=energy_scaled.components,
        activation_counts=energy_scaled.activation_counts,
        memory_traffic=energy_scaled.memory_traffic,
        dpu_features=energy_scaled.dpu_features,
        channels=energy_scaled.channels,
    )


def _digital_feature_breakdown(
    *,
    model: ModelConfig,
    hardware: HardwareConfig,
    specs: dec.ResolvedKnobSpecs | None,
    feature: str,
    ops: float,
    latency_ops: float,
    phase: str = "verify",
) -> dec.Breakdown:
    if ops <= 0.0:
        return _zero_breakdown()
    if hardware.mode == HardwareMode.legacy:
        costs, _mapping = dec._dpu_feature_costs_legacy(hardware)
    else:
        assert specs is not None
        costs, _mapping = dec._dpu_feature_costs_knob(specs)
    e_per, t_per = costs[feature]
    if phase == "draft":
        e_per, t_per = dec._dpu_feature_cost_for_phase(
            hardware=hardware,
            feature=feature,
            phase=phase,
            energy_per_op=e_per,
            latency_per_op=t_per,
        )
    energy_pj = ops * e_per
    latency_ns = dec._dpu_feature_latency_ns(
        model=model,
        hardware=hardware,
        feature=feature,
        ops=latency_ops,
        latency_per_op=t_per,
        parallel_units=dec._dpu_feature_parallel_units(hardware, feature),
    )
    extra_energy = 0.0
    extra_latency = 0.0
    if feature in {"attention_qk", "attention_pv"} and hardware.memory is not None:
        extra_energy, extra_raw_latency = dec._attention_cim_sram_component_cost(
            model=model,
            hardware=hardware,
            feature=feature,
            ops=ops,
            parallel_units=dec._dpu_feature_parallel_units(hardware, feature),
            phase=phase,
        )
        _lat_energy, extra_latency_raw_for_latency = dec._attention_cim_sram_component_cost(
            model=model,
            hardware=hardware,
            feature=feature,
            ops=latency_ops,
            parallel_units=dec._dpu_feature_parallel_units(hardware, feature),
            phase=phase,
        )
        extra_latency = max(0.0, extra_latency_raw_for_latency - latency_ns)
    stage = dec.DPU_STAGE_BY_FEATURE[feature]
    component = dec.DPU_COMPONENT_BY_FEATURE[feature]
    base = _breakdown_stage_only(
        stage=stage,
        component=component,
        energy_pj=energy_pj,
        latency_ns=latency_ns,
        feature=feature,
        ops=ops,
    )
    if extra_energy <= 0.0 and extra_latency <= 0.0:
        return base
    sram_extra = _breakdown_stage_only(
        stage=stage,
        component="attention_cim_sram",
        energy_pj=extra_energy,
        latency_ns=extra_latency,
    )
    return dec._sum_breakdowns(base, sram_extra)


def _control_breakdown(*, hardware: HardwareConfig, tokens: int, latency_tokens: int) -> dec.Breakdown:
    energy_pj = hardware.soc.control.energy_pj_per_token * float(tokens)
    latency_ns = hardware.soc.control.latency_ns_per_token * float(latency_tokens)
    return _breakdown_stage_only(stage="control", component="control", energy_pj=energy_pj, latency_ns=latency_ns)


def _attention_block_breakdown(
    *,
    model: ModelConfig,
    hardware: HardwareConfig,
    specs: dec.ResolvedKnobSpecs | None,
    q_tokens: int,
    kv_tokens: int,
    latency_q_tokens: int,
    latency_kv_tokens: int,
) -> dec.Breakdown:
    qk_ops = float(model.n_heads * q_tokens * kv_tokens * model.d_head)
    pv_ops = qk_ops
    softmax_ops = float(model.n_heads * q_tokens * kv_tokens)
    qk_latency_ops = float(model.n_heads * latency_q_tokens * latency_kv_tokens * model.d_head)
    pv_latency_ops = qk_latency_ops
    softmax_latency_ops = float(model.n_heads * latency_q_tokens * latency_kv_tokens)
    out = _zero_breakdown()
    for feature, ops, latency_ops in [
        ("attention_qk", qk_ops, qk_latency_ops),
        ("attention_softmax", softmax_ops, softmax_latency_ops),
        ("attention_pv", pv_ops, pv_latency_ops),
    ]:
        out = dec._sum_breakdowns(
            out,
            _digital_feature_breakdown(
                model=model,
                hardware=hardware,
                specs=specs,
                feature=feature,
                ops=ops,
                latency_ops=latency_ops,
            ),
        )
    return out


def _traditional_layer_breakdown(
    *,
    model: ModelConfig,
    hardware: HardwareConfig,
    specs: dec.ResolvedKnobSpecs | None,
    sequence_length: int,
) -> dec.Breakdown:
    out = _zero_breakdown()
    for stage in ["qkv", "wo", "ffn"]:
        out = dec._sum_breakdowns(
            out,
            _linear_sequence_breakdown(
                model=model,
                hardware=hardware,
                specs=specs,
                stage=stage,
                tokens=sequence_length,
                latency_tokens=sequence_length,
            ),
        )
    out = dec._sum_breakdowns(
        out,
        _attention_block_breakdown(
            model=model,
            hardware=hardware,
            specs=specs,
            q_tokens=sequence_length,
            kv_tokens=sequence_length,
            latency_q_tokens=sequence_length,
            latency_kv_tokens=sequence_length,
        ),
    )
    out = dec._sum_breakdowns(out, _control_breakdown(hardware=hardware, tokens=sequence_length, latency_tokens=sequence_length))
    return out


def _sequence_blocked_layer_breakdown(
    *,
    model: ModelConfig,
    hardware: HardwareConfig,
    specs: dec.ResolvedKnobSpecs | None,
    sequence_length: int,
    sequence_block: int,
) -> dec.Breakdown:
    out = _zero_breakdown()
    n_blocks = ceil(sequence_length / sequence_block)
    block_sizes = [
        min(sequence_block, sequence_length - start)
        for start in range(0, sequence_length, sequence_block)
    ]

    qkv_one = _analog_stage_one_token(model=model, hardware=hardware, specs=specs, stage="qkv")
    wo_one = _analog_stage_one_token(model=model, hardware=hardware, specs=specs, stage="wo")
    ffn_one = _analog_stage_one_token(model=model, hardware=hardware, specs=specs, stage="ffn")

    qkv_energy = _linear_sequence_breakdown(
        model=model,
        hardware=hardware,
        specs=specs,
        stage="qkv",
        tokens=sequence_length,
        latency_tokens=0,
    )
    out = dec._sum_breakdowns(out, qkv_energy)

    attention_energy = _zero_breakdown()
    attention_latency_sum = 0.0
    for block_size in block_sizes:
        block = _attention_block_breakdown(
            model=model,
            hardware=hardware,
            specs=specs,
            q_tokens=block_size,
            kv_tokens=sequence_length,
            latency_q_tokens=block_size,
            latency_kv_tokens=sequence_length,
        )
        attention_energy = dec._sum_breakdowns(attention_energy, block)
        attention_latency_sum += block.latency_ns

    qkv_block_latencies = [qkv_one.latency_ns * float(size) for size in block_sizes]
    attn_block_latencies = []
    for block_size in block_sizes:
        attn = _attention_block_breakdown(
            model=model,
            hardware=hardware,
            specs=specs,
            q_tokens=block_size,
            kv_tokens=sequence_length,
            latency_q_tokens=block_size,
            latency_kv_tokens=sequence_length,
        )
        attn_block_latencies.append(attn.latency_ns)

    overlap_latency = qkv_block_latencies[0] if qkv_block_latencies else 0.0
    for i, attn_lat in enumerate(attn_block_latencies):
        next_qkv = qkv_block_latencies[i + 1] if i + 1 < len(qkv_block_latencies) else 0.0
        overlap_latency += max(attn_lat, next_qkv)

    attention_energy = dec.Breakdown(
        energy_pj=attention_energy.energy_pj,
        latency_ns=overlap_latency,
        stages=attention_energy.stages.model_copy(
            update={
                "qk_latency_ns": attention_energy.stages.qk_latency_ns
                * (overlap_latency / attention_latency_sum if attention_latency_sum > 0 else 0.0),
                "pv_latency_ns": attention_energy.stages.pv_latency_ns
                * (overlap_latency / attention_latency_sum if attention_latency_sum > 0 else 0.0),
                "softmax_latency_ns": attention_energy.stages.softmax_latency_ns
                * (overlap_latency / attention_latency_sum if attention_latency_sum > 0 else 0.0),
            }
        ),
        components=attention_energy.components,
        activation_counts=attention_energy.activation_counts,
        memory_traffic=attention_energy.memory_traffic,
        dpu_features=attention_energy.dpu_features,
        channels=attention_energy.channels,
    )
    out = dec._sum_breakdowns(out, attention_energy)

    for stage, one in [("wo", wo_one), ("ffn", ffn_one)]:
        out = dec._sum_breakdowns(
            out,
            _linear_sequence_breakdown(
                model=model,
                hardware=hardware,
                specs=specs,
                stage=stage,
                tokens=sequence_length,
                latency_tokens=sequence_length,
            ),
        )
    out = dec._sum_breakdowns(out, _control_breakdown(hardware=hardware, tokens=sequence_length, latency_tokens=sequence_length))
    return out


def estimate_encoder_point(
    *,
    model: ModelConfig,
    hardware: HardwareConfig,
    sequence_length: int,
    dataflow: EncoderDataflow,
    sequence_block: int | None = None,
) -> EncoderPoint:
    if dataflow == "sequence_blocked" and sequence_block is None:
        raise ValueError("sequence_block is required for sequence_blocked dataflow")
    if dataflow == "traditional" and sequence_block is not None:
        raise ValueError("sequence_block must be omitted for traditional dataflow")

    specs = hardware.resolve_knob_specs() if hardware.mode == HardwareMode.knob_based else None
    if dataflow == "traditional":
        per_layer = _traditional_layer_breakdown(
            model=model,
            hardware=hardware,
            specs=specs,
            sequence_length=sequence_length,
        )
    else:
        assert sequence_block is not None
        per_layer = _sequence_blocked_layer_breakdown(
            model=model,
            hardware=hardware,
            specs=specs,
            sequence_length=sequence_length,
            sequence_block=sequence_block,
        )
    breakdown = per_layer.scale(float(model.n_layers))
    workload = encoder_workload_ops(model, sequence_length=sequence_length, sequence_block=sequence_block)
    leakage_energy_pj = dec._leakage_energy_pj(
        leakage_power_nw=dec._total_leakage_power_nw(hardware, model=model),
        burst_latency_ns=breakdown.latency_ns,
    )
    if leakage_energy_pj > 0.0:
        leakage = _breakdown_stage_only(
            stage="control",
            component="control",
            energy_pj=leakage_energy_pj,
            latency_ns=0.0,
        )
        breakdown = dec._sum_breakdowns(breakdown, leakage)
    energy_j = breakdown.energy_pj * 1e-12
    latency_s = breakdown.latency_ns * 1e-9
    total_ops = workload.total_ops_2op_per_mac_plus_softmax
    metrics = EncoderMetrics(
        energy_pj_per_sequence=breakdown.energy_pj,
        latency_ns_per_sequence=breakdown.latency_ns,
        sequences_per_s=0.0 if latency_s == 0.0 else 1.0 / latency_s,
        sequences_per_joule=0.0 if energy_j == 0.0 else 1.0 / energy_j,
        effective_tops_per_w_2op_per_mac=0.0 if energy_j == 0.0 else (total_ops / energy_j) / 1e12,
        effective_tops_2op_per_mac=0.0 if latency_s == 0.0 else (total_ops / latency_s) / 1e12,
    )
    notes = [
        "Encoder path charges full-sequence linear layers and LxL self-attention; decoder KV-cache traffic is not modeled.",
    ]
    if dataflow == "sequence_blocked":
        notes.append(
            "Sequence-blocked latency overlaps QKV projection for the next block with attention for the current block; it is an X-Former-style approximation, not an author simulator reproduction."
        )
    return EncoderPoint(
        sequence_length=sequence_length,
        sequence_block=sequence_block,
        dataflow=dataflow,
        workload=workload,
        metrics=metrics,
        breakdown=breakdown,
        notes=notes,
    )


def build_encoder_report(
    *,
    model: ModelConfig,
    hardware: HardwareConfig,
    sequence_lengths: list[int],
    dataflows: list[EncoderDataflow],
    sequence_block: int | None = None,
    paths: dict[str, str] | None = None,
) -> EncoderReport:
    points: list[EncoderPoint] = []
    for sequence_length in sequence_lengths:
        for dataflow in dataflows:
            point_block = sequence_block if dataflow == "sequence_blocked" else None
            points.append(
                estimate_encoder_point(
                    model=model,
                    hardware=hardware,
                    sequence_length=sequence_length,
                    dataflow=dataflow,
                    sequence_block=point_block,
                )
            )
    return EncoderReport(
        generated_at=datetime.now(timezone.utc).isoformat(),
        model_knobs=model.model_dump(mode="json"),
        hardware_knobs={
            "reuse_policy": hardware.reuse_policy.value,
            "library": hardware.library,
            "mode": hardware.mode.value,
            "schedule": hardware.soc.schedule.value,
        },
        resolved_library=hardware.resolved_library_payload(),
        hardware_mode=hardware.mode.value,
        paths=paths,
        area_breakdown_mm2=dec._area_breakdown_mm2(model, hardware),
        points=points,
        notes=[
            "This report evaluates BERT/encoder-style full-sequence inference on the configured hardware.",
            "The same HardwareConfig/component library is reused; only workload and timing semantics differ from the decoder calculator.",
        ],
    )


def write_report_outputs(report: EncoderReport, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = report.model_dump(mode="json")
    (output_dir / "encoder_report.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    rows = []
    for point in report.points:
        rows.append(
            {
                "model": point.workload.model,
                "sequence_length": point.sequence_length,
                "dataflow": point.dataflow,
                "sequence_block": point.sequence_block,
                "effective_tops_per_w": point.metrics.effective_tops_per_w_2op_per_mac,
                "effective_tops": point.metrics.effective_tops_2op_per_mac,
                "energy_pj_per_sequence": point.metrics.energy_pj_per_sequence,
                "latency_ns_per_sequence": point.metrics.latency_ns_per_sequence,
                "sequences_per_s": point.metrics.sequences_per_s,
                "area_mm2": report.area_breakdown_mm2.on_chip_mm2,
            }
        )
    _write_csv(output_dir / "encoder_rows.csv", rows)
    (output_dir / "summary.md").write_text(report_to_markdown(report), encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report_to_markdown(report: EncoderReport) -> str:
    lines = [
        "# Encoder Workload Report",
        "",
        "| Model | Dataflow | Seq. len. | Seq. block | TOPS/W | TOPS | Energy (uJ/seq) | Latency (us/seq) | Seq/s |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for point in report.points:
        m = point.metrics
        lines.append(
            f"| {point.workload.model} | {point.dataflow} | {point.sequence_length} | "
            f"{point.sequence_block or ''} | {m.effective_tops_per_w_2op_per_mac:.2f} | "
            f"{m.effective_tops_2op_per_mac:.2f} | {m.energy_pj_per_sequence / 1e6:.2f} | "
            f"{m.latency_ns_per_sequence / 1e3:.2f} | {m.sequences_per_s:.2f} |"
        )
    lines.append("")
    lines.append("## Notes")
    lines.append("")
    for note in report.notes:
        lines.append(f"- {note}")
    for point in report.points:
        for note in point.notes:
            lines.append(f"- {point.dataflow} L={point.sequence_length}: {note}")
    lines.append("")
    return "\n".join(lines)
