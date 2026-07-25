from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from . import estimator as dec
from .config import ModelConfig
from .encoder import EncoderDataflow, encoder_workload_ops


XFormerWorkload = Literal["encoder", "decoder"]
XFormerCalibrationName = Literal["table_iv_bert_base_l512"]
XFormerDecoderMode = Literal["stage_level", "effective_tops"]
XFormerKvPolicy = Literal["stream_per_layer", "resident_per_layer_sram"]

XFORMER_TABLE_IV_TRADITIONAL_LATENCY_MS = 7.94
XFORMER_TABLE_IV_SEQUENCE_BLOCKED_LATENCY_MS = 0.98
XFORMER_BERT512_PROJECTION_LATENCY_FRACTION = 0.28
XFORMER_BERT512_ATTENTION_LATENCY_FRACTION = 0.58
XFORMER_DYNAMIC_MVM_LATENCY_RATIO = 4.55
XFORMER_KV_STREAM_BANDWIDTH_GBPS = 1000.0
XFORMER_KV_ELEMENT_BYTES = 1.0
XFORMER_KV_SCALE_BYTES_PER_VECTOR = 2.0


class XFormerReplicaMetrics(BaseModel):
    latency_ms: float = Field(..., ge=0.0)
    latency_ms_per_token: float | None = Field(default=None, ge=0.0)
    sequences_per_s: float | None = Field(default=None, ge=0.0)
    tokens_per_s: float | None = Field(default=None, ge=0.0)
    effective_tops_2op_per_mac: float = Field(..., ge=0.0)
    stage_latencies_ms: dict[str, float] = Field(default_factory=dict)


class XFormerReplicaPoint(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    workload_type: XFormerWorkload
    dataflow: EncoderDataflow
    sequence_length: int | None = Field(default=None, ge=1)
    sequence_block: int | None = Field(default=None, ge=1)
    context_length: int | None = Field(default=None, ge=1)
    decode_tokens: int | None = Field(default=None, ge=1)
    workload: dict[str, Any]
    metrics: XFormerReplicaMetrics
    timing_model: str = "effective_tops"
    notes: list[str] = Field(default_factory=list)


class XFormerReplicaReport(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    generated_at: str
    calibration: dict[str, Any]
    model_knobs: dict[str, Any]
    points: list[XFormerReplicaPoint]
    notes: list[str] = Field(default_factory=list)


def bert_preset(name: str) -> ModelConfig:
    presets: dict[str, dict[str, Any]] = {
        "bert-base": {
            "name": "bert-base-xformer-workload",
            "n_layers": 12,
            "d_model": 768,
            "n_heads": 12,
            "n_kv_heads": 12,
            "activation_bits": 8,
            "ffn_type": "mlp",
            "d_ff": 3072,
        },
        "bert-large": {
            "name": "bert-large-xformer-workload",
            "n_layers": 24,
            "d_model": 1024,
            "n_heads": 16,
            "n_kv_heads": 16,
            "activation_bits": 8,
            "ffn_type": "mlp",
            "d_ff": 4096,
        },
    }
    try:
        return ModelConfig.model_validate(presets[name])
    except KeyError as exc:
        raise ValueError(f"Unknown X-Former model preset: {name}") from exc


def decoder_workload_ops(
    model: ModelConfig,
    *,
    context_length: int,
    decode_tokens: int = 1,
) -> dict[str, Any]:
    if context_length <= 0:
        raise ValueError("context_length must be positive")
    if decode_tokens <= 0:
        raise ValueError("decode_tokens must be positive")

    linear_per_token = sum(dec._analog_macs_per_token(model).values())
    linear_macs = float(model.n_layers * decode_tokens * linear_per_token)
    attention_qk_macs = 0.0
    attention_pv_macs = 0.0
    attention_softmax_ops = 0.0
    kv_cache_bytes = 0.0
    kv_cache_write_bytes = 0.0
    for i in range(decode_tokens):
        current_context = context_length + i
        qk = float(model.n_layers * model.n_heads * current_context * model.d_head)
        attention_qk_macs += qk
        attention_pv_macs += qk
        attention_softmax_ops += float(model.n_layers * model.n_heads * current_context)
        kv_cache_bytes += float(model.n_layers * 2 * current_context * model.kv_dim * XFORMER_KV_ELEMENT_BYTES)
        kv_cache_write_bytes += float(model.n_layers * 2 * model.kv_dim * XFORMER_KV_ELEMENT_BYTES)
    total_macs = linear_macs + attention_qk_macs + attention_pv_macs
    total_ops = 2.0 * total_macs + attention_softmax_ops
    return {
        "model": model.name or "unnamed-model",
        "context_length": context_length,
        "decode_tokens": decode_tokens,
        "linear_macs": linear_macs,
        "attention_qk_macs": attention_qk_macs,
        "attention_pv_macs": attention_pv_macs,
        "attention_softmax_ops": attention_softmax_ops,
        "kv_cache_stream_bytes": kv_cache_bytes,
        "kv_cache_write_bytes": kv_cache_write_bytes,
        "total_macs": total_macs,
        "total_ops_2op_per_mac_plus_softmax": total_ops,
    }


def _reference_workload_ops() -> float:
    reference_model = bert_preset("bert-base")
    return encoder_workload_ops(reference_model, sequence_length=512).total_ops_2op_per_mac_plus_softmax


def calibrated_effective_tops(
    *,
    dataflow: EncoderDataflow,
    calibration: XFormerCalibrationName = "table_iv_bert_base_l512",
) -> float:
    if calibration != "table_iv_bert_base_l512":
        raise ValueError(f"Unsupported X-Former calibration: {calibration}")
    reference_ops = _reference_workload_ops()
    if dataflow == "traditional":
        latency_s = XFORMER_TABLE_IV_TRADITIONAL_LATENCY_MS * 1e-3
    elif dataflow == "sequence_blocked":
        latency_s = XFORMER_TABLE_IV_SEQUENCE_BLOCKED_LATENCY_MS * 1e-3
    else:
        raise ValueError(f"Unsupported dataflow: {dataflow}")
    return (reference_ops / latency_s) / 1e12


def _metrics_from_ops(
    *,
    total_ops: float,
    dataflow: EncoderDataflow,
    decode_tokens: int | None,
    calibration: XFormerCalibrationName,
) -> XFormerReplicaMetrics:
    effective_tops = calibrated_effective_tops(dataflow=dataflow, calibration=calibration)
    latency_s = 0.0 if effective_tops == 0.0 else total_ops / (effective_tops * 1e12)
    latency_ms = latency_s * 1e3
    if decode_tokens is None:
        return XFormerReplicaMetrics(
            latency_ms=latency_ms,
            sequences_per_s=0.0 if latency_s == 0.0 else 1.0 / latency_s,
            effective_tops_2op_per_mac=effective_tops,
            stage_latencies_ms={},
        )
    latency_ms_per_token = latency_ms / float(decode_tokens)
    return XFormerReplicaMetrics(
        latency_ms=latency_ms,
        latency_ms_per_token=latency_ms_per_token,
        tokens_per_s=0.0 if latency_s == 0.0 else float(decode_tokens) / latency_s,
        effective_tops_2op_per_mac=effective_tops,
        stage_latencies_ms={},
    )


def _bert512_reference_components() -> dict[str, float]:
    model = bert_preset("bert-base")
    sequence_length = 512
    linear_macs_per_layer = float(sequence_length * sum(dec._analog_macs_per_token(model).values()))
    qkv_macs_per_layer = float(sequence_length * dec._analog_macs_per_token(model)["qkv"])
    attention_macs_per_layer = float(2 * model.n_heads * sequence_length * sequence_length * model.d_head)
    softmax_ops_per_layer = float(model.n_heads * sequence_length * sequence_length)
    return {
        "linear_macs_per_layer": linear_macs_per_layer,
        "qkv_macs_per_layer": qkv_macs_per_layer,
        "attention_macs_per_layer": attention_macs_per_layer,
        "softmax_ops_per_layer": softmax_ops_per_layer,
        "linear_macs_total": linear_macs_per_layer * model.n_layers,
        "attention_macs_total": attention_macs_per_layer * model.n_layers,
    }


def _stage_level_rates() -> dict[str, float]:
    ref = _bert512_reference_components()
    traditional_latency_ms = XFORMER_TABLE_IV_TRADITIONAL_LATENCY_MS
    projection_latency_ms = traditional_latency_ms * XFORMER_BERT512_PROJECTION_LATENCY_FRACTION
    raw_attention_latency_ms = traditional_latency_ms * XFORMER_BERT512_ATTENTION_LATENCY_FRACTION
    implied_projection_per_mac = projection_latency_ms / ref["linear_macs_total"]
    implied_attention_per_mac = raw_attention_latency_ms / ref["attention_macs_total"]
    ratio_attention_per_mac = implied_projection_per_mac * XFORMER_DYNAMIC_MVM_LATENCY_RATIO

    # The paper gives both a component share and a dynamic/static MVM ratio. Use the slower
    # rate so the decoder extension is not helped by optimistic pie-chart interpretation.
    attention_ms_per_mac = max(implied_attention_per_mac, ratio_attention_per_mac)
    projection_ms_per_mac = projection_latency_ms / ref["linear_macs_total"]
    softmax_ms_per_op = (traditional_latency_ms * 0.01) / (
        ref["softmax_ops_per_layer"] * bert_preset("bert-base").n_layers
    )
    return {
        "projection_ms_per_mac": projection_ms_per_mac,
        "attention_ms_per_mac": attention_ms_per_mac,
        "softmax_ms_per_op": softmax_ms_per_op,
        "kv_stream_ms_per_byte": 1e-6 / XFORMER_KV_STREAM_BANDWIDTH_GBPS,
        "projection_reference_latency_ms": projection_latency_ms,
        "attention_reference_latency_ms": raw_attention_latency_ms,
    }


def _stage_level_decoder_metrics(
    *,
    workload: dict[str, Any],
    decode_tokens: int,
    kv_policy: XFormerKvPolicy,
) -> XFormerReplicaMetrics:
    rates = _stage_level_rates()
    projection_ms = float(workload["linear_macs"]) * rates["projection_ms_per_mac"]
    qk_ms = float(workload["attention_qk_macs"]) * rates["attention_ms_per_mac"]
    pv_ms = float(workload["attention_pv_macs"]) * rates["attention_ms_per_mac"]
    softmax_ms = float(workload["attention_softmax_ops"]) * rates["softmax_ms_per_op"]
    if kv_policy == "stream_per_layer":
        kv_load_ms = float(workload["kv_cache_stream_bytes"]) * rates["kv_stream_ms_per_byte"]
    elif kv_policy == "resident_per_layer_sram":
        kv_load_ms = 0.0
    else:
        raise ValueError(f"Unsupported X-Former KV policy: {kv_policy}")
    kv_write_ms = float(workload["kv_cache_write_bytes"]) * rates["kv_stream_ms_per_byte"]
    latency_ms = projection_ms + qk_ms + pv_ms + softmax_ms + kv_load_ms + kv_write_ms
    total_ops = float(workload["total_ops_2op_per_mac_plus_softmax"])
    latency_s = latency_ms * 1e-3
    return XFormerReplicaMetrics(
        latency_ms=latency_ms,
        latency_ms_per_token=latency_ms / float(decode_tokens),
        tokens_per_s=0.0 if latency_s == 0.0 else float(decode_tokens) / latency_s,
        effective_tops_2op_per_mac=0.0 if latency_s == 0.0 else (total_ops / latency_s) / 1e12,
        stage_latencies_ms={
            "projection": projection_ms,
            "qk": qk_ms,
            "pv": pv_ms,
            "softmax": softmax_ms,
            "kv_load": kv_load_ms,
            "kv_write": kv_write_ms,
        },
    )


def estimate_encoder_point(
    *,
    model: ModelConfig,
    sequence_length: int,
    dataflow: EncoderDataflow,
    sequence_block: int | None,
    calibration: XFormerCalibrationName = "table_iv_bert_base_l512",
) -> XFormerReplicaPoint:
    if dataflow == "sequence_blocked" and sequence_block is None:
        raise ValueError("sequence_block is required for sequence_blocked dataflow")
    workload = encoder_workload_ops(
        model,
        sequence_length=sequence_length,
        sequence_block=sequence_block if dataflow == "sequence_blocked" else None,
    )
    metrics = _metrics_from_ops(
        total_ops=workload.total_ops_2op_per_mac_plus_softmax,
        dataflow=dataflow,
        decode_tokens=None,
        calibration=calibration,
    )
    notes = [
        "Latency is derived from X-Former's published BERT-base sequence-512 effective throughput for the selected dataflow.",
    ]
    if sequence_length == 512 and (model.name or "") == "bert-base-xformer-workload":
        notes.append("This point is the primary X-Former Table IV reproduction target.")
    return XFormerReplicaPoint(
        workload_type="encoder",
        dataflow=dataflow,
        sequence_length=sequence_length,
        sequence_block=sequence_block if dataflow == "sequence_blocked" else None,
        workload=workload.model_dump(mode="json"),
        metrics=metrics,
        timing_model="effective_tops",
        notes=notes,
    )


def estimate_decoder_point(
    *,
    model: ModelConfig,
    context_length: int,
    decode_tokens: int,
    dataflow: EncoderDataflow,
    calibration: XFormerCalibrationName = "table_iv_bert_base_l512",
    decoder_mode: XFormerDecoderMode = "stage_level",
    kv_policy: XFormerKvPolicy = "stream_per_layer",
) -> XFormerReplicaPoint:
    workload = decoder_workload_ops(model, context_length=context_length, decode_tokens=decode_tokens)
    if decoder_mode == "effective_tops":
        metrics = _metrics_from_ops(
            total_ops=float(workload["total_ops_2op_per_mac_plus_softmax"]),
            dataflow=dataflow,
            decode_tokens=decode_tokens,
            calibration=calibration,
        )
        notes = [
            "Decoder latency is a first-order upper-bound scaling from BERT-calibrated X-Former effective throughput; it is not a stage-level decoder timing extension.",
            "KV-cache movement is not charged, so this should only be used as a favorable sanity check.",
        ]
    elif decoder_mode == "stage_level":
        metrics = _stage_level_decoder_metrics(
            workload=workload,
            decode_tokens=decode_tokens,
            kv_policy=kv_policy,
        )
        notes = [
            "Decoder latency is computed from stage-level X-Former primitive timing calibrated to the BERT-base sequence-512 traditional point.",
            "Autoregressive decode is target-only and serial across generated tokens; BERT sequence blocking is not applied to one-token generation.",
            f"KV policy: {kv_policy}.",
        ]
    else:
        raise ValueError(f"Unsupported decoder mode: {decoder_mode}")
    return XFormerReplicaPoint(
        workload_type="decoder",
        dataflow=dataflow,
        context_length=context_length,
        decode_tokens=decode_tokens,
        workload=workload,
        metrics=metrics,
        timing_model=decoder_mode,
        notes=notes,
    )


def build_xformer_replica_report(
    *,
    model: ModelConfig,
    workload: XFormerWorkload,
    dataflows: list[EncoderDataflow],
    sequence_lengths: list[int] | None = None,
    sequence_block: int | None = 64,
    context_lengths: list[int] | None = None,
    decode_tokens: int = 1,
    calibration: XFormerCalibrationName = "table_iv_bert_base_l512",
    decoder_mode: XFormerDecoderMode = "stage_level",
    kv_policy: XFormerKvPolicy = "stream_per_layer",
) -> XFormerReplicaReport:
    points: list[XFormerReplicaPoint] = []
    if workload == "encoder":
        if not sequence_lengths:
            raise ValueError("sequence_lengths are required for encoder workload")
        for sequence_length in sequence_lengths:
            for dataflow in dataflows:
                points.append(
                    estimate_encoder_point(
                        model=model,
                        sequence_length=sequence_length,
                        dataflow=dataflow,
                        sequence_block=sequence_block if dataflow == "sequence_blocked" else None,
                        calibration=calibration,
                    )
                )
    elif workload == "decoder":
        if not context_lengths:
            raise ValueError("context_lengths are required for decoder workload")
        for context_length in context_lengths:
            for dataflow in dataflows:
                points.append(
                    estimate_decoder_point(
                        model=model,
                        context_length=context_length,
                        decode_tokens=decode_tokens,
                        dataflow=dataflow,
                        calibration=calibration,
                        decoder_mode=decoder_mode,
                        kv_policy=kv_policy,
                    )
                )
    else:
        raise ValueError(f"Unsupported workload: {workload}")

    return XFormerReplicaReport(
        generated_at=datetime.now(timezone.utc).isoformat(),
        calibration={
            "name": calibration,
            "source": "X-Former Table IV, BERT-base GLUE sequence length 512",
            "reference_sequence_length": 512,
            "traditional_latency_ms": XFORMER_TABLE_IV_TRADITIONAL_LATENCY_MS,
            "sequence_blocked_latency_ms": XFORMER_TABLE_IV_SEQUENCE_BLOCKED_LATENCY_MS,
            "sequence_block": 64,
            "traditional_effective_tops_2op_per_mac": calibrated_effective_tops(
                dataflow="traditional", calibration=calibration
            ),
            "sequence_blocked_effective_tops_2op_per_mac": calibrated_effective_tops(
                dataflow="sequence_blocked", calibration=calibration
            ),
            "decoder_mode": decoder_mode,
            "kv_policy": kv_policy,
            "stage_level_rates": _stage_level_rates(),
        },
        model_knobs=model.model_dump(mode="json"),
        points=points,
        notes=[
            "Encoder BERT points reproduce X-Former's published latency targets.",
            "Decoder points use the selected timing mode; stage_level is the intended X-Former decoder extension.",
        ],
    )


def report_to_markdown(report: XFormerReplicaReport) -> str:
    lines = [
        "# X-Former Replica Latency Report",
        "",
        "| Workload | Timing | Dataflow | Seq./Ctx. | Decode tokens | Latency (ms) | Latency/token (ms) | Throughput | Effective TOPS |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for point in report.points:
        length = point.sequence_length if point.workload_type == "encoder" else point.context_length
        throughput = point.metrics.sequences_per_s if point.workload_type == "encoder" else point.metrics.tokens_per_s
        latency_per_token = "" if point.metrics.latency_ms_per_token is None else f"{point.metrics.latency_ms_per_token:.4f}"
        decode_tokens = "" if point.decode_tokens is None else str(point.decode_tokens)
        lines.append(
            f"| {point.workload_type} | {point.timing_model} | {point.dataflow} | {length} | {decode_tokens} | "
            f"{point.metrics.latency_ms:.4f} | {latency_per_token} | "
            f"{0.0 if throughput is None else throughput:.2f} | {point.metrics.effective_tops_2op_per_mac:.2f} |"
        )
        if point.metrics.stage_latencies_ms:
            stage_text = ", ".join(
                f"{stage}={latency:.4f} ms"
                for stage, latency in point.metrics.stage_latencies_ms.items()
            )
            lines.append(f"<!-- {point.workload_type} {length} stage latencies: {stage_text} -->")
    lines.extend(
        [
            "",
            "## Notes",
            "",
            *[f"- {note}" for note in report.notes],
        ]
    )
    return "\n".join(lines) + "\n"


def write_report_outputs(report: XFormerReplicaReport, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = report.model_dump(mode="json")
    (output_dir / "xformer_replica_report.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with (output_dir / "xformer_replica_rows.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "workload_type",
                "dataflow",
                "sequence_length",
                "context_length",
                "decode_tokens",
                "latency_ms",
                "latency_ms_per_token",
                "sequences_per_s",
                "tokens_per_s",
                "effective_tops_2op_per_mac",
                "total_ops_2op_per_mac_plus_softmax",
                "timing_model",
                "stage_latencies_ms",
            ],
        )
        writer.writeheader()
        for point in report.points:
            writer.writerow(
                {
                    "workload_type": point.workload_type,
                    "dataflow": point.dataflow,
                    "sequence_length": point.sequence_length,
                    "context_length": point.context_length,
                    "decode_tokens": point.decode_tokens,
                    "latency_ms": point.metrics.latency_ms,
                    "latency_ms_per_token": point.metrics.latency_ms_per_token,
                    "sequences_per_s": point.metrics.sequences_per_s,
                    "tokens_per_s": point.metrics.tokens_per_s,
                    "effective_tops_2op_per_mac": point.metrics.effective_tops_2op_per_mac,
                    "total_ops_2op_per_mac_plus_softmax": point.workload[
                        "total_ops_2op_per_mac_plus_softmax"
                    ],
                    "timing_model": point.timing_model,
                    "stage_latencies_ms": json.dumps(point.metrics.stage_latencies_ms, sort_keys=True),
                }
            )
    (output_dir / "summary.md").write_text(report_to_markdown(report), encoding="utf-8")
