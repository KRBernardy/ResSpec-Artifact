import json

import pytest
from pathlib import Path

from selfspec_calculator.xformer_replica import bert_preset, build_xformer_replica_report
from selfspec_calculator.xformer_replica_cli import main


def test_xformer_replica_reproduces_table_iv_bert_base_l512() -> None:
    report = build_xformer_replica_report(
        model=bert_preset("bert-base"),
        workload="encoder",
        sequence_lengths=[512],
        dataflows=["traditional", "sequence_blocked"],
        sequence_block=64,
    )
    by_flow = {point.dataflow: point.metrics.latency_ms for point in report.points}
    assert by_flow["traditional"] == pytest.approx(7.94)
    assert by_flow["sequence_blocked"] == pytest.approx(0.98)


def test_xformer_replica_cli_writes_decoder_json(tmp_path: Path) -> None:
    model_path = tmp_path / "model.yaml"
    out_path = tmp_path / "report.json"
    model_path.write_text(
        """
name: tiny-decoder
n_layers: 2
d_model: 64
n_heads: 8
n_kv_heads: 2
activation_bits: 8
ffn_type: swiglu
d_ff: 256
""",
        encoding="utf-8",
    )
    rc = main(
        [
            "--workload",
            "decoder",
            "--model",
            str(model_path),
            "--context-lengths",
            "48",
            "--decode-tokens",
            "4",
            "--output",
            str(out_path),
        ]
    )
    assert rc == 0
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["points"][0]["workload_type"] == "decoder"
    assert payload["points"][0]["timing_model"] == "stage_level"
    assert payload["points"][0]["metrics"]["latency_ms_per_token"] > 0
    assert payload["points"][0]["metrics"]["stage_latencies_ms"]["kv_load"] > 0


def test_stage_level_decoder_is_not_effective_tops_scaling() -> None:
    model = bert_preset("bert-base")
    stage = build_xformer_replica_report(
        model=model,
        workload="decoder",
        context_lengths=[48],
        decode_tokens=4,
        dataflows=["sequence_blocked"],
        decoder_mode="stage_level",
    )
    scaling = build_xformer_replica_report(
        model=model,
        workload="decoder",
        context_lengths=[48],
        decode_tokens=4,
        dataflows=["sequence_blocked"],
        decoder_mode="effective_tops",
    )
    assert stage.points[0].metrics.latency_ms != pytest.approx(scaling.points[0].metrics.latency_ms)
    assert stage.points[0].metrics.stage_latencies_ms
    assert not scaling.points[0].metrics.stage_latencies_ms
