import json
from pathlib import Path

from selfspec_calculator.config import HardwareConfig, ModelConfig
from selfspec_calculator.encoder import build_encoder_report
from selfspec_calculator.encoder_cli import main


def test_encoder_report_has_traditional_and_sequence_blocked_points() -> None:
    model = ModelConfig.model_validate(
        {
            "name": "tiny-bert",
            "n_layers": 2,
            "d_model": 64,
            "n_heads": 8,
            "n_kv_heads": 8,
            "activation_bits": 8,
            "ffn_type": "mlp",
            "d_ff": 256,
        }
    )
    hardware = HardwareConfig.model_validate(
        {
            "reuse_policy": "reread",
            "library": "puma_like_v1",
            "soc": {"schedule": "layer-pipelined", "attention_cim_units": 2, "attention_cim_mac_lanes_per_unit": 8},
            "analog": {
                "xbar_size": 128,
                "num_columns_per_adc": 16,
                "dac_bits": 1,
                "adc": {"draft_bits": 8, "residual_bits": 8},
            },
        }
    )
    report = build_encoder_report(
        model=model,
        hardware=hardware,
        sequence_lengths=[16],
        dataflows=["traditional", "sequence_blocked"],
        sequence_block=8,
    )

    assert len(report.points) == 2
    assert {point.dataflow for point in report.points} == {"traditional", "sequence_blocked"}
    for point in report.points:
        assert point.workload.linear_macs > 0
        assert point.workload.attention_qk_macs > 0
        assert point.metrics.effective_tops_per_w_2op_per_mac > 0
        assert point.metrics.energy_pj_per_sequence > 0


def test_encoder_cli_writes_json(tmp_path: Path) -> None:
    model_path = tmp_path / "model.yaml"
    hardware_path = tmp_path / "hardware.yaml"
    out_path = tmp_path / "report.json"
    model_path.write_text(
        """
name: tiny-bert
n_layers: 1
d_model: 64
n_heads: 8
n_kv_heads: 8
activation_bits: 8
ffn_type: mlp
d_ff: 256
""",
        encoding="utf-8",
    )
    hardware_path.write_text(
        """
reuse_policy: reread
library: puma_like_v1
soc:
  schedule: layer-pipelined
  attention_cim_units: 2
  attention_cim_mac_lanes_per_unit: 8
analog:
  xbar_size: 128
  num_columns_per_adc: 16
  dac_bits: 1
  adc:
    draft_bits: 8
    residual_bits: 8
""",
        encoding="utf-8",
    )

    rc = main(
        [
            "--model",
            str(model_path),
            "--hardware",
            str(hardware_path),
            "--sequence-lengths",
            "16",
            "--output",
            str(out_path),
        ]
    )
    assert rc == 0
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["points"]
    assert payload["points"][0]["workload"]["model"] == "tiny-bert"
