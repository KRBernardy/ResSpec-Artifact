from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import ModelConfig
from .xformer_replica import bert_preset, build_xformer_replica_report, write_report_outputs


def _existing_path(value: str) -> Path:
    path = Path(value)
    if not path.exists():
        raise argparse.ArgumentTypeError(f"File not found: {value}")
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ppa-xformer-replica", add_help=True)
    parser.add_argument("--workload", choices=["encoder", "decoder"], required=True)
    model_group = parser.add_mutually_exclusive_group(required=True)
    model_group.add_argument("--model", type=_existing_path, help="Path to a model YAML")
    model_group.add_argument("--model-preset", choices=["bert-base", "bert-large"])
    parser.add_argument(
        "--sequence-lengths",
        nargs="+",
        type=int,
        default=None,
        help="Encoder sequence lengths",
    )
    parser.add_argument(
        "--context-lengths",
        nargs="+",
        type=int,
        default=None,
        help="Decoder context lengths",
    )
    parser.add_argument("--decode-tokens", type=int, default=1)
    parser.add_argument(
        "--dataflows",
        nargs="+",
        choices=["traditional", "sequence_blocked"],
        default=["sequence_blocked"],
    )
    parser.add_argument("--sequence-block", type=int, default=64)
    parser.add_argument(
        "--calibration",
        choices=["table_iv_bert_base_l512"],
        default="table_iv_bert_base_l512",
    )
    parser.add_argument(
        "--decoder-mode",
        choices=["stage_level", "effective_tops"],
        default="stage_level",
        help="Decoder timing mode. stage_level is the real X-Former decoder extension; effective_tops is a sanity bound.",
    )
    parser.add_argument(
        "--kv-policy",
        choices=["stream_per_layer", "resident_per_layer_sram"],
        default="stream_per_layer",
        help="Decoder KV policy for stage-level timing.",
    )
    parser.add_argument("--output", type=Path, default=None, help="Write JSON report to this path")
    parser.add_argument("--output-dir", type=Path, default=None, help="Write JSON/CSV/Markdown outputs")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        model = ModelConfig.from_yaml(args.model) if args.model is not None else bert_preset(args.model_preset)
        report = build_xformer_replica_report(
            model=model,
            workload=args.workload,
            dataflows=list(args.dataflows),
            sequence_lengths=args.sequence_lengths,
            sequence_block=args.sequence_block,
            context_lengths=args.context_lengths,
            decode_tokens=args.decode_tokens,
            calibration=args.calibration,
            decoder_mode=args.decoder_mode,
            kv_policy=args.kv_policy,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.output_dir is not None:
        write_report_outputs(report, args.output_dir)
        print(f"wrote X-Former replica outputs to {args.output_dir}")
        print(f"summary table: {args.output_dir / 'summary.md'}")
        return 0

    text = json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True)
    if args.output is None:
        print(text)
        return 0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
