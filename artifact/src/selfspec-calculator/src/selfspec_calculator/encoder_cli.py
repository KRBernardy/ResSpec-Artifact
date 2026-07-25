from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import HardwareConfig, ModelConfig
from .encoder import EncoderDataflow, build_encoder_report, write_report_outputs


def _existing_path(value: str) -> Path:
    path = Path(value)
    if not path.exists():
        raise argparse.ArgumentTypeError(f"File not found: {value}")
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ppa-encoder", add_help=True)
    parser.add_argument("--model", required=True, type=_existing_path, help="Path to encoder model YAML")
    parser.add_argument("--hardware", required=True, type=_existing_path, help="Path to hardware YAML")
    parser.add_argument(
        "--sequence-lengths",
        nargs="+",
        required=True,
        type=int,
        help="One or more encoder sequence lengths, e.g. 384 512",
    )
    parser.add_argument(
        "--dataflows",
        nargs="+",
        choices=["traditional", "sequence_blocked"],
        default=["traditional", "sequence_blocked"],
        help="Encoder dataflows to evaluate",
    )
    parser.add_argument(
        "--sequence-block",
        type=int,
        default=64,
        help="Sequence block size for sequence_blocked dataflow (default: 64)",
    )
    parser.add_argument("--output", type=Path, default=None, help="Write report JSON to this path")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Write JSON/CSV/Markdown outputs to this directory",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        model = ModelConfig.from_yaml(args.model)
        hardware = HardwareConfig.from_yaml(args.hardware)
        report = build_encoder_report(
            model=model,
            hardware=hardware,
            sequence_lengths=args.sequence_lengths,
            dataflows=list(args.dataflows),  # type: ignore[arg-type]
            sequence_block=args.sequence_block,
            paths={
                "model": str(args.model),
                "hardware": str(args.hardware),
            },
        )
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.output_dir is not None:
        write_report_outputs(report, args.output_dir)
        print(f"wrote encoder outputs to {args.output_dir}")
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
