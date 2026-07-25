#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze one seeded draft write-noise realization as a checkpoint."
    )
    parser.add_argument("--simulator-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--noise-std",
        type=float,
        nargs=3,
        metavar=("FFN", "QKV", "OUT"),
        default=(0.1, 0.1, 0.1),
    )
    args = parser.parse_args()

    simulator_root = args.simulator_root.expanduser().resolve()
    checkpoint = args.checkpoint.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not checkpoint.is_file():
        raise SystemExit(f"checkpoint not found: {checkpoint}")
    if output.exists():
        raise SystemExit(f"refusing to overwrite existing output: {output}")

    sys.path.insert(0, str(simulator_root))
    import generate as simulator  # noqa: PLC0415

    model = simulator._load_model(  # noqa: SLF001
        checkpoint, args.device, torch.bfloat16, use_tp=False
    )
    ffn_std, qkv_std, out_std = (float(value) for value in args.noise_std)
    counts = simulator.add_gaussian_noise_to_draft_weights_(
        model,
        per_layer_stds=[(ffn_std, qkv_std, out_std)] * len(model.layers),
        output_std=out_std,
        seed=int(args.seed),
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".partial")
    state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    torch.save(state, temporary)
    os.replace(temporary, output)

    metadata = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_checkpoint": str(checkpoint),
        "source_bytes": checkpoint.stat().st_size,
        "source_sha256": sha256(checkpoint),
        "output_checkpoint": str(output),
        "output_bytes": output.stat().st_size,
        "output_sha256": sha256(output),
        "noise": {
            "distribution": "multiplicative Gaussian write noise",
            "seed": int(args.seed),
            "ffn_std": ffn_std,
            "qkv_std": qkv_std,
            "out_std": out_std,
            "perturbed_parameter_counts": counts,
        },
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": args.device,
            "gpu": torch.cuda.get_device_name(torch.device(args.device)),
            "compute_capability": list(
                torch.cuda.get_device_capability(torch.device(args.device))
            ),
        },
    }
    write_json_atomic(output.with_suffix(output.suffix + ".meta.json"), metadata)
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
