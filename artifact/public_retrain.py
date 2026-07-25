#!/usr/bin/env python3
"""Rebuild a noise-aware Qwen3-1.7B checkpoint from pinned public inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ARTIFACT = Path(__file__).resolve().parent
ROOT = ARTIFACT.parent
SIMULATOR = ARTIFACT / "src" / "selfspec-gpt"

MODEL_ID = "Qwen/Qwen3-1.7B"
MODEL_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
MODEL_CHECKPOINT_SHA256 = (
    "258af4b37cc2e9949b06c2904045b8dfc08431a9669d292b3325c6b3bd5dc362"
)
DATASET_ID = "Salesforce/wikitext"
DATASET_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
DATASET_FILES = {
    "wikitext-103-raw-v1/train-00000-of-00002.parquet": (
        "74da360f23826045b3e6ac6375411fdb15f003030aa74f2596ed08b857cb9212"
    ),
    "wikitext-103-raw-v1/train-00001-of-00002.parquet": (
        "ba090ac30dbf5461e8dcbdd1a1b8e6f3cf9c2c756d64f0c1220450acd514f720"
    ),
    "wikitext-103-raw-v1/validation-00000-of-00001.parquet": (
        "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c"
    ),
}
MODEL_ALLOW_PATTERNS = (
    ".gitattributes",
    "LICENSE",
    "README.md",
    "config.json",
    "generation_config.json",
    "merges.txt",
    "model-*.safetensors",
    "model.safetensors.index.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)


class RetrainError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(command: list[str], *, cwd: Path) -> None:
    print(f"+ {shlex.join(command)}", flush=True)
    completed = subprocess.run(command, cwd=cwd, check=False)
    if completed.returncode:
        raise RetrainError(
            f"command exited {completed.returncode}: {shlex.join(command)}"
        )


def default_device() -> str:
    first = os.environ.get("RESSPEC_GPUS", "0").split(",", maxsplit=1)[0].strip()
    if not first:
        first = "0"
    return first if first.startswith("cuda:") else f"cuda:{first}"


def paths(training_root: Path, max_steps: int) -> dict[str, Path]:
    model_dir = training_root / "checkpoints" / "Qwen" / "Qwen3-1.7B"
    dataset_dir = training_root / "datasets" / "Salesforce__wikitext"
    output = model_dir / f"model_public_wikitext_noise_ft_step{max_steps}.pth"
    frozen = model_dir / (
        f"model_public_wikitext_noise_ft_step{max_steps}_"
        "frozen_noise_seed1234_local.pth"
    )
    return {
        "model_dir": model_dir,
        "dataset_dir": dataset_dir,
        "base_checkpoint": model_dir / "model.pth",
        "output_checkpoint": output,
        "frozen_checkpoint": frozen,
        "save_dir": training_root / "training" / f"qwen3_1p7b_step{max_steps}",
        "provenance": training_root / "public-retrain-provenance.json",
    }


def build_commands(
    *,
    training_root: Path,
    device: str,
    max_steps: int,
    python: str,
) -> dict[str, list[str]]:
    item = paths(training_root, max_steps)
    train = item["dataset_dir"] / "wikitext-103-raw-v1"
    finetune = [
        python,
        str(SIMULATOR / "scripts" / "finetune_noise_wikitext.py"),
        "--checkpoint_path",
        str(item["base_checkpoint"]),
        "--output_path",
        str(item["output_checkpoint"]),
        "--device",
        device,
        "--attention_backend",
        "sdpa",
        "--seed",
        "1234",
        "--train_parquet",
        str(train / "train-00000-of-00002.parquet"),
        str(train / "train-00001-of-00002.parquet"),
        "--val_parquet",
        str(train / "validation-00000-of-00001.parquet"),
        "--seq_len",
        "128",
        "--batch_size",
        "1",
        "--grad_accum_steps",
        "1",
        "--max_steps",
        str(max_steps),
        "--eval_interval",
        "25",
        "--eval_steps",
        "20",
        "--lr",
        "2e-5",
        "--warmup_steps",
        "20",
        "--weight_decay",
        "0.01",
        "--max_grad_norm",
        "1.0",
        "--noisy_ce_weight",
        "1.0",
        "--consistency_weight",
        "0.0",
        "--distill_kl_weight",
        "0.0",
        "--write_noise_std",
        "0.1",
        "0.1",
        "0.1",
        "--read_noise_std",
        "0.0",
        "--prob_clean",
        "0.0",
        "--prob_write",
        "1.0",
        "--prob_read",
        "0.0",
        "--prob_both",
        "0.0",
        "--save_interval",
        "100",
        "--save_dir",
        str(item["save_dir"]),
    ]
    freeze = [
        python,
        str(ARTIFACT / "experiments" / "freeze_draft_noise.py"),
        "--simulator-root",
        str(SIMULATOR),
        "--checkpoint",
        str(item["output_checkpoint"]),
        "--output",
        str(item["frozen_checkpoint"]),
        "--device",
        device,
        "--seed",
        "1234",
        "--noise-std",
        "0.1",
        "0.1",
        "0.1",
    ]
    convert = [
        python,
        str(SIMULATOR / "scripts" / "convert_hf_checkpoint.py"),
        "--checkpoint_dir",
        str(item["model_dir"]),
    ]
    return {"convert": convert, "finetune": finetune, "freeze": freeze}


def download_inputs(item: dict[str, Path]) -> None:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RetrainError(
            "huggingface_hub is unavailable; run through ./artifact/run.sh retrain"
        ) from exc

    snapshot_download(
        MODEL_ID,
        revision=MODEL_REVISION,
        local_dir=item["model_dir"],
        allow_patterns=list(MODEL_ALLOW_PATTERNS),
    )
    snapshot_download(
        DATASET_ID,
        repo_type="dataset",
        revision=DATASET_REVISION,
        local_dir=item["dataset_dir"],
        allow_patterns=list(DATASET_FILES),
    )


def verify_dataset(dataset_dir: Path) -> dict[str, str]:
    verified = {}
    for relative, expected in DATASET_FILES.items():
        path = dataset_dir / relative
        if not path.is_file():
            raise RetrainError(f"downloaded dataset file is missing: {path}")
        actual = sha256(path)
        if actual != expected:
            raise RetrainError(
                f"dataset checksum mismatch for {relative}: "
                f"expected {expected}, found {actual}"
            )
        verified[relative] = actual
    return verified


def write_provenance(
    *,
    item: dict[str, Path],
    commands: dict[str, list[str]],
    dataset_hashes: dict[str, str],
    max_steps: int,
    device: str,
    frozen: bool,
) -> None:
    outputs = {}
    for name in ("base_checkpoint", "output_checkpoint", "frozen_checkpoint"):
        path = item[name]
        if path.is_file():
            outputs[name] = {
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
    payload: dict[str, Any] = {
        "schema_version": 1,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "purpose": (
            "Optional training-provenance experiment from public inputs; "
            "not the archived evaluated checkpoint used for paper-result gates."
        ),
        "model": {"repo_id": MODEL_ID, "revision": MODEL_REVISION},
        "dataset": {
            "repo_id": DATASET_ID,
            "revision": DATASET_REVISION,
            "files": dataset_hashes,
        },
        "recipe": {
            "max_steps": max_steps,
            "seed": 1234,
            "device": device,
            "commands": commands,
        },
        "frozen_local_noise_realization": frozen,
        "outputs": outputs,
    }
    item["provenance"].parent.mkdir(parents=True, exist_ok=True)
    item["provenance"].write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", choices=("retrain",), default="retrain")
    parser.add_argument(
        "--training-root",
        type=Path,
        default=ROOT / "artifact-training" / "qwen3-1.7b-public",
    )
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--skip-freeze", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.max_steps < 1:
        raise RetrainError("--max-steps must be positive")
    training_root = args.training_root.expanduser().resolve()
    item = paths(training_root, args.max_steps)
    commands = build_commands(
        training_root=training_root,
        device=args.device,
        max_steps=args.max_steps,
        python=sys.executable,
    )
    plan = {
        "model": {"repo_id": MODEL_ID, "revision": MODEL_REVISION},
        "dataset": {"repo_id": DATASET_ID, "revision": DATASET_REVISION},
        "training_root": str(training_root),
        "commands": commands,
        "warning": (
            "This optional public-input rebuild is not expected to be byte-identical "
            "to the archived paper checkpoint across GPU architectures."
        ),
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0

    training_root.mkdir(parents=True, exist_ok=True)
    download_inputs(item)
    dataset_hashes = verify_dataset(item["dataset_dir"])
    if args.download_only:
        print(f"Downloaded and verified public inputs under {training_root}")
        return 0

    base = item["base_checkpoint"]
    if not base.is_file():
        run(commands["convert"], cwd=SIMULATOR)
    actual_base_hash = sha256(base)
    if actual_base_hash != MODEL_CHECKPOINT_SHA256:
        raise RetrainError(
            "converted base checkpoint checksum mismatch: "
            f"expected {MODEL_CHECKPOINT_SHA256}, found {actual_base_hash}"
        )
    if item["output_checkpoint"].exists():
        raise RetrainError(
            f"refusing to overwrite existing output: {item['output_checkpoint']}"
        )
    run(commands["finetune"], cwd=SIMULATOR)

    frozen = False
    if not args.skip_freeze:
        if item["frozen_checkpoint"].exists():
            raise RetrainError(
                f"refusing to overwrite existing output: {item['frozen_checkpoint']}"
            )
        run(commands["freeze"], cwd=ROOT)
        frozen = True

    write_provenance(
        item=item,
        commands=commands,
        dataset_hashes=dataset_hashes,
        max_steps=args.max_steps,
        device=args.device,
        frozen=frozen,
    )
    print(f"Public-input retraining complete: {item['provenance']}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RetrainError as exc:
        print(f"retrain error: {exc}", file=sys.stderr)
        raise SystemExit(2)
