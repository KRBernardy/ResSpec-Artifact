#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
from huggingface_hub import hf_hub_download

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from selfspec_stats import write_json


def _coerce_str(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _format_instruction_example(*, instruction: str, response: str, system_prompt: str) -> str:
    return (
        f"### System:\n{system_prompt.strip()}\n\n"
        f"### User:\n{instruction.strip()}\n\n"
        f"### Assistant:\n{response.strip()}"
    )


def _extract_dolly_example(record: Dict[str, Any], *, system_prompt: str) -> Tuple[str, str]:
    instruction = _coerce_str(record.get("instruction"))
    context = _coerce_str(record.get("context"))
    response = _coerce_str(record.get("response"))
    if not instruction or not response:
        return "", ""
    if context:
        instruction = f"{instruction}\n\nContext:\n{context}"
    text = _format_instruction_example(
        instruction=instruction,
        response=response,
        system_prompt=system_prompt,
    )
    category = _coerce_str(record.get("category"))
    return text, category


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError(f"Expected object record at {path}:{line_no}")
            records.append(obj)
    if not records:
        raise ValueError(f"No records loaded from {path}")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build train/val parquet files with a text column for instruction/chat finetuning."
    )
    parser.add_argument("--preset", type=str, choices=["dolly"], default="dolly")
    parser.add_argument("--source_path", type=Path, default=None, help="Local dataset file. If omitted, download the default source for the preset.")
    parser.add_argument("--cache_dir", type=Path, default=Path("datasets/instruction_raw"))
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--train_name", type=str, default="train.parquet")
    parser.add_argument("--val_name", type=str, default="validation.parquet")
    parser.add_argument("--meta_name", type=str, default="meta.json")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--val_fraction", type=float, default=0.05)
    parser.add_argument("--limit", type=int, default=0, help="Optional max number of records to keep after shuffle. 0 keeps all.")
    parser.add_argument("--system_prompt", type=str, default="You are a helpful assistant.")
    args = parser.parse_args()

    if not (0.0 < float(args.val_fraction) < 0.5):
        raise ValueError("--val_fraction must be between 0 and 0.5")

    if args.source_path is None:
        if args.preset != "dolly":
            raise ValueError(f"No default download configured for preset: {args.preset}")
        args.cache_dir.mkdir(parents=True, exist_ok=True)
        downloaded = hf_hub_download(
            repo_id="databricks/databricks-dolly-15k",
            filename="databricks-dolly-15k.jsonl",
            repo_type="dataset",
            local_dir=str(args.cache_dir),
        )
        source_path = Path(downloaded)
    else:
        source_path = args.source_path

    records = _load_jsonl(source_path)
    rows: List[Dict[str, Any]] = []
    for idx, record in enumerate(records):
        if args.preset == "dolly":
            text, category = _extract_dolly_example(record, system_prompt=str(args.system_prompt))
        else:
            raise ValueError(f"Unsupported preset: {args.preset}")
        if not text:
            continue
        rows.append(
            {
                "text": text,
                "source_index": idx,
                "category": category,
            }
        )

    if not rows:
        raise ValueError("No usable training rows were built")

    rng = random.Random(int(args.seed))
    rng.shuffle(rows)
    if int(args.limit) > 0:
        rows = rows[: int(args.limit)]

    val_count = max(1, int(round(len(rows) * float(args.val_fraction))))
    val_rows = rows[:val_count]
    train_rows = rows[val_count:]
    if not train_rows:
        raise ValueError("Validation split consumed all rows; increase dataset size or lower --val_fraction")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / args.train_name
    val_path = output_dir / args.val_name
    meta_path = output_dir / args.meta_name

    pd.DataFrame(train_rows).to_parquet(train_path, index=False)
    pd.DataFrame(val_rows).to_parquet(val_path, index=False)

    categories = sorted({row["category"] for row in rows if row["category"]})
    write_json(
        meta_path,
        {
            "preset": args.preset,
            "source_path": str(source_path),
            "train_path": str(train_path),
            "val_path": str(val_path),
            "seed": int(args.seed),
            "system_prompt": str(args.system_prompt),
            "record_count": len(rows),
            "train_count": len(train_rows),
            "val_count": len(val_rows),
            "categories": categories,
        },
    )
    print(train_path)
    print(val_path)
    print(meta_path)


if __name__ == "__main__":
    main()
