#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from selfspec_stats import write_json
from tokenizer import get_tokenizer, resolve_tokenizer_path


def _load_lines(path: Path) -> List[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _token_length(tokenizer, text: str) -> int:
    # Match the dataset runner's BOS-inclusive accounting.
    return len(tokenizer.encode(text)) + 1


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a long-context prompt set by concatenating contiguous lines from an existing prompt-source file."
    )
    parser.add_argument("--source", type=Path, required=True, help="Source .txt file (one line per source fragment).")
    parser.add_argument("--checkpoint_paths", type=Path, nargs="+", required=True, help="Model checkpoints whose tokenizers must all reach --min_tokens.")
    parser.add_argument("--out_txt", type=Path, required=True, help="Output .txt file (one prompt per line).")
    parser.add_argument("--out_meta", type=Path, default=None, help="Optional metadata JSON path.")
    parser.add_argument("--min_tokens", type=int, default=4096, help="Minimum BOS-inclusive token length required for every checkpoint tokenizer.")
    parser.add_argument("--target_count", type=int, default=100, help="Target number of prompts to emit.")
    parser.add_argument(
        "--advance_fraction",
        type=float,
        default=0.5,
        help="Advance start position by this fraction of the consumed source lines after each prompt.",
    )
    args = parser.parse_args()

    if args.min_tokens <= 0:
        raise ValueError("--min_tokens must be > 0")
    if args.target_count <= 0:
        raise ValueError("--target_count must be > 0")
    if not (0.0 < float(args.advance_fraction) <= 1.0):
        raise ValueError("--advance_fraction must be in (0, 1]")
    if not args.source.is_file():
        raise FileNotFoundError(str(args.source))

    lines = _load_lines(args.source)
    if not lines:
        raise ValueError(f"No non-empty lines found in {args.source}")

    tokenizers: Dict[str, object] = {}
    tokenizer_paths: Dict[str, str] = {}
    for checkpoint_path in args.checkpoint_paths:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(str(checkpoint_path))
        tokenizer_path = resolve_tokenizer_path(checkpoint_path.parent)
        if not tokenizer_path.is_file():
            raise FileNotFoundError(str(tokenizer_path))
        tag = checkpoint_path.parent.name
        tokenizers[tag] = get_tokenizer(tokenizer_path, checkpoint_path)
        tokenizer_paths[tag] = str(tokenizer_path)

    prompts: List[str] = []
    prompt_meta: List[dict] = []
    start = 0
    while start < len(lines) and len(prompts) < int(args.target_count):
        pieces: List[str] = []
        end = start
        lengths_by_model: Dict[str, int] = {}
        min_len = 0

        while end < len(lines) and min_len < int(args.min_tokens):
            pieces.append(lines[end])
            text = " ".join(pieces)
            lengths_by_model = {tag: _token_length(tok, text) for tag, tok in tokenizers.items()}
            min_len = min(lengths_by_model.values())
            end += 1

        if min_len < int(args.min_tokens):
            break

        prompt_text = " ".join(pieces)
        consumed_lines = end - start
        prompts.append(prompt_text)
        prompt_meta.append(
            {
                "prompt_index": len(prompts) - 1,
                "source_start_line": start + 1,
                "source_end_line_inclusive": end,
                "consumed_lines": consumed_lines,
                "char_length": len(prompt_text),
                "token_lengths": lengths_by_model,
            }
        )

        advance = max(1, int(round(consumed_lines * float(args.advance_fraction))))
        start += advance

    if not prompts:
        raise ValueError(
            f"Could not build any prompts from {args.source} that reach {args.min_tokens} tokens across all tokenizers."
        )

    args.out_txt.parent.mkdir(parents=True, exist_ok=True)
    args.out_txt.write_text("\n".join(prompts) + "\n", encoding="utf-8")

    out_meta = args.out_meta or args.out_txt.with_suffix(".meta.json")
    write_json(
        out_meta,
        {
            "source": str(args.source),
            "source_line_count": len(lines),
            "checkpoint_paths": [str(path) for path in args.checkpoint_paths],
            "tokenizer_paths": tokenizer_paths,
            "min_tokens": int(args.min_tokens),
            "target_count": int(args.target_count),
            "generated_count": len(prompts),
            "advance_fraction": float(args.advance_fraction),
            "prompts": prompt_meta,
        },
    )

    print(f"Wrote {len(prompts)} prompts to {args.out_txt}")
    print(f"Wrote metadata to {out_meta}")


if __name__ == "__main__":
    main()
