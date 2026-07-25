#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gzip
import json
import random
import ssl
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from selfspec_stats import write_json


ROLE_ALIASES = {
    "assistant": "assistant",
    "gpt": "assistant",
    "bot": "assistant",
    "model": "assistant",
    "chatgpt": "assistant",
    "user": "user",
    "human": "user",
    "prompter": "user",
    "customer": "user",
    "system": "system",
}


def _read_text(path: Path) -> str:
    if path.name.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8").read()
    return path.read_text(encoding="utf-8")


def _load_records(path: Path) -> List[Dict[str, Any]]:
    if path.name.endswith(".jsonl") or path.name.endswith(".jsonl.gz"):
        records: List[Dict[str, Any]] = []
        for idx, line in enumerate(_read_text(path).splitlines(), start=1):
            if not line.strip():
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError(f"Expected object record at {path}:{idx}; got {type(obj)}")
            records.append(obj)
        return records

    if path.name.endswith(".json") or path.name.endswith(".json.gz"):
        payload = json.loads(_read_text(path))
        if isinstance(payload, list):
            if not all(isinstance(x, dict) for x in payload):
                raise ValueError(f"Expected a list of objects in {path}")
            return list(payload)
        if isinstance(payload, dict):
            for key in ("data", "records", "examples", "rows"):
                val = payload.get(key)
                if isinstance(val, list) and all(isinstance(x, dict) for x in val):
                    return list(val)
        raise ValueError(f"Unsupported JSON structure in {path}")

    raise ValueError(f"Unsupported source format: {path}")


def _download_if_needed(*, source_url: str, cache_path: Path) -> Path:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.is_file():
        return cache_path
    print(f"Downloading {source_url} -> {cache_path}")
    ctx = ssl._create_unverified_context()
    with urllib.request.urlopen(source_url, context=ctx, timeout=60) as src, cache_path.open("wb") as dst:
        while True:
            chunk = src.read(1 << 20)
            if not chunk:
                break
            dst.write(chunk)
    return cache_path


def _normalize_role(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return None
    return ROLE_ALIASES.get(value.strip().lower())


def _coerce_str(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _extract_instruction(record: Dict[str, Any], *, instruction_field: str, input_field: Optional[str]) -> str:
    instruction = _coerce_str(record.get(instruction_field))
    extra_input = _coerce_str(record.get(input_field)) if input_field else ""
    if not instruction:
        return ""
    if not extra_input:
        return instruction
    return f"{instruction}\n\nInput:\n{extra_input}"


def _extract_dolly(record: Dict[str, Any]) -> str:
    instruction = _coerce_str(record.get("instruction"))
    context = _coerce_str(record.get("context"))
    if not instruction:
        return ""
    if not context:
        return instruction
    return f"{instruction}\n\nContext:\n{context}"


def _extract_messages_generic(messages: Sequence[Dict[str, Any]]) -> List[Dict[str, str]]:
    normalized: List[Dict[str, str]] = []
    for item in messages:
        if not isinstance(item, dict):
            continue
        role = _normalize_role(item.get("role"))
        content = _coerce_str(item.get("content"))
        if not role and "from" in item:
            role = _normalize_role(item.get("from"))
        if not content and "value" in item:
            content = _coerce_str(item.get("value"))
        if not role or not content:
            continue
        normalized.append({"role": role, "content": content})
    return normalized


def _extract_ultrachat(record: Dict[str, Any]) -> List[Dict[str, str]]:
    messages = record.get("messages")
    if not isinstance(messages, list):
        return []
    return _extract_messages_generic(messages)


def _extract_sharegpt(record: Dict[str, Any]) -> List[Dict[str, str]]:
    messages = record.get("conversations")
    if not isinstance(messages, list):
        return []
    return _extract_messages_generic(messages)


def _extract_mt_bench_first_turn(record: Dict[str, Any]) -> str:
    turns = record.get("turns")
    if not isinstance(turns, list) or not turns:
        return ""
    first = turns[0]
    return _coerce_str(first)


def _trim_to_generation_prefix(messages: Sequence[Dict[str, str]]) -> List[Dict[str, str]]:
    trimmed = list(messages)
    while trimmed and trimmed[-1]["role"] == "assistant":
        trimmed.pop()
    while trimmed and trimmed[-1]["role"] == "system":
        trimmed.pop()
    return trimmed


def _format_chat_markdown(
    messages: Sequence[Dict[str, str]],
    *,
    system_prompt: str,
    assistant_cue: str,
) -> str:
    parts: List[str] = []
    saw_system = False
    for message in messages:
        role = message["role"]
        content = message["content"].strip()
        if not content:
            continue
        if role == "system":
            saw_system = True
            parts.append(f"### System:\n{content}")
        elif role == "user":
            parts.append(f"### User:\n{content}")
        elif role == "assistant":
            parts.append(f"### Assistant:\n{content}")
    if system_prompt and not saw_system:
        parts.insert(0, f"### System:\n{system_prompt.strip()}")
    parts.append(f"### Assistant:\n{assistant_cue}".rstrip())
    return "\n\n".join(parts).strip()


def _format_instruction_markdown(instruction: str, *, system_prompt: str, assistant_cue: str) -> str:
    parts = []
    if system_prompt:
        parts.append(f"### System:\n{system_prompt.strip()}")
    parts.append(f"### User:\n{instruction.strip()}")
    parts.append(f"### Assistant:\n{assistant_cue}".rstrip())
    return "\n\n".join(parts).strip()


def _build_prompt(
    record: Dict[str, Any],
    *,
    preset: str,
    style: str,
    system_prompt: str,
    assistant_cue: str,
    instruction_field: str,
    input_field: Optional[str],
) -> str:
    if preset == "dolly":
        instruction = _extract_dolly(record)
        if not instruction:
            return ""
        return _format_instruction_markdown(instruction, system_prompt=system_prompt, assistant_cue=assistant_cue)

    if preset == "alpaca":
        instruction = _extract_instruction(record, instruction_field="instruction", input_field="input")
        if not instruction:
            return ""
        return _format_instruction_markdown(instruction, system_prompt=system_prompt, assistant_cue=assistant_cue)

    if preset == "generic_instruction":
        instruction = _extract_instruction(record, instruction_field=instruction_field, input_field=input_field)
        if not instruction:
            return ""
        return _format_instruction_markdown(instruction, system_prompt=system_prompt, assistant_cue=assistant_cue)

    if preset == "ultrachat":
        messages = _trim_to_generation_prefix(_extract_ultrachat(record))
        if not messages:
            return ""
        return _format_chat_markdown(messages, system_prompt=system_prompt, assistant_cue=assistant_cue)

    if preset == "sharegpt":
        messages = _trim_to_generation_prefix(_extract_sharegpt(record))
        if not messages:
            return ""
        return _format_chat_markdown(messages, system_prompt=system_prompt, assistant_cue=assistant_cue)

    if preset == "mt_bench":
        first_turn = _extract_mt_bench_first_turn(record)
        if not first_turn:
            return ""
        return _format_instruction_markdown(first_turn, system_prompt=system_prompt, assistant_cue=assistant_cue)

    if preset == "generic_messages":
        raw_messages = record.get("messages")
        if not isinstance(raw_messages, list):
            return ""
        messages = _trim_to_generation_prefix(_extract_messages_generic(raw_messages))
        if not messages:
            return ""
        return _format_chat_markdown(messages, system_prompt=system_prompt, assistant_cue=assistant_cue)

    raise ValueError(f"Unsupported preset: {preset}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a chat/instruction prompt set in JSONL format for speculative decoding sweeps."
    )
    parser.add_argument(
        "--preset",
        type=str,
        choices=["dolly", "alpaca", "ultrachat", "sharegpt", "mt_bench", "generic_instruction", "generic_messages"],
        required=True,
    )
    parser.add_argument("--source", type=Path, default=None, help="Local source file (.json/.jsonl/.jsonl.gz).")
    parser.add_argument("--source_url", type=str, default=None, help="Optional URL to download the source file from.")
    parser.add_argument("--cache_path", type=Path, default=None, help="Local cache file used with --source_url.")
    parser.add_argument("--out_jsonl", type=Path, required=True, help="Output JSONL file with field `prompt`.")
    parser.add_argument("--out_meta", type=Path, default=None, help="Optional metadata JSON path.")
    parser.add_argument("--limit", type=int, default=300, help="Maximum prompts to emit after filtering.")
    parser.add_argument("--shuffle", action="store_true", help="Shuffle records before truncating to --limit.")
    parser.add_argument("--seed", type=int, default=1234, help="Shuffle seed.")
    parser.add_argument("--dedupe", action="store_true", help="Deduplicate exact prompt text.")
    parser.add_argument("--system_prompt", type=str, default="You are a helpful assistant.")
    parser.add_argument("--assistant_cue", type=str, default="")
    parser.add_argument("--instruction_field", type=str, default="instruction")
    parser.add_argument("--input_field", type=str, default="input")
    args = parser.parse_args()

    if args.source is None and args.source_url is None:
        raise ValueError("Provide either --source or --source_url.")
    if args.source is not None and args.source_url is not None:
        raise ValueError("Provide only one of --source or --source_url.")
    if int(args.limit) <= 0:
        raise ValueError("--limit must be > 0")

    source_path = args.source
    if source_path is None:
        cache_path = args.cache_path
        if cache_path is None:
            url_tail = args.source_url.rsplit("/", 1)[-1] or "dataset.jsonl"
            cache_path = Path("out/instruction_workloads/raw") / url_tail
        source_path = _download_if_needed(source_url=str(args.source_url), cache_path=cache_path)

    records = _load_records(source_path)
    if args.shuffle:
        rng = random.Random(int(args.seed))
        rng.shuffle(records)

    prompts: List[Dict[str, Any]] = []
    seen: set[str] = set()
    skipped = 0
    for idx, record in enumerate(records):
        prompt = _build_prompt(
            record,
            preset=str(args.preset),
            style="chat_markdown",
            system_prompt=str(args.system_prompt),
            assistant_cue=str(args.assistant_cue),
            instruction_field=str(args.instruction_field),
            input_field=str(args.input_field) if args.input_field else None,
        ).strip()
        if not prompt:
            skipped += 1
            continue
        if args.dedupe:
            if prompt in seen:
                continue
            seen.add(prompt)
        prompts.append(
            {
                "prompt": prompt,
                "source_index": idx,
                "preset": str(args.preset),
                "question_id": record.get("question_id"),
                "category": record.get("category"),
            }
        )
        if len(prompts) >= int(args.limit):
            break

    if not prompts:
        raise ValueError(f"No prompts could be built from {source_path}")

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_jsonl.open("w", encoding="utf-8") as f:
        for item in prompts:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    out_meta = args.out_meta or args.out_jsonl.with_suffix(".meta.json")
    write_json(
        out_meta,
        {
            "preset": str(args.preset),
            "source": str(source_path),
            "source_url": None if args.source_url is None else str(args.source_url),
            "count": len(prompts),
            "limit": int(args.limit),
            "shuffle": bool(args.shuffle),
            "seed": int(args.seed),
            "dedupe": bool(args.dedupe),
            "system_prompt": str(args.system_prompt),
            "assistant_cue": str(args.assistant_cue),
            "skipped_records": int(skipped),
            "instruction_field": str(args.instruction_field),
            "input_field": None if args.input_field is None else str(args.input_field),
            "out_jsonl": str(args.out_jsonl),
        },
    )

    print(f"Wrote {len(prompts)} prompts to {args.out_jsonl}")
    print(f"Wrote metadata to {out_meta}")


if __name__ == "__main__":
    main()
