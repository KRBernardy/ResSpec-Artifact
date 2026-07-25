#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import List, Optional, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import generate as g
from model import set_attention_backend, set_read_noise_std
from tokenizer import get_tokenizer, resolve_tokenizer_path


DEFAULT_CUDA_DEVICE = (
    "cuda:1"
    if torch.cuda.is_available() and torch.cuda.device_count() > 1
    else ("cuda:0" if torch.cuda.is_available() else "cpu")
)


def _parse_prompt(value: str):
    try:
        return int(value)
    except ValueError:
        return value


def _nvidia_smi_id_from_device(device: str) -> Optional[str]:
    if not device.startswith("cuda:"):
        return None
    try:
        logical_index = int(device.split(":", 1)[1])
    except (IndexError, ValueError):
        return None
    properties = torch.cuda.get_device_properties(logical_index)
    uuid = getattr(properties, "uuid", None)
    if uuid:
        if isinstance(uuid, bytes):
            uuid = uuid.decode("ascii")
        return str(uuid)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        devices = [value.strip() for value in visible.split(",") if value.strip()]
        if logical_index >= len(devices):
            raise RuntimeError(
                f"logical {device} is not present in CUDA_VISIBLE_DEVICES={visible!r}"
            )
        return devices[logical_index]
    return str(logical_index)


def _query_gpu_power_watts(gpu_id: str) -> float:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--id={}".format(gpu_id),
            "--query-gpu=power.draw",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    first = out.splitlines()[0].strip()
    return float(first)


class PowerSampler:
    def __init__(self, gpu_id: str, interval_s: float) -> None:
        self.gpu_id = str(gpu_id)
        self.interval_s = float(interval_s)
        self.samples: List[Tuple[float, float]] = []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._stop.clear()

        def _worker() -> None:
            while not self._stop.is_set():
                t = time.perf_counter()
                try:
                    power = _query_gpu_power_watts(self.gpu_id)
                    self.samples.append((t, power))
                except Exception:
                    pass
                self._stop.wait(self.interval_s)

        self._thread = threading.Thread(target=_worker, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, 2.0 * self.interval_s))

    def mean_power_watts(self) -> Optional[float]:
        if not self.samples:
            return None
        return float(sum(p for _, p in self.samples) / len(self.samples))


def _run_one(
    model: g.Transformer,
    encoded_prompt: torch.Tensor,
    prompt_length: int,
    *,
    max_new_tokens: int,
    top_k: int,
    temperature: float,
    device: str,
    power_interval_s: float,
) -> dict:
    gpu_id = _nvidia_smi_id_from_device(device)
    sampler = None if gpu_id is None else PowerSampler(gpu_id, power_interval_s)

    g.device_sync([device])
    if sampler is not None:
        sampler.start()
    t0 = time.perf_counter()
    seq, _ = g.generate(
        model,
        encoded_prompt,
        max_new_tokens,
        batch_size=1,
        draft_model=None,
        speculate_k=5,
        interactive=False,
        callback=lambda _: None,
        temperature=temperature,
        top_k=top_k,
    )
    g.device_sync([device])
    elapsed = time.perf_counter() - t0
    if sampler is not None:
        sampler.stop()

    tokens_generated = int(seq.size(-1) - prompt_length)
    tok_per_s = float(tokens_generated / max(elapsed, 1e-9))
    mean_power = None if sampler is None else sampler.mean_power_watts()
    if mean_power is None:
        energy_j = None
        tok_per_j = None
    else:
        energy_j = float(mean_power * elapsed)
        tok_per_j = float(tokens_generated / max(energy_j, 1e-9))

    return {
        "elapsed_s": float(elapsed),
        "tokens_generated": int(tokens_generated),
        "tokens_per_sec": tok_per_s,
        "mean_power_watts": mean_power,
        "energy_joules": energy_j,
        "tokens_per_joule": tok_per_j,
        "num_power_samples": 0 if sampler is None else len(sampler.samples),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark target-only GPU baseline throughput and approximate energy efficiency.")
    parser.add_argument("--checkpoint_path", type=Path, required=True, help="Model checkpoint (.pth).")
    parser.add_argument("--device", type=str, default=DEFAULT_CUDA_DEVICE, help="Device to benchmark on.")
    parser.add_argument("--prompt", type=str, default="64", help="Prompt text or integer synthetic prompt length.")
    parser.add_argument("--max_new_tokens", type=int, default=32, help="Generated tokens per sample.")
    parser.add_argument("--num_samples", type=int, default=10, help="Timed benchmark samples.")
    parser.add_argument("--top_k", type=int, default=200, help="Top-k sampling.")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature.")
    parser.add_argument("--attention_backend", type=str, choices=["flex", "sdpa"], default="flex")
    parser.add_argument("--read_noise_std", type=float, default=0.0, help="Relative read-noise std.")
    parser.add_argument("--power_sample_interval_s", type=float, default=0.1, help="GPU power polling interval in seconds.")
    parser.add_argument("--out_json", type=Path, default=None, help="Optional output JSON path.")
    args = parser.parse_args()

    checkpoint_path = args.checkpoint_path
    if not checkpoint_path.is_file():
        raise FileNotFoundError(str(checkpoint_path))

    tokenizer_path = resolve_tokenizer_path(checkpoint_path.parent)
    if not tokenizer_path.is_file():
        raise FileNotFoundError(str(tokenizer_path))

    set_attention_backend(args.attention_backend)
    set_read_noise_std(float(args.read_noise_std))

    model = g._load_model(checkpoint_path, args.device, torch.bfloat16, use_tp=False, int8_act_quant=False)
    tokenizer = get_tokenizer(tokenizer_path, checkpoint_path)
    prompt = _parse_prompt(args.prompt)
    if isinstance(prompt, int):
        encoded = torch.randint(0, 1024, (prompt,), device=args.device, dtype=torch.int64)
    else:
        encoded = g.encode_tokens(tokenizer, prompt, bos=True, device=args.device)
    prompt_length = int(encoded.size(-1))

    # Warmup so model load / autotuning does not contaminate the timed samples.
    _run_one(
        model,
        encoded,
        prompt_length,
        max_new_tokens=int(args.max_new_tokens),
        top_k=int(args.top_k),
        temperature=float(args.temperature),
        device=args.device,
        power_interval_s=float(args.power_sample_interval_s),
    )

    runs = []
    for _ in range(int(args.num_samples)):
        runs.append(
            _run_one(
                model,
                encoded,
                prompt_length,
                max_new_tokens=int(args.max_new_tokens),
                top_k=int(args.top_k),
                temperature=float(args.temperature),
                device=args.device,
                power_interval_s=float(args.power_sample_interval_s),
            )
        )

    tok_s_vals = [float(r["tokens_per_sec"]) for r in runs]
    tok_j_vals = [float(r["tokens_per_joule"]) for r in runs if r["tokens_per_joule"] is not None]
    power_vals = [float(r["mean_power_watts"]) for r in runs if r["mean_power_watts"] is not None]
    if len(tok_j_vals) != len(runs) or any(int(r["num_power_samples"]) <= 0 for r in runs):
        raise RuntimeError(
            "nvidia-smi returned no usable power samples for one or more timed runs; "
            "verify power.draw permissions and GPU visibility"
        )

    result = {
        "checkpoint_path": str(checkpoint_path),
        "device": str(args.device),
        "nvidia_smi_device": _nvidia_smi_id_from_device(args.device),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "prompt": {"value": prompt if isinstance(prompt, str) else None, "synthetic_length": prompt if isinstance(prompt, int) else None},
        "prompt_length": int(prompt_length),
        "max_new_tokens": int(args.max_new_tokens),
        "num_samples": int(args.num_samples),
        "attention_backend": str(args.attention_backend),
        "read_noise_std": float(args.read_noise_std),
        "power_sample_interval_s": float(args.power_sample_interval_s),
        "runs": runs,
        "summary": {
            "tokens_per_sec_mean": float(statistics.mean(tok_s_vals)),
            "tokens_per_sec_stdev": float(statistics.pstdev(tok_s_vals)) if len(tok_s_vals) > 1 else 0.0,
            "tokens_per_joule_mean": float(statistics.mean(tok_j_vals)) if tok_j_vals else None,
            "tokens_per_joule_stdev": float(statistics.pstdev(tok_j_vals)) if len(tok_j_vals) > 1 else 0.0,
            "mean_power_watts_mean": float(statistics.mean(power_vals)) if power_vals else None,
        },
    }

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        partial = args.out_json.with_name(args.out_json.name + ".partial")
        with partial.open("w") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
        partial.replace(args.out_json)

    print(f"checkpoint={checkpoint_path}")
    print(f"device={args.device}")
    print(f"prompt_length={prompt_length}")
    print(f"max_new_tokens={args.max_new_tokens}")
    print(f"num_samples={args.num_samples}")
    print(f"target_only_tok_per_s={result['summary']['tokens_per_sec_mean']:.4f}")
    if result["summary"]["tokens_per_joule_mean"] is not None:
        print(f"target_only_tok_per_j={result['summary']['tokens_per_joule_mean']:.6f}")
    if result["summary"]["mean_power_watts_mean"] is not None:
        print(f"mean_power_w={result['summary']['mean_power_watts_mean']:.4f}")
    if args.out_json is not None:
        print(f"wrote_json={args.out_json}")


if __name__ == "__main__":
    main()
