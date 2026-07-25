#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import generate as g
from model import set_attention_backend, set_attention_compute_quant_bits, set_read_noise_std
from tokenizer import get_tokenizer, resolve_tokenizer_path
from quantize import (
    reset_post_matmul_output_quant_state,
    set_post_matmul_output_quant_bits,
    set_post_matmul_output_quant_clip_scale,
    set_post_matmul_output_quant_psum_mode,
    set_post_matmul_output_quant_stochastic_mode,
)

DEFAULT_CUDA_DEVICE = (
    "cuda:1"
    if torch.cuda.is_available() and torch.cuda.device_count() > 1
    else ("cuda:0" if torch.cuda.is_available() else "cpu")
)


def _coerce_write_noise_stds(values: Sequence[float]) -> Dict[str, float]:
    vals = [float(v) for v in values]
    if len(vals) == 1:
        ffn = qkv = out = vals[0]
    elif len(vals) == 3:
        ffn, qkv, out = vals
    else:
        raise ValueError("--write_noise_std must have 1 or 3 values (FFN QKV OUT)")
    if ffn < 0 or qkv < 0 or out < 0:
        raise ValueError("--write_noise_std values must be >= 0")
    return {"ffn": float(ffn), "qkv": float(qkv), "out": float(out)}


def _iter_parquet_text(paths: Sequence[Path], *, text_key: str, batch_rows: int = 2048) -> Iterator[str]:
    for path in paths:
        pf = pq.ParquetFile(str(path))
        for batch in pf.iter_batches(columns=[text_key], batch_size=batch_rows):
            texts = batch.column(0).to_pylist()
            for text in texts:
                if not isinstance(text, str):
                    continue
                s = text.strip()
                if s:
                    yield s


class ParquetTokenStream:
    def __init__(
        self,
        *,
        parquet_paths: Sequence[Path],
        tokenizer,
        text_key: str = "text",
        add_bos: bool = False,
        add_eos: bool = True,
    ) -> None:
        if len(parquet_paths) == 0:
            raise ValueError("No parquet files provided")
        self.parquet_paths = [Path(p) for p in parquet_paths]
        self.tokenizer = tokenizer
        self.text_key = text_key
        self.add_bos = bool(add_bos)
        self.add_eos = bool(add_eos)
        self.bos_id = int(tokenizer.bos_id())
        self.eos_id = int(tokenizer.eos_id())
        self._buffer: deque[int] = deque()
        self._reset_iter()

    def _reset_iter(self) -> None:
        self._iter = _iter_parquet_text(self.parquet_paths, text_key=self.text_key)

    def reset(self) -> None:
        self._buffer.clear()
        self._reset_iter()

    def _append_encoded(self, text: str) -> None:
        ids = self.tokenizer.encode(text)
        if len(ids) == 0:
            return
        if self.add_bos:
            self._buffer.append(self.bos_id)
        self._buffer.extend(int(t) for t in ids)
        if self.add_eos and self.eos_id >= 0:
            self._buffer.append(self.eos_id)

    def _fill(self, min_tokens: int) -> None:
        while len(self._buffer) < int(min_tokens):
            try:
                text = next(self._iter)
            except StopIteration:
                self._reset_iter()
                text = next(self._iter)
            self._append_encoded(text)

    def next_tokens(self, n_tokens: int) -> List[int]:
        n_tokens = int(n_tokens)
        self._fill(n_tokens)
        out = [self._buffer.popleft() for _ in range(n_tokens)]
        return out

    def next_batch(self, *, batch_size: int, seq_len: int, device: str) -> Tuple[torch.Tensor, torch.Tensor]:
        n = int(batch_size) * (int(seq_len) + 1)
        toks = self.next_tokens(n)
        x = torch.tensor(toks, dtype=torch.long, device=device).view(batch_size, seq_len + 1)
        return x[:, :seq_len], x[:, 1:]


def _bucket_for_param(name: str) -> Optional[str]:
    if name == "output.weight":
        return "out"
    if name.endswith("feed_forward.w1.weight") or name.endswith("feed_forward.w2.weight") or name.endswith("feed_forward.w3.weight"):
        return "ffn"
    if name.endswith("attention.wqkv.weight"):
        return "qkv"
    if name.endswith("attention.wo.weight"):
        return "out"
    return None


def _layer_index_for_param(name: str) -> Optional[int]:
    if not name.startswith("layers."):
        return None
    rest = name[len("layers.") :]
    idx_str, _, _ = rest.partition(".")
    if idx_str.isdigit():
        return int(idx_str)
    return None


def _collect_write_noise_params(
    model: torch.nn.Module,
    *,
    trainable_only: bool = False,
) -> Dict[str, List[torch.nn.Parameter]]:
    groups: Dict[str, List[torch.nn.Parameter]] = {"ffn": [], "qkv": [], "out": []}
    for name, param in model.named_parameters():
        if trainable_only and (not param.requires_grad):
            continue
        if not param.is_floating_point():
            continue
        bucket = _bucket_for_param(name)
        if bucket is None:
            continue
        groups[bucket].append(param)
    return groups


def _set_trainable_params_(
    model: torch.nn.Module,
    *,
    train_buckets: Optional[Sequence[str]],
    train_last_n_layers: int,
) -> Dict[str, int]:
    active_restriction = (train_buckets is not None and len(train_buckets) > 0) or int(train_last_n_layers) > 0
    bucket_set = None if not train_buckets else {str(x) for x in train_buckets}
    n_layers = len(getattr(model, "layers", []))
    min_layer_idx = max(0, n_layers - int(train_last_n_layers)) if int(train_last_n_layers) > 0 else 0

    stats = {
        "trainable_tensors": 0,
        "frozen_tensors": 0,
        "trainable_params": 0,
        "frozen_params": 0,
    }

    for name, param in model.named_parameters():
        allow = True
        if active_restriction:
            allow = False
            bucket = _bucket_for_param(name)
            if bucket is not None and (bucket_set is None or bucket in bucket_set):
                layer_idx = _layer_index_for_param(name)
                if layer_idx is None or layer_idx >= min_layer_idx:
                    allow = True
        param.requires_grad_(allow)
        if allow:
            stats["trainable_tensors"] += 1
            stats["trainable_params"] += int(param.numel())
        else:
            stats["frozen_tensors"] += 1
            stats["frozen_params"] += int(param.numel())
    return stats


def _collect_cuda_indices(param_groups: Dict[str, Sequence[torch.nn.Parameter]]) -> List[int]:
    idx: set[int] = set()
    for params in param_groups.values():
        for p in params:
            if p.device.type == "cuda" and p.device.index is not None:
                idx.add(int(p.device.index))
    return sorted(idx)


@torch.no_grad()
def _apply_write_noise_(
    *,
    param_groups: Dict[str, Sequence[torch.nn.Parameter]],
    stds: Dict[str, float],
    seed: int,
    add: bool,
) -> None:
    if all(float(stds[k]) <= 0 for k in ("ffn", "qkv", "out")):
        return

    cuda_indices = _collect_cuda_indices(param_groups)
    with torch.random.fork_rng(devices=cuda_indices):
        torch.manual_seed(int(seed))
        for bucket in ("ffn", "qkv", "out"):
            std = float(stds[bucket])
            if std <= 0:
                continue
            for p in param_groups[bucket]:
                # Relative write noise with exact undo:
                # add=True:  p <- p * (1 + eps),  eps ~ N(0, std)
                # add=False: p <- p / (1 + eps)  (same seed -> same eps)
                factor = 1.0 + torch.randn_like(p) * std
                if add:
                    p.mul_(factor)
                else:
                    p.div_(factor)


@dataclass
class ModeDistribution:
    names: Tuple[str, ...]
    probs: Tuple[float, ...]

    @classmethod
    def from_args(cls, *, clean: float, write: float, read: float, both: float) -> "ModeDistribution":
        raw = {
            "clean": max(0.0, float(clean)),
            "write": max(0.0, float(write)),
            "read": max(0.0, float(read)),
            "both": max(0.0, float(both)),
        }
        total = sum(raw.values())
        if total <= 0:
            raw = {"clean": 1.0, "write": 0.0, "read": 0.0, "both": 0.0}
            total = 1.0
        names = tuple(raw.keys())
        probs = tuple(raw[k] / total for k in names)
        return cls(names=names, probs=probs)

    def sample(self, rng: random.Random) -> str:
        return rng.choices(self.names, weights=self.probs, k=1)[0]


def _default_wikitext_paths() -> Tuple[List[Path], List[Path]]:
    base = Path("datasets/Salesforce__wikitext/wikitext-103-raw-v1")
    train = [
        base / "train-00000-of-00002.parquet",
        base / "train-00001-of-00002.parquet",
    ]
    val = [base / "validation-00000-of-00001.parquet"]
    return train, val


def _require_files(paths: Sequence[Path], *, name: str) -> None:
    missing = [str(p) for p in paths if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {name} parquet file(s): {missing}")


def _set_optimizer_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = float(lr)


def _lr_for_step(step: int, *, base_lr: float, warmup_steps: int) -> float:
    if warmup_steps <= 0:
        return float(base_lr)
    if step >= warmup_steps:
        return float(base_lr)
    return float(base_lr) * (float(step) / float(max(1, warmup_steps)))


@torch.no_grad()
def _grad_norm_and_finite(model: torch.nn.Module) -> Tuple[float, bool]:
    norms: List[torch.Tensor] = []
    for p in model.parameters():
        g = p.grad
        if g is None:
            continue
        if not torch.isfinite(g).all():
            return float("nan"), False
        norms.append(torch.linalg.vector_norm(g.float(), ord=2))
    if len(norms) == 0:
        return 0.0, True
    total = torch.linalg.vector_norm(torch.stack(norms), ord=2)
    return float(total.item()), bool(torch.isfinite(total).item())


@torch.no_grad()
def _grad_norm_and_finite_with_extra(
    model: torch.nn.Module,
    *,
    extra_params: Optional[Sequence[torch.nn.Parameter]] = None,
) -> Tuple[float, bool]:
    norms: List[torch.Tensor] = []
    for p in model.parameters():
        g = p.grad
        if g is None:
            continue
        if not torch.isfinite(g).all():
            return float("nan"), False
        norms.append(torch.linalg.vector_norm(g.float(), ord=2))
    for p in extra_params or ():
        g = p.grad
        if g is None:
            continue
        if not torch.isfinite(g).all():
            return float("nan"), False
        norms.append(torch.linalg.vector_norm(g.float(), ord=2))
    if len(norms) == 0:
        return 0.0, True
    total = torch.linalg.vector_norm(torch.stack(norms), ord=2)
    return float(total.item()), bool(torch.isfinite(total).item())


@torch.no_grad()
def _compute_acceptance_weights(
    *,
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    mode: str,
    topk: int,
    keep_ratio: float,
    tau: float,
) -> torch.Tensor:
    student_flat = student_logits.float().reshape(-1, student_logits.size(-1))
    teacher_flat = teacher_logits.float().reshape(-1, teacher_logits.size(-1))
    n_tokens = int(student_flat.size(0))
    if n_tokens == 0:
        return torch.empty(0, device=student_logits.device, dtype=student_logits.dtype)

    teacher_probs = F.softmax(teacher_flat, dim=-1)
    student_log_probs = F.log_softmax(student_flat, dim=-1)
    per_token_kl = F.kl_div(student_log_probs, teacher_probs, reduction="none").sum(dim=-1)
    teacher_top1 = teacher_flat.argmax(dim=-1)

    mode = str(mode or "none").lower()
    if mode == "none":
        weights = torch.ones_like(per_token_kl)
    elif mode == "easy_kl":
        keep_ratio = min(max(float(keep_ratio), 0.0), 1.0)
        keep_n = max(1, int(math.ceil(float(n_tokens) * keep_ratio)))
        values, _ = torch.topk(per_token_kl, keep_n, largest=False)
        threshold = values[-1]
        weights = (per_token_kl <= threshold).float()
    else:
        topk = max(1, min(int(topk), int(student_flat.size(-1))))
        topk_ids = torch.topk(student_flat, topk, dim=-1).indices
        in_topk = (topk_ids == teacher_top1.unsqueeze(-1)).any(dim=-1).float()
        if mode == "teacher_topk":
            weights = in_topk
        elif mode == "hybrid":
            tau = max(float(tau), 1e-6)
            weights = in_topk * torch.exp(-per_token_kl / tau)
        else:
            raise ValueError(f"Unknown acceptance weight mode: {mode}")

        if float(weights.sum().item()) <= 0:
            weights = torch.ones_like(per_token_kl)

    denom = weights.sum().clamp_min(1e-6)
    weights = weights * (float(n_tokens) / denom)
    return weights.to(dtype=student_logits.dtype)


def _compute_student_losses(
    *,
    logits: torch.Tensor,
    y: torch.Tensor,
    clean_targets: Optional[torch.Tensor],
    clean_teacher_logits: Optional[torch.Tensor],
    token_mask: Optional[torch.Tensor],
    noisy_ce_weight: float,
    consistency_weight: float,
    distill_kl_weight: float,
    distill_temperature: float,
    acceptance_weight_mode: str,
    acceptance_topk: int,
    acceptance_keep_ratio: float,
    acceptance_tau: float,
) -> Tuple[torch.Tensor, torch.Tensor, float, float]:
    flat_logits = logits.float().reshape(-1, logits.size(-1))
    flat_y = y.reshape(-1)
    flat_mask: Optional[torch.Tensor] = None
    if token_mask is not None:
        flat_mask = token_mask.reshape(-1).float()
        if float(flat_mask.sum().item()) <= 0:
            raise ValueError("empty_token_mask")

    per_token_main = F.cross_entropy(flat_logits, flat_y, reduction="none")
    if flat_mask is None:
        main_loss = per_token_main.mean()
    else:
        main_loss = (per_token_main * flat_mask).sum() / flat_mask.sum().clamp_min(1e-6)
    if not torch.isfinite(main_loss):
        raise ValueError("nonfinite_loss")
    total_loss = float(noisy_ce_weight) * main_loss

    cons_loss_val = 0.0
    if clean_targets is not None and float(consistency_weight) > 0:
        per_token_cons = F.cross_entropy(flat_logits, clean_targets.reshape(-1), reduction="none")
        if flat_mask is None:
            cons_loss = per_token_cons.mean()
        else:
            cons_loss = (per_token_cons * flat_mask).sum() / flat_mask.sum().clamp_min(1e-6)
        if not torch.isfinite(cons_loss):
            raise ValueError("nonfinite_consistency_loss")
        total_loss = total_loss + float(consistency_weight) * cons_loss
        cons_loss_val = float(cons_loss.item())

    distill_loss_val = 0.0
    if clean_teacher_logits is not None and float(distill_kl_weight) > 0:
        temp = float(distill_temperature)
        weight_mode = str(acceptance_weight_mode or "none")
        token_weights = _compute_acceptance_weights(
            student_logits=logits,
            teacher_logits=clean_teacher_logits,
            mode=weight_mode,
            topk=int(acceptance_topk),
            keep_ratio=float(acceptance_keep_ratio),
            tau=float(acceptance_tau),
        )
        student_log_probs = F.log_softmax(
            logits.float().reshape(-1, logits.size(-1)) / temp,
            dim=-1,
        )
        teacher_probs = F.softmax(
            clean_teacher_logits.float().reshape(-1, clean_teacher_logits.size(-1)) / temp,
            dim=-1,
        )
        per_token_distill = F.kl_div(student_log_probs, teacher_probs, reduction="none").sum(dim=-1)
        if flat_mask is not None:
            per_token_distill = per_token_distill * flat_mask
            if weight_mode != "none":
                token_weights = token_weights.float() * flat_mask
        if weight_mode == "none":
            if flat_mask is None:
                distill_loss = per_token_distill.mean() * (temp * temp)
            else:
                distill_loss = (per_token_distill.sum() / flat_mask.sum().clamp_min(1e-6)) * (temp * temp)
        else:
            distill_loss = ((per_token_distill * token_weights.float()).sum() / token_weights.float().sum().clamp_min(1e-6)) * (temp * temp)
        if not torch.isfinite(distill_loss):
            raise ValueError("nonfinite_distill_loss")
        total_loss = total_loss + float(distill_kl_weight) * distill_loss
        distill_loss_val = float(distill_loss.item())

    if not torch.isfinite(total_loss):
        raise ValueError("nonfinite_total_loss")
    return total_loss, main_loss, cons_loss_val, distill_loss_val


def _compute_weight_compactness_loss(
    named_params: Sequence[Tuple[str, torch.nn.Parameter]],
    *,
    rms_mult: float,
) -> Optional[torch.Tensor]:
    penalties: List[torch.Tensor] = []
    for name, param in named_params:
        if not name.endswith("weight"):
            continue
        if not param.is_floating_point():
            continue
        w = param.float()
        rms = torch.sqrt(torch.mean(w * w).detach() + 1e-8)
        excess = torch.relu(w.abs() - float(rms_mult) * rms)
        penalties.append(torch.mean((excess / rms.clamp_min(1e-8)) ** 2))
    if len(penalties) == 0:
        return None
    return torch.stack(penalties).mean()


def _apply_regularizers_(
    *,
    total_loss: torch.Tensor,
    trainable_named_params: Sequence[Tuple[str, torch.nn.Parameter]],
    weight_compactness_weight: float,
    weight_compactness_rms_mult: float,
) -> Tuple[torch.Tensor, float]:
    compactness_loss_val = 0.0
    if float(weight_compactness_weight) > 0:
        compactness_loss = _compute_weight_compactness_loss(
            trainable_named_params,
            rms_mult=float(weight_compactness_rms_mult),
        )
        if compactness_loss is not None:
            if not torch.isfinite(compactness_loss):
                raise ValueError("nonfinite_weight_compactness_loss")
            total_loss = total_loss + float(weight_compactness_weight) * compactness_loss
            compactness_loss_val = float(compactness_loss.item())
    return total_loss, compactness_loss_val


@torch.no_grad()
def _asam_ascent_(
    named_params: Sequence[Tuple[str, torch.nn.Parameter]],
    *,
    rho: float,
    eta: float,
) -> Dict[str, torch.Tensor]:
    if rho <= 0:
        return {}
    scaled_norm_terms: List[torch.Tensor] = []
    for name, param in named_params:
        if param.grad is None:
            continue
        scale = param.abs().add(float(eta)) if name.endswith("weight") else torch.ones_like(param)
        scaled_norm_terms.append(torch.linalg.vector_norm((param.grad * scale).float(), ord=2))
    if not scaled_norm_terms:
        return {}
    grad_norm = torch.linalg.vector_norm(torch.stack(scaled_norm_terms), ord=2)
    if float(grad_norm.item()) <= 0:
        return {}
    step_scale = float(rho) / float(grad_norm.item() + 1e-12)
    eps_by_name: Dict[str, torch.Tensor] = {}
    for name, param in named_params:
        if param.grad is None:
            continue
        scale = param.abs().add(float(eta)) if name.endswith("weight") else torch.ones_like(param)
        eps = param.grad * scale * scale * step_scale
        param.add_(eps)
        eps_by_name[name] = eps
    return eps_by_name


@torch.no_grad()
def _asam_restore_(
    named_params: Sequence[Tuple[str, torch.nn.Parameter]],
    eps_by_name: Dict[str, torch.Tensor],
) -> None:
    for name, param in named_params:
        eps = eps_by_name.get(name)
        if eps is not None:
            param.sub_(eps)


@torch.no_grad()
def _awp_ascent_(
    named_params: Sequence[Tuple[str, torch.nn.Parameter]],
    *,
    adv_lr: float,
    adv_eps: float,
    eta: float,
) -> Dict[str, torch.Tensor]:
    if adv_lr <= 0 or adv_eps <= 0:
        return {}
    grad_terms: List[torch.Tensor] = []
    for _, param in named_params:
        if param.grad is None:
            continue
        grad_terms.append(torch.linalg.vector_norm(param.grad.float(), ord=2))
    if not grad_terms:
        return {}
    grad_norm = torch.linalg.vector_norm(torch.stack(grad_terms), ord=2)
    if float(grad_norm.item()) <= 0:
        return {}

    delta_by_name: Dict[str, torch.Tensor] = {}
    step_scale = float(adv_lr) / float(grad_norm.item() + 1e-12)
    for name, param in named_params:
        if param.grad is None:
            continue
        param_scale = param.detach().abs().add(float(eta))
        delta = param.grad * param_scale * step_scale
        max_delta = param_scale * float(adv_eps)
        delta = torch.maximum(torch.minimum(delta, max_delta), -max_delta)
        param.add_(delta)
        delta_by_name[name] = delta
    return delta_by_name


@torch.no_grad()
def _awp_restore_(
    named_params: Sequence[Tuple[str, torch.nn.Parameter]],
    delta_by_name: Dict[str, torch.Tensor],
) -> None:
    for name, param in named_params:
        delta = delta_by_name.get(name)
        if delta is not None:
            param.sub_(delta)


def _disable_kv_cache_(model: torch.nn.Module) -> None:
    for layer in getattr(model, "layers", []):
        layer.attention.kv_cache = None


def _force_setup_kv_cache_(model: torch.nn.Module, *, device: str, max_batch_size: int, max_seq_length: int) -> None:
    model.max_batch_size = -1
    model.max_seq_length = -1
    with torch.device(device):
        model.setup_caches(max_batch_size=max_batch_size, max_seq_length=max_seq_length)


@torch.no_grad()
def _build_student_rollout_batch(
    *,
    model: torch.nn.Module,
    device: str,
    prompt_tokens: torch.Tensor,
    seq_len: int,
    prompt_len: int,
    top_k: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    prompt_len = int(prompt_len)
    total_len = int(seq_len) + 1
    gen_len = total_len - prompt_len
    if gen_len <= 0:
        raise ValueError("student_rollout_prompt_len must be < seq_len + 1")

    prompt_1d = prompt_tokens[:, :prompt_len].to(device=device, dtype=torch.long).reshape(-1)
    _force_setup_kv_cache_(model, device=device, max_batch_size=1, max_seq_length=total_len)
    reset_post_matmul_output_quant_state(model)
    generated_seq, _ = g.generate(
        model,
        prompt_1d,
        gen_len,
        batch_size=1,
        draft_model=None,
        speculate_k=1,
        interactive=False,
        callback=lambda _: None,
        temperature=0.0,
        top_k=int(top_k),
    )
    full_seq = generated_seq[0, :total_len].to(device=device, dtype=torch.long)
    x = full_seq[:-1].view(1, -1)
    y = full_seq[1:].view(1, -1)
    token_mask = torch.zeros_like(y, dtype=torch.float32)
    token_mask[:, max(0, prompt_len - 1) :] = 1.0
    _disable_kv_cache_(model)
    return x, y, token_mask


@torch.no_grad()
def _scale_grads_(model: torch.nn.Module, scale: float) -> None:
    s = float(scale)
    for p in model.parameters():
        if p.grad is not None:
            p.grad.mul_(s)


@torch.no_grad()
def _scale_grads_with_extra_(
    model: torch.nn.Module,
    scale: float,
    *,
    extra_params: Optional[Sequence[torch.nn.Parameter]] = None,
) -> None:
    _scale_grads_(model, scale)
    s = float(scale)
    for p in extra_params or ():
        if p.grad is not None:
            p.grad.mul_(s)


@torch.no_grad()
def _evaluate_clean_loss(
    *,
    model: torch.nn.Module,
    val_stream: ParquetTokenStream,
    device: str,
    batch_size: int,
    seq_len: int,
    eval_steps: int,
) -> float:
    model.eval()
    set_read_noise_std(0.0)
    output_quant_snapshot: List[Tuple[torch.nn.Module, int]] = []
    for child in model.modules():
        if hasattr(child, "output_quant_bits"):
            output_quant_snapshot.append((child, int(child.output_quant_bits)))
            child.output_quant_bits = 0
    val_stream.reset()
    input_pos = torch.arange(0, seq_len, device=device, dtype=torch.int64)
    losses: List[float] = []
    try:
        for _ in range(int(eval_steps)):
            x, y = val_stream.next_batch(batch_size=batch_size, seq_len=seq_len, device=device)
            logits = g.model_forward(model, x, input_pos)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))
            losses.append(float(loss.item()))
    finally:
        for child, bits in output_quant_snapshot:
            child.output_quant_bits = bits
        model.train()
    return float(sum(losses) / max(1, len(losses)))


def parse_args() -> argparse.Namespace:
    train_default, val_default = _default_wikitext_paths()

    parser = argparse.ArgumentParser(description="Fine-tune a model on WikiText with mixed write/read noise.")
    parser.add_argument("--checkpoint_path", type=Path, required=True, help="Base checkpoint (.pth) to fine-tune.")
    parser.add_argument("--output_path", type=Path, default=Path("checkpoints/Qwen/Qwen3-0.6B/model_wikitext_noise_ft.pth"))
    parser.add_argument("--device", type=str, default=DEFAULT_CUDA_DEVICE)
    parser.add_argument("--teacher_checkpoint_path", type=Path, default=None, help="Optional frozen teacher checkpoint (.pth) for clean consistency targets.")
    parser.add_argument("--teacher_device", type=str, default=None, help="Teacher device when --teacher_checkpoint_path is provided (defaults to --device).")
    parser.add_argument("--attention_backend", type=str, choices=["flex", "sdpa"], default="sdpa")
    parser.add_argument("--seed", type=int, default=1234)

    parser.add_argument("--train_parquet", type=Path, nargs="+", default=train_default, help="Train parquet file(s).")
    parser.add_argument("--val_parquet", type=Path, nargs="+", default=val_default, help="Validation parquet file(s).")
    parser.add_argument("--text_key", type=str, default="text", help="Parquet text column.")

    parser.add_argument("--seq_len", type=int, default=192)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum_steps", type=int, default=8)
    parser.add_argument("--max_steps", type=int, default=200)
    parser.add_argument("--eval_interval", type=int, default=25)
    parser.add_argument("--eval_steps", type=int, default=20)
    parser.add_argument("--log_interval", type=int, default=1)

    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--warmup_steps", type=int, default=20)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument(
        "--noisy_ce_weight",
        type=float,
        default=1.0,
        help="Weight on standard CE loss computed from noisy forward.",
    )
    parser.add_argument(
        "--consistency_weight",
        type=float,
        default=0.0,
        help="If > 0 and write noise is active, add CE(noisy_logits, clean_argmax_tokens) with this weight.",
    )
    parser.add_argument(
        "--distill_kl_weight",
        type=float,
        default=0.0,
        help="If > 0 and write noise is active, add KL(student || clean teacher) with this weight.",
    )
    parser.add_argument(
        "--distill_temperature",
        type=float,
        default=1.0,
        help="Temperature used for KL teacher distillation.",
    )
    parser.add_argument(
        "--acceptance_weight_mode",
        type=str,
        choices=["none", "easy_kl", "teacher_topk", "hybrid"],
        default="none",
        help="Optional acceptance-aware weighting applied to the teacher KL loss.",
    )
    parser.add_argument(
        "--acceptance_topk",
        type=int,
        default=4,
        help="Student top-k used by acceptance-aware token weighting.",
    )
    parser.add_argument(
        "--acceptance_keep_ratio",
        type=float,
        default=0.5,
        help="For easy_kl mode, keep the lowest-KL fraction of tokens.",
    )
    parser.add_argument(
        "--acceptance_tau",
        type=float,
        default=0.5,
        help="Temperature-like scale for acceptance-aware weighting.",
    )
    parser.add_argument(
        "--asam_rho",
        type=float,
        default=0.0,
        help="If > 0, enable ASAM with this rho. Current implementation expects --grad_accum_steps 1.",
    )
    parser.add_argument(
        "--asam_eta",
        type=float,
        default=0.01,
        help="ASAM eta used in the adaptive scaling term.",
    )
    parser.add_argument(
        "--awp_lr",
        type=float,
        default=0.0,
        help="If > 0, enable one-step adversarial weight perturbation with this ascent step size.",
    )
    parser.add_argument(
        "--awp_eps",
        type=float,
        default=0.0,
        help="Relative max perturbation magnitude for AWP.",
    )
    parser.add_argument(
        "--awp_eta",
        type=float,
        default=1e-3,
        help="AWP eta added to |w| when building the relative perturbation scale.",
    )
    parser.add_argument("--optimizer", type=str, choices=["adamw", "sgd"], default="adamw")
    parser.add_argument("--sgd_momentum", type=float, default=0.9)

    parser.add_argument(
        "--write_noise_std",
        type=float,
        nargs="+",
        default=[1e-3, 1e-3, 1e-3],
        help="Relative write noise std (multiplicative). Provide 1 value (all buckets) or 3 values: FFN QKV OUT.",
    )
    parser.add_argument(
        "--read_noise_std",
        type=float,
        default=1e-4,
        help="Relative read noise std (multiplicative) used in read/both modes.",
    )
    parser.add_argument(
        "--student_adc_bits",
        type=int,
        default=0,
        help="Draft-side ADC-style interface quantization bits applied to the trainable student model's analog linear outputs during training. 0 disables.",
    )
    parser.add_argument(
        "--teacher_adc_bits",
        type=int,
        default=0,
        help="Optional ADC-style interface quantization bits applied to the frozen distillation teacher. Leave at 0 to keep the teacher truly clean.",
    )
    parser.add_argument(
        "--student_attention_quant_bits",
        type=int,
        default=0,
        help="If > 0, fake-quantize student attention compute (Q/K/V and attention output) at this bitwidth during training.",
    )
    parser.add_argument("--student_attention_quantize_qkv", action="store_true", help="If set, quantize student Q/K/V tensors before attention compute.")
    parser.add_argument("--student_attention_quantize_scores", action="store_true", help="If set, quantize student QK^T scores in the SDPA attention path.")
    parser.add_argument("--student_attention_quantize_pv", action="store_true", help="If set, quantize student P@V outputs in the SDPA attention path.")
    parser.add_argument("--student_attention_q_bits", type=int, default=None, help="Optional override for student Q attention-compute quantization bits.")
    parser.add_argument("--student_attention_k_bits", type=int, default=None, help="Optional override for student K attention-compute quantization bits.")
    parser.add_argument("--student_attention_v_bits", type=int, default=None, help="Optional override for student V attention-compute quantization bits.")
    parser.add_argument("--student_attention_score_bits", type=int, default=None, help="Optional override for student QK^T score quantization bits.")
    parser.add_argument("--student_attention_pv_bits", type=int, default=None, help="Optional override for student P@V quantization bits.")
    parser.add_argument("--student_attention_output_bits", type=int, default=None, help="Optional override for student attention-output quantization bits.")
    parser.add_argument(
        "--teacher_attention_quant_bits",
        type=int,
        default=0,
        help="Optional fake-quantization bitwidth for teacher attention compute. Leave at 0 to keep the teacher clean.",
    )
    parser.add_argument("--teacher_attention_quantize_qkv", action="store_true", help="If set, quantize teacher Q/K/V tensors before attention compute.")
    parser.add_argument("--teacher_attention_quantize_scores", action="store_true", help="If set, quantize teacher QK^T scores in the SDPA attention path.")
    parser.add_argument("--teacher_attention_quantize_pv", action="store_true", help="If set, quantize teacher P@V outputs in the SDPA attention path.")
    parser.add_argument("--teacher_attention_q_bits", type=int, default=None, help="Optional override for teacher Q attention-compute quantization bits.")
    parser.add_argument("--teacher_attention_k_bits", type=int, default=None, help="Optional override for teacher K attention-compute quantization bits.")
    parser.add_argument("--teacher_attention_v_bits", type=int, default=None, help="Optional override for teacher V attention-compute quantization bits.")
    parser.add_argument("--teacher_attention_score_bits", type=int, default=None, help="Optional override for teacher QK^T score quantization bits.")
    parser.add_argument("--teacher_attention_pv_bits", type=int, default=None, help="Optional override for teacher P@V quantization bits.")
    parser.add_argument("--teacher_attention_output_bits", type=int, default=None, help="Optional override for teacher attention-output quantization bits.")
    parser.add_argument(
        "--student_adc_stochastic_rounding",
        action="store_true",
        help="If set, use stochastic rounding for the student draft-side ADC fake-quant path during training only.",
    )
    parser.add_argument(
        "--student_adc_threshold_jitter",
        type=float,
        default=0.0,
        help="Optional pre-round threshold jitter for the student draft-side ADC fake-quant path, measured in quantization-step units. Training only.",
    )
    parser.add_argument(
        "--student_adc_learnable_clip",
        action="store_true",
        help="If set, learn one shared clip multiplier for the student draft-side ADC quantizer across the whole model.",
    )
    parser.add_argument(
        "--student_adc_init_clip_scale",
        type=float,
        default=1.0,
        help="Initial shared clip multiplier for the student draft-side ADC quantizer when --student_adc_learnable_clip is enabled.",
    )
    parser.add_argument(
        "--student_adc_psum_splits",
        type=int,
        default=1,
        help="If > 1, approximate accumulation-aware partial-sum quantization by splitting each linear accumulation into this many chunks during student training only.",
    )
    parser.add_argument(
        "--weight_compactness_weight",
        type=float,
        default=0.0,
        help="Weight on a uniform tail-compactness regularizer over trainable weight tensors.",
    )
    parser.add_argument(
        "--weight_compactness_rms_mult",
        type=float,
        default=3.0,
        help="Tail threshold for compactness regularization, measured in per-tensor RMS multiples.",
    )

    parser.add_argument("--prob_clean", type=float, default=0.25, help="Sampling probability weight for clean mode.")
    parser.add_argument("--prob_write", type=float, default=0.25, help="Sampling probability weight for write-only mode.")
    parser.add_argument("--prob_read", type=float, default=0.25, help="Sampling probability weight for read-only mode.")
    parser.add_argument("--prob_both", type=float, default=0.25, help="Sampling probability weight for write+read mode.")
    parser.add_argument(
        "--train_buckets",
        type=str,
        nargs="+",
        choices=["ffn", "qkv", "out"],
        default=None,
        help="Optional subset of noisy weight buckets to optimize. Noise is still applied to all buckets.",
    )
    parser.add_argument(
        "--train_last_n_layers",
        type=int,
        default=0,
        help="If > 0, only optimize selected buckets in the last N transformer layers (plus output head when selected).",
    )
    parser.add_argument(
        "--teacher_generated_ratio",
        type=float,
        default=0.0,
        help="Fraction of batches replaced by clean-teacher generated prefixes.",
    )
    parser.add_argument(
        "--teacher_generated_prompt_len",
        type=int,
        default=64,
        help="Prompt length used when building teacher-generated training sequences.",
    )
    parser.add_argument(
        "--teacher_generated_top_k",
        type=int,
        default=1,
        help="Top-k used for teacher-generated sequences (1 = greedy).",
    )
    parser.add_argument(
        "--student_rollout_ratio",
        type=float,
        default=0.0,
        help="Fraction of batches replaced by student-generated quantized prefixes for decode-style distillation.",
    )
    parser.add_argument(
        "--student_rollout_prompt_len",
        type=int,
        default=64,
        help="Prompt length used when building student-rollout training sequences.",
    )
    parser.add_argument(
        "--student_rollout_top_k",
        type=int,
        default=1,
        help="Top-k used for student-rollout sequence generation (1 = greedy).",
    )
    parser.add_argument(
        "--student_rollout_noisy_ce_weight",
        type=float,
        default=0.0,
        help="CE weight to use on student-generated rollout batches. Default 0 to avoid self-reinforcing sampled tokens.",
    )

    parser.add_argument("--save_interval", type=int, default=50, help="Save intermediate checkpoint every N steps (0 disables).")
    parser.add_argument("--save_dir", type=Path, default=Path("out/finetune_qwen3_0p6b_wikitext_noise"))
    parser.add_argument(
        "--max_attempt_steps",
        type=int,
        default=0,
        help="Max train attempts including skipped non-finite batches. 0 defaults to max(2*max_steps, max_steps+100).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.checkpoint_path.is_file():
        raise FileNotFoundError(str(args.checkpoint_path))
    if args.teacher_checkpoint_path is not None and not args.teacher_checkpoint_path.is_file():
        raise FileNotFoundError(str(args.teacher_checkpoint_path))
    _require_files(args.train_parquet, name="train")
    _require_files(args.val_parquet, name="val")
    if args.seq_len < 8:
        raise ValueError("--seq_len must be >= 8")
    if args.batch_size < 1 or args.grad_accum_steps < 1:
        raise ValueError("--batch_size and --grad_accum_steps must be >= 1")
    if args.max_steps < 1:
        raise ValueError("--max_steps must be >= 1")
    if float(args.noisy_ce_weight) < 0 or float(args.consistency_weight) < 0 or float(args.distill_kl_weight) < 0:
        raise ValueError("--noisy_ce_weight, --consistency_weight, and --distill_kl_weight must be >= 0")
    if float(args.distill_temperature) <= 0:
        raise ValueError("--distill_temperature must be > 0")
    if float(args.acceptance_keep_ratio) <= 0 or float(args.acceptance_keep_ratio) > 1:
        raise ValueError("--acceptance_keep_ratio must be in (0, 1]")
    if int(args.acceptance_topk) <= 0:
        raise ValueError("--acceptance_topk must be >= 1")
    if float(args.acceptance_tau) <= 0:
        raise ValueError("--acceptance_tau must be > 0")
    if float(args.asam_rho) < 0:
        raise ValueError("--asam_rho must be >= 0")
    if float(args.asam_eta) <= 0:
        raise ValueError("--asam_eta must be > 0")
    if float(args.awp_lr) < 0 or float(args.awp_eps) < 0:
        raise ValueError("--awp_lr and --awp_eps must be >= 0")
    if float(args.awp_eta) <= 0:
        raise ValueError("--awp_eta must be > 0")
    if float(args.teacher_generated_ratio) < 0 or float(args.teacher_generated_ratio) > 1:
        raise ValueError("--teacher_generated_ratio must be in [0, 1]")
    if int(args.teacher_generated_prompt_len) <= 0:
        raise ValueError("--teacher_generated_prompt_len must be >= 1")
    if int(args.teacher_generated_top_k) <= 0:
        raise ValueError("--teacher_generated_top_k must be >= 1")
    if float(args.student_rollout_ratio) < 0 or float(args.student_rollout_ratio) > 1:
        raise ValueError("--student_rollout_ratio must be in [0, 1]")
    if int(args.student_rollout_prompt_len) <= 0:
        raise ValueError("--student_rollout_prompt_len must be >= 1")
    if int(args.student_rollout_top_k) <= 0:
        raise ValueError("--student_rollout_top_k must be >= 1")
    if float(args.student_rollout_noisy_ce_weight) < 0:
        raise ValueError("--student_rollout_noisy_ce_weight must be >= 0")
    if int(args.student_adc_bits) < 0 or int(args.teacher_adc_bits) < 0:
        raise ValueError("--student_adc_bits and --teacher_adc_bits must be >= 0")
    if int(args.student_attention_quant_bits) < 0 or int(args.teacher_attention_quant_bits) < 0:
        raise ValueError("--student_attention_quant_bits and --teacher_attention_quant_bits must be >= 0")
    for name in [
        "student_attention_q_bits",
        "student_attention_k_bits",
        "student_attention_v_bits",
        "student_attention_score_bits",
        "student_attention_pv_bits",
        "student_attention_output_bits",
        "teacher_attention_q_bits",
        "teacher_attention_k_bits",
        "teacher_attention_v_bits",
        "teacher_attention_score_bits",
        "teacher_attention_pv_bits",
        "teacher_attention_output_bits",
    ]:
        value = getattr(args, name)
        if value is not None and int(value) < 0:
            raise ValueError(f"--{name} must be >= 0")
    if float(args.student_adc_threshold_jitter) < 0:
        raise ValueError("--student_adc_threshold_jitter must be >= 0")
    if float(args.student_adc_init_clip_scale) <= 0:
        raise ValueError("--student_adc_init_clip_scale must be > 0")
    if bool(args.student_adc_learnable_clip) and int(args.student_adc_bits) <= 0:
        raise ValueError("--student_adc_learnable_clip requires --student_adc_bits > 0")
    if int(args.student_adc_psum_splits) < 1:
        raise ValueError("--student_adc_psum_splits must be >= 1")
    if float(args.weight_compactness_weight) < 0:
        raise ValueError("--weight_compactness_weight must be >= 0")
    if float(args.weight_compactness_rms_mult) <= 0:
        raise ValueError("--weight_compactness_rms_mult must be > 0")
    if int(args.train_last_n_layers) < 0:
        raise ValueError("--train_last_n_layers must be >= 0")
    if float(args.asam_rho) > 0 and int(args.grad_accum_steps) != 1:
        raise ValueError("Current ASAM implementation requires --grad_accum_steps 1.")
    if float(args.awp_lr) > 0 and int(args.grad_accum_steps) != 1:
        raise ValueError("Current AWP implementation requires --grad_accum_steps 1.")
    if float(args.asam_rho) > 0 and float(args.awp_lr) > 0:
        raise ValueError("Use either ASAM or AWP in one run, not both.")
    if float(args.teacher_generated_ratio) > 0 and int(args.batch_size) != 1:
        raise ValueError("Current teacher-generated-prefix implementation requires --batch_size 1.")
    if int(args.teacher_generated_prompt_len) >= int(args.seq_len) + 1:
        raise ValueError("--teacher_generated_prompt_len must be < seq_len + 1")
    if float(args.student_rollout_ratio) > 0 and int(args.batch_size) != 1:
        raise ValueError("Current student-rollout implementation requires --batch_size 1.")
    if int(args.student_rollout_prompt_len) >= int(args.seq_len) + 1:
        raise ValueError("--student_rollout_prompt_len must be < seq_len + 1")

    torch.manual_seed(int(args.seed))
    random.seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    precision = torch.bfloat16
    set_attention_backend(args.attention_backend)
    set_read_noise_std(0.0)

    tokenizer_path = resolve_tokenizer_path(args.checkpoint_path.parent)
    tokenizer = get_tokenizer(tokenizer_path, args.checkpoint_path)

    print(f"Loading model from {args.checkpoint_path} on {args.device}")
    model = g._load_model(args.checkpoint_path, args.device, precision, use_tp=False)
    student_adc_log_clip: Optional[torch.nn.Parameter] = None
    if int(args.student_attention_quant_bits) > 0:
        set_attention_compute_quant_bits(
            model,
            int(args.student_attention_quant_bits),
            quantize_qkv=bool(args.student_attention_quantize_qkv),
            quantize_scores=bool(args.student_attention_quantize_scores),
            quantize_pv=bool(args.student_attention_quantize_pv),
            q_bits=args.student_attention_q_bits,
            k_bits=args.student_attention_k_bits,
            v_bits=args.student_attention_v_bits,
            score_bits=args.student_attention_score_bits,
            pv_bits=args.student_attention_pv_bits,
            output_bits=args.student_attention_output_bits,
        )
    if int(args.student_adc_bits) > 0:
        set_post_matmul_output_quant_bits(model, int(args.student_adc_bits))
        set_post_matmul_output_quant_stochastic_mode(
            model,
            stochastic_rounding=bool(args.student_adc_stochastic_rounding),
            threshold_jitter=float(args.student_adc_threshold_jitter),
            training_only=True,
        )
        if bool(args.student_adc_learnable_clip):
            init_clip = float(args.student_adc_init_clip_scale)
            student_adc_log_clip = torch.nn.Parameter(
                torch.tensor(math.log(init_clip), device=args.device, dtype=torch.float32)
            )
            set_post_matmul_output_quant_clip_scale(
                model,
                lambda p=student_adc_log_clip: p.exp(),
            )
        if int(args.student_adc_psum_splits) > 1:
            set_post_matmul_output_quant_psum_mode(
                model,
                psum_splits=int(args.student_adc_psum_splits),
                training_only=True,
            )
    model.train()
    with torch.device(args.device):
        model.setup_caches(max_batch_size=int(args.batch_size), max_seq_length=int(args.seq_len))
    # For full-sequence training we do not use autoregressive KV caching across steps.
    # Keeping kv_cache tensors attached to previous-step graphs can break backward.
    _disable_kv_cache_(model)
    input_pos = torch.arange(0, int(args.seq_len), device=args.device, dtype=torch.int64)
    trainable_stats = _set_trainable_params_(
        model,
        train_buckets=args.train_buckets,
        train_last_n_layers=int(args.train_last_n_layers),
    )

    teacher = None
    teacher_device = args.device
    teacher_input_pos = input_pos
    if args.teacher_checkpoint_path is not None:
        teacher_device = args.teacher_device or args.device
        print(f"Loading frozen teacher from {args.teacher_checkpoint_path} on {teacher_device}")
        teacher = g._load_model(args.teacher_checkpoint_path, teacher_device, precision, use_tp=False)
        if int(args.teacher_attention_quant_bits) > 0:
            set_attention_compute_quant_bits(
                teacher,
                int(args.teacher_attention_quant_bits),
                quantize_qkv=bool(args.teacher_attention_quantize_qkv),
                quantize_scores=bool(args.teacher_attention_quantize_scores),
                quantize_pv=bool(args.teacher_attention_quantize_pv),
                q_bits=args.teacher_attention_q_bits,
                k_bits=args.teacher_attention_k_bits,
                v_bits=args.teacher_attention_v_bits,
                score_bits=args.teacher_attention_score_bits,
                pv_bits=args.teacher_attention_pv_bits,
                output_bits=args.teacher_attention_output_bits,
            )
        if int(args.teacher_adc_bits) > 0:
            set_post_matmul_output_quant_bits(teacher, int(args.teacher_adc_bits))
        teacher.eval()
        with torch.device(teacher_device):
            teacher.setup_caches(max_batch_size=int(args.batch_size), max_seq_length=int(args.seq_len))
        _disable_kv_cache_(teacher)
        teacher_input_pos = torch.arange(0, int(args.seq_len), device=teacher_device, dtype=torch.int64)

    write_noise_stds = _coerce_write_noise_stds(args.write_noise_std)
    read_noise_std = max(0.0, float(args.read_noise_std))
    mode_dist = ModeDistribution.from_args(
        clean=args.prob_clean,
        write=args.prob_write,
        read=args.prob_read,
        both=args.prob_both,
    )
    mode_rng = random.Random(int(args.seed) + 17)

    noise_params = _collect_write_noise_params(model, trainable_only=False)
    print(
        "Write-noise params (num tensors): "
        f"ffn={len(noise_params['ffn'])}, qkv={len(noise_params['qkv'])}, out={len(noise_params['out'])}"
    )
    print(
        "Trainable params: "
        f"tensors={trainable_stats['trainable_tensors']}, params={trainable_stats['trainable_params']} | "
        f"frozen_tensors={trainable_stats['frozen_tensors']}, frozen_params={trainable_stats['frozen_params']}"
    )
    print(f"Noise mix probs: {dict(zip(mode_dist.names, mode_dist.probs))}")
    print(f"Write noise stds: {write_noise_stds}, read noise std: {read_noise_std}")
    print(
        "ADC bits: "
        f"student/draft={int(args.student_adc_bits)}, "
        f"teacher={int(args.teacher_adc_bits)}"
    )
    print(
        "Attention compute quant bits: "
        f"student/draft={int(args.student_attention_quant_bits)}, "
        f"teacher={int(args.teacher_attention_quant_bits)}"
    )
    print(
        "Attention component overrides: "
        f"student(q={args.student_attention_q_bits}, k={args.student_attention_k_bits}, v={args.student_attention_v_bits}, score={args.student_attention_score_bits}, pv={args.student_attention_pv_bits}, out={args.student_attention_output_bits}) | "
        f"teacher(q={args.teacher_attention_q_bits}, k={args.teacher_attention_k_bits}, v={args.teacher_attention_v_bits}, score={args.teacher_attention_score_bits}, pv={args.teacher_attention_pv_bits}, out={args.teacher_attention_output_bits})"
    )
    print(
        "Attention quant stages: "
        f"student(qkv={bool(args.student_attention_quantize_qkv)}, qk={bool(args.student_attention_quantize_scores)}, pv={bool(args.student_attention_quantize_pv)}) | "
        f"teacher(qkv={bool(args.teacher_attention_quantize_qkv)}, qk={bool(args.teacher_attention_quantize_scores)}, pv={bool(args.teacher_attention_quantize_pv)})"
    )
    print(
        "Student ADC training noise: "
        f"stochastic_rounding={bool(args.student_adc_stochastic_rounding)}, "
        f"threshold_jitter={float(args.student_adc_threshold_jitter)}"
    )
    if student_adc_log_clip is not None:
        print(f"Student ADC learnable clip: enabled init={float(args.student_adc_init_clip_scale)}")
    if int(args.student_adc_psum_splits) > 1:
        print(f"Student ADC PSUM mode: psum_splits={int(args.student_adc_psum_splits)}")
    if float(args.weight_compactness_weight) > 0:
        print(
            "Weight compactness regularization: "
            f"weight={float(args.weight_compactness_weight)}, "
            f"rms_mult={float(args.weight_compactness_rms_mult)}"
        )
    if float(args.student_rollout_ratio) > 0:
        print(
            "Student rollout distillation: "
            f"ratio={float(args.student_rollout_ratio)}, "
            f"prompt_len={int(args.student_rollout_prompt_len)}, "
            f"top_k={int(args.student_rollout_top_k)}, "
            f"rollout_noisy_ce_weight={float(args.student_rollout_noisy_ce_weight)}"
        )

    train_stream = ParquetTokenStream(
        parquet_paths=args.train_parquet,
        tokenizer=tokenizer,
        text_key=args.text_key,
        add_bos=False,
        add_eos=True,
    )
    val_stream = ParquetTokenStream(
        parquet_paths=args.val_parquet,
        tokenizer=tokenizer,
        text_key=args.text_key,
        add_bos=False,
        add_eos=True,
    )

    trainable_named_params = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    trainable_params = [p for _, p in trainable_named_params]
    if len(trainable_params) == 0:
        raise ValueError("No trainable parameters selected. Adjust --train_buckets / --train_last_n_layers.")
    extra_optimizer_params: List[torch.nn.Parameter] = []
    optimizer_param_groups: List[dict] = [
        {
            "params": trainable_params,
            "weight_decay": float(args.weight_decay),
        }
    ]
    if student_adc_log_clip is not None:
        extra_optimizer_params.append(student_adc_log_clip)
        optimizer_param_groups.append(
            {
                "params": [student_adc_log_clip],
                "weight_decay": 0.0,
            }
        )

    if args.optimizer == "adamw":
        optimizer = torch.optim.AdamW(
            optimizer_param_groups,
            lr=float(args.lr),
            betas=(0.9, 0.95),
            eps=1e-8,
        )
    else:
        optimizer = torch.optim.SGD(
            optimizer_param_groups,
            lr=float(args.lr),
            momentum=float(args.sgd_momentum),
            nesterov=False,
        )

    args.save_dir.mkdir(parents=True, exist_ok=True)
    mode_counts = {"clean": 0, "write": 0, "read": 0, "both": 0}
    teacher_generated_batches = 0
    student_rollout_batches = 0
    last_clean_val_loss: Optional[float] = None
    last_clean_val_ppl: Optional[float] = None
    tokens_per_step = int(args.batch_size) * int(args.seq_len) * int(args.grad_accum_steps)
    train_start = time.perf_counter()

    max_steps = int(args.max_steps)
    max_attempt_steps = int(args.max_attempt_steps)
    if max_attempt_steps <= 0:
        max_attempt_steps = max(2 * max_steps, max_steps + 100)

    step = 0
    attempt = 0
    skipped_nonfinite_steps = 0

    while step < max_steps and attempt < max_attempt_steps:
        attempt += 1
        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        accum_main_loss = 0.0
        accum_cons_loss = 0.0
        accum_distill_loss = 0.0
        accum_compactness_loss = 0.0
        bad_step = False
        bad_reason = ""

        for micro in range(int(args.grad_accum_steps)):
            mode = mode_dist.sample(mode_rng)
            mode_counts[mode] += 1

            use_write = mode in ("write", "both")
            use_read = mode in ("read", "both")
            this_read_noise = read_noise_std if use_read else 0.0
            token_mask: Optional[torch.Tensor] = None

            noise_seed = int(args.seed) + attempt * 100003 + micro
            try:
                x, y = train_stream.next_batch(batch_size=int(args.batch_size), seq_len=int(args.seq_len), device=args.device)
                if teacher is not None and float(args.teacher_generated_ratio) > 0 and mode_rng.random() < float(args.teacher_generated_ratio):
                    prompt_len = int(args.teacher_generated_prompt_len)
                    teacher_prompt = x[:, :prompt_len].to(teacher_device).reshape(-1)
                    gen_len = int(args.seq_len) + 1 - prompt_len
                    teacher.max_batch_size = -1
                    teacher.max_seq_length = -1
                    with torch.device(teacher_device):
                        teacher.setup_caches(max_batch_size=1, max_seq_length=int(args.seq_len) + 1)
                    with torch.no_grad():
                        generated_seq, _ = g.generate(
                            teacher,
                            teacher_prompt,
                            gen_len,
                            batch_size=1,
                            draft_model=None,
                            speculate_k=1,
                            interactive=False,
                            callback=lambda _: None,
                            temperature=0.0,
                            top_k=int(args.teacher_generated_top_k),
                        )
                    full_seq = generated_seq[0, : int(args.seq_len) + 1].to(args.device, dtype=torch.long)
                    x = full_seq[:-1].view(1, -1)
                    y = full_seq[1:].view(1, -1)
                    teacher_generated_batches += 1
                    _disable_kv_cache_(teacher)
                rollout_active = float(args.student_rollout_ratio) > 0 and mode_rng.random() < float(args.student_rollout_ratio)
                if rollout_active:
                    set_read_noise_std(this_read_noise)
                    if use_write:
                        _apply_write_noise_(param_groups=noise_params, stds=write_noise_stds, seed=noise_seed, add=True)
                    try:
                        x, y, token_mask = _build_student_rollout_batch(
                            model=model,
                            device=args.device,
                            prompt_tokens=x,
                            seq_len=int(args.seq_len),
                            prompt_len=int(args.student_rollout_prompt_len),
                            top_k=int(args.student_rollout_top_k),
                        )
                        student_rollout_batches += 1
                    finally:
                        set_read_noise_std(0.0)
                        if use_write:
                            _apply_write_noise_(param_groups=noise_params, stds=write_noise_stds, seed=noise_seed, add=False)

                needs_clean_teacher = (
                    use_write or rollout_active
                ) and (
                    float(args.consistency_weight) > 0 or float(args.distill_kl_weight) > 0
                )
                set_read_noise_std(0.0 if needs_clean_teacher else this_read_noise)
                clean_targets: Optional[torch.Tensor] = None
                clean_teacher_logits: Optional[torch.Tensor] = None
                if needs_clean_teacher:
                    with torch.no_grad():
                        if teacher is not None:
                            clean_logits = g.model_forward(teacher, x.to(teacher_device), teacher_input_pos)
                            if float(args.consistency_weight) > 0:
                                clean_targets = clean_logits.argmax(dim=-1).to(args.device)
                            if float(args.distill_kl_weight) > 0:
                                clean_teacher_logits = clean_logits.to(args.device)
                        else:
                            clean_logits = g.model_forward(model, x, input_pos)
                            if float(args.consistency_weight) > 0:
                                clean_targets = clean_logits.argmax(dim=-1)
                            if float(args.distill_kl_weight) > 0:
                                clean_teacher_logits = clean_logits.detach()

                set_read_noise_std(this_read_noise)
                if use_write:
                    _apply_write_noise_(param_groups=noise_params, stds=write_noise_stds, seed=noise_seed, add=True)

                reset_post_matmul_output_quant_state(model)
                logits = g.model_forward(model, x, input_pos)
                if not torch.isfinite(logits).all():
                    bad_step = True
                    bad_reason = "nonfinite_logits"
                    break
                local_noisy_ce_weight = float(args.student_rollout_noisy_ce_weight) if rollout_active else float(args.noisy_ce_weight)
                try:
                    total_loss, main_loss, cons_loss_val, distill_loss_val = _compute_student_losses(
                        logits=logits,
                        y=y,
                        clean_targets=clean_targets,
                        clean_teacher_logits=clean_teacher_logits,
                        token_mask=token_mask,
                        noisy_ce_weight=local_noisy_ce_weight,
                        consistency_weight=float(args.consistency_weight),
                        distill_kl_weight=float(args.distill_kl_weight),
                        distill_temperature=float(args.distill_temperature),
                        acceptance_weight_mode=str(args.acceptance_weight_mode),
                        acceptance_topk=int(args.acceptance_topk),
                        acceptance_keep_ratio=float(args.acceptance_keep_ratio),
                        acceptance_tau=float(args.acceptance_tau),
                    )
                    total_loss, compactness_loss_val = _apply_regularizers_(
                        total_loss=total_loss,
                        trainable_named_params=trainable_named_params,
                        weight_compactness_weight=float(args.weight_compactness_weight),
                        weight_compactness_rms_mult=float(args.weight_compactness_rms_mult),
                    )
                except ValueError as exc:
                    bad_step = True
                    bad_reason = str(exc)
                    break

                if float(args.asam_rho) > 0:
                    total_loss.backward()
                    grad_norm, grads_finite = _grad_norm_and_finite_with_extra(
                        model,
                        extra_params=extra_optimizer_params,
                    )
                    if (not grads_finite) or (not math.isfinite(grad_norm)):
                        bad_step = True
                        bad_reason = "nonfinite_grad"
                        break
                    eps_by_name = _asam_ascent_(
                        trainable_named_params,
                        rho=float(args.asam_rho),
                        eta=float(args.asam_eta),
                    )
                    optimizer.zero_grad(set_to_none=True)
                    reset_post_matmul_output_quant_state(model)
                    logits = g.model_forward(model, x, input_pos)
                    if not torch.isfinite(logits).all():
                        bad_step = True
                        bad_reason = "nonfinite_logits_asam"
                        _asam_restore_(trainable_named_params, eps_by_name)
                        break
                    try:
                        total_loss, main_loss, cons_loss_val, distill_loss_val = _compute_student_losses(
                            logits=logits,
                            y=y,
                            clean_targets=clean_targets,
                            clean_teacher_logits=clean_teacher_logits,
                            token_mask=token_mask,
                            noisy_ce_weight=local_noisy_ce_weight,
                            consistency_weight=float(args.consistency_weight),
                            distill_kl_weight=float(args.distill_kl_weight),
                            distill_temperature=float(args.distill_temperature),
                            acceptance_weight_mode=str(args.acceptance_weight_mode),
                            acceptance_topk=int(args.acceptance_topk),
                            acceptance_keep_ratio=float(args.acceptance_keep_ratio),
                            acceptance_tau=float(args.acceptance_tau),
                        )
                        total_loss, compactness_loss_val = _apply_regularizers_(
                            total_loss=total_loss,
                            trainable_named_params=trainable_named_params,
                            weight_compactness_weight=float(args.weight_compactness_weight),
                            weight_compactness_rms_mult=float(args.weight_compactness_rms_mult),
                        )
                    except ValueError as exc:
                        bad_step = True
                        bad_reason = f"{exc}_asam"
                        _asam_restore_(trainable_named_params, eps_by_name)
                        break
                    (total_loss / float(args.grad_accum_steps)).backward()
                    _asam_restore_(trainable_named_params, eps_by_name)
                elif float(args.awp_lr) > 0 and float(args.awp_eps) > 0:
                    total_loss.backward()
                    grad_norm, grads_finite = _grad_norm_and_finite_with_extra(
                        model,
                        extra_params=extra_optimizer_params,
                    )
                    if (not grads_finite) or (not math.isfinite(grad_norm)):
                        bad_step = True
                        bad_reason = "nonfinite_grad"
                        break
                    delta_by_name = _awp_ascent_(
                        trainable_named_params,
                        adv_lr=float(args.awp_lr),
                        adv_eps=float(args.awp_eps),
                        eta=float(args.awp_eta),
                    )
                    optimizer.zero_grad(set_to_none=True)
                    reset_post_matmul_output_quant_state(model)
                    logits = g.model_forward(model, x, input_pos)
                    if not torch.isfinite(logits).all():
                        bad_step = True
                        bad_reason = "nonfinite_logits_awp"
                        _awp_restore_(trainable_named_params, delta_by_name)
                        break
                    try:
                        total_loss, main_loss, cons_loss_val, distill_loss_val = _compute_student_losses(
                            logits=logits,
                            y=y,
                            clean_targets=clean_targets,
                            clean_teacher_logits=clean_teacher_logits,
                            token_mask=token_mask,
                            noisy_ce_weight=local_noisy_ce_weight,
                            consistency_weight=float(args.consistency_weight),
                            distill_kl_weight=float(args.distill_kl_weight),
                            distill_temperature=float(args.distill_temperature),
                            acceptance_weight_mode=str(args.acceptance_weight_mode),
                            acceptance_topk=int(args.acceptance_topk),
                            acceptance_keep_ratio=float(args.acceptance_keep_ratio),
                            acceptance_tau=float(args.acceptance_tau),
                        )
                        total_loss, compactness_loss_val = _apply_regularizers_(
                            total_loss=total_loss,
                            trainable_named_params=trainable_named_params,
                            weight_compactness_weight=float(args.weight_compactness_weight),
                            weight_compactness_rms_mult=float(args.weight_compactness_rms_mult),
                        )
                    except ValueError as exc:
                        bad_step = True
                        bad_reason = f"{exc}_awp"
                        _awp_restore_(trainable_named_params, delta_by_name)
                        break
                    (total_loss / float(args.grad_accum_steps)).backward()
                    _awp_restore_(trainable_named_params, delta_by_name)
                else:
                    (total_loss / float(args.grad_accum_steps)).backward()
                accum_main_loss += float(main_loss.item())
                accum_cons_loss += cons_loss_val
                accum_distill_loss += distill_loss_val
                accum_compactness_loss += compactness_loss_val
                accum_loss += float(total_loss.item())
            finally:
                if use_write:
                    _apply_write_noise_(param_groups=noise_params, stds=write_noise_stds, seed=noise_seed, add=False)

            grad_norm, grads_finite = _grad_norm_and_finite_with_extra(
                model,
                extra_params=extra_optimizer_params,
            )
            if (not grads_finite) or (not math.isfinite(grad_norm)):
                bad_step = True
                bad_reason = "nonfinite_grad"
                break

        set_read_noise_std(0.0)
        if bad_step:
            skipped_nonfinite_steps += 1
            optimizer.zero_grad(set_to_none=True)
            print(f"[skip] attempt={attempt:04d} reason={bad_reason}")
            continue

        step += 1
        lr_now = _lr_for_step(step, base_lr=float(args.lr), warmup_steps=int(args.warmup_steps))
        _set_optimizer_lr(optimizer, lr_now)

        if float(args.max_grad_norm) > 0:
            grad_norm, grads_finite = _grad_norm_and_finite_with_extra(
                model,
                extra_params=extra_optimizer_params,
            )
            if (not grads_finite) or (not math.isfinite(grad_norm)):
                skipped_nonfinite_steps += 1
                optimizer.zero_grad(set_to_none=True)
                print(f"[skip] attempt={attempt:04d} reason=nonfinite_grad_preclip")
                step -= 1
                continue
            max_grad_norm = float(args.max_grad_norm)
            if grad_norm > max_grad_norm:
                _scale_grads_with_extra_(
                    model,
                    max_grad_norm / (grad_norm + 1e-6),
                    extra_params=extra_optimizer_params,
                )
        else:
            grad_norm = 0.0
        optimizer.step()

        step_time = time.perf_counter() - t0
        train_loss = accum_loss / float(args.grad_accum_steps)
        train_main_loss = accum_main_loss / float(args.grad_accum_steps)
        train_cons_loss = accum_cons_loss / float(args.grad_accum_steps)
        train_distill_loss = accum_distill_loss / float(args.grad_accum_steps)
        train_compactness_loss = accum_compactness_loss / float(args.grad_accum_steps)
        current_student_adc_clip_scale = None if student_adc_log_clip is None else float(student_adc_log_clip.detach().exp().item())

        if int(args.log_interval) > 0 and (step % int(args.log_interval) == 0):
            tok_s = float(tokens_per_step) / max(step_time, 1e-9)
            print(
                f"step={step:04d} attempt={attempt:04d} "
                f"loss={train_loss:.4f} main={train_main_loss:.4f} cons={train_cons_loss:.4f} distill={train_distill_loss:.4f} compact={train_compactness_loss:.4f} lr={lr_now:.3e} "
                f"grad_norm={grad_norm:.3f} tok/s={tok_s:.1f}"
                + ("" if current_student_adc_clip_scale is None else f" adc_clip={current_student_adc_clip_scale:.4f}")
            )

        if int(args.eval_interval) > 0 and (step % int(args.eval_interval) == 0):
            val_loss = _evaluate_clean_loss(
                model=model,
                val_stream=val_stream,
                device=args.device,
                batch_size=int(args.batch_size),
                seq_len=int(args.seq_len),
                eval_steps=int(args.eval_steps),
            )
            last_clean_val_loss = float(val_loss)
            last_clean_val_ppl = float(torch.exp(torch.tensor(val_loss)).item())
            print(f"[eval] step={step:04d} clean_val_loss={val_loss:.4f} ppl={last_clean_val_ppl:.2f}")

        if int(args.save_interval) > 0 and (step % int(args.save_interval) == 0):
            ckpt_path = args.save_dir / f"model_step_{step:04d}.pth"
            torch.save(model.state_dict(), ckpt_path)
            print(f"saved intermediate checkpoint: {ckpt_path}")

    if step < max_steps:
        raise RuntimeError(
            f"Training stopped early: completed {step}/{max_steps} steps after {attempt} attempts "
            f"(skipped_nonfinite_steps={skipped_nonfinite_steps}). "
            "Increase --max_attempt_steps or adjust training settings."
        )

    elapsed = time.perf_counter() - train_start
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.output_path)
    set_read_noise_std(0.0)
    final_clean_val_loss: Optional[float] = None
    final_clean_val_ppl: Optional[float] = None
    if int(args.eval_steps) > 0:
        final_clean_val_loss = float(
            _evaluate_clean_loss(
                model=model,
                val_stream=val_stream,
                device=args.device,
                batch_size=int(args.batch_size),
                seq_len=int(args.seq_len),
                eval_steps=int(args.eval_steps),
            )
        )
        final_clean_val_ppl = float(torch.exp(torch.tensor(final_clean_val_loss)).item())
        print(
            "[final_eval] "
            f"clean_val_loss={final_clean_val_loss:.4f} "
            f"ppl={final_clean_val_ppl:.2f}"
        )

    summary = {
        "checkpoint_path": str(args.checkpoint_path),
        "teacher_checkpoint_path": None if args.teacher_checkpoint_path is None else str(args.teacher_checkpoint_path),
        "teacher_device": None if args.teacher_checkpoint_path is None else str(teacher_device),
        "output_path": str(args.output_path),
        "noisy_ce_weight": float(args.noisy_ce_weight),
        "consistency_weight": float(args.consistency_weight),
        "distill_kl_weight": float(args.distill_kl_weight),
        "distill_temperature": float(args.distill_temperature),
        "acceptance_weight_mode": str(args.acceptance_weight_mode),
        "acceptance_topk": int(args.acceptance_topk),
        "acceptance_keep_ratio": float(args.acceptance_keep_ratio),
        "acceptance_tau": float(args.acceptance_tau),
        "asam_rho": float(args.asam_rho),
        "asam_eta": float(args.asam_eta),
        "awp_lr": float(args.awp_lr),
        "awp_eps": float(args.awp_eps),
        "awp_eta": float(args.awp_eta),
        "train_parquet": [str(p) for p in args.train_parquet],
        "val_parquet": [str(p) for p in args.val_parquet],
        "steps": int(step),
        "attempt_steps": int(attempt),
        "skipped_nonfinite_steps": int(skipped_nonfinite_steps),
        "target_steps": int(max_steps),
        "tokens_per_step": int(tokens_per_step),
        "elapsed_sec": float(elapsed),
        "mode_counts": {k: int(v) for k, v in mode_counts.items()},
        "teacher_generated_batches": int(teacher_generated_batches),
        "student_rollout_batches": int(student_rollout_batches),
        "write_noise_stds": write_noise_stds,
        "read_noise_std": float(read_noise_std),
        "student_adc_bits": int(args.student_adc_bits),
        "student_attention_quant_bits": int(args.student_attention_quant_bits),
        "student_attention_quantize_qkv": bool(args.student_attention_quantize_qkv),
        "student_attention_quantize_scores": bool(args.student_attention_quantize_scores),
        "student_attention_quantize_pv": bool(args.student_attention_quantize_pv),
        "student_attention_q_bits": None if args.student_attention_q_bits is None else int(args.student_attention_q_bits),
        "student_attention_k_bits": None if args.student_attention_k_bits is None else int(args.student_attention_k_bits),
        "student_attention_v_bits": None if args.student_attention_v_bits is None else int(args.student_attention_v_bits),
        "student_attention_score_bits": None if args.student_attention_score_bits is None else int(args.student_attention_score_bits),
        "student_attention_pv_bits": None if args.student_attention_pv_bits is None else int(args.student_attention_pv_bits),
        "student_attention_output_bits": None if args.student_attention_output_bits is None else int(args.student_attention_output_bits),
        "draft_adc_bits": int(args.student_adc_bits),
        "teacher_adc_bits": int(args.teacher_adc_bits),
        "teacher_attention_quant_bits": int(args.teacher_attention_quant_bits),
        "teacher_attention_quantize_qkv": bool(args.teacher_attention_quantize_qkv),
        "teacher_attention_quantize_scores": bool(args.teacher_attention_quantize_scores),
        "teacher_attention_quantize_pv": bool(args.teacher_attention_quantize_pv),
        "teacher_attention_q_bits": None if args.teacher_attention_q_bits is None else int(args.teacher_attention_q_bits),
        "teacher_attention_k_bits": None if args.teacher_attention_k_bits is None else int(args.teacher_attention_k_bits),
        "teacher_attention_v_bits": None if args.teacher_attention_v_bits is None else int(args.teacher_attention_v_bits),
        "teacher_attention_score_bits": None if args.teacher_attention_score_bits is None else int(args.teacher_attention_score_bits),
        "teacher_attention_pv_bits": None if args.teacher_attention_pv_bits is None else int(args.teacher_attention_pv_bits),
        "teacher_attention_output_bits": None if args.teacher_attention_output_bits is None else int(args.teacher_attention_output_bits),
        "teacher_is_clean": bool(int(args.teacher_adc_bits) == 0),
        "student_adc_stochastic_rounding": bool(args.student_adc_stochastic_rounding),
        "student_adc_threshold_jitter": float(args.student_adc_threshold_jitter),
        "student_adc_learnable_clip": bool(args.student_adc_learnable_clip),
        "student_adc_init_clip_scale": float(args.student_adc_init_clip_scale),
        "student_adc_final_clip_scale": None if student_adc_log_clip is None else float(student_adc_log_clip.detach().exp().item()),
        "student_adc_psum_splits": int(args.student_adc_psum_splits),
        "weight_compactness_weight": float(args.weight_compactness_weight),
        "weight_compactness_rms_mult": float(args.weight_compactness_rms_mult),
        "mode_probs": dict(zip(mode_dist.names, mode_dist.probs)),
        "train_buckets": None if args.train_buckets is None else [str(x) for x in args.train_buckets],
        "train_last_n_layers": int(args.train_last_n_layers),
        "trainable_stats": {k: int(v) for k, v in trainable_stats.items()},
        "teacher_generated_ratio": float(args.teacher_generated_ratio),
        "teacher_generated_prompt_len": int(args.teacher_generated_prompt_len),
        "teacher_generated_top_k": int(args.teacher_generated_top_k),
        "student_rollout_ratio": float(args.student_rollout_ratio),
        "student_rollout_prompt_len": int(args.student_rollout_prompt_len),
        "student_rollout_top_k": int(args.student_rollout_top_k),
        "student_rollout_noisy_ce_weight": float(args.student_rollout_noisy_ce_weight),
        "last_clean_val_loss": last_clean_val_loss,
        "last_clean_val_ppl": last_clean_val_ppl,
        "final_clean_val_loss": final_clean_val_loss,
        "final_clean_val_ppl": final_clean_val_ppl,
    }
    summary_path = args.save_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"saved final checkpoint: {args.output_path}")
    print(f"wrote run summary: {summary_path}")


if __name__ == "__main__":
    main()
