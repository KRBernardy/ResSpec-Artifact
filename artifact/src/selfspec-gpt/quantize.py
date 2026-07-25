# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizer import get_tokenizer, resolve_tokenizer_path

try:
    from GPTQ import GenericGPTQRunner, InputRecorder
    from eval import get_task_dict, evaluate, lm_eval
except:
    pass

from model import ModelArgs, Transformer

##### Quantization Primitives ######

DEFAULT_ADC_PARTIAL_SUM_WIDTH = 128


def _effective_adc_bits_for_accumulation(
    bits: int,
    *,
    accum_features: int,
    partial_sum_width: int = DEFAULT_ADC_PARTIAL_SUM_WIDTH,
) -> int:
    bits = int(bits)
    if bits <= 0:
        return bits

    accum_features = int(accum_features)
    partial_sum_width = int(partial_sum_width)
    if accum_features <= 0 or partial_sum_width <= 0:
        return bits

    partial_sum_count = max(1, (accum_features + partial_sum_width - 1) // partial_sum_width)
    return bits + int(partial_sum_count - 1).bit_length()

def dynamically_quantize_per_channel(x, quant_min, quant_max, target_dtype):
    # assumes symmetric quantization
    # assumes axis == 0
    # assumes dense memory format
    # TODO(future): relax ^ as needed

    # default setup for affine quantization of activations
    eps = torch.finfo(torch.float32).eps

    # get min and max
    min_val, max_val = torch.aminmax(x, dim=1)

    # calculate scales and zero_points based on min and max
    # reference: https://fburl.com/code/srbiybme
    min_val_neg = torch.min(min_val, torch.zeros_like(min_val))
    max_val_pos = torch.max(max_val, torch.zeros_like(max_val))
    device = min_val_neg.device

    # reference: https://fburl.com/code/4wll53rk
    max_val_pos = torch.max(-min_val_neg, max_val_pos)
    scales = max_val_pos / (float(quant_max - quant_min) / 2)
    # ensure scales is the same dtype as the original tensor
    scales = torch.clamp(scales, min=eps).to(x.dtype)
    zero_points = torch.zeros(min_val_neg.size(), dtype=torch.int64, device=device)

    # quantize based on qmin/qmax/scales/zp
    # reference: https://www.internalfb.com/code/fbsource/[8edc275012b1]/fbcode/caffe2/torch/ao/quantization/fx/_decomposed.py?lines=63
    x_div = x / scales.unsqueeze(-1)
    x_round = torch.round(x_div)
    x_zp = x_round + zero_points.unsqueeze(-1)
    quant = torch.clamp(x_zp, quant_min, quant_max).to(target_dtype)

    return quant, scales, zero_points

def get_group_qparams(w, n_bit=4, groupsize=128):
    # needed for GPTQ with padding
    if groupsize > w.shape[-1]:
        groupsize = w.shape[-1]
    assert groupsize > 1
    assert w.shape[-1] % groupsize == 0
    assert w.dim() == 2

    to_quant = w.reshape(-1, groupsize)
    assert torch.isnan(to_quant).sum() == 0

    max_val = to_quant.amax(dim=1, keepdim=True)
    min_val = to_quant.amin(dim=1, keepdim=True)
    max_int = 2**n_bit - 1
    scales = (max_val - min_val).clamp(min=1e-6) / max_int
    zeros = min_val + scales * (2 ** (n_bit - 1))
    return scales.to(torch.bfloat16).reshape(w.shape[0], -1), zeros.to(
        torch.bfloat16
    ).reshape(w.shape[0], -1)


def pack_scales_and_zeros(scales, zeros):
    assert scales.shape == zeros.shape
    assert scales.dtype == torch.bfloat16
    assert zeros.dtype == torch.bfloat16
    return (
        torch.cat(
            [
                scales.reshape(scales.size(0), scales.size(1), 1),
                zeros.reshape(zeros.size(0), zeros.size(1), 1),
            ],
            2,
        )
        .transpose(0, 1)
        .contiguous()
    )


def unpack_scales_and_zeros(scales_and_zeros):
    assert len(scales_and_zeros.shape) == 3 and scales_and_zeros.shape[2] == 2
    assert scales_and_zeros.dtype == torch.float
    return torch.split(scales_and_zeros.transpose(0, 1), 1, 2)


def group_quantize_tensor_from_qparams(w, scales, zeros, n_bit=4, groupsize=128):
    assert groupsize > 1
    # needed for GPTQ single column quantize
    if groupsize > w.shape[-1] and scales.shape[-1] == 1:
        groupsize = w.shape[-1]

    assert w.shape[-1] % groupsize == 0
    assert w.dim() == 2

    to_quant = w.reshape(-1, groupsize)
    assert torch.isnan(to_quant).sum() == 0

    scales = scales.reshape(-1, 1)
    zeros = zeros.reshape(-1, 1)
    min_val = zeros - scales * (2 ** (n_bit - 1))
    max_int = 2**n_bit - 1
    min_int = 0
    w_int32 = (
        to_quant.sub(min_val)
        .div(scales)
        .round()
        .clamp_(min_int, max_int)
        .to(torch.int32)
        .reshape_as(w)
    )

    return w_int32


def group_quantize_tensor(w, n_bit=4, groupsize=128):
    scales, zeros = get_group_qparams(w, n_bit, groupsize)
    w_int32 = group_quantize_tensor_from_qparams(w, scales, zeros, n_bit, groupsize)
    scales_and_zeros = pack_scales_and_zeros(scales, zeros)
    return w_int32, scales_and_zeros


def group_dequantize_tensor_from_qparams(
    w_int32, scales, zeros, n_bit=4, groupsize=128
):
    assert groupsize > 1
    # needed for GPTQ single column dequantize
    if groupsize > w_int32.shape[-1] and scales.shape[-1] == 1:
        groupsize = w_int32.shape[-1]
    assert w_int32.shape[-1] % groupsize == 0
    assert w_int32.dim() == 2

    w_int32_grouped = w_int32.reshape(-1, groupsize)
    scales = scales.reshape(-1, 1)
    zeros = zeros.reshape(-1, 1)

    w_dq = (
        w_int32_grouped.sub(2 ** (n_bit - 1)).mul(scales).add(zeros).reshape_as(w_int32)
    )
    return w_dq


def group_dequantize_tensor(w_int32, scales_and_zeros, n_bit=4, groupsize=128):
    scales, zeros = unpack_scales_and_zeros(scales_and_zeros)
    return group_dequantize_tensor_from_qparams(
        w_int32, scales, zeros, n_bit, groupsize
    )

class QuantHandler:
    def __init__(self, mod):
        self.mod = mod

    def create_quantized_state_dict(self) -> "StateDict":
        pass

    def convert_for_runtime(self) -> "nn.Module":
        pass

class GPTQQuantHandler(QuantHandler):
    """
    This class implements a GPTQ QuantHandler that can be used to apply GPTQ to a model in concert with the GenericGPTQRunner class.
    Unlike the base QuantHandler class, the user does not need to implement the create_quantized_state_dict, instead they have to reimplement
    __init__ such that it defines the functions for the quantization mode. User is expected to reimplement convert_for_runtime.

    The following functions (which must be defined in __init__) are used to define the quantization mode for both GPTQ and
    create_quantized_state_dict. Here is a description of each function.

    get_qparams_func:
        A function that calculates the quantization qparams for an input tensor.
        Args:
            weight: A 2d weight tensor with non-integer dtype.
        Returns:
            qparams: it can have any format but will need to be handled by the other defined functions below.

    quantize_func:
        A function that applies quantization to an input tensor. It should be noted
        that this function needs to be able to handle quantizing the entire weight tensor, a single group,
        or a single column.
        Args:
            weight: A 2d weight tensor with non-integer dtype.
            qparams: the output from get_qparams_func
        Returns:
            quantized_weight: A 2d quantized weight tensor (generally with an integer dtype)


    dequantize_func:
        A function that dequantizes an input quantized weight tensor. It should be noted
        that this function needs to be able to handle dequantizing the entire weight tensor, a single group,
        or a single column.
        Args:
            quantized_weight: A 2d quantized weight tensor (generally with an integer dtype)
            qparams: the output from get_qparams_func
        Returns:
            weight: A 2d weight tensor with non-integer dtype.

    combine_qparams_list_func:
        A function that combines several qparams into one qparam.
        Args:
            qparams_list: a list of qparams objects, each obtained by calling get_qparams_func
            on a single group from a weight tensor
        Returns:
            qparams: an object of the same format as the qparams above.

    skip_layer_func:
        A function that determines which linear layers should be skipped during GPTQ
        Args:
            weight: A 2d weight tensor with non-integer dtype.
        Returns:
            skip: boolean indicating whether layer should be skipped

    make_names_and_values_dict_func:
        A function that prepares the qparams and quantized_weight and creates a dictionary indicating how they
        should be inserted into the state_dict. Generally any packing of the weight and qparams should be done here.
        Args:
            quantized_weight: A 2d quantized weight tensor (generally with an integer dtype)
            qparams: the output from get_qparams_func
        Returns:
            names_and_values_dict: a dictionary mapping the name of the parameters of the quantized module to the
            corresponding quantized weights and qparams.
    """
    def __init__(self):
        assert self.mod is not None
        assert self.get_qparams_func is not None
        assert self.quantize_func is not None
        assert self.dequantize_func is not None
        assert self.combine_qparams_list_func is not None
        assert self.make_names_and_values_dict_func is not None

    @staticmethod
    def get_inputs(model, tokenizer, calibration_tasks, calibration_limit, calibration_seq_length, pad_calibration_inputs) -> "MultiInput":
        input_recorder = InputRecorder(
            model,
            tokenizer,
            calibration_seq_length,
            pad_calibration_inputs,
        )

        try:
            lm_eval.tasks.initialize_tasks()
        except:
            pass
        task_dict = get_task_dict(calibration_tasks)
        print("Obtaining GPTQ calibration inputs on: ", calibration_tasks)

        evaluate(
            input_recorder,
            task_dict,
            limit=calibration_limit,
        )
        inputs = input_recorder.get_recorded_inputs()
        assert inputs is not None, (
            f"No inputs were collected, use a task other than {calibration_tasks}, "+
            f"use option pad_calibration_inputs, or decrease calibration_sequence_length (currently "+
            f"{calibration_seq_length})"
        )
        print(f"Obtained {len(inputs[0].values)} calibration samples")
        return inputs

    @torch.no_grad()
    def create_quantized_state_dict(
        self,
        tokenizer,
        blocksize,
        percdamp,
        groupsize,
        calibration_tasks,
        calibration_limit,
        calibration_seq_length,
        pad_calibration_inputs,
    ) -> "StateDict":
        inputs = GPTQQuantHandler.get_inputs(self.mod, tokenizer, calibration_tasks, calibration_limit, calibration_seq_length, pad_calibration_inputs)
        print("Tracing model for GPTQ")
        GPTQ_runner = GenericGPTQRunner(
            self.mod,
            inputs,
            blocksize,
            percdamp,
            groupsize,
        ).configure_quantization_mode(
            self.get_qparams_func,
            self.quantize_func,
            self.dequantize_func,
            self.combine_qparams_list_func,
            self.make_names_and_values_dict_func,
            self.skip_layer_func
        )

        print("Applying GPTQ to weights")
        GPTQ_runner.run()
        return GPTQ_runner.get_quantized_state_dict()

    def convert_for_runtime(self) -> "nn.Module":
        pass

##### Weight-only int8 per-channel quantized code ######

def replace_linear_weight_only_int8_per_channel(module):
    for name, child in module.named_children():
        if isinstance(child, nn.Linear):
            setattr(module, name, WeightOnlyInt8Linear(child.in_features, child.out_features))
        else:
            replace_linear_weight_only_int8_per_channel(child)

class WeightOnlyInt8QuantHandler:
    def __init__(self, mod, *, act_quant: bool = False):
        self.mod = mod
        self.act_quant = bool(act_quant)

    @torch.no_grad()
    def create_quantized_state_dict(self):
        cur_state_dict = self.mod.state_dict()
        for fqn, mod in self.mod.named_modules():
            if isinstance(mod, torch.nn.Linear):
                int8_weight, scales, _ = dynamically_quantize_per_channel(mod.weight.float(), -128, 127, torch.int8)
                cur_state_dict[f"{fqn}.weight"] = int8_weight
                cur_state_dict[f"{fqn}.scales"] = scales.to(mod.weight.dtype)

        return cur_state_dict

    def convert_for_runtime(self):
        if self.act_quant:
            replace_linear_weight_only_int8_per_channel_act_quant(self.mod)
        else:
            replace_linear_weight_only_int8_per_channel(self.mod)
        return self.mod


class WeightOnlyInt8Linear(torch.nn.Module):
    __constants__ = ['in_features', 'out_features']
    in_features: int
    out_features: int
    weight: torch.Tensor

    def __init__(self, in_features: int, out_features: int, bias: bool = True,
                 device=None, dtype=None) -> None:
        factory_kwargs = {'device': device, 'dtype': dtype}
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("weight", torch.empty((out_features, in_features), dtype=torch.int8))
        self.register_buffer("scales", torch.ones(out_features, dtype=torch.bfloat16))
        self.output_quant_bits = 0
        self.output_quant_partial_sum_width = DEFAULT_ADC_PARTIAL_SUM_WIDTH

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        out = F.linear(input, self.weight.to(dtype=input.dtype)) * self.scales
        if self.output_quant_bits:
            out = fake_quantize_per_token_symmetric(
                out,
                bits=_effective_adc_bits_for_accumulation(
                    int(self.output_quant_bits),
                    accum_features=int(self.in_features),
                    partial_sum_width=int(self.output_quant_partial_sum_width),
                ),
            )
        return out


def _quantize_activation_per_row_int8(x: torch.Tensor, *, eps: float = 1e-8) -> tuple[torch.Tensor, torch.Tensor]:
    # x: [N, K] float
    x_f = x.float()
    absmax = x_f.abs().amax(dim=1, keepdim=True)
    scale = absmax / 127.0
    scale = torch.clamp(scale, min=eps)
    x_int = torch.clamp((x_f / scale).round(), -128, 127).to(torch.int8)
    return x_int, scale.squeeze(1)


def _int_mm_padded(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    # CUDA aten._int_mm requires x.size(0) > 16 (M dimension). Pad rows if needed.
    n = x.size(0)
    if x.device.type == "cuda" and n <= 16:
        pad = 17 - n
        x = torch.cat([x, torch.zeros(pad, x.size(1), dtype=x.dtype, device=x.device)], dim=0)
        y = torch.ops.aten._int_mm(x, w)
        return y[:n]
    return torch.ops.aten._int_mm(x, w)


class WeightOnlyInt8ActQuantLinear(torch.nn.Module):
    __constants__ = ["in_features", "out_features"]
    in_features: int
    out_features: int
    weight: torch.Tensor

    def __init__(self, in_features: int, out_features: int, bias: bool = True, device=None, dtype=None) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("weight", torch.empty((out_features, in_features), dtype=torch.int8))
        self.register_buffer("scales", torch.ones(out_features, dtype=torch.bfloat16))
        self.output_quant_bits = 0
        self.output_quant_partial_sum_width = DEFAULT_ADC_PARTIAL_SUM_WIDTH

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        origin_x_size = input.size()
        x = input.reshape(-1, origin_x_size[-1])
        x_int8, x_scale = _quantize_activation_per_row_int8(x)
        y_int32 = _int_mm_padded(x_int8, self.weight.t())
        y = y_int32.float() * x_scale[:, None] * self.scales.float()[None, :]
        y = y.reshape(origin_x_size[:-1] + (self.out_features,))
        y = y.to(dtype=input.dtype)
        if self.output_quant_bits:
            y = fake_quantize_per_token_symmetric(
                y,
                bits=_effective_adc_bits_for_accumulation(
                    int(self.output_quant_bits),
                    accum_features=int(self.in_features),
                    partial_sum_width=int(self.output_quant_partial_sum_width),
                ),
            )
        return y


def replace_linear_weight_only_int8_per_channel_act_quant(module):
    for name, child in module.named_children():
        if isinstance(child, nn.Linear):
            setattr(module, name, WeightOnlyInt8ActQuantLinear(child.in_features, child.out_features))
        else:
            replace_linear_weight_only_int8_per_channel_act_quant(child)


class FakeActQuantLinear(torch.nn.Module):
    __constants__ = ["in_features", "out_features"]
    in_features: int
    out_features: int
    weight: torch.Tensor

    def __init__(self, weight: torch.Tensor):
        super().__init__()
        self.in_features = int(weight.size(1))
        self.out_features = int(weight.size(0))
        self.weight = torch.nn.Parameter(weight)
        self.output_quant_bits = 0
        self.output_quant_partial_sum_width = DEFAULT_ADC_PARTIAL_SUM_WIDTH

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        origin_x_size = input.size()
        x = input.reshape(-1, origin_x_size[-1])
        x_int8, x_scale = _quantize_activation_per_row_int8(x)
        x_dq = x_int8.float() * x_scale[:, None]
        x_dq = x_dq.reshape(origin_x_size).to(dtype=input.dtype)
        out = F.linear(x_dq, self.weight)
        if self.output_quant_bits:
            out = fake_quantize_per_token_symmetric(
                out,
                bits=_effective_adc_bits_for_accumulation(
                    int(self.output_quant_bits),
                    accum_features=int(self.in_features),
                    partial_sum_width=int(self.output_quant_partial_sum_width),
                ),
            )
        return out


class FpOutputQuantLinear(torch.nn.Module):
    __constants__ = ["in_features", "out_features"]
    in_features: int
    out_features: int

    def __init__(self, linear: nn.Linear):
        super().__init__()
        self.in_features = int(linear.in_features)
        self.out_features = int(linear.out_features)
        self.weight = linear.weight
        if linear.bias is None:
            self.bias = None
        else:
            self.bias = linear.bias
        self.output_quant_bits = 0
        self.output_quant_stochastic_rounding = False
        self.output_quant_threshold_jitter = 0.0
        self.output_quant_training_only = True
        self.output_quant_clip_scale = None
        self.output_quant_partial_sum_width = DEFAULT_ADC_PARTIAL_SUM_WIDTH
        self.output_quant_psum_splits = 1
        self.output_quant_psum_training_only = True
        self.output_quant_delta_readout = False
        self.output_quant_delta_dac_bits = 0
        self.output_quant_prev_reconstructed = None
        self.output_quant_prev_reconstructed_psums = None

    def reset_output_quant_state(self) -> None:
        self.output_quant_prev_reconstructed = None
        self.output_quant_prev_reconstructed_psums = None

    def _current_quant_kwargs(self) -> tuple[bool, float, object]:
        apply_stochastic = bool(self.output_quant_stochastic_rounding)
        apply_jitter = float(self.output_quant_threshold_jitter)
        if bool(self.output_quant_training_only) and (not self.training):
            apply_stochastic = False
            apply_jitter = 0.0
        clip_scale = self.output_quant_clip_scale
        if callable(clip_scale):
            clip_scale = clip_scale()
        return apply_stochastic, apply_jitter, clip_scale

    def _fake_quantize_with_bits(
        self,
        x: torch.Tensor,
        *,
        bits: int,
        apply_stochastic: bool,
        apply_jitter: float,
        clip_scale,
    ) -> torch.Tensor:
        return fake_quantize_per_token_symmetric(
            x,
            bits=int(bits),
            stochastic_rounding=apply_stochastic,
            threshold_jitter=apply_jitter,
            clip_scale=clip_scale,
        )

    def _fake_quantize_output(
        self,
        x: torch.Tensor,
        *,
        accum_features: int | None = None,
        add_partial_sum_bits: bool = True,
        apply_stochastic: bool,
        apply_jitter: float,
        clip_scale,
    ) -> torch.Tensor:
        bits = int(self.output_quant_bits)
        if add_partial_sum_bits:
            bits = _effective_adc_bits_for_accumulation(
                bits,
                accum_features=int(self.in_features if accum_features is None else accum_features),
                partial_sum_width=int(self.output_quant_partial_sum_width),
            )
        return self._fake_quantize_with_bits(
            x,
            bits=bits,
            apply_stochastic=apply_stochastic,
            apply_jitter=apply_jitter,
            clip_scale=clip_scale,
        )

    def _apply_delta_readout_quant(
        self,
        out: torch.Tensor,
        *,
        accum_features: int | None = None,
        add_partial_sum_bits: bool = True,
        apply_stochastic: bool,
        apply_jitter: float,
        clip_scale,
    ) -> torch.Tensor:
        if out.numel() == 0:
            return out

        original_shape = out.shape
        if out.dim() == 1:
            seq_view = out.view(1, 1, -1)
            restore = lambda y: y.view(original_shape)
        elif out.dim() == 2:
            seq_view = out.unsqueeze(1)
            restore = lambda y: y.squeeze(1)
        elif out.dim() == 3:
            seq_view = out
            restore = lambda y: y
        else:
            batch = int(torch.tensor(original_shape[:-2]).prod().item())
            seq_view = out.reshape(batch, original_shape[-2], original_shape[-1])
            restore = lambda y: y.reshape(original_shape)

        prev = self.output_quant_prev_reconstructed
        expected_shape = (seq_view.size(0), seq_view.size(-1))
        if (
            prev is None
            or tuple(prev.shape) != expected_shape
            or prev.device != seq_view.device
            or prev.dtype != seq_view.dtype
        ):
            prev = None

        reconstructed_steps = []
        for token_idx in range(seq_view.size(1)):
            current = seq_view[:, token_idx, :]
            if prev is None:
                current_reconstructed = self._fake_quantize_output(
                    current,
                    accum_features=int(self.in_features if accum_features is None else accum_features),
                    add_partial_sum_bits=bool(add_partial_sum_bits),
                    apply_stochastic=apply_stochastic,
                    apply_jitter=apply_jitter,
                    clip_scale=clip_scale,
                )
            else:
                prev_feedback = prev
                if int(self.output_quant_delta_dac_bits) > 0:
                    prev_feedback = self._fake_quantize_with_bits(
                        prev,
                        bits=int(self.output_quant_delta_dac_bits),
                        apply_stochastic=False,
                        apply_jitter=0.0,
                        clip_scale=None,
                    )
                delta = current - prev_feedback
                delta_reconstructed = self._fake_quantize_output(
                    delta,
                    accum_features=int(self.in_features if accum_features is None else accum_features),
                    add_partial_sum_bits=bool(add_partial_sum_bits),
                    apply_stochastic=apply_stochastic,
                    apply_jitter=apply_jitter,
                    clip_scale=clip_scale,
                )
                # The DAC-limited baseline affects the analog subtraction path, while
                # the digital feedback register still adds back the stored previous output.
                current_reconstructed = prev + delta_reconstructed
            reconstructed_steps.append(current_reconstructed)
            prev = current_reconstructed.detach()

        self.output_quant_prev_reconstructed = prev
        return restore(torch.stack(reconstructed_steps, dim=1))

    def _apply_delta_readout_quant_psum(
        self,
        input: torch.Tensor,
        *,
        apply_stochastic: bool,
        apply_jitter: float,
        clip_scale,
    ) -> torch.Tensor:
        psum_splits = int(self.output_quant_psum_splits)
        x_chunks = torch.tensor_split(input, psum_splits, dim=-1)
        w_chunks = torch.tensor_split(self.weight, psum_splits, dim=1)

        prev_psums = self.output_quant_prev_reconstructed_psums
        if prev_psums is None or len(prev_psums) != psum_splits:
            prev_psums = [None] * psum_splits

        reconstructed_partials = []
        next_prev_psums = []
        for prev_partial, x_chunk, w_chunk in zip(prev_psums, x_chunks, w_chunks):
            partial = F.linear(x_chunk, w_chunk, None)
            self.output_quant_prev_reconstructed = prev_partial
            partial_reconstructed = self._apply_delta_readout_quant(
                partial,
                accum_features=int(x_chunk.size(-1)),
                add_partial_sum_bits=False,
                apply_stochastic=apply_stochastic,
                apply_jitter=apply_jitter,
                clip_scale=clip_scale,
            )
            reconstructed_partials.append(partial_reconstructed)
            next_prev_psums.append(self.output_quant_prev_reconstructed)

        self.output_quant_prev_reconstructed_psums = next_prev_psums
        self.output_quant_prev_reconstructed = None

        out = None
        for partial in reconstructed_partials:
            out = partial if out is None else (out + partial)
        if self.bias is not None:
            out = out + self.bias
        return out

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.output_quant_bits:
            apply_stochastic, apply_jitter, clip_scale = self._current_quant_kwargs()
            use_psum = int(self.output_quant_psum_splits) > 1
            if bool(self.output_quant_psum_training_only) and (not self.training):
                use_psum = False
            if bool(self.output_quant_delta_readout):
                if use_psum:
                    out = self._apply_delta_readout_quant_psum(
                        input,
                        apply_stochastic=apply_stochastic,
                        apply_jitter=apply_jitter,
                        clip_scale=clip_scale,
                    )
                else:
                    out = F.linear(input, self.weight, self.bias)
                    out = self._apply_delta_readout_quant(
                        out,
                        apply_stochastic=apply_stochastic,
                        apply_jitter=apply_jitter,
                        clip_scale=clip_scale,
                    )
            elif use_psum:
                x_chunks = torch.tensor_split(input, int(self.output_quant_psum_splits), dim=-1)
                w_chunks = torch.tensor_split(self.weight, int(self.output_quant_psum_splits), dim=1)
                out = None
                for x_chunk, w_chunk in zip(x_chunks, w_chunks):
                    partial = F.linear(x_chunk, w_chunk, None)
                    partial = self._fake_quantize_output(
                        partial,
                        accum_features=int(x_chunk.size(-1)),
                        add_partial_sum_bits=False,
                        apply_stochastic=apply_stochastic,
                        apply_jitter=apply_jitter,
                        clip_scale=clip_scale,
                    )
                    out = partial if out is None else (out + partial)
                if self.bias is not None:
                    out = out + self.bias
            else:
                out = F.linear(input, self.weight, self.bias)
                out = self._fake_quantize_output(
                    out,
                    accum_features=int(self.in_features),
                    apply_stochastic=apply_stochastic,
                    apply_jitter=apply_jitter,
                    clip_scale=clip_scale,
                )
        else:
            out = F.linear(input, self.weight, self.bias)
        return out


def replace_linear_fp_output_quant(module: torch.nn.Module) -> None:
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, name, FpOutputQuantLinear(child))
        else:
            replace_linear_fp_output_quant(child)


def replace_linear_fake_act_quant(module):
    for name, child in module.named_children():
        if isinstance(child, nn.Linear):
            setattr(module, name, FakeActQuantLinear(child.weight.detach().to(dtype=child.weight.dtype)))
        else:
            replace_linear_fake_act_quant(child)


def fake_quantize_per_token_symmetric(
    x: torch.Tensor,
    *,
    bits: int,
    stochastic_rounding: bool = False,
    threshold_jitter: float = 0.0,
    clip_scale = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    if bits <= 0:
        return x
    if not x.is_floating_point():
        return x
    if bits < 2 or bits > 32:
        raise ValueError("bits must be an integer in [2, 32]")
    if float(threshold_jitter) < 0:
        raise ValueError("threshold_jitter must be >= 0")

    qmin = -(1 << (bits - 1))
    qmax = (1 << (bits - 1)) - 1

    origin = x.size()
    if x.numel() == 0:
        return x
    x2 = x.reshape(-1, origin[-1]).float()
    absmax = x2.abs().amax(dim=1, keepdim=True)
    clip_bound = absmax
    if clip_scale is not None:
        if isinstance(clip_scale, torch.Tensor):
            clip_scale_t = clip_scale.to(device=x2.device, dtype=x2.dtype)
        else:
            clip_scale_t = torch.tensor(float(clip_scale), device=x2.device, dtype=x2.dtype)
        clip_bound = torch.clamp(absmax * clip_scale_t, min=eps)
        x2 = x2.clamp(min=-clip_bound, max=clip_bound)
    scale = clip_bound / float(qmax)
    scale = torch.clamp(scale, min=eps)
    x_scaled = x2 / scale
    if float(threshold_jitter) > 0:
        x_scaled = x_scaled + (torch.rand_like(x_scaled) * 2.0 - 1.0) * float(threshold_jitter)
    if stochastic_rounding:
        q_floor = torch.floor(x_scaled)
        q = q_floor + torch.bernoulli((x_scaled - q_floor).clamp_(0.0, 1.0))
    else:
        q = torch.round(x_scaled)
    q = torch.clamp(q, qmin, qmax)
    y = (q * scale).reshape(origin)
    return y.to(dtype=x.dtype)


def set_post_matmul_output_quant_bits(module: torch.nn.Module, bits: int) -> None:
    bits = int(bits)
    if bits == 0:
        return
    if bits < 2 or bits > 16:
        raise ValueError("post-matmul quantization bits must be 0 or an integer in [2, 16]")

    replace_linear_fp_output_quant(module)
    for child in module.modules():
        if hasattr(child, "output_quant_bits"):
            child.output_quant_bits = bits


def set_post_matmul_output_quant_stochastic_mode(
    module: torch.nn.Module,
    *,
    stochastic_rounding: bool = False,
    threshold_jitter: float = 0.0,
    training_only: bool = True,
) -> None:
    if float(threshold_jitter) < 0:
        raise ValueError("post-matmul threshold jitter must be >= 0")

    for child in module.modules():
        if hasattr(child, "output_quant_bits"):
            child.output_quant_stochastic_rounding = bool(stochastic_rounding)
            child.output_quant_threshold_jitter = float(threshold_jitter)
            child.output_quant_training_only = bool(training_only)


def set_post_matmul_output_quant_clip_scale(module: torch.nn.Module, clip_scale) -> None:
    for child in module.modules():
        if hasattr(child, "output_quant_bits"):
            child.output_quant_clip_scale = clip_scale


def set_post_matmul_output_quant_partial_sum_width(
    module: torch.nn.Module,
    *,
    partial_sum_width: int = DEFAULT_ADC_PARTIAL_SUM_WIDTH,
) -> None:
    partial_sum_width = int(partial_sum_width)
    if partial_sum_width < 0:
        raise ValueError("post-matmul partial_sum_width must be >= 0")

    for child in module.modules():
        if hasattr(child, "output_quant_bits"):
            child.output_quant_partial_sum_width = partial_sum_width


def set_post_matmul_output_quant_delta_mode(
    module: torch.nn.Module,
    *,
    delta_readout: bool = False,
) -> None:
    for child in module.modules():
        if hasattr(child, "output_quant_bits"):
            child.output_quant_delta_readout = bool(delta_readout)
            if hasattr(child, "reset_output_quant_state"):
                child.reset_output_quant_state()


def set_post_matmul_output_quant_delta_dac_bits(
    module: torch.nn.Module,
    *,
    bits: int = 0,
) -> None:
    bits = int(bits)
    if bits != 0 and (bits < 2 or bits > 16):
        raise ValueError("delta-readout DAC bits must be 0 or an integer in [2, 16]")

    for child in module.modules():
        if hasattr(child, "output_quant_bits"):
            child.output_quant_delta_dac_bits = bits
            if hasattr(child, "reset_output_quant_state"):
                child.reset_output_quant_state()


def reset_post_matmul_output_quant_state(module: torch.nn.Module) -> None:
    for child in module.modules():
        if hasattr(child, "reset_output_quant_state"):
            child.reset_output_quant_state()


def set_post_matmul_output_quant_psum_mode(
    module: torch.nn.Module,
    *,
    psum_splits: int = 1,
    training_only: bool = True,
) -> None:
    psum_splits = int(psum_splits)
    if psum_splits < 1:
        raise ValueError("post-matmul psum_splits must be >= 1")

    for child in module.modules():
        if hasattr(child, "output_quant_bits"):
            child.output_quant_psum_splits = psum_splits
            child.output_quant_psum_training_only = bool(training_only)

##### weight only int4 per channel groupwise quantized code ######

def prepare_int4_weight_and_scales_and_zeros(weight_bf16, groupsize, inner_k_tiles):
    weight_int32, scales_and_zeros = group_quantize_tensor(
        weight_bf16, n_bit=4, groupsize=groupsize
    )
    weight_int4pack = torch.ops.aten._convert_weight_to_int4pack(weight_int32, inner_k_tiles)
    return weight_int4pack, scales_and_zeros


def linear_forward_int4(x, weight_int4pack, scales_and_zeros, out_features, groupsize):
    origin_x_size = x.size()
    x = x.reshape(-1, origin_x_size[-1])
    c = torch.ops.aten._weight_int4pack_mm(x, weight_int4pack, groupsize, scales_and_zeros)
    new_shape = origin_x_size[:-1] + (out_features,)
    c = c.reshape(new_shape)
    return c


def _check_linear_int4_k(k, groupsize = 1, inner_k_tiles = 1):
    return k % groupsize == 0 and k % (inner_k_tiles * 16) == 0

def replace_linear_int4(module, groupsize, inner_k_tiles, padding):
    for name, child in module.named_children():
        if isinstance(child, nn.Linear):
            if _check_linear_int4_k(child.in_features, groupsize, inner_k_tiles):
                setattr(module, name, WeightOnlyInt4Linear(
                    child.in_features, child.out_features, bias=False,
                    groupsize=groupsize, inner_k_tiles=inner_k_tiles, padding=False,
                ))
            elif padding:
                setattr(module, name, WeightOnlyInt4Linear(
                    child.in_features, child.out_features, bias=False,
                    groupsize=groupsize, inner_k_tiles=inner_k_tiles, padding=True,
                ))
        else:
            replace_linear_int4(child, groupsize, inner_k_tiles, padding)


class WeightOnlyInt4QuantHandler:
    def __init__(self, mod, groupsize=128, inner_k_tiles=8, padding=True):
        self.mod = mod
        self.groupsize = groupsize
        self.inner_k_tiles = inner_k_tiles
        self.padding = padding
        assert groupsize in [32, 64, 128, 256]
        assert inner_k_tiles in [2, 4, 8]

    @torch.no_grad()
    def create_quantized_state_dict(self, use_cuda = True):
        if use_cuda:
            device="cuda"
        else:
            device="cpu"

        cur_state_dict = self.mod.state_dict()
        for fqn, mod in self.mod.named_modules():
            if isinstance(mod, torch.nn.Linear):
                assert not mod.bias
                out_features = mod.out_features
                in_features = mod.in_features
                assert out_features % 8 == 0, "require out_features % 8 == 0"
                print(f"linear: {fqn}, in={in_features}, out={out_features}")

                weight = mod.weight.data
                if not _check_linear_int4_k(in_features, self.groupsize, self.inner_k_tiles):
                    if self.padding:
                        from model import find_multiple
                        import torch.nn.functional as F
                        print(f"warning: {fqn} is padded to satisfy in_features % 1024 == 0")
                        padded_in_features = find_multiple(in_features, 1024)
                        weight = F.pad(weight, pad=(0, padded_in_features - in_features))
                    else:
                        print(f"warning: {fqn} is skipped, int4 requires that in_features is 32, 64, or is divisible by 1024, " +
                            "and that groupsize and inner_k_tiles*16 evenly divide into it")
                        continue
                weight_int4pack, scales_and_zeros = prepare_int4_weight_and_scales_and_zeros(
                    weight.to(torch.bfloat16).to(device=device), self.groupsize, self.inner_k_tiles
                )
                cur_state_dict[f"{fqn}.weight"] = weight_int4pack.to('cpu')
                cur_state_dict[f"{fqn}.scales_and_zeros"] = scales_and_zeros.to('cpu')

        return cur_state_dict

    def convert_for_runtime(self):
        replace_linear_int4(self.mod, self.groupsize, self.inner_k_tiles, self.padding)
        return self.mod

class WeightOnlyInt4GPTQQuantHandler(GPTQQuantHandler):
    def __init__(self, mod, groupsize=128, inner_k_tiles=8, padding=True):
        from model import find_multiple
        self.mod = mod
        self.groupsize = groupsize
        self.inner_k_tiles = inner_k_tiles
        self.padding = padding
        self.get_qparams_func = lambda w: get_group_qparams(w, 4, groupsize)
        self.quantize_func = lambda w, qparams: \
            group_quantize_tensor_from_qparams(w, qparams[0], qparams[1], 4, groupsize)
        self.dequantize_func = lambda q, qparams: \
            group_dequantize_tensor_from_qparams(q, qparams[0], qparams[1], 4, groupsize).float()
        self.combine_qparams_list_func = lambda qparams_list: \
            [torch.cat(x, dim=1) for x in zip(*qparams_list)]
        # skip unless padding=True or its correctly sized
        self.skip_layer_func = lambda linear_weight: not (
            _check_linear_int4_k(linear_weight.shape[-1], groupsize, inner_k_tiles) or padding
        )
        # we need to do the padding here, both for q and the qparams if necessary
        def make_names_and_values_dict_func(q, qparams):
            k = q.shape[1]
            new_k = find_multiple(k, 1024)
            # how much we need to pad the weight
            delta_k = new_k - q.shape[1]
            final_q = torch.ops.aten._convert_weight_to_int4pack(F.pad(q, pad=(0, delta_k)), inner_k_tiles)
            scales_and_zeros = pack_scales_and_zeros(*qparams)
            # how many new groups we need for padded weight
            delta_groups = new_k // groupsize - scales_and_zeros.shape[0]
            final_s_and_z = F.pad(scales_and_zeros, pad=(0,0,0,0,0, delta_groups), value=1)
            return {"weight": final_q, "scales_and_zeros": final_s_and_z}
        self.make_names_and_values_dict_func = make_names_and_values_dict_func
        super().__init__()


    def convert_for_runtime(self):
        replace_linear_int4(self.mod, self.groupsize, self.inner_k_tiles, self.padding)
        return self.mod

class WeightOnlyInt4Linear(torch.nn.Module):
    __constants__ = ['in_features', 'out_features']
    in_features: int
    out_features: int
    weight: torch.Tensor

    def __init__(
            self, in_features: int, out_features: int,
            bias=True, device=None, dtype=None, groupsize: int = 128, inner_k_tiles: int = 8, padding: bool = True,
    ) -> None:
        super().__init__()
        self.padding = padding
        if padding:
            from model import find_multiple
            self.origin_in_features = in_features
            in_features = find_multiple(in_features, 1024)

        self.in_features = in_features
        self.out_features = out_features
        assert not bias, "require bias=False"
        self.groupsize = groupsize
        self.inner_k_tiles = inner_k_tiles

        assert out_features % 8 == 0, "require out_features % 8 == 0"
        assert in_features % (inner_k_tiles * 16) == 0, "require in_features % (innerKTiles * 16) == 0"
        self.register_buffer(
            "weight",
            torch.empty((out_features // 8, in_features // (inner_k_tiles * 16), 32, inner_k_tiles // 2), dtype=torch.int32)
        )
        self.register_buffer(
            "scales_and_zeros",
            torch.empty((in_features // groupsize, out_features, 2), dtype=torch.bfloat16)
        )

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        input = input.to(torch.bfloat16)
        if self.padding:
            import torch.nn.functional as F
            input = F.pad(input, pad=(0, self.in_features - self.origin_in_features))
        return linear_forward_int4(
            input,
            self.weight, self.scales_and_zeros, self.out_features, self.groupsize
        )


def quantize(
    checkpoint_path: Path = Path("checkpoints/meta-llama/Llama-2-7b-chat-hf/model.pth"),
    mode: str = 'int8',
    # following arguments only available when setting int4 quantization.
    groupsize: int = 128,
    # following arguments only used for GPTQ
    calibration_tasks: list = ["hellaswag"],
    calibration_limit: int = 1000,
    calibration_seq_length: int = 100,
    pad_calibration_inputs: bool = False,
    percdamp: float = .01,
    blocksize: int = 128,
    label: str = '',
) -> None:
    assert checkpoint_path.is_file(), checkpoint_path

    device = 'cpu'
    precision = torch.bfloat16

    print("Loading model ...")
    t0 = time.time()

    with torch.device('meta'):
        model = Transformer(ModelArgs.from_checkpoint_dir(checkpoint_path.parent))

    checkpoint = torch.load(str(checkpoint_path), mmap=True, weights_only=True)
    model.load_state_dict(checkpoint, assign=True)
    model = model.to(dtype=precision, device=device)

    if mode == 'int8':
        print("Quantizing model weights for int8 weight-only symmetric per-channel quantization")
        quant_handler = WeightOnlyInt8QuantHandler(model)
        quantized_state_dict = quant_handler.create_quantized_state_dict()

        dir_name = checkpoint_path.parent
        base_name = checkpoint_path.name
        new_base_name = base_name.replace('.pth', f'{label}int8.pth')

    elif mode == 'int4':
        print("Quantizing model weights for int4 weight-only affine per-channel groupwise quantization")
        quant_handler = WeightOnlyInt4QuantHandler(model, groupsize)
        quantized_state_dict = quant_handler.create_quantized_state_dict()

        dir_name = checkpoint_path.parent
        base_name = checkpoint_path.name
        new_base_name = base_name.replace('.pth', f"{label}int4.g{groupsize}.pth")

    elif mode == 'int4-gptq':
        print("Quantizing model weights for int4 weight-only affine per-channel groupwise quantization using GPTQ...")
        quant_handler = WeightOnlyInt4GPTQQuantHandler(model, groupsize)

        tokenizer_path = resolve_tokenizer_path(checkpoint_path.parent)
        assert tokenizer_path.is_file(), str(tokenizer_path)
        tokenizer = get_tokenizer(tokenizer_path, checkpoint_path)

        quantized_state_dict = quant_handler.create_quantized_state_dict(
            tokenizer,
            blocksize,
            percdamp,
            groupsize,
            calibration_tasks,
            calibration_limit,
            calibration_seq_length,
            pad_calibration_inputs
        )

        dir_name = checkpoint_path.parent
        base_name = checkpoint_path.name
        new_base_name = base_name.replace('.pth', f"{label}int4-gptq.g{groupsize}.pth")
    else:
        raise ValueError(f"Invalid quantization mode {mode} needs to be one of [int8, int4, int4-gpptq]")

    quantize_path = dir_name / new_base_name
    print(f"Writing quantized weights to {quantize_path}")
    quantize_path.unlink(missing_ok=True) # remove existing file if one already there
    torch.save(quantized_state_dict, quantize_path)
    print(f"Quantization complete took {time.time() - t0:.02f} seconds")
    return

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Quantize a model.')
    parser.add_argument('--checkpoint_path', type=Path, default=Path("checkpoints/meta-llama/Llama-2-7b-chat-hf/model.pth"), help='Path to the model checkpoint to be quantized.')
    parser.add_argument('--mode', '-q', type=str, default='int8', choices=['int8', 'int4', 'int4-gptq'], help='type of quantization to perform')
    parser.add_argument('--groupsize', type=int, default=32, help='Group size for int4 quantization.')
    parser.add_argument('--calibration_tasks', type=str, nargs='+', default=['wikitext'], help='tasks to do gptq calibration on, if doing gptq')
    parser.add_argument('--calibration_limit', type=int, default=1000, help='number of samples to use for gptq calibration')
    parser.add_argument('--calibration_seq_length', type=int, default=100, help='length of sequences to use for gptq calibration')
    parser.add_argument('--pad_calibration_inputs', type=bool, default=False, help='pads sequences shorter than calibration_seq_length to that length, yielding more calibration inputs but running much slower')
    parser.add_argument('--percdamp', type=float, default=.01, help='gptq percentage dampening')
    parser.add_argument('--blocksize', type=int, default=128, help='blocksize for gptq')
    parser.add_argument('--label', type=str, default='_', help='label to add to output filename')

    args = parser.parse_args()
    quantize(args.checkpoint_path, args.mode, args.groupsize, args.calibration_tasks, args.calibration_limit, args.calibration_seq_length, args.pad_calibration_inputs, args.percdamp, args.blocksize, args.label)
