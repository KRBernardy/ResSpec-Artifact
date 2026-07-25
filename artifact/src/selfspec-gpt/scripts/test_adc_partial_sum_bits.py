import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from quantize import (
    FpOutputQuantLinear,
    _effective_adc_bits_for_accumulation,
    fake_quantize_per_token_symmetric,
)


def _assert_eq(got, expected, msg=""):
    if got != expected:
        raise AssertionError(f"{msg}\nGOT: {got}\nEXPECTED: {expected}")


def _assert_close(got: torch.Tensor, expected: torch.Tensor, msg=""):
    try:
        torch.testing.assert_close(got, expected, rtol=0.0, atol=0.0)
    except AssertionError as exc:
        raise AssertionError(f"{msg}\n{exc}") from exc


def main() -> None:
    torch.manual_seed(0)

    _assert_eq(
        _effective_adc_bits_for_accumulation(4, accum_features=1024, partial_sum_width=128),
        7,
        "1024-wide accumulation should add 3 effective bits over a 128-row crossbar",
    )

    base_linear = nn.Linear(1024, 3, bias=True)
    mod = FpOutputQuantLinear(base_linear)
    mod.output_quant_bits = 4
    x = torch.randn(2, 1024)
    got = mod(x)
    expected = fake_quantize_per_token_symmetric(
        F.linear(x, base_linear.weight, base_linear.bias),
        bits=7,
    )
    _assert_close(got, expected, "default ADC path should use boosted effective bits")

    delta_linear = nn.Linear(1024, 2, bias=False)
    delta_mod = FpOutputQuantLinear(delta_linear)
    delta_mod.output_quant_bits = 4
    delta_mod.output_quant_delta_readout = True
    delta_x = torch.randn(1, 1, 1024)
    delta_got = delta_mod(delta_x)
    delta_expected = fake_quantize_per_token_symmetric(
        F.linear(delta_x, delta_linear.weight, None),
        bits=7,
    )
    _assert_close(delta_got, delta_expected, "delta-readout first token should use boosted effective bits")

    psum_linear = nn.Linear(256, 2, bias=True)
    psum_mod = FpOutputQuantLinear(psum_linear)
    psum_mod.output_quant_bits = 4
    psum_mod.output_quant_psum_splits = 2
    psum_mod.train()
    psum_x = torch.randn(3, 256)
    psum_got = psum_mod(psum_x)
    psum_expected = None
    for x_chunk, w_chunk in zip(torch.tensor_split(psum_x, 2, dim=-1), torch.tensor_split(psum_linear.weight, 2, dim=1)):
        partial = F.linear(x_chunk, w_chunk, None)
        partial = fake_quantize_per_token_symmetric(partial, bits=4)
        psum_expected = partial if psum_expected is None else (psum_expected + partial)
    psum_expected = psum_expected + psum_linear.bias
    _assert_close(psum_got, psum_expected, "explicit PSUM split mode should not add extra effective bits")

    print("OK")


if __name__ == "__main__":
    main()
