# Matched SOTA Baseline Runs

Prompt length: `64`
Generated tokens: `32`

## Workload Operation Counts

| Model | Linear MACs | Attention QK MACs | Attention PV MACs | Softmax ops | Block ops |
|---|---:|---:|---:|---:|---:|
| qwen3-0.6b | 1.2214e+10 | 7.2942e+07 | 7.2942e+07 | 1.1397e+06 | 1.2361e+10 |
| llama-3.2-1b | 3.4360e+10 | 8.3362e+07 | 8.3362e+07 | 1.3025e+06 | 3.4528e+10 |
| qwen3-1.7b | 4.8855e+10 | 1.4588e+08 | 1.4588e+08 | 1.1397e+06 | 4.9148e+10 |

## Baseline Rows

| Model | Baseline | Scope | Status | Latency (ms) | tok/s | Energy (mJ) | tok/J | Area (mm2) |
|---|---|---|---|---:|---:|---:|---:|---:|
| qwen3-0.6b | HARDSEA | attention_qk_softmax_pv | scoped_projection | 1.833e-01 | 174579.67 | 1.790e-01 | 178758.61 | 4.950 |
| qwen3-0.6b | PIM-GPT | transformer_block_peak_no_lm_head | lower_bound_projection | 6.036 | 5301.91 | 9.047 | 3537.17 | 6.400e-01 |
| qwen3-0.6b | HyFlexPIM | linear_layers_analog_peak | lower_bound_projection | 1.213e-02 | 2637362.64 | 2.710e-01 | 118073.65 | 11.240 |
| llama-3.2-1b | HARDSEA | attention_qk_softmax_pv | scoped_projection | 2.095e-01 | 152757.21 | 2.046e-01 | 156413.78 | 4.950 |
| llama-3.2-1b | PIM-GPT | transformer_block_peak_no_lm_head | lower_bound_projection | 16.859 | 1898.07 | 25.271 | 1266.30 | 6.400e-01 |
| llama-3.2-1b | HyFlexPIM | linear_layers_analog_peak | lower_bound_projection | 3.413e-02 | 937500.00 | 7.624e-01 | 41971.49 | 11.240 |
| qwen3-1.7b | HARDSEA | attention_qk_softmax_pv | scoped_projection | 3.652e-01 | 87629.48 | 3.566e-01 | 89727.08 | 4.950 |
| qwen3-1.7b | PIM-GPT | transformer_block_peak_no_lm_head | lower_bound_projection | 23.998 | 1333.44 | 35.971 | 889.60 | 6.400e-01 |
| qwen3-1.7b | HyFlexPIM | linear_layers_analog_peak | lower_bound_projection | 4.853e-02 | 659340.66 | 1.084 | 29518.41 | 11.240 |

## Basis And Caveats

- `HARDSEA` / `attention_qk_softmax_pv`: HARDSEA TVLSI 2024 Table V average throughput 802.1 GOPS and average energy efficiency 821.3 GOPS/W at 300 MHz, 0.9 V.
  - Attention-only row; linear layers, layernorm, residual paths, and LM head are outside this scope.
  - Uses the calculator workload dimensions rather than HARDSEA's BERT/GPT-2 benchmark shapes.
- `PIM-GPT` / `transformer_block_peak_no_lm_head`: PIM-GPT hardware configuration: 8 channels, 16 banks/channel, one MAC unit per bank, 16 BF16 multipliers per MAC unit at 1 GHz, plus 8*149.29 mW PIM MAC power and 304.59 mW ASIC power.
  - Peak compute lower bound; excludes DRAM row timing, refresh, row-buffer effects, I/O, and scheduling stalls.
  - Includes calculator transformer-block work only; LM head is excluded unless modeled separately.
  - Area is the published ASIC core area only; DRAM/PIM die area is not included.
- `HyFlexPIM` / `linear_layers_analog_peak`: HyFlexPIM ISCA 2025 Table 2 analog RRAM module: 24 PUs, 512 arrays per PU, 64x128 array size, 100 ns conversion cycle, and 22,336.59 mW total analog-module power.
  - Analog linear-layer lower bound; excludes digital RRAM attention, SFU, SVD/rank mapping, and movement.
  - Does not reproduce HyFlexPIM's accuracy recovery, SLC/MLC assignment, or process scaling flow.
  - Area is the published analog RRAM module total only; digital RRAM module area is not included.

## Notes

- Operation counts are derived from selfspec-calculator ModelConfig YAMLs so they match the calculator workload abstraction.
- Rows marked scoped_projection have a deliberately limited scope that matches a published baseline metric.
- Rows marked lower_bound_projection are peak analytical runs and need event-model validation before final paper claims.
