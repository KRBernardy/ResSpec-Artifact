# X-Former Workload Calibration Diagnostics

This directory records a same-dimension diagnostic run for the X-Former-like
bit-sliced ReRAM + SRAM-CIM attention baseline.

The main result is negative: these files should not be used to claim that our
baseline is quantitatively calibrated to X-Former. X-Former reports BERT
encoder workloads with sequence blocking, while the standard calculator path is
decoder-oriented and charges KV/cache movement. The ad hoc encoder-style
estimate removes decoder KV/cache movement, but it still uses our DC/CACTI
SRAM-attention component model rather than X-Former's author simulator and
sequence-blocking timing model.

Files:

- `summary.json` / `summary.md`: standard calculator runs with BERT-base and
  BERT-large dimensions. These retain decoder-style KV/cache semantics.
- `encoder_style_summary.json` / `encoder_style_summary.md`: ad hoc
  encoder-style estimate generated on `PKUa100` from private calculator
  primitives. These remove decoder KV/cache traffic and leakage, but remain a
  scoped estimate rather than an X-Former reproduction.
- `true_encoder/`: outputs from the new `ppa-encoder` path added to
  `selfspec-calculator` on `PKUa100`. This path evaluates full-sequence BERT
  encoder inference with full-sequence linear layers, `L x L` self-attention, no
  decoder KV-cache traffic, and an X-Former-style sequence-blocked timing
  option. The result remains below X-Former's 13.44 TOPS/W because the current
  baseline uses ResSpec's DC/CACTI SRAM-attention component model rather than
  X-Former's optimized CMOS attention-engine author model.
- `report_*.json`, `model_*.yaml`, `hardware_xformer_like_int8.yaml`, and
  `stats_k0.json`: raw calculator inputs and outputs.

Use this directory as provenance for why the rebuttal does not claim direct
calibration to X-Former's reported 13.44 TOPS/W.
