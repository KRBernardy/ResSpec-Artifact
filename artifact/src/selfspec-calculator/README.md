# selfspec-calculator

Parametric hardware PPA estimator for the Self-Speculating Analog Architecture described in `Roadmap.md`.

## Quickstart

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[dev]"
ppa-calculator \
  --model examples/model.yaml \
  --hardware examples/hardware.yaml \
  --stats examples/stats.json \
  --prompt-lengths 64 128 256 \
  --output out/report.json
```

For optimal-`K` sweeps from measured acceptance means:

```bash
ppa-k-sweep \
  --model examples/model_qwen3_0p6b.yaml \
  --hardware examples/hardware_soc_area.yaml \
  --acceptance-sweep acceptance_sweep.yaml \
  --prompt-lengths 128 \
  --output out/k_sweep.json
```

For matched-workload SOTA baseline projections:

```bash
ppa-sota-baselines \
  --prompt-length 64 \
  --generated-tokens 32 \
  --output-dir out/sota_baselines_L64_T32
```

For a local HyFlexPIM analytical simulator on the same decode workload:

```bash
ppa-hyflexpim \
  --prompt-length 64 \
  --generated-tokens 32 \
  --slc-rate 0.20 \
  --output-dir out/hyflexpim_L64_T32
```


For a latency-only X-Former reproduction/extension baseline calibrated to the published BERT-base sequence-512 point:

```bash
ppa-xformer-replica \
  --workload encoder \
  --model-preset bert-base \
  --sequence-lengths 512 \
  --dataflows traditional sequence_blocked \
  --output-dir out/xformer_replica_bert_base
```

Use `--workload decoder --model <model.yaml> --context-lengths ...` to extend the same calibrated effective throughput to decoder-only workloads. X-Former did not report decoder/KV-cache workloads, so decoder reports are labeled as calibrated extensions rather than direct reproductions.

For BERT/encoder-style full-sequence inference on the same hardware component library:

```bash
ppa-encoder \
  --model examples/model_bert_base_xformer.yaml \
  --hardware examples/hardware_traditional_bitslice_1bdac_6badc_iso_parallel.yaml \
  --sequence-lengths 384 512 \
  --dataflows traditional sequence_blocked \
  --sequence-block 64 \
  --output out/encoder_report.json
```

## `model.yaml`

`activation_bits` is required and is used with `analog.dac_bits` to compute serial slicing:

```yaml
activation_bits: 12
```

For grouped-query attention, set `n_kv_heads`; when omitted it defaults to
`n_heads` for standard MHA-compatible behavior.

The calculator uses:

```text
num_slices = ceil(activation_bits / analog.dac_bits)
```

## `hardware.yaml` formats

The tool supports two mutually exclusive formats.

### 1) Knob-based (preferred)

```yaml
reuse_policy: reuse
library: puma_like_v1
# Optional: load libraries from a custom JSON file.
# If omitted, packaged default libraries are used.
library_file: library_custom_minimal.json

analog:
  xbar_size: 128
  num_columns_per_adc: 16
  dac_bits: 4
  adc:
    # Optional per-path override; if omitted, both paths use analog.num_columns_per_adc.
    # num_columns_per_adc:
    #   draft: 16
    #   residual: 32
    draft_bits: 4
    residual_bits: 12
```

Optional SoC extensions (all optional; default to zero/disabled so older configs keep working):

```yaml
soc:
  schedule: serialized  # or: layer-pipelined
  attention_cim_units: 1  # parallel SRAM-CIM units for QK/PV digital attention stages
  attention_cim_mac_lanes_per_unit: 1  # intra-unit QK/PV throughput lanes; default preserves serial per-op timing
  softmax_units: 1       # softmax/SFU throughput lanes inside the modeled digital overhead
  elementwise_units: 1   # FFN activation/gate throughput lanes inside the modeled digital overhead
  kv_prompt_reuse_per_burst: false  # stage prompt KV once per speculative burst; K=0 is unchanged
  attention_kv_bits: 8   # reference precision for QK/PV attention MAC cost scaling
  draft_attention_kv_bits: null  # optional draft-only QK/PV precision; verifier keeps reference precision
  attention_cim_mac_area_mm2_per_unit: 0.0  # MAC logic area per attention SRAM-CIM unit (DC fill target)
  attention_cim_storage_bits_per_element: null  # optional override; default uses model.activation_bits
  verify_setup:
    energy_pj_per_burst: 0.0  # optional override (otherwise resolved from library, if available)
    latency_ns_per_burst: 0.0 # optional override (otherwise resolved from library, if available)
  buffers_add: {}  # optional override fields (otherwise resolved from library, if available)
  control: {}      # optional override fields (otherwise resolved from library, if available)
  # Any field provided here overrides the library (including explicit `0.0`).

memory:
  # Enables bytes-based KV-cache modeling (SRAM buffer + off-chip HBM + fabric).
  # PPA coefficients (energy/byte, bandwidth, latency, and optional area) can be provided explicitly,
  # but are typically resolved from the selected `library` (e.g., `science_adi9405_v1_neurosim`).
  # Any field provided here overrides the library (including explicit `0.0`).
  sram: {}  # speculative KV SRAM buffer
  attention_cim_sram: {}  # local SRAM-CIM storage/read path for QK/PV units
  hbm: {}
  fabric: {}
  # Optional for area + dynamic-energy modeling of attention SRAM-CIM storage:
  # attention_cim_sram.capacity_bytes lets the tool derive area-per-byte from a
  # profile SRAM macro; if omitted, the estimator falls back to memory.sram for
  # attention SRAM area only so older configs keep their previous area behavior.
  kv_cache:
    # Optional capacity check: enforce `L_prompt + K <= max_context_tokens` during sweeps.
    max_context_tokens: null
    hbm:
      value_bytes_per_elem: 1
      scale_bytes: 2
      scales_per_token_per_head: 2
    # sram: { ...optional override... }

analog:
  periphery:
    # Optional override fields (otherwise resolved from library, if available).
    # Any field provided here overrides the library (including explicit `0.0`).
    input_registers: {}
    output_registers: {}
    tia: {}
    snh: {}
    mux: {}
    io_buffers: {}
    subarray_switches: {}
    write_drivers: {}
```

Digital library schema:
- Coarse coefficients remain supported: `digital.attention`, `digital.softmax`, `digital.elementwise`, `digital.kv_cache`.
- Optional feature-level coefficients may be provided in `digital.features.*`:
  - `attention_qk`, `attention_softmax`, `attention_pv`, `ffn_activation`, `ffn_gate_multiply`, `kv_cache_update`.
- If a feature coefficient is missing, the calculator applies deterministic compatibility mapping from the coarse fields.

Examples:
- `examples/hardware_soc_memory.yaml` (SRAM + HBM + fabric KV-cache model)
- `examples/hardware_analog_periphery.yaml` (non-zero analog periphery + buffers/control)
- `examples/hardware_soc_area.yaml` (component area breakdown; off-chip HBM area reported separately)
- `examples/hardware_science_adi9405_v1_neurosim.yaml` (most complete packaged Science / ADI9405 reference profile)
- `examples/hardware_hyflexpim_song_2025.yaml` (Song-anchored analog ReRAM front-end on top of the original SRAM-CIM / digital backend)
- `examples/hardware_custom_library.yaml` (custom JSON library source via `library_file`, including explicit `digital.features.*`)

Validation rules:
- `xbar_size`, `num_columns_per_adc`, `dac_bits`, `draft_bits`, and `residual_bits` must be positive integers.
- `xbar_size % analog.num_columns_per_adc == 0`.
- If `analog.adc.num_columns_per_adc.{draft,residual}` is provided, each stage-specific value must also divide `xbar_size`.
- Requested ADC/DAC bit-widths must exist in the selected library.
- If `library` is omitted, default is `puma_like_v1`.
- `library_file` path handling:
  - if absolute, it is used as-is;
  - if relative, it is resolved relative to the `hardware.yaml` file location.
- Library source precedence:
  - if `library_file` is set, libraries are loaded only from that JSON file;
  - otherwise, packaged default libraries are used.
- Invalid custom library files fail fast with explicit errors (for example: file not found, malformed JSON, missing required sections like `adc/dac/array/digital`).

Paper provenance helper:
- `HardwareConfig.paper_library_extract("science_adi9405_2024")` returns a machine-readable extraction from the Science paper + supplement in `reference/`.
- `HardwareConfig.paper_library_missing_specs("science_adi9405_2024")` returns spec paths that are not provided by the paper (for example, missing bit-resolved ADC/DAC tables and `128x128` geometry).
- This extract is for provenance/gap analysis; it is not a complete runnable estimator library.

### 2) Legacy explicit-cost (backward compatible)

Keep existing `costs.*` format (see `examples/hardware_legacy.yaml`).

⚠️ Mixed configs are rejected: do not provide both `analog.*` and `costs.*` in the same file.

## Reporting

The JSON report includes:
- stage-level breakdown (`qkv`, `wo`, `ffn`, `qk`, `pv`, `softmax`, `elementwise`, `kv_cache`),
- component-level breakdown (`arrays`, `dac`, `adc_draft`, `adc_residual`, register/periphery, attention/digital components),
- optional SoC components (`buffers_add`, `control`, and analog periphery blocks such as input/output registers, S&H, mux, and IO buffers),
- optional memory components (`sram`, `hbm`, `fabric`) and `memory_traffic` bytes,
- DPU feature subtotals per phase (`dpu_features`) with independent latency/energy for:
  - attention (`attention_qk`, `attention_softmax`, `attention_pv`)
  - FFN digital work (`ffn_activation`, `ffn_gate_multiply`)
  - KV update (`kv_cache_update`, when memory model is disabled)
- compute-vs-movement channel totals (`channels`) for each phase,
- DPU compatibility provenance (`dpu_feature_mapping`) indicating `explicit:*` vs `mapped:*` feature coefficients,
- movement coverage metadata (`movement_accounting`) with modeled/proxy/excluded movement items and ownership rules,
- leakage summary per sweep point (`leakage`) with total leakage power (nW), leakage energy (pJ), and effective burst latency (ns),
- resolved library entries (for knob-based runs),
- analog activation counts (`dac_conversions`, `adc_*_conversions`, etc.) for knob-based runs,
- baseline/delta and break-even fields compatible with previous outputs.
- area reporting:
  - stage-level `area` (`qkv/wo/ffn/digital` mm^2, backward compatible), and
  - component-level `area_breakdown_mm2` with `on_chip_mm2`, `off_chip_hbm_mm2`, and `on_chip_components` (arrays/DAC/ADC/periphery/SRAM/fabric/digital-overhead).

## `ppa-k-sweep`

`ppa-k-sweep` evaluates multiple candidate burst lengths `K` from measured acceptance summaries.

Input format (`json|yaml`) supports either:

```yaml
candidates:
  - k: 1
    expected_accepted_tokens: 0.8
  - k: 5
    expected_accepted_tokens: 4.85
```

or a shorthand map:

```yaml
1: 0.8
5: 4.85
```

For each candidate, the tool:

- builds estimator-compatible stats from `E[a] = expected_accepted_tokens`,
- evaluates latency/token, throughput, and tokens/J for each prompt length,
- reports the best `K` by throughput and by tokens/J.

When only `E[a]` is available, the tool fits a truncated-geometric accepted-prefix distribution that preserves the same mean. This fallback assumes a constant per-position draft/verifier match probability and solves for that probability from the reported mean acceptance. Because the mismatch-gated pipeline model is histogram-aware, rerun final paper results with the measured accepted-prefix histogram whenever available.

For `soc.schedule: layer-pipelined`, the estimator separates completed verifier outputs from in-flight pipeline work. A mismatch stops later verifier completions and commit writes, but energy and memory traffic still include partial suffix and bonus work that had already entered the layer pipeline. The overhang charge uses the model layer count as the pipeline depth and charges a suffix position at distance `d` from the mismatch by `(depth - d) / depth` of that position's verify cost.

## `ppa-batch-inputs`

`ppa-batch-inputs` batch-processes the current simulator sweep files under `inputs/`.

Default behavior:

```bash
ppa-batch-inputs
```

This:

- scans `inputs/*.json`,
- reads `results_by_k.<K>.mean_accepted` from each file,
- infers the model config from the checkpoint path,
- applies ADC-bit overrides from the input file on top of a hardware template,
- writes one detailed JSON output per input file under `out/batch_inputs/`,
- writes:
  - `out/batch_inputs/summary.json`
  - `out/batch_inputs/summary.md`
  - `out/batch_inputs/summary_best.json`
  - `out/batch_inputs/summary_best.md`

The default hardware template is:

```text
examples/hardware_soc_area.yaml
```

`summary.md` contains the full table across every `(input file, K)` row.

`summary_best.md` contains one best-throughput row per input file.

The summary table columns are:

- model
- ADC bits
- K value
- acceptance rate
- final PPA

where `final PPA` is rendered as a compact metrics string:

```text
lat=<...>us/tok; thr=<...> tok/s; tok/J=<...>; area=<...>mm^2
```

## `ppa-sota-baselines`

`ppa-sota-baselines` computes calculator-aligned operation counts for the
current example model YAMLs and emits matched-workload rows for:

- `HARDSEA`: scoped attention-only projection using the paper's average
  attention throughput and energy efficiency.
- `PIM-GPT`: peak transformer-block lower-bound projection from published
  GDDR6-PIM MAC parallelism and power.
- `HyFlexPIM`: peak analog-linear lower-bound projection from published
  analog RRAM module geometry and power.

Outputs are written as:

- `sota_baseline_report.json`
- `workload_ops.csv`
- `sota_baseline_rows.csv`
- `summary.md`

Rows marked `lower_bound_projection` are sizing scaffolds, not final
paper-ready claims until the baseline event/mapping models are validated.

## `ppa-hyflexpim`

`ppa-hyflexpim` runs a local HyFlexPIM-style decode simulator for the
current model YAMLs. It uses the paper's hybrid SLC/MLC analog RRAM
organization, post-SVD two-GEMV mapping, bit-serial INT8 analog MVM
timing, digital RRAM attention timing, and PU/chip sizing from analog
weight capacity.

The simulator reports two dataflow views:

- `single_stream`: autoregressive request latency. One generated token
  traverses the layers in order, so layer-PU pipelining cannot make the
  next token of the same sequence independent.
- `paper_pipeline`: HyFlexPIM's steady-state layer-PU pipeline period
  for multiple independent streamed inputs, matching the paper's PU-per-
  layer dataflow assumption.

Useful knobs:

- `--slc-rate`: fraction of post-SVD ranks mapped to SLC. Decoder-model
  sensitivity usually starts at `0.20`.
- `--svd-rank-scale`: scale on the paper's hard-threshold SVD rank.
  `1.0` approximately preserves original MAC and parameter count.
- `--tensor-pus-per-layer`: override automatic PUs per layer.
- `--analog-power-mode`: use full active-PU analog power or only the
  assigned-module fraction.
- `--throughput-mode`: choose `single_stream` or `paper_pipeline` for
  the headline `tok/s` field. Both modes are always emitted in the
  detailed output.

Outputs are written as:

- `hyflexpim_report.json`
- `hyflexpim_rows.csv`
- `hyflexpim_layer_components.csv`
- `summary.md`

## Modeling assumptions

- This project is an analytical calculator (closed-form counting), not an event/instruction simulator.
- Serialized phase accounting is step-indexed:
  - draft and verify-drafted steps use `L_i = L_prompt + i` for `i = 0..K-1`,
  - verify-bonus uses `L_prompt + K`.
- `soc.schedule` affects how `latency_ns_per_token` is reported:
  - `serialized`: end-to-end serialized time per committed token.
  - `layer-pipelined`: draft remains serialized; verify executes a mismatch-gated pipelined burst.
    - `K=0`: reported latency/token falls back to stop-and-go full-precision token latency.
    - `K>0`: verify executes the accepted drafted-prefix check plus the first mismatching verifier step; the bonus verifier step executes only when all `K` drafts are accepted.
    - verify burst latency includes pipeline fill: the first verify token pays full serialized verify latency, and later verify tokens advance at the bottleneck stage period.
    - acceptance affects executed verify work, committed tokens, and commit-side writes.
- DPU feature coefficients support backward-compatible fallback:
  - missing `digital.features.*` entries are mapped from coarse digital coefficients.
- When `memory` is configured:
  - Draft KV reads are charged for all `K` proposal steps.
  - Verify-stage KV reads are mismatch-gated via outcome-conditioned executed-step accounting.
  - HBM KV writes are commit-only (Policy B).
  - ownership rule: KV update compute is excluded from DPU features and owned by movement accounting (`kv_cache` stage + `sram/hbm/fabric` components).
  - `memory.sram` models the speculative KV SRAM buffer, while `memory.attention_cim_sram` models the local QK/PV SRAM-CIM read path.
  - SRAM leakage is split the same way: `leakage_power.kv_sram_nw` is the CACTI KV SRAM macro leakage, and `leakage_power.attention_cim_sram_nw` is an explicit total override. When the attention field is omitted, the estimator derives attention-local SRAM leakage by scaling the CACTI KV SRAM leakage density by the model-dependent `attention_cim_sram` area; explicitly setting it to `0.0` forces zero leakage for that part.
  - non-KV intermediate movement is currently excluded and explicitly reported under `movement_accounting.excluded`.
  - Optional capacity check: when `memory.kv_cache.max_context_tokens` is set, sweeps must satisfy `L_prompt + K <= max_context_tokens`.
- Full-read dual-ADC latency uses parallel timing:
  - energy sums ADC-Draft + ADC-Residual,
  - latency uses `max(adc_draft_scan, adc_residual_scan)`.
- `buffers_add` on analog output streams uses streamed lane-parallel timing:
  - latency scales with ADC scan steps (`outputs / adc_lanes`), not raw output count,
  - only incremental latency beyond the already-modeled analog output stream is charged.
- Analog readout periphery on the ADC output stream uses overlap-aware timing:
  - `TIA`, `SNH`, `MUX`, and output-side IO contribute energy separately,
  - wall-clock readout latency uses the bottleneck streamed output path rather than summing each block as a full scan pass.
- Memory hierarchy latency uses transfer-path bottlenecks:
  - energy remains additive across `SRAM`, `HBM`, and `fabric`,
  - wall-clock latency does not unconditionally sum every hierarchy layer as separate end-to-end phases.
- Leakage model (v1):
  - component leakage coefficients are always-on over burst wall-clock time,
  - leakage energy is `E_leak_burst[pJ] = P_leak_total[nW] * T_burst_effective[ns] * 1e-6`,
  - `T_burst_effective` is schedule-aware (serialized burst time vs layer-pipelined burst time).
