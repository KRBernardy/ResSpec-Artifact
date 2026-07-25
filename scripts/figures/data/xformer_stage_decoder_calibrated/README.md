# X-Former Stage-Level Decoder Timing Bundle

This bundle contains the stage-level X-Former decoder timing extension generated on PKUa100.

It supersedes the earlier `xformer_replica_calibrated/decoder_*` effective-TOPS scaling sanity check. The effective-TOPS scaling folders are retained only as a warning/reference, not as the fair decoder baseline.

## Calibration

The encoder reproduction still uses X-Former's BERT-base sequence-512 Table IV latency:

| Dataflow | Published latency |
|---|---:|
| traditional | 7.94 ms/inference |
| sequence blocking, SB=64 | 0.98 ms/inference |

For decoder extension, the model does not apply BERT end-to-end TOPS to decoder workloads. Instead it derives stage-level primitive rates from the BERT-base traditional latency and X-Former's published architectural notes:

- projection/FFN/QKV run on the spatial ReRAM projection engine;
- QK and PV run on the 8T-SRAM AHCT attention engine;
- attention dynamic MVM is treated as slower than static projection MVM using X-Former's 4.55x dynamic-MVM statement;
- decoder KV cache is streamed per layer from a backing cache into the reusable attention engine;
- BERT sequence blocking is not applied to one-token autoregressive decoding.

## Stage-Level Decoder Results

Context length is 48 and decode length is 32 tokens.

| Model | Latency | Latency/token | Throughput | Main bottleneck |
|---|---:|---:|---:|---|
| qwen3_0p6b | 0.7485 ms | 0.0234 ms | 42.75k tok/s | projection 0.5764 ms |
| llama3_2_1b | 1.7548 ms | 0.0548 ms | 18.24k tok/s | projection 1.5919 ms |
| qwen3_1p7b | 2.6479 ms | 0.0827 ms | 12.08k tok/s | projection 2.3055 ms |

These numbers are a target-only X-Former decoder extension. They are appropriate for comparing against ResSpec throughput, because ResSpec can amortize verifier projection/FFN work across accepted draft bursts while X-Former target-only decoding cannot.

The paper's WikiText headline figure uses context length 64 and decode length 32 tokens. The corresponding calibrated X-Former decoder points are stored in `decoder_stage_level_l64/`:

| Model | Latency | Latency/token | Throughput | Main bottleneck |
|---|---:|---:|---:|---|
| qwen3_0p6b | 0.7917 ms | 0.0247 ms | 40.42k tok/s | projection 0.5764 ms |
| llama3_2_1b | 1.7958 ms | 0.0561 ms | 17.82k tok/s | projection 1.5919 ms |
| qwen3_1p7b | 2.7337 ms | 0.0854 ms | 11.71k tok/s | projection 2.3055 ms |

## ResSpec Comparison

The ResSpec throughputs below use the best MT-bench PPA points in `../mt_bench_hwtrue/summary_best.md`.

| Model | ResSpec throughput | Calibrated X-Former decoder throughput | ResSpec / X-Former |
|---|---:|---:|---:|
| Qwen3-0.6B | 43.10k tok/s | 42.75k tok/s | 1.01x |
| Llama-3.2-1B | 59.00k tok/s | 18.24k tok/s | 3.24x |
| Qwen3-1.7B | 32.95k tok/s | 12.08k tok/s | 2.73x |

Safe wording: ResSpec matches or outperforms the calibrated X-Former target-only decoder extension under the same decoder workload and model dimensions. This is not a decoder number directly reported by X-Former.

The Qwen3-0.6B row is a small-model stress case. ResSpec's best MT-bench point there uses only K=2 with about 0.70 acceptance, so it commits about 2.4 tokens per burst, while the calibrated X-Former target-only decoder is already fast at this size. This is why the comparison is parity on Qwen3-0.6B but clearer on the larger models.

For the WikiText L64/T32 headline figure, the ratios are 0.97x, 2.66x, and 2.41x for Qwen3-0.6B, Llama-3.2-1B, and Qwen3-1.7B, respectively.
