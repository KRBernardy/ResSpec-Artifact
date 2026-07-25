# X-Former Replica Calibrated Latency Bundle

This bundle contains a latency-only X-Former reproduction and a first-order decoder scaling sanity check from PKUa100.

The new remote calculator path is `ppa-xformer-replica`.

## Calibration

The replica is calibrated to X-Former's published BERT-base GLUE sequence-512 latency:

| Dataflow | X-Former latency |
|---|---:|
| traditional | 7.94 ms/inference |
| sequence blocking, SB=64 | 0.98 ms/inference |

The calibrated effective throughputs are:

| Dataflow | Effective TOPS, 2-op/MAC convention |
|---|---:|
| traditional | 12.18 |
| sequence_blocked | 98.65 |

This is a reproduction target by construction, not an independent reimplementation of the full X-Former simulator.

## Decoder Scaling Sanity Check

The decoder reports reuse the calibrated BERT sequence-blocked effective throughput on ResSpec decoder model dimensions with context length 48 and 32 generated tokens.

These decoder numbers are **not** a real X-Former decoder timing extension. They should not be used as the final calibrated baseline, because they apply a BERT effective-TOPS number to decoder compute. A real extension must model stage-level timing and decoder KV-cache behavior.

| Model | Context | Decode tokens | Latency | Latency/token | Throughput |
|---|---:|---:|---:|---:|---:|
| llama3_2_1b | 48 | 32 | 0.6340 ms | 0.0198 ms | 50471.64 tok/s |
| qwen3_0p6b | 48 | 32 | 0.2309 ms | 0.0072 ms | 138558.72 tok/s |
| qwen3_1p7b | 48 | 32 | 0.9190 ms | 0.0287 ms | 34818.81 tok/s |

These decoder numbers should only be labeled as a favorable upper-bound sanity check. X-Former did not report decoder-only or KV-cache generation workloads. The first-order scaling charges compute latency from the calibrated BERT throughput and does not charge decoder KV-cache movement.

## What a Real Decoder Extension Needs

A real X-Former decoder extension must model:

- projection-engine timing for one-token QKV, output projection, and FFN;
- AHCT timing for one-query QK and PV over the current context length;
- K/V cache load/store for every decoder layer;
- whether K/V is streamed from backing memory into the single reusable attention engine or stored in per-layer SRAM;
- scheduler overlap across layers/tokens, since BERT sequence blocking does not directly transfer to autoregressive decoding.
