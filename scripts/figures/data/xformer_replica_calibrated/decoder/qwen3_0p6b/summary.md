# X-Former Replica Latency Report

| Workload | Dataflow | Seq./Ctx. | Decode tokens | Latency (ms) | Latency/token (ms) | Throughput | Effective TOPS |
|---|---|---:|---:|---:|---:|---:|---:|
| decoder | sequence_blocked | 48 | 32 | 0.2309 | 0.0072 | 138558.72 | 98.65 |

## Notes

- This latency-only report first reproduces X-Former's published BERT-base sequence-512 latency by construction, then provides requested workloads under the selected approximation.
- Encoder BERT points are reproduction targets; decoder points are only favorable scaling sanity checks unless stage-level decoder timing is enabled.
