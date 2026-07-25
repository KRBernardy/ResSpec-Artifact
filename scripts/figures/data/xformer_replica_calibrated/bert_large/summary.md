# X-Former Replica Latency Report

| Workload | Dataflow | Seq./Ctx. | Decode tokens | Latency (ms) | Latency/token (ms) | Throughput | Effective TOPS |
|---|---|---:|---:|---:|---:|---:|---:|
| encoder | traditional | 384 |  | 20.2437 |  | 49.40 | 12.18 |
| encoder | sequence_blocked | 384 |  | 2.4986 |  | 400.22 | 98.65 |
| encoder | traditional | 512 |  | 27.5229 |  | 36.33 | 12.18 |
| encoder | sequence_blocked | 512 |  | 3.3970 |  | 294.38 | 98.65 |

## Notes

- This latency-only report first reproduces X-Former's published BERT-base sequence-512 latency by construction, then provides requested workloads under the selected approximation.
- Encoder BERT points are reproduction targets; decoder points are only favorable scaling sanity checks unless stage-level decoder timing is enabled.
