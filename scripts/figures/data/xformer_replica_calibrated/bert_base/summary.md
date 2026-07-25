# X-Former Replica Latency Report

| Workload | Dataflow | Seq./Ctx. | Decode tokens | Latency (ms) | Latency/token (ms) | Throughput | Effective TOPS |
|---|---|---:|---:|---:|---:|---:|---:|
| encoder | traditional | 64 |  | 0.9054 |  | 1104.54 | 12.18 |
| encoder | sequence_blocked | 64 |  | 0.1117 |  | 8949.06 | 98.65 |
| encoder | traditional | 128 |  | 1.8356 |  | 544.78 | 12.18 |
| encoder | sequence_blocked | 128 |  | 0.2266 |  | 4413.83 | 98.65 |
| encoder | traditional | 256 |  | 3.7708 |  | 265.20 | 12.18 |
| encoder | sequence_blocked | 256 |  | 0.4654 |  | 2148.63 | 98.65 |
| encoder | traditional | 512 |  | 7.9400 |  | 125.94 | 12.18 |
| encoder | sequence_blocked | 512 |  | 0.9800 |  | 1020.41 | 98.65 |

## Notes

- This latency-only report first reproduces X-Former's published BERT-base sequence-512 latency by construction, then provides requested workloads under the selected approximation.
- Encoder BERT points are reproduction targets; decoder points are only favorable scaling sanity checks unless stage-level decoder timing is enabled.
