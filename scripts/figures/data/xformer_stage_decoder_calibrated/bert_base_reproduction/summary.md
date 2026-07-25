# X-Former Replica Latency Report

| Workload | Timing | Dataflow | Seq./Ctx. | Decode tokens | Latency (ms) | Latency/token (ms) | Throughput | Effective TOPS |
|---|---|---|---:|---:|---:|---:|---:|---:|
| encoder | effective_tops | traditional | 512 |  | 7.9400 |  | 125.94 | 12.18 |
| encoder | effective_tops | sequence_blocked | 512 |  | 0.9800 |  | 1020.41 | 98.65 |

## Notes

- Encoder BERT points reproduce X-Former's published latency targets.
- Decoder points use the selected timing mode; stage_level is the intended X-Former decoder extension.
