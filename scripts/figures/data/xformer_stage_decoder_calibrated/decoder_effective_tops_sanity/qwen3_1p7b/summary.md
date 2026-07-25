# X-Former Replica Latency Report

| Workload | Timing | Dataflow | Seq./Ctx. | Decode tokens | Latency (ms) | Latency/token (ms) | Throughput | Effective TOPS |
|---|---|---|---:|---:|---:|---:|---:|---:|
| decoder | effective_tops | sequence_blocked | 48 | 32 | 0.9190 | 0.0287 | 34818.81 | 98.65 |

## Notes

- Encoder BERT points reproduce X-Former's published latency targets.
- Decoder points use the selected timing mode; stage_level is the intended X-Former decoder extension.
