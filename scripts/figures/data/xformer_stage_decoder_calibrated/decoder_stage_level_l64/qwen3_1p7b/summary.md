# X-Former Replica Latency Report

| Workload | Timing | Dataflow | Seq./Ctx. | Decode tokens | Latency (ms) | Latency/token (ms) | Throughput | Effective TOPS |
|---|---|---|---:|---:|---:|---:|---:|---:|
| decoder | stage_level | traditional | 64 | 32 | 2.7337 | 0.0854 | 11705.59 | 33.21 |
<!-- decoder 64 stage latencies: projection=2.3055 ms, qk=0.1390 ms, pv=0.1390 ms, softmax=0.0024 ms, kv_load=0.1459 ms, kv_write=0.0018 ms -->

## Notes

- Encoder BERT points reproduce X-Former's published latency targets.
- Decoder points use the selected timing mode; stage_level is the intended X-Former decoder extension.
