# X-Former Replica Latency Report

| Workload | Timing | Dataflow | Seq./Ctx. | Decode tokens | Latency (ms) | Latency/token (ms) | Throughput | Effective TOPS |
|---|---|---|---:|---:|---:|---:|---:|---:|
| decoder | stage_level | traditional | 48 | 32 | 2.6479 | 0.0827 | 12084.92 | 34.24 |
<!-- decoder 48 stage latencies: projection=2.3055 ms, qk=0.1111 ms, pv=0.1111 ms, softmax=0.0019 ms, kv_load=0.1165 ms, kv_write=0.0018 ms -->

## Notes

- Encoder BERT points reproduce X-Former's published latency targets.
- Decoder points use the selected timing mode; stage_level is the intended X-Former decoder extension.
