# X-Former Replica Latency Report

| Workload | Timing | Dataflow | Seq./Ctx. | Decode tokens | Latency (ms) | Latency/token (ms) | Throughput | Effective TOPS |
|---|---|---|---:|---:|---:|---:|---:|---:|
| decoder | stage_level | traditional | 64 | 32 | 0.7917 | 0.0247 | 40420.27 | 28.85 |
<!-- decoder 64 stage latencies: projection=0.5764 ms, qk=0.0695 ms, pv=0.0695 ms, softmax=0.0024 ms, kv_load=0.0729 ms, kv_write=0.0009 ms -->

## Notes

- Encoder BERT points reproduce X-Former's published latency targets.
- Decoder points use the selected timing mode; stage_level is the intended X-Former decoder extension.
