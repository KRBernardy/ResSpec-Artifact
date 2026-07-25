# X-Former Replica Latency Report

| Workload | Timing | Dataflow | Seq./Ctx. | Decode tokens | Latency (ms) | Latency/token (ms) | Throughput | Effective TOPS |
|---|---|---|---:|---:|---:|---:|---:|---:|
| decoder | stage_level | traditional | 48 | 32 | 0.7485 | 0.0234 | 42750.09 | 30.44 |
<!-- decoder 48 stage latencies: projection=0.5764 ms, qk=0.0555 ms, pv=0.0555 ms, softmax=0.0019 ms, kv_load=0.0583 ms, kv_write=0.0009 ms -->

## Notes

- Encoder BERT points reproduce X-Former's published latency targets.
- Decoder points use the selected timing mode; stage_level is the intended X-Former decoder extension.
