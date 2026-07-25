# X-Former Replica Latency Report

| Workload | Timing | Dataflow | Seq./Ctx. | Decode tokens | Latency (ms) | Latency/token (ms) | Throughput | Effective TOPS |
|---|---|---|---:|---:|---:|---:|---:|---:|
| decoder | stage_level | traditional | 48 | 32 | 1.7548 | 0.0548 | 18235.19 | 35.64 |
<!-- decoder 48 stage latencies: projection=1.5919 ms, qk=0.0635 ms, pv=0.0635 ms, softmax=0.0022 ms, kv_load=0.0333 ms, kv_write=0.0005 ms -->

## Notes

- Encoder BERT points reproduce X-Former's published latency targets.
- Decoder points use the selected timing mode; stage_level is the intended X-Former decoder extension.
