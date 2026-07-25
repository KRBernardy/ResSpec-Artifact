# X-Former Replica Latency Report

| Workload | Timing | Dataflow | Seq./Ctx. | Decode tokens | Latency (ms) | Latency/token (ms) | Throughput | Effective TOPS |
|---|---|---|---:|---:|---:|---:|---:|---:|
| decoder | stage_level | traditional | 64 | 32 | 1.7958 | 0.0561 | 17819.66 | 34.87 |
<!-- decoder 64 stage latencies: projection=1.5919 ms, qk=0.0795 ms, pv=0.0795 ms, softmax=0.0027 ms, kv_load=0.0417 ms, kv_write=0.0005 ms -->

## Notes

- Encoder BERT points reproduce X-Former's published latency targets.
- Decoder points use the selected timing mode; stage_level is the intended X-Former decoder extension.
