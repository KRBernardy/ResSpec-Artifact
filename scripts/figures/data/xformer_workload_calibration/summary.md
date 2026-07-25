# X-Former Workload Diagnostic

Same-dimension diagnostic run for the X-Former-like bit-sliced ReRAM + SRAM-CIM attention baseline. This standard calculator path retains decoder-style KV/cache semantics, so these numbers should not be used as a successful calibration to X-Former's encoder workload.

| Variant | Model | Seq. len. | Effective TOPS/W | vs X-Former 13.44 | Energy pJ/context vector | Latency ns/context vector |
|---|---:|---:|---:|---:|---:|---:|
| int8 | BERT-base | 384 | 0.45 | 0.03x | 408694294.85 | 69124.03 |
| int8 | BERT-base | 512 | 0.35 | 0.03x | 534196350.75 | 78646.75 |
| int8 | BERT-large | 384 | 0.58 | 0.04x | 1102381427.73 | 157858.26 |
| int8 | BERT-large | 512 | 0.45 | 0.03x | 1441416575.75 | 201233.81 |
| paper | BERT-base | 384 | 0.34 | 0.03x | 542163639.67 | 102189.69 |
| paper | BERT-base | 512 | 0.27 | 0.02x | 706957189.96 | 111712.41 |
| paper | BERT-large | 384 | 0.44 | 0.03x | 1459681660.59 | 223989.57 |
| paper | BERT-large | 512 | 0.34 | 0.03x | 1907812764.84 | 285163.92 |

effective_tops_per_w_2op_per_mac = 2 * model MACs per context vector * calculator baseline context-vectors/J / 1e12. Calculator energy includes modeled analog linear layers, SRAM-CIM/digital attention/softmax/elementwise, memory movement, control, and leakage. This is a workload-calibration check, not an author-simulator reproduction.
