# X-Former-Like Encoder Workload Evaluation

ppa-encoder uses the same HardwareConfig/component library as the decoder calculator but switches to encoder semantics: full-sequence linear layers, LxL self-attention, no autoregressive KV-cache traffic, and optional X-Former-style sequence-blocking overlap for QKV projection and attention.

| Variant | Model | Dataflow | Seq. len. | TOPS/W | vs X-Former 13.44 | Energy uJ/seq | Latency us/seq |
|---|---|---|---:|---:|---:|---:|---:|
| int8 | bert-base-xformer-workload | sequence_blocked | 384 | 0.97 | 0.07x | 72630.26 | 11697.65 |
| int8 | bert-base-xformer-workload | traditional | 384 | 0.97 | 0.07x | 72856.62 | 12630.57 |
| int8 | bert-base-xformer-workload | sequence_blocked | 512 | 0.77 | 0.06x | 125043.73 | 18991.81 |
| int8 | bert-base-xformer-workload | traditional | 512 | 0.77 | 0.06x | 125361.83 | 20302.82 |
| int8 | bert-large-xformer-workload | sequence_blocked | 384 | 1.23 | 0.09x | 200326.56 | 28588.39 |
| int8 | bert-large-xformer-workload | traditional | 384 | 1.23 | 0.09x | 200779.28 | 30454.23 |
| int8 | bert-large-xformer-workload | sequence_blocked | 512 | 0.98 | 0.07x | 342321.97 | 47215.78 |
| int8 | bert-large-xformer-workload | traditional | 512 | 0.98 | 0.07x | 342958.16 | 49837.79 |
| paper | bert-base-xformer-workload | sequence_blocked | 384 | 0.57 | 0.04x | 123137.01 | 21322.44 |
| paper | bert-base-xformer-workload | traditional | 384 | 0.57 | 0.04x | 123486.96 | 22764.75 |
| paper | bert-base-xformer-workload | sequence_blocked | 512 | 0.45 | 0.03x | 213324.25 | 35208.27 |
| paper | bert-base-xformer-workload | traditional | 512 | 0.45 | 0.03x | 213815.38 | 37232.43 |
| paper | bert-large-xformer-workload | sequence_blocked | 384 | 0.73 | 0.05x | 337282.65 | 52964.02 |
| paper | bert-large-xformer-workload | traditional | 384 | 0.73 | 0.05x | 337982.57 | 55848.65 |
| paper | bert-large-xformer-workload | sequence_blocked | 512 | 0.58 | 0.04x | 580770.74 | 88761.69 |
| paper | bert-large-xformer-workload | traditional | 512 | 0.58 | 0.04x | 581753.01 | 92810.00 |
