# Encoder-Style X-Former Workload Estimate

This ad hoc script calls private estimator primitives to charge BERT encoder sequence linear layers over all sequence positions and attention QK/PV over LxL. It removes decoder KV/HBM traffic and leakage. Latency is an unoverlapped estimator sum, so TOPS/W is the primary comparison; this is still not an X-Former author-simulator reproduction or sequence-blocking timing model.

| Variant | Model | Seq. len. | Effective TOPS/W | vs X-Former 13.44 | Energy uJ/sequence |
|---|---:|---:|---:|---:|---:|
| int8 | BERT-base | 384 | 1.01 | 0.08x | 69791.98 |
| int8 | BERT-base | 512 | 0.80 | 0.06x | 120435.63 |
| int8 | BERT-large | 384 | 1.27 | 0.09x | 193389.97 |
| int8 | BERT-large | 512 | 1.01 | 0.08x | 330865.70 |
| paper | BERT-base | 384 | 0.60 | 0.04x | 117963.40 |
| paper | BERT-base | 512 | 0.47 | 0.04x | 204781.43 |
| paper | BERT-large | 384 | 0.76 | 0.06x | 324431.65 |
| paper | BERT-large | 512 | 0.60 | 0.04x | 559233.92 |
