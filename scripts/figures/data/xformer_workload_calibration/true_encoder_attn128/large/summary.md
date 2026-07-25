# Encoder Workload Report

| Model | Dataflow | Seq. len. | Seq. block | TOPS/W | TOPS | Energy (uJ/seq) | Latency (us/seq) | Seq/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| bert-large-xformer-workload | traditional | 384 |  | 1.26 | 19.99 | 196381.38 | 12328.74 | 81.11 |
| bert-large-xformer-workload | sequence_blocked | 384 | 64 | 1.26 | 23.56 | 195928.66 | 10462.90 | 95.58 |
| bert-large-xformer-workload | traditional | 512 |  | 1.00 | 19.02 | 335139.67 | 17614.71 | 56.77 |
| bert-large-xformer-workload | sequence_blocked | 512 | 64 | 1.00 | 22.35 | 334503.47 | 14992.70 | 66.70 |

## Notes

- This report evaluates BERT/encoder-style full-sequence inference on the configured hardware.
- The same HardwareConfig/component library is reused; only workload and timing semantics differ from the decoder calculator.
- traditional L=384: Encoder path charges full-sequence linear layers and LxL self-attention; decoder KV-cache traffic is not modeled.
- sequence_blocked L=384: Encoder path charges full-sequence linear layers and LxL self-attention; decoder KV-cache traffic is not modeled.
- sequence_blocked L=384: Sequence-blocked latency overlaps QKV projection for the next block with attention for the current block; it is an X-Former-style approximation, not an author simulator reproduction.
- traditional L=512: Encoder path charges full-sequence linear layers and LxL self-attention; decoder KV-cache traffic is not modeled.
- sequence_blocked L=512: Encoder path charges full-sequence linear layers and LxL self-attention; decoder KV-cache traffic is not modeled.
- sequence_blocked L=512: Sequence-blocked latency overlaps QKV projection for the next block with attention for the current block; it is an X-Former-style approximation, not an author simulator reproduction.
