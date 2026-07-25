# Encoder Workload Report

| Model | Dataflow | Seq. len. | Seq. block | TOPS/W | TOPS | Energy (uJ/seq) | Latency (us/seq) | Seq/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| bert-base-xformer-workload | traditional | 384 |  | 0.99 | 12.12 | 71207.41 | 5833.51 | 171.42 |
| bert-base-xformer-workload | sequence_blocked | 384 | 64 | 1.00 | 13.91 | 71024.60 | 5080.10 | 196.85 |
| bert-base-xformer-workload | traditional | 512 |  | 0.79 | 11.76 | 122429.89 | 8219.16 | 121.67 |
| bert-base-xformer-workload | sequence_blocked | 512 | 64 | 0.79 | 13.99 | 122111.80 | 6908.16 | 144.76 |

## Notes

- This report evaluates BERT/encoder-style full-sequence inference on the configured hardware.
- The same HardwareConfig/component library is reused; only workload and timing semantics differ from the decoder calculator.
- traditional L=384: Encoder path charges full-sequence linear layers and LxL self-attention; decoder KV-cache traffic is not modeled.
- sequence_blocked L=384: Encoder path charges full-sequence linear layers and LxL self-attention; decoder KV-cache traffic is not modeled.
- sequence_blocked L=384: Sequence-blocked latency overlaps QKV projection for the next block with attention for the current block; it is an X-Former-style approximation, not an author simulator reproduction.
- traditional L=512: Encoder path charges full-sequence linear layers and LxL self-attention; decoder KV-cache traffic is not modeled.
- sequence_blocked L=512: Encoder path charges full-sequence linear layers and LxL self-attention; decoder KV-cache traffic is not modeled.
- sequence_blocked L=512: Sequence-blocked latency overlaps QKV projection for the next block with attention for the current block; it is an X-Former-style approximation, not an author simulator reproduction.
