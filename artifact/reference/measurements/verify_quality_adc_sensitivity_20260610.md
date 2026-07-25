# Verify ADC Quality Sensitivity

- prompts: `out/wikitext103_test_prompts_300.txt`
- examples: `100`
- seq_len evaluated: `96` next-token positions per example
- metric: PPL against WikiText next tokens plus top-1 agreement vs the unquantized verifier

| model | mode | loss | PPL | target top-1 | top-1 agreement vs FP | top-1 agreement vs 10-bit |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | fp | 5.597045 | 269.63 | 0.1629 | - | 0.7607 |
| Qwen3-0.6B | verify8_delta_dac8 | 5.664644 | 288.49 | 0.1609 | 0.7923 | 0.7841 |
| Qwen3-0.6B | verify9_delta_dac8 | 5.663461 | 288.14 | 0.1617 | 0.8027 | 0.7854 |
| Qwen3-0.6B | verify10_delta_dac8 | 5.679390 | 292.77 | 0.1592 | 0.7607 | 1.0000 |
| Llama-3.2-1B | fp | 4.133656 | 62.41 | 0.3116 | - | 0.8050 |
| Llama-3.2-1B | verify8_delta_dac8 | 4.730542 | 113.36 | 0.2718 | 0.7996 | 0.9062 |
| Llama-3.2-1B | verify9_delta_dac8 | 4.666716 | 106.35 | 0.2772 | 0.8087 | 0.9127 |
| Llama-3.2-1B | verify10_delta_dac8 | 4.666144 | 106.29 | 0.2734 | 0.8050 | 1.0000 |
| Qwen3-1.7B | fp | 7.735946 | 2289.17 | 0.0652 | - | 0.9560 |
| Qwen3-1.7B | verify8_delta_dac8 | 7.803750 | 2449.77 | 0.0619 | 0.9559 | 0.9709 |
| Qwen3-1.7B | verify9_delta_dac8 | 7.800222 | 2441.15 | 0.0623 | 0.9582 | 0.9747 |
| Qwen3-1.7B | verify10_delta_dac8 | 7.801261 | 2443.68 | 0.0618 | 0.9560 | 1.0000 |
