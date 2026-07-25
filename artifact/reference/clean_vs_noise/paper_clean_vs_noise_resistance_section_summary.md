# Paper Summary: Clean WikiText-Only vs Noise-Resistant Checkpoints

## Scope

This file is the paper-facing summary for the experiment that compares:

- clean-only checkpoints trained on WikiText next-token CE only
- existing noise-resistant checkpoints already used elsewhere in the repo

Clean-only training settings:

- dataset: `datasets/Salesforce__wikitext/wikitext-103-raw-v1`
- objective: plain next-token cross-entropy
- no write/read noise
- no ADC quantization
- no teacher/self-distillation
- no synthetic or on-policy prefixes

Figure-ready companion files:

- `out/paper_clean_vs_noise_resistance_main_table.csv`
- `out/paper_clean_vs_noise_resistance_acceptance_histograms.csv`

## Provenance Caveat

- `Qwen3-0.6B` is the cleanest provenance-matched comparison in this set.
- `Llama-3.2-1B` and `Qwen3-1.7B` use archived noise-resistant references whose summaries point to a missing `model_wikitext_noise_ft_joint.pth` intermediate checkpoint.

## Main Table

| Model | Clean Loss | Clean PPL | Noise-Resistant Loss | Noise-Resistant PPL | Write Mean Accepted Clean | Write Mean Accepted Noise-Resistant | ADC Mean Accepted Clean | ADC Mean Accepted Noise-Resistant |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 3.894830 | 49.147675 | 5.887388 | 360.462433 | 2.354142 | 3.321646 | 2.256228 | 2.981664 |
| Llama-3.2-1B | 4.346064 | 77.174080 | 3.688471 | 39.983650 | 2.413070 | 3.957295 | 2.427861 | 3.819298 |
| Qwen3-1.7B | 7.407929 | 1649.007568 | 7.766295 | 2359.713379 | 0.117373 | 4.859684 | 0.121599 | 4.426415 |

## Per-Model Detail

### Qwen3-0.6B

Checkpoints:
- clean-only: `model_wikitext_clean_ft_ceonly_step50.pth`
- noise-resistant: `model_wikitext_noise_ft_rel10_write_teacher_klmix_awp_qkvout_step50.pth`

Clean quality:
- clean-only loss: 3.894830
- clean-only ppl: 49.147675
- noise-resistant loss: 5.887388
- noise-resistant ppl: 360.462433
- delta ppl (noise-resistant minus clean-only): 311.314758

Write-noise self-speculation (`k=5`):
- clean-only mean_accepted: 2.354142
- noise-resistant mean_accepted: 3.321646
- delta (noise-resistant minus clean-only): 0.967505
- clean-only total_bursts: 833.000000
- noise-resistant total_bursts: 656.000000
- clean-only histogram counts: 0:221, 1:145, 2:104, 3:77, 4:53, 5:233
- clean-only histogram probs: 0:0.265306, 1:0.174070, 2:0.124850, 3:0.092437, 4:0.063625, 5:0.279712
- noise-resistant histogram counts: 0:121, 1:51, 2:61, 3:45, 4:19, 5:359
- noise-resistant histogram probs: 0:0.184451, 1:0.077744, 2:0.092988, 3:0.068598, 4:0.028963, 5:0.547256

ADC-limited self-speculation (`k=5`):
- clean-only mean_accepted: 2.256228
- noise-resistant mean_accepted: 2.981664
- delta (noise-resistant minus clean-only): 0.725437
- clean-only total_bursts: 843.000000
- noise-resistant total_bursts: 709.000000
- clean-only histogram counts: 0:228, 1:160, 2:109, 3:83, 4:40, 5:223
- clean-only histogram probs: 0:0.270463, 1:0.189798, 2:0.129300, 3:0.098458, 4:0.047450, 5:0.264531
- noise-resistant histogram counts: 0:173, 1:66, 2:72, 3:33, 4:20, 5:345
- noise-resistant histogram probs: 0:0.244006, 1:0.093089, 2:0.101551, 3:0.046544, 4:0.028209, 5:0.486601

Primary source files:
- clean training summary: `out/ft_qwen0p6b_clean_ceonly_step50/summary.json`
- noise-resistant quality file: `out/qwen0p6b_quality_screen.json`
- clean write eval: `out/clean_qwen0p6b_targetself_write10pct_rel_s100_flex_cuda0/stats_meta_Lprompt_64.json`
- noise-resistant write eval: `out/qwen0p6b_roadmap_top_s100.json`
- clean adc eval: `out/clean_qwen0p6b_targetself_adc8_s100_sdpa_cuda0/stats_meta_Lprompt_64.json`
- noise-resistant adc eval: `out/corrected_qwen0p6b_oldtuned_targetself_adc8_s100_sdpa_cuda1/stats_meta_Lprompt_64.json`

### Llama-3.2-1B

Checkpoints:
- clean-only: `model_wikitext_clean_ft_ceonly_step400.pth`
- noise-resistant: `model_wikitext_noise_ft_rel10_write_cons_step400.pth`

Clean quality:
- clean-only loss: 4.346064
- clean-only ppl: 77.174080
- noise-resistant loss: 3.688471
- noise-resistant ppl: 39.983650
- delta ppl (noise-resistant minus clean-only): -37.190430

Write-noise self-speculation (`k=5`):
- clean-only mean_accepted: 2.413070
- noise-resistant mean_accepted: 3.957295
- delta (noise-resistant minus clean-only): 1.544225
- clean-only total_bursts: 811.000000
- noise-resistant total_bursts: 562.000000
- clean-only histogram counts: 0:195, 1:138, 2:110, 3:90, 4:61, 5:217
- clean-only histogram probs: 0:0.240444, 1:0.170160, 2:0.135635, 3:0.110974, 4:0.075216, 5:0.267571
- noise-resistant histogram counts: 0:53, 1:31, 2:38, 3:26, 4:31, 5:383
- noise-resistant histogram probs: 0:0.094306, 1:0.055160, 2:0.067616, 3:0.046263, 4:0.055160, 5:0.681495

ADC-limited self-speculation (`k=5`):
- clean-only mean_accepted: 2.427861
- noise-resistant mean_accepted: 3.819298
- delta (noise-resistant minus clean-only): 1.391438
- clean-only total_bursts: 804.000000
- noise-resistant total_bursts: 570.000000
- clean-only histogram counts: 0:174, 1:150, 2:118, 3:89, 4:66, 5:207
- clean-only histogram probs: 0:0.216418, 1:0.186567, 2:0.146766, 3:0.110697, 4:0.082090, 5:0.257463
- noise-resistant histogram counts: 0:62, 1:35, 2:42, 3:34, 4:29, 5:368
- noise-resistant histogram probs: 0:0.108772, 1:0.061404, 2:0.073684, 3:0.059649, 4:0.050877, 5:0.645614

Primary source files:
- clean training summary: `out/ft_llama3p2_1b_clean_ceonly_step400/summary.json`
- noise-resistant quality file: `out/llama3p2_1b_quality_screen.json`
- clean write eval: `out/clean_llama3p2_1b_targetself_write10pct_rel_s100_flex_cuda0/stats_meta_Lprompt_64.json`
- noise-resistant write eval: `out/llama3p2_1b_roadmap_screen_s100.json`
- clean adc eval: `out/clean_llama3p2_1b_targetself_adc8_s100_flex_cuda0/stats_meta_Lprompt_64.json`
- noise-resistant adc eval: `out/corrected_llama3p2_1b_oldtuned_targetself_adc8_s100_flex_cuda1/stats_meta_Lprompt_64.json`

Comparison caveat: The noise-resistant reference summary points to a missing `model_wikitext_noise_ft_joint.pth` intermediate checkpoint, so this comparison is empirically useful but not provenance-matched from the exact same visible start point.

### Qwen3-1.7B

Checkpoints:
- clean-only: `model_wikitext_clean_ft_ceonly_step400.pth`
- noise-resistant: `model_wikitext_noise_ft_rel10_write_cons_step400.pth`

Clean quality:
- clean-only loss: 7.407929
- clean-only ppl: 1649.007568
- noise-resistant loss: 7.766295
- noise-resistant ppl: 2359.713379
- delta ppl (noise-resistant minus clean-only): 710.705811

Write-noise self-speculation (`k=5`):
- clean-only mean_accepted: 0.117373
- noise-resistant mean_accepted: 4.859684
- delta (noise-resistant minus clean-only): 4.742311
- clean-only total_bursts: 2360.000000
- noise-resistant total_bursts: 506.000000
- clean-only histogram counts: 0:2258, 1:42, 2:12, 3:13, 4:3, 5:32
- clean-only histogram probs: 0:0.956780, 1:0.017797, 2:0.005085, 3:0.005508, 4:0.001271, 5:0.013559
- noise-resistant histogram counts: 0:3, 1:10, 2:2, 3:3, 4:4, 5:484
- noise-resistant histogram probs: 0:0.005929, 1:0.019763, 2:0.003953, 3:0.005929, 4:0.007905, 5:0.956522

ADC-limited self-speculation (`k=5`):
- clean-only mean_accepted: 0.121599
- noise-resistant mean_accepted: 4.426415
- delta (noise-resistant minus clean-only): 4.304816
- clean-only total_bursts: 2352.000000
- noise-resistant total_bursts: 530.000000
- clean-only histogram counts: 0:2254, 1:32, 2:16, 3:11, 4:6, 5:33
- clean-only histogram probs: 0:0.958333, 1:0.013605, 2:0.006803, 3:0.004677, 4:0.002551, 5:0.014031
- noise-resistant histogram counts: 0:29, 1:20, 2:13, 3:12, 4:16, 5:440
- noise-resistant histogram probs: 0:0.054717, 1:0.037736, 2:0.024528, 3:0.022642, 4:0.030189, 5:0.830189

Primary source files:
- clean training summary: `out/ft_qwen3_1p7b_clean_ceonly_step400/summary.json`
- noise-resistant quality file: `out/qwen3_1p7b_quality_screen.json`
- clean write eval: `out/clean_qwen3_1p7b_targetself_write10pct_rel_s100_flex_cuda0/stats_meta_Lprompt_64.json`
- noise-resistant write eval: `out/qwen3_1p7b_roadmap_screen_s100.json`
- clean adc eval: `out/clean_qwen3_1p7b_targetself_adc6_s100_flex_cuda0/stats_meta_Lprompt_64.json`
- noise-resistant adc eval: `out/corrected_qwen3_1p7b_oldtuned_targetself_adc6_s100_flex_cuda1/stats_meta_Lprompt_64.json`

Comparison caveat: The noise-resistant reference summary points to a missing `model_wikitext_noise_ft_joint.pth` intermediate checkpoint, so this comparison is empirically useful but not provenance-matched from the exact same visible start point.

## Suggested Figure Panels

- Figure A: clean PPL by model and condition from `paper_clean_vs_noise_resistance_main_table.csv`.
- Figure B: write-noise mean accepted by model and condition from `paper_clean_vs_noise_resistance_main_table.csv`.
- Figure C: ADC mean accepted by model and condition from `paper_clean_vs_noise_resistance_main_table.csv`.
- Figure D: acceptance histograms for `Qwen3-1.7B` from `paper_clean_vs_noise_resistance_acceptance_histograms.csv`.

