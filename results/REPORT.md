| reader | EM | F1 | verbatim | words | false abstain | abstain recall | abstain precision | overall | s / question |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B zero-shot prompt | 22.5 | 37.9 | 72.4 | 2.4 | 12.0 | 84.7 | 64.0 | 47.3 | 0.126 |
| Qwen2.5-0.5B 2-shot prompt | 28.4 | 45.6 | 65.9 | 4.0 | 5.4 | 46.4 | 68.5 | 45.8 | 0.205 |
| Qwen2.5-0.5B LoRA fine-tuned | 35.9 | 52.8 | 87.9 | 3.1 | 3.6 | 97.8 | 87.3 | 61.9 | 0.138 |
| Qwen2.5-1.5B zero-shot prompt | 36.3 | 56.3 | 80.8 | 4.5 | 9.4 | 97.3 | 72.4 | 64.6 | 0.251 |
| Qwen2.5-1.5B 2-shot prompt | 40.6 | 61.4 | 82.6 | 4.0 | 2.3 | 79.2 | 89.5 | 65.0 | 0.303 |
| Qwen2.5-1.5B LoRA fine-tuned | 43.4 | 65.0 | 93.2 | 3.3 | 2.5 | 97.8 | 90.9 | 71.6 | 0.215 |

| paired comparison (overall score) | difference | 95 % CI |
|---|---|---|
| 0.5b_lora vs 0.5b_zeroshot | +14.6 | [+11.9, +17.3] |
| 0.5b_lora vs 0.5b_fewshot | +16.1 | [+13.2, +19.3] |
| 1.5b_lora vs 1.5b_zeroshot | +7.1 | [+4.9, +9.2] |
| 1.5b_lora vs 1.5b_fewshot | +6.6 | [+4.3, +8.9] |
| 0.5b_lora vs 1.5b_fewshot | -3.1 | [-6.0, -0.1] |

| adapter | train examples | steps | trainable params | % of model | minutes | peak GPU MB | loss first → last |
|---|---|---|---|---|---|---|---|
| 0.5b | 2768 | 173 | 2.16 M | 0.44 | 4.9 | 1438 | 0.711 → 0.465 |
| 1.5b | 2768 | 173 | 4.36 M | 0.28 | 7.6 | 3857 | 0.524 → 0.332 |
