Comparison on the 30 cases every run finished

| Metric | holdout | qwen2.5-3b-holdout | qwen2.5-3b-tuned-v1-holdout | qwen2.5-3b-tuned-holdout |
|---|---|---|---|---|
| Model | `gemini-3.5-flash` | `ollama:qwen2.5:3b` | `ollama:qwen2.5-3b-investigator` | `ollama:qwen2.5-3b-investigator` |
| Correct BLOCK / correct ALLOW / escalated / harmful | 4 / 1 / 24 / 1 | 2 / 0 / 25 / 3 | 0 / 0 / 28 / 2 | 2 / 1 / 25 / 2 |
| Harmful error rate | 3% | 10% | 7% | 7% |
| Expected cost per case | $27.33 | $37.50 | $61.33 | $34.17 |
| Key fraud signals reported as risk | 83% | 10% | 90% | 72% |
| Claims whose numbers are in the cited data | 99% | 88% | 98% | 93% |
| All four tools called, no tool errors | 100% | 97% | 100% | 93% |
| Steps per case | 2.0 | 7.2 | 2.0 | 2.6 |
| Input / output tokens per case | 4,710 / 2,323 | 28,183 / 2,625 | 4,431 / 545 | 7,262 / 699 |
| Latency p50 / p95 (s) | 13 / 20 | 592 / 1,659 | 129 / 145 | 174 / 371 |
