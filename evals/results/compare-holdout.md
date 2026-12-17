Comparison on the 10 cases every run finished

| Metric | holdout | qwen2.5-3b-holdout |
|---|---|---|
| Model | `gemini-3.5-flash` | `ollama:qwen2.5:3b` |
| Correct BLOCK / correct ALLOW / escalated / harmful | 1 / 0 / 8 / 1 | 1 / 0 / 8 / 1 |
| Harmful error rate | 10% | 10% |
| Expected cost per case | $29.00 | $29.00 |
| Key fraud signals reported as risk | 83% | 11% |
| Claims whose numbers are in the cited data | 100% | 100% |
| All four tools called, no tool errors | 100% | 100% |
| Steps per case | 2.0 | 7.0 |
| Input / output tokens per case | 4,703 / 2,556 | 27,329 / 2,563 |
| Latency p50 / p95 (s) | 14 / 23 | 679 / 2,261 |
