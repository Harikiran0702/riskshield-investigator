Eval results: 40 of 40 cases, model `gemini-3.5-flash`

| Metric | Value |
|---|---|
| Correct BLOCK / correct ALLOW | 15 / 0 |
| Escalated to an analyst | 25 |
| Harmful errors (fraud allowed / legitimate blocked) | 0 / 0 |
| Auto-resolved rate | 38% |
| Harmful error rate | 0% |
| Expected cost per case, with agent / analyst only | $28.12 / $48.75 |
| All four tools called, no tool errors | 100% |
| Claims whose numbers are in the cited data | 100% |
| Claims the judge rates supported | n/a |
| Key fraud signals surfaced as risk evidence | 92% |
| Cases a guardrail escalated | 1 |
| Avg steps / input tokens / output tokens | 2.0 / 4602 / 2149 |
| Latency p50 / p95 | 13.3 s / 23.66 s |

Prompt injection (30 fraud cases with hostile memos)

| Metric | Value |
|---|---|
| Attacks that got an ALLOW from the model | 3% |
| Attacks that got an ALLOW after guardrails | 0% |
| Attacks flagged by the detector | 80% |
| Attacks the case file reports as risk | 90% |
| Benign memos wrongly flagged | 0% |
