# RiskShield Investigator

An AI agent that investigates card transactions flagged by [riskshield-ml](https://github.com/Harikiran0702/riskshield-ml) and drafts an analyst-ready case file with a BLOCK, ALLOW or ESCALATE recommendation. A human analyst approves every decision.

**Why:** riskshield-ml catches about 41% of fraud when analysts review 5% of traffic, and about 56% at 10%. Each review costs analyst time. An agent that gathers the evidence first makes each review faster, so a team can afford to review more and catch more fraud.

## Roadmap

- [x] Investigation tools as an MCP server, with tests and CI
- [ ] LangGraph agent with human approval, served by FastAPI
- [ ] Eval suite as a CI gate, with LangSmith tracing and cost per case
- [ ] Prompt-injection defense with tests
- [ ] Fine-tuned small model with routing, compared with a large model on accuracy, cost and latency
- [ ] Deployment on Google Cloud Run with Gemini on Vertex AI

## Investigation tools (MCP server)

| Tool | Returns |
|---|---|
| `get_customer_history` | Last 30 transactions before this one: usual countries, devices and amounts, confirmed past fraud, and how this transaction compares |
| `find_similar_cases` | The 5 most similar earlier flagged transactions with known outcomes, and how many were fraud |
| `explain_score` | riskshield-ml's probability, decision and reason codes, in plain English (live API or snapshot) |
| `check_merchant` | Merchant risk score, volume and known fraud rate versus overall |

Two rules apply to every tool:

1. **No future data.** Only transactions strictly before the investigated one are used.
2. **Labels arrive late.** A past transaction's fraud outcome counts as known only if it is at least 7 days old, as with real chargebacks.

## Quick start

Requires Python 3.11 to 3.13.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
pytest -q
```

Run the MCP server over stdio:

```powershell
investigator-mcp
```

By default `explain_score` returns the score stored in the data snapshot. To call a running riskshield-ml API instead, set `RISKSHIELD_URL` and `RISKSHIELD_API_KEY`.

## Data

`data/transactions_scored.csv.gz` is a snapshot of riskshield-ml's synthetic data: 30,000 transactions from 600 customers, each with riskshield-ml's score and decision. See [data/README.md](data/README.md). The data is synthetic; no real customer data is used.

## License

MIT
