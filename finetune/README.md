# Fine-tuning a small model

The untuned Qwen2.5-3B did worse than having no agent at all on the 30-case holdout
comparison (see the README). This folder distils the large model's investigations into it
with QLoRA and runs the same comparison again.

## 1. Make training case files with the large model

`evals/train.jsonl` holds 531 flagged transactions that share no customer with the holdout
set, no transaction with the main set and no customer with a payer memo, so the tuned
model is never tested on what it learned from. It keeps the real mix of fraud and
legitimate cases. Run Gemini on Vertex AI over it:

```bash
gcloud auth application-default login
export GOOGLE_GENAI_USE_VERTEXAI=true GOOGLE_CLOUD_PROJECT=<project> GOOGLE_CLOUD_LOCATION=global
investigator-eval run --dataset train --name train-flash --rpm 60 --concurrency 3
```

At list price this is about $0.03 a case, so roughly $16. It is resumable.

## 2. Keep the good ones and export chat data

```bash
investigator-finetune export --runs train-flash --block-runs baseline amount-guardrail \
  --balance --block-repeat 2
```

A result is kept only if all four tools were called without errors, every claim is grounded
in the tool it cites, no guardrail had to step in and the recommendation was not a false
block or a missed fraud. Each kept result is written to `finetune/data/sft.jsonl` as one
chat in the agent's exact run-time shape: system prompt, task, four tool calls, four tool
results, `submit_case_file`, with the same tool definitions the MCP server lists.

The kept set is balanced before it is written. Trained on everything that passed the filter
(264 ESCALATE, 74 ALLOW, 19 BLOCK), the small model escalated 28 of 30 holdout cases and never
blocked. `--balance` caps escalations at the ALLOW + BLOCK count, keeping escalated fraud
first. `--block-runs` adds the correct BLOCKs from the main eval runs, and `--block-repeat 2`
shows each BLOCK twice. Any example from a holdout customer is dropped, so the holdout stays
unseen. An old ALLOW that a newer guardrail would now refuse is dropped as well.

Each example also gets a `text` field: the whole conversation exactly as Ollama will show it
to the model at serve time. Train and serve must see identical text. The first tuned model
was trained on Hugging Face's rendering of the chat template, but Ollama prints the tool list
differently (it sorts the case file's fields alphabetically, puts the four tool calls in one
block and gives each tool result its own turn). The tuned model then left out `confidence`
every time. `finetune/ollama_system.txt` holds the system turn as Ollama renders it, and
`render_ollama` builds the rest. If the system prompt or a tool changes, regenerate that file
with `python finetune/make_ollama_system.py` (needs Go). It renders the real request with
Ollama's own template code, pinned to the Ollama version in `finetune/ollama_render/go.mod`.

## 3. Train on Colab

Open `qwen_qlora.ipynb` in Google Colab on a free T4 GPU, upload `finetune/data/sft.jsonl`
and run all cells. It trains a rank-16 LoRA on each example's `text`, using the 4-bit base for two epochs, with the
loss on the assistant turns only, and downloads `qwen2.5-3b-investigator.Q4_K_M.gguf`.

## 4. Load it into Ollama

Reuse the base model's chat template so tool calls are parsed the same way:

```powershell
ollama show qwen2.5:3b --modelfile > Modelfile.base
# replace the FROM line with the downloaded file
(Get-Content Modelfile.base) -replace '^FROM .*', 'FROM ./qwen2.5-3b-investigator.Q4_K_M.gguf' | Set-Content Modelfile
ollama create qwen2.5-3b-investigator -f Modelfile
```

## 5. Compare on the same holdout cases

```bash
investigator-eval run --dataset holdout --name qwen2.5-3b-tuned-holdout --model ollama:qwen2.5-3b-investigator --limit 30
investigator-eval compare holdout qwen2.5-3b-holdout qwen2.5-3b-tuned-holdout --dataset holdout --out compare-holdout-tuned
```
