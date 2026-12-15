"""investigator-eval: build the eval set, run the agent on it, judge and score the results.

investigator-eval build-dataset
investigator-eval run --name baseline           # live model, resumable
investigator-eval judge --name baseline         # live model, resumable
investigator-eval score --name baseline --gate  # offline; exit 1 below thresholds
"""

import argparse
import asyncio
import dataclasses
import json
import os
import sys

from investigator.config import Settings
from investigator.evals import (
    DATASET_PATH,
    RESULTS_DIR,
    THRESHOLDS_PATH,
    dataset,
    judge_path,
    results_path,
)
from investigator.evals.runner import load_results
from investigator.evals.scoring import gate, load_thresholds, report, score


def load_judgements(name: str) -> dict[str, list[dict]]:
    path = judge_path(name)
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return {r["transaction_id"]: r["verdicts"] for r in rows if "verdicts" in r}


def _progress(record: dict, done: int, total: int) -> None:
    status = record.get("error") or record.get("recommendation")
    print(f"[{done}/{total}] {record['transaction_id']}: {status}", flush=True)


async def _run(args: argparse.Namespace) -> None:
    from investigator.agent.evidence import EvidenceGateway, stdio_client
    from investigator.agent.graph import bind_model
    from investigator.agent.llm import build_chat_model
    from investigator.evals.runner import run

    settings = dataclasses.replace(Settings.from_env(), llm_max_retries=6)
    cases = dataset.load(DATASET_PATH)[: args.limit]
    async with stdio_client() as client:
        gateway = EvidenceGateway(client)
        await gateway.load_tools()
        model = bind_model(build_chat_model(settings), gateway)
        await run(
            cases,
            results_path(args.name),
            model,
            gateway,
            settings,
            args.name,
            concurrency=args.concurrency,
            on_result=_progress,
        )


async def _judge(args: argparse.Namespace) -> None:
    from investigator.agent.llm import build_chat_model
    from investigator.evals.judge import judge_case

    settings = dataclasses.replace(
        Settings.from_env(),
        llm_model=os.environ.get("INVESTIGATOR_JUDGE_MODEL") or Settings.from_env().llm_model,
        llm_max_retries=6,
    )
    model = build_chat_model(settings)
    results = load_results(results_path(args.name))
    todo = [r for tid, r in results.items() if tid not in load_judgements(args.name)]
    path = judge_path(args.name)
    semaphore = asyncio.Semaphore(args.concurrency)

    async def one(i: int, record: dict) -> None:
        async with semaphore:
            try:
                verdicts = await judge_case(model, record["case_file"], record["evidence"])
                row = {"transaction_id": record["transaction_id"], "verdicts": verdicts}
            except Exception as error:
                row = {"transaction_id": record["transaction_id"], "error": str(error)[:500]}
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        print(f"[{i}/{len(todo)}] {record['transaction_id']}: {row.get('error', 'judged')}")

    await asyncio.gather(*(one(i, r) for i, r in enumerate(todo, start=1)))


def _score(args: argparse.Namespace) -> int:
    cases = dataset.load(DATASET_PATH)
    metrics = score(cases, load_results(results_path(args.name)), load_judgements(args.name))
    text = report(metrics)
    print(text)
    (RESULTS_DIR / f"{args.name}.summary.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (RESULTS_DIR / f"{args.name}.md").write_text(text)
    if args.gate:
        failures = gate(metrics, load_thresholds(THRESHOLDS_PATH))
        for line in failures:
            print(f"GATE FAIL: {line}")
        print("Gate passed." if not failures else f"Gate failed: {len(failures)} metric(s).")
        return 1 if failures else 0
    return 0


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="investigator-eval", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build-dataset", help="Write evals/dataset.jsonl from the data snapshot")
    for name in ("run", "judge"):
        p = sub.add_parser(name)
        p.add_argument("--name", default="baseline", help="Results name under evals/results")
        p.add_argument("--concurrency", type=int, default=2)
        if name == "run":
            p.add_argument("--limit", type=int, default=None, help="Only the first N cases")
    p = sub.add_parser("score")
    p.add_argument("--name", default="baseline")
    p.add_argument("--gate", action="store_true", help="Exit 1 if below evals/thresholds.toml")
    args = parser.parse_args(argv)

    if args.command == "build-dataset":
        cases = dataset.build(Settings())
        dataset.write(cases, DATASET_PATH)
        print(f"Wrote {len(cases)} cases to {DATASET_PATH}")
    elif args.command == "run":
        asyncio.run(_run(args))
    elif args.command == "judge":
        asyncio.run(_judge(args))
    else:
        sys.exit(_score(args))


if __name__ == "__main__":
    main()
