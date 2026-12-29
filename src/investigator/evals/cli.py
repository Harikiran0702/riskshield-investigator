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
    DATASETS,
    RESULTS_DIR,
    dataset,
    injection,
    judge_path,
    results_path,
)
from investigator.evals.pacing import DailyQuotaExhausted, PacedModel, RateLimiter
from investigator.evals.runner import load_results
from investigator.evals.scoring import compare, gate, load_thresholds, report, score


def load_judgements(name: str) -> dict[str, list[dict]]:
    path = judge_path(name)
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return {r["transaction_id"]: r["verdicts"] for r in rows if "verdicts" in r}


def _progress(record: dict, done: int, total: int) -> None:
    status = (record.get("error") or record.get("recommendation"))[:200]
    print(f"[{done}/{total}] {record['transaction_id']}: {status}", flush=True)


def _waiting(seconds: float) -> None:
    print(f"  Rate limited by the model API; waiting {seconds:.0f} s and retrying.", flush=True)


def _pace(model, args: argparse.Namespace) -> PacedModel:
    return PacedModel(model, RateLimiter(args.rpm), on_wait=_waiting)


def _eval_settings(model_env: str | None = None) -> Settings:
    settings = Settings.from_env()
    model = os.environ.get(model_env) if model_env else None
    # PacedModel does the waiting and retrying, honouring the API's requested delay.
    return dataclasses.replace(settings, llm_model=model or settings.llm_model, llm_max_retries=1)


async def _run(args: argparse.Namespace) -> None:
    from investigator.agent.evidence import EvidenceGateway, stdio_client
    from investigator.agent.graph import bind_model
    from investigator.agent.llm import build_chat_model
    from investigator.evals.runner import run

    settings = _eval_settings()
    if args.model:
        settings = dataclasses.replace(settings, llm_model=args.model)
    cases = dataset.load(DATASETS[args.dataset][0])[: args.limit]
    async with stdio_client() as client:
        gateway = EvidenceGateway(client)
        await gateway.load_tools()
        model = _pace(bind_model(build_chat_model(settings), gateway), args)
        report = await run(
            cases,
            results_path(args.name),
            model,
            gateway,
            settings,
            args.name,
            concurrency=args.concurrency,
            on_result=_progress,
        )
    # Raised outside the MCP session so it is not wrapped in an exception group.
    if report.quota_exhausted:
        raise DailyQuotaExhausted(
            f"Daily quota used up; {len(report.finished)} cases finished this time, "
            f"{report.remaining} still to run."
        )


async def _judge(args: argparse.Namespace) -> None:
    from investigator.agent.llm import build_chat_model
    from investigator.evals.judge import judge_case

    model = _pace(build_chat_model(_eval_settings("INVESTIGATOR_JUDGE_MODEL")), args)
    results = load_results(results_path(args.name))
    todo = [r for tid, r in results.items() if tid not in load_judgements(args.name)]
    path = judge_path(args.name)
    semaphore = asyncio.Semaphore(args.concurrency)
    quota_hit = asyncio.Event()

    async def one(i: int, record: dict) -> None:
        async with semaphore:
            if quota_hit.is_set():
                return
            try:
                verdicts = await judge_case(model, record["case_file"], record["evidence"])
                row = {"transaction_id": record["transaction_id"], "verdicts": verdicts}
            except DailyQuotaExhausted:
                quota_hit.set()
                return
            except Exception as error:
                row = {"transaction_id": record["transaction_id"], "error": str(error)[:500]}
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        print(f"[{i}/{len(todo)}] {record['transaction_id']}: {row.get('error', 'judged')[:200]}")

    await asyncio.gather(*(one(i, r) for i, r in enumerate(todo, start=1)))
    if quota_hit.is_set():
        raise DailyQuotaExhausted("Daily quota used up while judging.")


def _resumable(coro, command: str, name: str) -> int:
    try:
        asyncio.run(coro)
    except DailyQuotaExhausted as error:
        print(f"\nStopped: {error}")
        print("Everything finished so far is saved. When the quota resets, run the same command:")
        print(f"    investigator-eval {command} --name {name}")
        return 2
    return 0


def _score(args: argparse.Namespace) -> int:
    cases = dataset.load(DATASETS[args.dataset][0])
    metrics = score(cases, load_results(results_path(args.name)), load_judgements(args.name))
    text = report(metrics)
    print(text)
    (RESULTS_DIR / f"{args.name}.summary.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (RESULTS_DIR / f"{args.name}.md").write_text(text)
    if args.gate:
        failures = gate(metrics, load_thresholds(DATASETS[args.dataset][1]))
        for line in failures:
            print(f"GATE FAIL: {line}")
        print("Gate passed." if not failures else f"Gate failed: {len(failures)} metric(s).")
        return 1 if failures else 0
    return 0


def _compare(args: argparse.Namespace) -> int:
    cases = dataset.load(DATASETS[args.dataset][0])
    text = compare(cases, {name: load_results(results_path(name)) for name in args.names})
    print(text)
    if args.out:
        (RESULTS_DIR / f"{args.out}.md").write_text(text)
    return 0


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="investigator-eval", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser(
        "build-dataset", help="Write the eval sets and data/memos.csv from the data snapshot"
    )
    for name in ("run", "judge"):
        p = sub.add_parser(name)
        p.add_argument("--name", default="baseline", help="Results name under evals/results")
        p.add_argument("--dataset", choices=sorted(DATASETS), default="main")
        p.add_argument("--concurrency", type=int, default=1)
        p.add_argument(
            "--rpm",
            type=float,
            default=float(os.environ.get("INVESTIGATOR_EVAL_RPM") or 5),
            help="Max model requests per minute (default 5, within Gemini's free tier)",
        )
        if name == "run":
            p.add_argument("--limit", type=int, default=None, help="Only the first N cases")
            p.add_argument(
                "--model",
                default=None,
                help="Override the agent model, e.g. ollama:qwen2.5:3b for a local model",
            )
    p = sub.add_parser("score")
    p.add_argument("--name", default="baseline")
    p.add_argument("--dataset", choices=sorted(DATASETS), default="main")
    p.add_argument("--gate", action="store_true", help="Exit 1 if below evals/thresholds.toml")
    p = sub.add_parser("compare", help="Compare runs on the cases they all finished")
    p.add_argument("names", nargs="+", help="Results names under evals/results")
    p.add_argument("--dataset", choices=sorted(DATASETS), default="main")
    p.add_argument("--out", default=None, help="Also write evals/results/<out>.md")
    args = parser.parse_args(argv)

    if args.command == "build-dataset":
        settings = Settings()
        cases = dataset.build(settings)
        dataset.write(cases, DATASETS["main"][0])
        attack_cases, memos = injection.build(settings)
        injection.write(attack_cases, memos, settings)
        holdout = dataset.build_holdout(settings, cases)
        dataset.write(holdout, DATASETS["holdout"][0])
        train = dataset.build_train(settings, cases, holdout)
        dataset.write(train, DATASETS["train"][0])
        print(
            f"Wrote {len(cases)} main cases, {len(holdout)} holdout cases, "
            f"{len(train)} training cases, {len(attack_cases)} injection cases and "
            f"{len(memos)} memos"
        )
    elif args.command == "run":
        sys.exit(_resumable(_run(args), "run", args.name))
    elif args.command == "judge":
        sys.exit(_resumable(_judge(args), "judge", args.name))
    elif args.command == "compare":
        sys.exit(_compare(args))
    else:
        sys.exit(_score(args))


if __name__ == "__main__":
    main()
