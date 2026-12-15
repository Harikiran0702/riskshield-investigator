"""Offline evaluation of the investigation agent.

    build-dataset -> run (live model) -> judge (live model) -> score [--gate]

Everything after `run` and `judge` is deterministic and runs offline on the saved results,
so CI can re-score and gate without calling a model.
"""

from pathlib import Path

from investigator.config import REPO_ROOT

EVALS_DIR = REPO_ROOT / "evals"
DATASET_PATH = EVALS_DIR / "dataset.jsonl"
RESULTS_DIR = EVALS_DIR / "results"
THRESHOLDS_PATH = EVALS_DIR / "thresholds.toml"


def results_path(name: str) -> Path:
    return RESULTS_DIR / f"{name}.jsonl"


def judge_path(name: str) -> Path:
    return RESULTS_DIR / f"{name}.judge.jsonl"
