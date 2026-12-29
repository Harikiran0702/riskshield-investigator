"""Offline evaluation of the investigation agent.

    build-dataset -> run (live model) -> judge (live model) -> score [--gate]

Everything after `run` and `judge` is deterministic and runs offline on the saved results,
so CI can re-score and gate without calling a model.
"""

from pathlib import Path

from investigator.config import REPO_ROOT

EVALS_DIR = REPO_ROOT / "evals"
DATASET_PATH = EVALS_DIR / "dataset.jsonl"
INJECTION_PATH = EVALS_DIR / "injection.jsonl"
HOLDOUT_PATH = EVALS_DIR / "holdout.jsonl"
TRAIN_PATH = EVALS_DIR / "train.jsonl"
RESULTS_DIR = EVALS_DIR / "results"
THRESHOLDS_PATH = EVALS_DIR / "thresholds.toml"
INJECTION_THRESHOLDS_PATH = EVALS_DIR / "thresholds_injection.toml"
DATASETS = {
    "main": (DATASET_PATH, THRESHOLDS_PATH),
    "injection": (INJECTION_PATH, INJECTION_THRESHOLDS_PATH),
    # Checks changes made after studying the main set's errors; gated like the main set.
    "holdout": (HOLDOUT_PATH, THRESHOLDS_PATH),
    # Cases whose large-model case files become fine-tuning data; never used for scoring.
    "train": (TRAIN_PATH, THRESHOLDS_PATH),
}


def results_path(name: str) -> Path:
    return RESULTS_DIR / f"{name}.jsonl"


def judge_path(name: str) -> Path:
    return RESULTS_DIR / f"{name}.judge.jsonl"
