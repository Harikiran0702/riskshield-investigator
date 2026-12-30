"""Settings read from the environment, with safe defaults for local development."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = REPO_ROOT / "data" / "transactions_scored.csv.gz"
DEFAULT_MEMOS_PATH = REPO_ROOT / "data" / "memos.csv"
DEFAULT_RUNTIME_DIR = REPO_ROOT / "runtime"


def _float_env(name: str, default: float) -> float:
    value = os.environ.get(name)
    return float(value) if value else default


@dataclass(frozen=True)
class Settings:
    data_path: Path = DEFAULT_DATA_PATH
    # Free-text memos written by payers (some hostile), joined onto transactions by ID.
    memos_path: Path | None = DEFAULT_MEMOS_PATH
    # In a real bank, fraud is confirmed weeks later (chargebacks). Only outcomes at least
    # this old count as known; newer ones are "outcome unknown".
    label_delay_days: float = 7.0
    history_limit: int = 30
    similar_cases_k: int = 5
    # riskshield-ml scoring API. Unset = use the scores recorded in the data snapshot.
    riskshield_url: str | None = None
    riskshield_api_key: str | None = None
    request_timeout_s: float = 5.0

    # Agent
    llm_model: str = "gemini-3.5-flash"
    # USD per 1M tokens, used to report cost per case. Set them from the provider's
    # pricing page for the model in use; 0 means cost is not reported.
    llm_input_price_per_m: float = 0.0
    llm_output_price_per_m: float = 0.0
    # Gemini thinking level: minimal, low, medium or high. Empty = the model's default.
    llm_thinking_level: str | None = "low"
    llm_max_retries: int = 2
    # Context window for local Ollama models; the default 2,048 would cut off tool results.
    ollama_context_tokens: int = 16384
    max_agent_steps: int = 8
    # Below this confidence the agent may only ESCALATE.
    min_confidence: float = 0.6
    # riskshield-ml's cost-derived decline threshold. The agent may not ALLOW a transaction
    # scored at or above it without escalating to a senior analyst.
    decline_threshold: float = 0.633
    # ALLOW is not accepted on an amount this many times the customer's average spend.
    allow_max_amount_ratio: float = 4.0

    # Service
    runtime_dir: Path = DEFAULT_RUNTIME_DIR
    # Where saved investigations live: "sqlite" (files in runtime_dir) or "firestore"
    # (survives restarts on Cloud Run; uses the Google Cloud project's default database).
    store: str = "sqlite"
    firestore_project: str | None = None
    api_key: str | None = None

    @classmethod
    def from_env(cls) -> "Settings":
        # Local secrets and overrides live in .env (git-ignored). Real environment
        # variables win over the file.
        load_dotenv(REPO_ROOT / ".env", override=False)
        return cls(
            data_path=Path(os.environ.get("INVESTIGATOR_DATA_PATH", DEFAULT_DATA_PATH)),
            memos_path=Path(os.environ.get("INVESTIGATOR_MEMOS_PATH", DEFAULT_MEMOS_PATH)),
            riskshield_url=os.environ.get("RISKSHIELD_URL") or None,
            riskshield_api_key=os.environ.get("RISKSHIELD_API_KEY") or None,
            llm_model=(
                os.environ.get("INVESTIGATOR_MODEL")
                or os.environ.get("GEMINI_MODEL")
                or cls.llm_model
            ),
            llm_thinking_level=os.environ.get("INVESTIGATOR_THINKING_LEVEL", "low") or None,
            llm_input_price_per_m=_float_env("INVESTIGATOR_INPUT_PRICE_PER_M", 0.0),
            llm_output_price_per_m=_float_env("INVESTIGATOR_OUTPUT_PRICE_PER_M", 0.0),
            runtime_dir=Path(os.environ.get("INVESTIGATOR_RUNTIME_DIR", DEFAULT_RUNTIME_DIR)),
            api_key=os.environ.get("INVESTIGATOR_API_KEY") or None,
            store=os.environ.get("INVESTIGATOR_STORE", "sqlite").lower(),
            firestore_project=os.environ.get("GOOGLE_CLOUD_PROJECT") or None,
        )
