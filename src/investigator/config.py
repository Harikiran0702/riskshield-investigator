"""Settings read from the environment, with safe defaults for local development."""

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = REPO_ROOT / "data" / "transactions_scored.csv.gz"


@dataclass(frozen=True)
class Settings:
    data_path: Path = DEFAULT_DATA_PATH
    # In a real bank, fraud is confirmed weeks later (chargebacks). Only outcomes at least
    # this old count as known; newer ones are "outcome unknown".
    label_delay_days: float = 7.0
    history_limit: int = 30
    similar_cases_k: int = 5
    # riskshield-ml scoring API. Unset = use the scores recorded in the data snapshot.
    riskshield_url: str | None = None
    riskshield_api_key: str | None = None
    request_timeout_s: float = 5.0

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            data_path=Path(os.environ.get("INVESTIGATOR_DATA_PATH", DEFAULT_DATA_PATH)),
            riskshield_url=os.environ.get("RISKSHIELD_URL") or None,
            riskshield_api_key=os.environ.get("RISKSHIELD_API_KEY") or None,
        )
