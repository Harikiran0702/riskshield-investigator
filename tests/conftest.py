import pandas as pd
import pytest

from investigator.config import Settings
from investigator.store import TransactionStore, load_frame


@pytest.fixture(scope="session")
def settings() -> Settings:
    return Settings()


@pytest.fixture(scope="session")
def frame(settings) -> pd.DataFrame:
    return load_frame(settings.data_path, settings.memos_path)


@pytest.fixture(scope="session")
def store(frame) -> TransactionStore:
    return TransactionStore(frame)


@pytest.fixture(scope="session")
def late_review_id(frame) -> str:
    """A flagged transaction late in the data, so it has plenty of known history."""
    return frame[frame["decision"] == "REVIEW"].iloc[-1]["transaction_id"]


@pytest.fixture(scope="session")
def first_id(frame) -> str:
    """The very first transaction: no history and no known outcomes exist before it."""
    times = pd.to_datetime(frame["timestamp"], utc=True, format="ISO8601")
    return frame.loc[times.idxmin(), "transaction_id"]
