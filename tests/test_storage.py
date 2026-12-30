"""Saved investigations in a document store (Firestore in production) survive a restart.

The tests run on an in-memory store. With FIRESTORE_EMULATOR_HOST set (the Firebase
emulator), they also run against real Firestore code.
"""

import os
import uuid

import pytest
from agent_helpers import ScriptedModel, gather, submit
from fastapi.testclient import TestClient
from mcp import Client

from investigator.agent.storage import (
    DocStoreDecisionLog,
    DocStoreSaver,
    FirestoreDocStore,
    MemoryDocStore,
    _deep_merge,
)
from investigator.api import create_app
from investigator.config import Settings
from investigator.mcp_server import build_server


class EmulatorDocStore(FirestoreDocStore):
    """Firestore on the emulator, in a collection prefix of its own so tests don't mix."""

    def __init__(self) -> None:
        super().__init__(project="demo-investigator")
        self.prefix = f"t{uuid.uuid4().hex[:8]}_"

    def _p(self, path: str) -> str:
        return self.prefix + path

    def get(self, path):
        return super().get(self._p(path))

    def set_many(self, docs):
        super().set_many([(self._p(p), d, m) for p, d, m in docs])

    def where(self, collection, field, value):
        return super().where(self._p(collection), field, value)

    def all(self, collection):
        return super().all(self._p(collection))

    def delete_under(self, path, subcollections):
        super().delete_under(self._p(path), subcollections)


STORES = [MemoryDocStore]
if os.environ.get("FIRESTORE_EMULATOR_HOST"):
    STORES.append(EmulatorDocStore)


@pytest.fixture(params=STORES, ids=lambda c: c.__name__)
def docs(request):
    return request.param()


def make_client(store, tmp_path, docs, replies) -> TestClient:
    settings = Settings(runtime_dir=tmp_path, store="firestore")
    app = create_app(
        settings,
        model_factory=lambda _: ScriptedModel(replies),
        client_factory=lambda: Client(build_server(store, settings)),
        doc_store_factory=lambda _: docs,
    )
    return TestClient(app)


def test_a_paused_case_survives_a_restart_and_closes_after_it(
    store, tmp_path, late_review_id, docs
):
    with make_client(store, tmp_path, docs, [gather(late_review_id), submit("BLOCK", 0.85)]) as c:
        case_id = c.post("/investigations", json={"transaction_id": late_review_id}).json()[
            "investigation_id"
        ]
    assert not list(tmp_path.glob("*.sqlite"))  # nothing was kept on the instance's disk

    # A new server process: same store, nothing in memory.
    with make_client(store, tmp_path, docs, []) as c:
        paused = c.get(f"/investigations/{case_id}").json()
        assert paused["status"] == "awaiting_review"
        assert paused["recommendation"] == "BLOCK" and len(paused["tools_called"]) == 4
        closed = c.post(
            f"/investigations/{case_id}/review", json={"analyst": "asha", "action": "approve"}
        ).json()
        assert closed["status"] == "closed" and closed["final_decision"] == "BLOCK"

    (row,) = DocStoreDecisionLog(docs).all()
    assert row["investigation_id"] == case_id and row["final_decision"] == "BLOCK"
    assert row["overridden"] == 0 and row["analyst"] == "asha"


def test_an_interrupted_case_resumes_on_a_new_server(store, tmp_path, late_review_id, docs):
    def outage(_messages):
        raise RuntimeError("model API unavailable")

    with make_client(store, tmp_path, docs, [gather(late_review_id), outage]) as c:
        body = c.post("/investigations", json={"transaction_id": late_review_id}).json()
        assert body["status"] == "interrupted"

    with make_client(store, tmp_path, docs, [submit("ALLOW", 0.9)]) as c:
        assert c.get(f"/investigations/{body['investigation_id']}").json()["status"] == (
            "interrupted"
        )
        resumed = c.post(f"/investigations/{body['investigation_id']}/resume").json()
        assert resumed["status"] == "awaiting_review"
        assert len(resumed["tools_called"]) == 4  # evidence from before the restart is kept


def test_history_is_listed_newest_first_and_a_thread_can_be_deleted(
    store, tmp_path, late_review_id, docs
):
    with make_client(store, tmp_path, docs, [gather(late_review_id), submit()]) as c:
        case_id = c.post("/investigations", json={"transaction_id": late_review_id}).json()[
            "investigation_id"
        ]
    saver = DocStoreSaver(docs)
    config = {"configurable": {"thread_id": case_id}}
    history = list(saver.list(config))
    ids = [t.config["configurable"]["checkpoint_id"] for t in history]
    assert len(ids) > 3 and ids == sorted(ids, reverse=True)
    assert saver.get_tuple(config).config == history[0].config
    assert len(list(saver.list(config, limit=2))) == 2
    assert all(
        t.config["configurable"]["checkpoint_id"] < ids[1]
        for t in saver.list(config, before=history[1].config)
    )
    saver.delete_thread(case_id)
    assert saver.get_tuple(config) is None
    assert docs.all(f"investigations/{case_id}/checkpoints") == []


def test_merge_keeps_other_nested_fields_like_firestore():
    assert _deep_merge({"latest": {"a": 1}, "x": 1}, {"latest": {"b": 2}}) == {
        "latest": {"a": 1, "b": 2},
        "x": 1,
    }
