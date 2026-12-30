"""Saved investigations that survive a server restart: LangGraph checkpoints and the
decision log, kept in a document store.

Locally the graph uses SQLite files in runtime/. On Cloud Run those files vanish when the
instance shuts down, so INVESTIGATOR_STORE=firestore keeps both in Firestore instead
(the free tier covers a demo: 1 GiB stored, 50,000 reads and 20,000 writes a day).

Layout, one document per thread plus two subcollections:

    investigations/{thread_id}                       latest checkpoint id per namespace
    investigations/{thread_id}/checkpoints/{key}     one saved step
    investigations/{thread_id}/writes/{key}          pending writes of a step
    decisions/{investigation_id}                     one closed case

Every lookup is by document id or a single equality filter, so Firestore needs no
custom indexes.
"""

import asyncio
import json
import threading
from collections.abc import AsyncIterator, Iterator, Sequence
from datetime import UTC, datetime
from typing import Any, Protocol
from urllib.parse import quote

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    get_checkpoint_id,
    get_checkpoint_metadata,
    writes_sort_key,
)

ROOT = "investigations"


class DocStore(Protocol):
    """The few document operations the saver needs. Paths alternate collection/document."""

    def get(self, path: str) -> dict[str, Any] | None: ...

    def set_many(self, docs: Sequence[tuple[str, dict[str, Any], bool]]) -> None:
        """Write (path, data, merge) items together."""

    def where(self, collection: str, field: str, value: Any) -> list[dict[str, Any]]: ...

    def all(self, collection: str) -> list[dict[str, Any]]: ...

    def delete_under(self, path: str, subcollections: Sequence[str]) -> None: ...


def _deep_merge(old: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    """Firestore's set(merge=True): nested maps are merged, other fields replaced."""
    out = dict(old)
    for k, v in new.items():
        out[k] = (
            _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
        )
    return out


class MemoryDocStore:
    """In-process stand-in for Firestore, used by the tests."""

    def __init__(self) -> None:
        self.docs: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def get(self, path: str) -> dict[str, Any] | None:
        with self._lock:
            doc = self.docs.get(path)
            return dict(doc) if doc is not None else None

    def set_many(self, docs: Sequence[tuple[str, dict[str, Any], bool]]) -> None:
        with self._lock:
            for path, data, merge in docs:
                if merge and path in self.docs:
                    self.docs[path] = _deep_merge(self.docs[path], data)
                else:
                    self.docs[path] = dict(data)

    def _children(self, collection: str) -> list[dict[str, Any]]:
        prefix = collection + "/"
        return [
            dict(d)
            for p, d in self.docs.items()
            if p.startswith(prefix) and "/" not in p[len(prefix) :]
        ]

    def where(self, collection: str, field: str, value: Any) -> list[dict[str, Any]]:
        with self._lock:
            return [d for d in self._children(collection) if d.get(field) == value]

    def all(self, collection: str) -> list[dict[str, Any]]:
        with self._lock:
            return self._children(collection)

    def delete_under(self, path: str, subcollections: Sequence[str]) -> None:
        with self._lock:
            for p in list(self.docs):
                if p == path or p.startswith(path + "/"):
                    del self.docs[p]


class FirestoreDocStore:
    """The real store: Firestore's default database, which is the one with a free tier."""

    BATCH_LIMIT = 500  # Firestore's limit on writes in one batch

    def __init__(self, project: str | None = None, client: Any = None) -> None:
        if client is None:
            from google.cloud import firestore

            client = firestore.Client(project=project)
        self.client = client

    def get(self, path: str) -> dict[str, Any] | None:
        snapshot = self.client.document(path).get()
        return snapshot.to_dict() if snapshot.exists else None

    def set_many(self, docs: Sequence[tuple[str, dict[str, Any], bool]]) -> None:
        for start in range(0, len(docs), self.BATCH_LIMIT):
            batch = self.client.batch()
            for path, data, merge in docs[start : start + self.BATCH_LIMIT]:
                batch.set(self.client.document(path), data, merge=merge)
            batch.commit()

    def where(self, collection: str, field: str, value: Any) -> list[dict[str, Any]]:
        from google.cloud.firestore_v1.base_query import FieldFilter

        query = self.client.collection(collection).where(filter=FieldFilter(field, "==", value))
        return [s.to_dict() for s in query.stream()]

    def all(self, collection: str) -> list[dict[str, Any]]:
        return [s.to_dict() for s in self.client.collection(collection).stream()]

    def delete_under(self, path: str, subcollections: Sequence[str]) -> None:
        doc = self.client.document(path)
        for name in subcollections:
            for snapshot in doc.collection(name).stream():
                snapshot.reference.delete()
        doc.delete()


def _key(*parts: str) -> str:
    # Document ids may not contain "/"; namespaces of subgraphs can contain other symbols.
    return "~".join(quote(p, safe="") or "_" for p in parts)


class DocStoreSaver(BaseCheckpointSaver):
    """A LangGraph checkpointer on a DocStore. Same data and semantics as the SQLite saver:
    each checkpoint is stored whole, with its pending writes beside it."""

    def __init__(self, store: DocStore, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.store = store

    # Sync API (the async methods below wrap these in a thread).

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        thread_id = str(config["configurable"]["thread_id"])
        ns = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = get_checkpoint_id(config)
        if not checkpoint_id:
            head = self.store.get(f"{ROOT}/{thread_id}") or {}
            checkpoint_id = head.get("latest", {}).get(_key(ns))
            if not checkpoint_id:
                return None
        doc = self.store.get(f"{ROOT}/{thread_id}/checkpoints/{_key(ns, checkpoint_id)}")
        return self._tuple(thread_id, doc) if doc else None

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        if config is None:
            raise NotImplementedError("Listing checkpoints needs a thread_id")
        thread_id = str(config["configurable"]["thread_id"])
        ns = config["configurable"].get("checkpoint_ns")
        wanted_id = get_checkpoint_id(config)
        before_id = get_checkpoint_id(before) if before else None
        docs = sorted(
            self.store.all(f"{ROOT}/{thread_id}/checkpoints"),
            key=lambda d: d["checkpoint_id"],
            reverse=True,
        )
        count = 0
        for doc in docs:
            if ns is not None and doc["checkpoint_ns"] != ns:
                continue
            if wanted_id and doc["checkpoint_id"] != wanted_id:
                continue
            if before_id and doc["checkpoint_id"] >= before_id:
                continue
            metadata = json.loads(doc["metadata"])
            if filter and any(metadata.get(k) != v for k, v in filter.items()):
                continue
            yield self._tuple(thread_id, doc)
            count += 1
            if limit is not None and count >= limit:
                return

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        thread_id = str(config["configurable"]["thread_id"])
        ns = config["configurable"].get("checkpoint_ns", "")
        type_, blob = self.serde.dumps_typed(checkpoint)
        doc = {
            "thread_id": thread_id,
            "checkpoint_ns": ns,
            "checkpoint_id": checkpoint["id"],
            "parent_checkpoint_id": config["configurable"].get("checkpoint_id"),
            "type": type_,
            "checkpoint": blob,
            "metadata": json.dumps(get_checkpoint_metadata(config, metadata), ensure_ascii=False),
        }
        self.store.set_many(
            [
                (f"{ROOT}/{thread_id}/checkpoints/{_key(ns, checkpoint['id'])}", doc, False),
                (
                    f"{ROOT}/{thread_id}",
                    {
                        "latest": {_key(ns): checkpoint["id"]},
                        "updated_at": datetime.now(UTC).isoformat(),
                    },
                    True,
                ),
            ]
        )
        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": ns,
                "checkpoint_id": checkpoint["id"],
            }
        }

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        thread_id = str(config["configurable"]["thread_id"])
        ns = str(config["configurable"].get("checkpoint_ns", ""))
        checkpoint_id = str(config["configurable"]["checkpoint_id"])
        # Special channels (errors, interrupts) replace an earlier write; others keep the first.
        replace = all(channel in WRITES_IDX_MAP for channel, _ in writes)
        docs = []
        for i, (channel, value) in enumerate(writes):
            idx = WRITES_IDX_MAP.get(channel, i)
            path = f"{ROOT}/{thread_id}/writes/{_key(ns, checkpoint_id, task_id, str(idx))}"
            if not replace and self.store.get(path) is not None:
                continue
            type_, blob = self.serde.dumps_typed(value)
            docs.append(
                (
                    path,
                    {
                        "checkpoint": _key(ns, checkpoint_id),
                        "task_id": task_id,
                        "task_path": task_path,
                        "idx": idx,
                        "channel": channel,
                        "type": type_,
                        "value": blob,
                    },
                    False,
                )
            )
        if docs:
            self.store.set_many(docs)

    def delete_thread(self, thread_id: str) -> None:
        self.store.delete_under(f"{ROOT}/{thread_id}", ["checkpoints", "writes"])

    def _tuple(self, thread_id: str, doc: dict[str, Any]) -> CheckpointTuple:
        ns, checkpoint_id = doc["checkpoint_ns"], doc["checkpoint_id"]
        writes = sorted(
            self.store.where(f"{ROOT}/{thread_id}/writes", "checkpoint", _key(ns, checkpoint_id)),
            key=lambda w: writes_sort_key(w["task_path"], w["task_id"], w["idx"]),
        )
        parent = doc.get("parent_checkpoint_id")
        return CheckpointTuple(
            config={
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": ns,
                    "checkpoint_id": checkpoint_id,
                }
            },
            checkpoint=self.serde.loads_typed((doc["type"], bytes(doc["checkpoint"]))),
            metadata=json.loads(doc["metadata"]),
            parent_config=(
                {
                    "configurable": {
                        "thread_id": thread_id,
                        "checkpoint_ns": ns,
                        "checkpoint_id": parent,
                    }
                }
                if parent
                else None
            ),
            pending_writes=[
                (w["task_id"], w["channel"], self.serde.loads_typed((w["type"], bytes(w["value"]))))
                for w in writes
            ],
        )

    # Async API, as the FastAPI service and graph use it.

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        return await asyncio.to_thread(self.get_tuple, config)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        items = await asyncio.to_thread(
            lambda: list(self.list(config, filter=filter, before=before, limit=limit))
        )
        for item in items:
            yield item

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        return await asyncio.to_thread(self.put, config, checkpoint, metadata, new_versions)

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        await asyncio.to_thread(self.put_writes, config, writes, task_id, task_path)

    async def adelete_thread(self, thread_id: str) -> None:
        await asyncio.to_thread(self.delete_thread, thread_id)


class DocStoreDecisionLog:
    """The decision log (same interface as DecisionLog) on a DocStore."""

    COLLECTION = "decisions"

    def __init__(self, store: DocStore) -> None:
        self.store = store

    def record(
        self,
        *,
        investigation_id: str,
        transaction_id: str,
        agent_recommendation: str,
        recommendation: str,
        final_decision: str,
        review: dict[str, Any],
        confidence: float,
        tools_called: list[str],
        input_tokens: int,
        output_tokens: int,
    ) -> None:
        row = {
            "investigation_id": investigation_id,
            "transaction_id": transaction_id,
            "closed_at": datetime.now(UTC).isoformat(),
            "agent_recommendation": agent_recommendation,
            "recommendation": recommendation,
            "final_decision": final_decision,
            "overridden": int(review["action"] == "override"),
            "analyst": review["analyst"],
            "note": review.get("note", ""),
            "confidence": confidence,
            "tools_called": json.dumps(tools_called),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        }
        # Keyed by investigation, so replaying a case after a crash does not duplicate it.
        self.store.set_many([(f"{self.COLLECTION}/{investigation_id}", row, False)])

    def all(self) -> list[dict[str, Any]]:
        return sorted(self.store.all(self.COLLECTION), key=lambda r: r["closed_at"])
