"""The memory loop: extract -> reconcile (ADD/UPDATE/DELETE/NOOP) -> store.

This is the heart of the library. ``Memory`` is wired from four pluggable parts
(an LLM, an embedder, a vector store, a metadata store) so the same logic runs
with real models in production and with fakes in the tests.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Dict, List, Optional

from . import prompts
from .embeddings import HashEmbedder
from .llm import BaseLLM
from .store import InMemoryVectorStore, SQLiteMetadataStore


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_id() -> str:
    return uuid.uuid4().hex


def _format_conversation(messages: List[Dict[str, str]]) -> str:
    lines = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


class Memory:
    """Long-term memory for an LLM app.

    Parameters
    ----------
    llm            : anything implementing ``BaseLLM`` (see ``llm.py``)
    embedder       : object with ``dim`` and ``embed(texts) -> list[list[float]]``
    vector_store   : object with ``upsert / delete / search``
    metadata_store : object with the SQLite store's method set
    search_limit   : how many similar memories to retrieve as reconciliation candidates
    """

    def __init__(self, llm, embedder, vector_store, metadata_store, search_limit: int = 5):
        self.llm: BaseLLM = llm
        self.embedder = embedder
        self.vectors = vector_store
        self.meta = metadata_store
        self.search_limit = search_limit

    # ------------------------------------------------------------------ #
    # Construction
    # ------------------------------------------------------------------ #
    @classmethod
    def default(cls, persist_dir: str = "./mem0_data", search_limit: int = 5) -> "Memory":
        """Production wiring: Chroma + sentence-transformers + SQLite + env-selected LLM."""
        import os

        from .embeddings import SentenceTransformerEmbedder
        from .llm import get_llm
        from .store import ChromaVectorStore

        os.makedirs(persist_dir, exist_ok=True)
        return cls(
            llm=get_llm(),
            embedder=SentenceTransformerEmbedder(),
            vector_store=ChromaVectorStore(persist_dir=os.path.join(persist_dir, "chroma")),
            metadata_store=SQLiteMetadataStore(os.path.join(persist_dir, "mem0.db")),
            search_limit=search_limit,
        )

    @classmethod
    def in_memory(cls, llm: BaseLLM, db_path: str = ":memory:", search_limit: int = 5) -> "Memory":
        """Lightweight wiring (hash embeddings + in-memory vectors). Handy for demos/tests."""
        return cls(
            llm=llm,
            embedder=HashEmbedder(),
            vector_store=InMemoryVectorStore(),
            metadata_store=SQLiteMetadataStore(db_path),
            search_limit=search_limit,
        )

    # ------------------------------------------------------------------ #
    # Write path
    # ------------------------------------------------------------------ #
    def add(self, user_id: str, messages) -> List[Dict]:
        """Extract facts from ``messages`` and reconcile them into memory.

        Returns one result dict per decision, e.g.::

            {"id": "...", "memory": "Lives in Bangalore",
             "event": "UPDATE", "previous_memory": "Lives in Pune"}
        """
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]

        facts = self._extract_facts(messages)
        if not facts:
            return []

        candidates, index_to_uuid = self._gather_candidates(user_id, facts)

        if not candidates:
            # Nothing to reconcile against - every fact is new.
            decisions = [{"id": i, "text": f, "event": "ADD"} for i, f in enumerate(facts)]
        else:
            decisions = self._decide(candidates, facts)

        return self._apply(user_id, decisions, index_to_uuid)

    def _extract_facts(self, messages: List[Dict[str, str]]) -> List[str]:
        conversation = _format_conversation(messages)
        try:
            data = self.llm.chat_json(prompts.build_extraction_messages(conversation))
        except Exception:
            return []
        facts = data.get("facts", []) if isinstance(data, dict) else []
        # Keep clean, de-duplicated, non-empty strings.
        seen, out = set(), []
        for f in facts:
            f = (f or "").strip()
            if f and f.lower() not in seen:
                seen.add(f.lower())
                out.append(f)
        return out

    def _gather_candidates(self, user_id: str, facts: List[str]):
        """Retrieve memories similar to any extracted fact and number them 0..N-1."""
        fact_embeddings = self.embedder.embed(facts)
        ordered_ids: List[str] = []
        for emb in fact_embeddings:
            for mem_id, _score in self.vectors.search(user_id, emb, self.search_limit):
                if mem_id not in ordered_ids:
                    ordered_ids.append(mem_id)

        candidates, index_to_uuid = [], {}
        for idx, mem_id in enumerate(ordered_ids):
            row = self.meta.get(mem_id)
            if not row:
                continue  # vector/metadata drift - skip
            candidates.append({"id": idx, "text": row["text"]})
            index_to_uuid[idx] = mem_id
        return candidates, index_to_uuid

    def _decide(self, candidates: List[Dict], facts: List[str]) -> List[Dict]:
        try:
            data = self.llm.chat_json(prompts.build_decision_messages(candidates, facts))
            ops = data.get("memory", []) if isinstance(data, dict) else []
            if not isinstance(ops, list):
                raise ValueError("`memory` was not a list")
            return ops
        except Exception:
            # If the model misbehaves, fail safe by adding the facts as new memories.
            base = len(candidates)
            return [{"id": base + i, "text": f, "event": "ADD"} for i, f in enumerate(facts)]

    def _apply(self, user_id: str, decisions: List[Dict], index_to_uuid: Dict[int, str]) -> List[Dict]:
        results = []
        for op in decisions:
            event = str(op.get("event", "")).upper()
            text = (op.get("text") or "").strip()
            try:
                op_id = int(op.get("id"))
            except (TypeError, ValueError):
                op_id = None

            target_uuid = index_to_uuid.get(op_id) if op_id is not None else None

            if event == "ADD" or (event in ("UPDATE", "DELETE", "NONE") and target_uuid is None):
                # ADD, or a malformed reference to a non-existent memory -> treat as ADD.
                if text:
                    results.append(self._create(user_id, text))
            elif event == "UPDATE":
                if text:
                    results.append(self._update(user_id, target_uuid, text))
            elif event == "DELETE":
                results.append(self._delete_internal(user_id, target_uuid))
            else:  # NONE / NOOP / unknown -> leave as-is
                row = self.meta.get(target_uuid) if target_uuid else None
                results.append(
                    {
                        "id": target_uuid,
                        "memory": row["text"] if row else text,
                        "event": "NOOP",
                    }
                )
        return results

    def _create(self, user_id: str, text: str) -> Dict:
        mem_id = _new_id()
        ts = _now()
        emb = self.embedder.embed([text])[0]
        self.meta.add_memory(mem_id, user_id, text, ts)
        self.vectors.upsert(mem_id, emb, user_id)
        self.meta.add_history(mem_id, user_id, "ADD", None, text, ts)
        return {"id": mem_id, "memory": text, "event": "ADD"}

    def _update(self, user_id: str, mem_id: str, text: str) -> Dict:
        ts = _now()
        old = self.meta.get(mem_id)
        old_text = old["text"] if old else None
        emb = self.embedder.embed([text])[0]
        self.meta.update_memory(mem_id, text, ts)
        self.vectors.upsert(mem_id, emb, user_id)
        self.meta.add_history(mem_id, user_id, "UPDATE", old_text, text, ts)
        return {"id": mem_id, "memory": text, "event": "UPDATE", "previous_memory": old_text}

    def _delete_internal(self, user_id: str, mem_id: str) -> Dict:
        ts = _now()
        old = self.meta.get(mem_id)
        old_text = old["text"] if old else None
        # History is recorded before the row is removed so the change log survives deletion.
        self.meta.add_history(mem_id, user_id, "DELETE", old_text, None, ts)
        self.vectors.delete(mem_id)
        self.meta.delete_memory(mem_id)
        return {"id": mem_id, "memory": old_text, "event": "DELETE", "previous_memory": old_text}

    # ------------------------------------------------------------------ #
    # Read / management path
    # ------------------------------------------------------------------ #
    def search(self, user_id: str, query: str, top_k: int = 5) -> List[Dict]:
        emb = self.embedder.embed([query])[0]
        hits = self.vectors.search(user_id, emb, top_k)
        out = []
        for mem_id, score in hits:
            row = self.meta.get(mem_id)
            if not row:
                continue
            out.append(
                {
                    "id": mem_id,
                    "memory": row["text"],
                    "score": round(float(score), 4),
                    "created_at": row["created_at"],
                    "updated_at": row["updated_at"],
                }
            )
        return out

    def get_all(self, user_id: str) -> List[Dict]:
        return [
            {
                "id": r["id"],
                "memory": r["text"],
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
            }
            for r in self.meta.get_all(user_id)
        ]

    def delete(self, memory_id: str) -> bool:
        row = self.meta.get(memory_id)
        if not row:
            return False
        self._delete_internal(row["user_id"], memory_id)
        return True

    def history(self, memory_id: str) -> List[Dict]:
        return self.meta.get_history(memory_id)
