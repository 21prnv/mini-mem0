"""Storage backends.

Two concerns, deliberately split:

* Metadata + history  -> SQLite (source of truth for memory text & change log).
* Vector index        -> Chroma in production, a pure-python store in tests.

The memory core only relies on the small method sets used below, so any object
with the same shape can be dropped in.
"""
from __future__ import annotations

import math
import sqlite3
import threading
from typing import Dict, List, Optional, Tuple


# --------------------------------------------------------------------------- #
# Metadata + history (SQLite)
# --------------------------------------------------------------------------- #
class SQLiteMetadataStore:
    def __init__(self, path: str = "mem0.db"):
        self._lock = threading.Lock()
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self.conn:
            self.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id         TEXT PRIMARY KEY,
                    user_id    TEXT NOT NULL,
                    text       TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_memories_user ON memories(user_id);

                CREATE TABLE IF NOT EXISTS history (
                    id         INTEGER PRIMARY KEY AUTOINCREMENT,
                    memory_id  TEXT NOT NULL,
                    user_id    TEXT NOT NULL,
                    event      TEXT NOT NULL,           -- ADD | UPDATE | DELETE
                    old_text   TEXT,
                    new_text   TEXT,
                    timestamp  TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_history_memory ON history(memory_id);
                """
            )

    # -- memories ----------------------------------------------------------- #
    def add_memory(self, mem_id: str, user_id: str, text: str, ts: str) -> None:
        with self._lock, self.conn:
            self.conn.execute(
                "INSERT INTO memories (id, user_id, text, created_at, updated_at) VALUES (?,?,?,?,?)",
                (mem_id, user_id, text, ts, ts),
            )

    def update_memory(self, mem_id: str, text: str, ts: str) -> None:
        with self._lock, self.conn:
            self.conn.execute(
                "UPDATE memories SET text = ?, updated_at = ? WHERE id = ?", (text, ts, mem_id)
            )

    def delete_memory(self, mem_id: str) -> None:
        with self._lock, self.conn:
            self.conn.execute("DELETE FROM memories WHERE id = ?", (mem_id,))

    def get(self, mem_id: str) -> Optional[Dict]:
        row = self.conn.execute("SELECT * FROM memories WHERE id = ?", (mem_id,)).fetchone()
        return dict(row) if row else None

    def get_all(self, user_id: str) -> List[Dict]:
        rows = self.conn.execute(
            "SELECT * FROM memories WHERE user_id = ? ORDER BY created_at", (user_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    # -- history ------------------------------------------------------------ #
    def add_history(
        self, memory_id: str, user_id: str, event: str, old_text, new_text, ts: str
    ) -> None:
        with self._lock, self.conn:
            self.conn.execute(
                "INSERT INTO history (memory_id, user_id, event, old_text, new_text, timestamp)"
                " VALUES (?,?,?,?,?,?)",
                (memory_id, user_id, event, old_text, new_text, ts),
            )

    def get_history(self, memory_id: str) -> List[Dict]:
        rows = self.conn.execute(
            "SELECT * FROM history WHERE memory_id = ? ORDER BY id", (memory_id,)
        ).fetchall()
        return [dict(r) for r in rows]


# --------------------------------------------------------------------------- #
# Vector index
# --------------------------------------------------------------------------- #
class InMemoryVectorStore:
    """Pure-python cosine-similarity index. Used by the tests and offline demos."""

    def __init__(self):
        self._data: Dict[str, Tuple[List[float], str]] = {}  # id -> (embedding, user_id)

    def upsert(self, mem_id: str, embedding: List[float], user_id: str) -> None:
        self._data[mem_id] = (list(embedding), user_id)

    def delete(self, mem_id: str) -> None:
        self._data.pop(mem_id, None)

    def search(self, user_id: str, embedding: List[float], top_k: int) -> List[Tuple[str, float]]:
        scored = [
            (mem_id, _cosine(embedding, emb))
            for mem_id, (emb, uid) in self._data.items()
            if uid == user_id
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]


class ChromaVectorStore:
    """Persistent vector index backed by Chroma."""

    def __init__(self, persist_dir: str = "./chroma", collection: str = "memories"):
        import chromadb

        self.client = chromadb.PersistentClient(path=persist_dir)
        # We pass our own embeddings, so no embedding function is configured here.
        self.collection = self.client.get_or_create_collection(
            name=collection, metadata={"hnsw:space": "cosine"}
        )

    def upsert(self, mem_id: str, embedding: List[float], user_id: str) -> None:
        self.collection.upsert(
            ids=[mem_id], embeddings=[list(embedding)], metadatas=[{"user_id": user_id}]
        )

    def delete(self, mem_id: str) -> None:
        self.collection.delete(ids=[mem_id])

    def search(self, user_id: str, embedding: List[float], top_k: int) -> List[Tuple[str, float]]:
        res = self.collection.query(
            query_embeddings=[list(embedding)],
            n_results=top_k,
            where={"user_id": user_id},
        )
        ids = (res.get("ids") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        # cosine distance -> similarity
        return [(i, 1.0 - d) for i, d in zip(ids, dists)]


def _cosine(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)
