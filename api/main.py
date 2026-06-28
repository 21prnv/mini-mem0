"""FastAPI service exposing the memory layer over HTTP.

Run it:
    export MEM0_LLM_PROVIDER=ollama       # or openai (+ OPENAI_API_KEY)
    uvicorn api.main:app --reload

The ``Memory`` instance is created once at startup. Set MEM0_PERSIST_DIR to
choose where Chroma + SQLite live (default: ./mem0_data).
"""
from __future__ import annotations

import os
from typing import Dict, List

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from memory import Memory

app = FastAPI(title="mini-mem0", version="0.1.0")

_memory: Memory = None


def get_memory() -> Memory:
    global _memory
    if _memory is None:
        _memory = Memory.default(persist_dir=os.getenv("MEM0_PERSIST_DIR", "./mem0_data"))
    return _memory


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #
class MessageIn(BaseModel):
    role: str = Field(default="user", examples=["user", "assistant"])
    content: str


class AddRequest(BaseModel):
    user_id: str
    messages: List[MessageIn]


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@app.get("/health")
def health() -> Dict:
    return {"status": "ok"}


@app.post("/memories")
def add_memories(req: AddRequest) -> Dict:
    messages = [m.model_dump() for m in req.messages]
    results = get_memory().add(req.user_id, messages)
    return {"user_id": req.user_id, "results": results}


@app.get("/memories/search")
def search_memories(
    user_id: str = Query(...),
    query: str = Query(...),
    top_k: int = Query(5, ge=1, le=50),
) -> Dict:
    results = get_memory().search(user_id, query, top_k=top_k)
    return {"user_id": user_id, "query": query, "results": results}


@app.get("/memories")
def list_memories(user_id: str = Query(...)) -> Dict:
    return {"user_id": user_id, "memories": get_memory().get_all(user_id)}


@app.delete("/memories/{memory_id}")
def delete_memory(memory_id: str) -> Dict:
    if not get_memory().delete(memory_id):
        raise HTTPException(status_code=404, detail="memory not found")
    return {"id": memory_id, "deleted": True}


@app.get("/memories/{memory_id}/history")
def memory_history(memory_id: str) -> Dict:
    return {"id": memory_id, "history": get_memory().history(memory_id)}
