"""Prompt templates for the two LLM calls in the memory loop.

1. FACT EXTRACTION  - turn a conversation into atomic, durable facts.
2. UPDATE DECISION  - reconcile new facts against existing memories
                      (ADD / UPDATE / DELETE / NONE).

The uppercase task tags (EXTRACT_FACTS_TASK / MEMORY_DECISION_TASK) double as
stable markers a fake LLM can branch on in the tests.
"""
from __future__ import annotations

import json
from typing import Dict, List


FACT_EXTRACTION_SYSTEM = """You are a memory extraction engine (EXTRACT_FACTS_TASK).

Read the conversation and extract durable, atomic facts worth remembering about
the user across future sessions: preferences, plans, relationships, personal and
professional details, health info, and other stable facts.

Rules:
- One self-contained fact per item. Split compound statements apart.
- Write each fact as a short third-person statement about the user
  (e.g. "Lives in Pune", "Is vegetarian", "Works as a data scientist").
- Capture only durable facts. Ignore small talk, questions, and transient state.
- Never invent information. Every fact must be grounded in the conversation.
- If there is nothing worth remembering, return an empty list.

Return ONLY JSON in this exact shape:
{"facts": ["fact 1", "fact 2"]}"""


UPDATE_DECISION_SYSTEM = """You maintain a user's long-term memory (MEMORY_DECISION_TASK).

You are given the EXISTING memories (each with a stable integer id) and a list of
NEW facts just extracted from a conversation. Decide, for each piece of
information, exactly one operation:

- ADD    : the new fact is genuinely new information. Assign it a new integer id
           (any integer not already used by an existing memory).
- UPDATE : the new fact refines, expands, or corrects an existing memory. Reuse
           that memory's existing id and put the prior text in "old_memory".
- DELETE : the new fact directly contradicts / invalidates an existing memory and
           there is no good replacement text. Reuse that memory's id.
- NONE   : the information is already captured by an existing memory. Reuse its id.

Guidelines:
- Prefer UPDATE over ADD when the new fact is about the same attribute as an
  existing one (e.g. an old city replaced by a new city).
- Prefer UPDATE over DELETE+ADD when a single memory can absorb the new fact.
- Use DELETE only to remove information that is now false with no replacement.
- Only ever reference integer ids that appear in EXISTING memories; for ADD,
  introduce a fresh integer id. Never invent ids for the other operations.

Return ONLY JSON in this exact shape:
{"memory": [
  {"id": 3, "text": "Lives in Bangalore", "event": "UPDATE", "old_memory": "Lives in Pune"},
  {"id": 7, "text": "Allergic to peanuts", "event": "ADD"},
  {"id": 1, "text": "Owns a dog", "event": "NONE"}
]}"""


def build_extraction_messages(conversation: str) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": FACT_EXTRACTION_SYSTEM},
        {"role": "user", "content": f"Conversation:\n{conversation}\n\nExtract the facts as JSON."},
    ]


def build_decision_messages(existing: List[Dict], new_facts: List[str]) -> List[Dict[str, str]]:
    """``existing`` is a list of {"id": int, "text": str}; ``new_facts`` a list of strings."""
    payload = {
        "existing_memories": existing,
        "new_facts": new_facts,
    }
    user = (
        "EXISTING memories and NEW facts:\n"
        f"{json.dumps(payload, indent=2)}\n\n"
        "Return the operations as JSON."
    )
    return [
        {"role": "system", "content": UPDATE_DECISION_SYSTEM},
        {"role": "user", "content": user},
    ]
