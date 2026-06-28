"""Tests for the core memory loop.

The focus is the ADD / UPDATE / DELETE / NOOP reconciliation decision. We drive
it with a scripted fake LLM (no network, no model download) and the lightweight
hash-embedder + in-memory vector store, so the logic is exercised deterministically.
"""
import json

import pytest

from memory.llm import BaseLLM
from memory.memory import Memory


class MockLLM(BaseLLM):
    """Scripted LLM. Returns queued responses, branching on the prompt's task tag.

    * extraction calls (tagged EXTRACT_FACTS_TASK) consume ``facts``
    * decision calls   (tagged MEMORY_DECISION_TASK) consume ``decisions``
    """

    def __init__(self, facts=None, decisions=None):
        self.facts = list(facts or [])
        self.decisions = list(decisions or [])
        self.extraction_calls = 0
        self.decision_calls = 0

    def chat(self, messages, temperature=0.1):
        joined = "\n".join(m["content"] for m in messages)
        if "EXTRACT_FACTS_TASK" in joined:
            self.extraction_calls += 1
            return json.dumps({"facts": self.facts.pop(0)})
        if "MEMORY_DECISION_TASK" in joined:
            self.decision_calls += 1
            return json.dumps({"memory": self.decisions.pop(0)})
        raise AssertionError("unexpected LLM call")


def make_memory(facts=None, decisions=None):
    return Memory.in_memory(MockLLM(facts=facts, decisions=decisions))


# --------------------------------------------------------------------------- #
# ADD
# --------------------------------------------------------------------------- #
def test_first_fact_is_added_without_a_decision_call():
    llm = MockLLM(facts=[["Lives in Pune"]])
    mem = Memory.in_memory(llm)

    results = mem.add("alice", [{"role": "user", "content": "I live in Pune"}])

    assert [r["event"] for r in results] == ["ADD"]
    assert llm.decision_calls == 0  # nothing to reconcile against yet
    all_mems = mem.get_all("alice")
    assert len(all_mems) == 1
    assert all_mems[0]["memory"] == "Lives in Pune"


def test_unrelated_new_fact_is_added_alongside_existing():
    mem = make_memory(
        facts=[["Lives in Pune"], ["Is vegetarian"]],
        decisions=[[{"id": 1, "text": "Is vegetarian", "event": "ADD"}]],
    )
    mem.add("alice", "I live in Pune")
    results = mem.add("alice", "I am vegetarian")

    assert [r["event"] for r in results] == ["ADD"]
    assert {m["memory"] for m in mem.get_all("alice")} == {"Lives in Pune", "Is vegetarian"}


# --------------------------------------------------------------------------- #
# NOOP
# --------------------------------------------------------------------------- #
def test_already_known_fact_is_noop():
    mem = make_memory(
        facts=[["Lives in Pune"], ["Lives in Pune"]],
        decisions=[[{"id": 0, "text": "Lives in Pune", "event": "NONE"}]],
    )
    mem.add("alice", "I live in Pune")
    results = mem.add("alice", "Just so you know, I live in Pune")

    assert [r["event"] for r in results] == ["NOOP"]
    assert len(mem.get_all("alice")) == 1  # no duplicate


# --------------------------------------------------------------------------- #
# UPDATE
# --------------------------------------------------------------------------- #
def test_refined_fact_updates_in_place():
    mem = make_memory(
        facts=[["Lives in Pune"], ["Lives in Bangalore"]],
        decisions=[
            [{"id": 0, "text": "Lives in Bangalore", "event": "UPDATE", "old_memory": "Lives in Pune"}]
        ],
    )
    mem.add("alice", "I live in Pune")
    results = mem.add("alice", "I just moved to Bangalore")

    assert results[0]["event"] == "UPDATE"
    assert results[0]["previous_memory"] == "Lives in Pune"
    all_mems = mem.get_all("alice")
    assert len(all_mems) == 1  # same memory, refined
    assert all_mems[0]["memory"] == "Lives in Bangalore"


# --------------------------------------------------------------------------- #
# DELETE
# --------------------------------------------------------------------------- #
def test_contradicting_fact_deletes_memory():
    mem = make_memory(
        facts=[["Eats meat"], ["Does not eat meat"]],
        decisions=[[{"id": 0, "text": "", "event": "DELETE"}]],
    )
    add_res = mem.add("alice", "I eat meat")
    mem_id = add_res[0]["id"]

    results = mem.add("alice", "Actually I stopped eating meat")

    assert results[0]["event"] == "DELETE"
    assert mem.get_all("alice") == []
    # The change log survives deletion.
    events = [h["event"] for h in mem.history(mem_id)]
    assert events == ["ADD", "DELETE"]


# --------------------------------------------------------------------------- #
# Hallucinated id is handled safely (falls back to ADD)
# --------------------------------------------------------------------------- #
def test_update_with_unknown_id_falls_back_to_add():
    mem = make_memory(
        facts=[["Lives in Pune"], ["Has a dog named Rex"]],
        decisions=[[{"id": 99, "text": "Has a dog named Rex", "event": "UPDATE"}]],
    )
    mem.add("alice", "I live in Pune")
    results = mem.add("alice", "My dog Rex is great")

    assert results[0]["event"] == "ADD"
    assert len(mem.get_all("alice")) == 2


# --------------------------------------------------------------------------- #
# Search / recall
# --------------------------------------------------------------------------- #
def test_search_recalls_relevant_memory():
    mem = make_memory(facts=[["Is vegetarian", "Lives in Pune", "Works as a data scientist"]])
    mem.add("alice", "I'm vegetarian, live in Pune, and work as a data scientist")

    hits = mem.search("alice", "what food does the user eat", top_k=3)

    assert hits, "expected at least one hit"
    assert hits[0]["memory"] == "Is vegetarian"


def test_search_is_scoped_per_user():
    mem = make_memory(facts=[["Lives in Pune"], ["Lives in Delhi"]])
    mem.add("alice", "I live in Pune")
    mem.add("bob", "I live in Delhi")

    alice_hits = mem.search("alice", "where do they live", top_k=5)
    assert {h["memory"] for h in alice_hits} == {"Lives in Pune"}


# --------------------------------------------------------------------------- #
# History + management
# --------------------------------------------------------------------------- #
def test_history_records_each_change():
    mem = make_memory(
        facts=[["Lives in Pune"], ["Lives in Bangalore"]],
        decisions=[
            [{"id": 0, "text": "Lives in Bangalore", "event": "UPDATE", "old_memory": "Lives in Pune"}]
        ],
    )
    res = mem.add("alice", "I live in Pune")
    mem_id = res[0]["id"]
    mem.add("alice", "Moved to Bangalore")

    hist = mem.history(mem_id)
    assert [h["event"] for h in hist] == ["ADD", "UPDATE"]
    assert hist[0]["new_text"] == "Lives in Pune"
    assert hist[1]["old_text"] == "Lives in Pune"
    assert hist[1]["new_text"] == "Lives in Bangalore"


def test_delete_management():
    mem = make_memory(facts=[["Lives in Pune"]])
    res = mem.add("alice", "I live in Pune")
    mem_id = res[0]["id"]

    assert mem.delete(mem_id) is True
    assert mem.get_all("alice") == []
    assert mem.delete(mem_id) is False  # already gone


def test_empty_extraction_returns_no_results():
    mem = make_memory(facts=[[]])
    assert mem.add("alice", "hello there") == []
