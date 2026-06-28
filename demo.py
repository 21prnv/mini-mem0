"""Multi-turn conversation demo for mini-mem0.

It feeds a short conversation in turns, shows what the memory loop decided on
each turn (ADD / UPDATE / DELETE / NOOP), then proves recall by asking about a
fact the user stated several turns earlier.

Usage:
    python demo.py            # offline: rule-based fake LLM + hash embeddings (no downloads)
    python demo.py --real     # real LLM (set MEM0_LLM_PROVIDER) + Chroma + sentence-transformers
"""
from __future__ import annotations

import re
import sys

from memory.llm import BaseLLM
from memory.memory import Memory


# --------------------------------------------------------------------------- #
# A tiny rule-based stand-in LLM so the demo runs with zero setup.
# It is NOT smart - it just makes the memory loop observable offline.
# --------------------------------------------------------------------------- #
class DemoLLM(BaseLLM):
    def __init__(self, fact_script):
        self._facts = list(fact_script)  # one list of facts per add() call
        self._turn = 0

    def chat_json(self, messages, temperature=0.1):
        joined = "\n".join(m["content"] for m in messages)
        # The actual data lives in the user message (the last one); the system
        # message contains an example object whose braces we must not parse.
        user_content = messages[-1]["content"]
        if "EXTRACT_FACTS_TASK" in joined:
            facts = self._facts[self._turn] if self._turn < len(self._facts) else []
            self._turn += 1
            return {"facts": facts}
        if "MEMORY_DECISION_TASK" in joined:
            return {"memory": self._decide(user_content)}
        raise AssertionError("unexpected call")

    def chat(self, messages, temperature=0.1):  # not used; chat_json is overridden
        raise NotImplementedError

    @staticmethod
    def _decide(prompt_text):
        # The decision prompt embeds the existing memories + new facts as JSON.
        import json

        payload = json.loads(prompt_text[prompt_text.index("{") : prompt_text.rindex("}") + 1])
        existing = payload["existing_memories"]
        new_facts = payload["new_facts"]
        ops = []
        next_id = (max([e["id"] for e in existing]) + 1) if existing else 0

        for fact in new_facts:
            match = _find_same_topic(fact, existing)
            if match is None:
                ops.append({"id": next_id, "text": fact, "event": "ADD"})
                next_id += 1
            elif _norm(match["text"]) == _norm(fact):
                ops.append({"id": match["id"], "text": match["text"], "event": "NONE"})
            elif _is_contradiction(fact):
                ops.append({"id": match["id"], "text": fact, "event": "DELETE"})
            else:
                ops.append(
                    {"id": match["id"], "text": fact, "event": "UPDATE", "old_memory": match["text"]}
                )
        return ops


def _norm(s):
    return re.sub(r"\s+", " ", s.strip().lower())


def _is_contradiction(fact):
    return bool(re.search(r"\b(not|no longer|stopped|doesn't|does not|never)\b", fact.lower()))


def _find_same_topic(fact, existing):
    """Naive 'same attribute' check: shared leading words (e.g. 'Lives in ...')."""
    fact_prefix = _norm(fact).split()[:2]
    for e in existing:
        if _norm(e["text"]).split()[:2] == fact_prefix:
            return e
    return None


# --------------------------------------------------------------------------- #
# The scripted conversation
# --------------------------------------------------------------------------- #
CONVERSATION = [
    ("Hi! I'm Ravi. I live in Pune and I'm vegetarian.",
     ["Name is Ravi", "Lives in Pune", "Is vegetarian"]),
    ("By the way, I work as a data scientist at a startup.",
     ["Works as a data scientist at a startup"]),
    ("Quick question - any good Python libraries for plotting?",
     []),  # transient: nothing durable to remember
    ("Oh, I should mention I just moved to Bangalore last week.",
     ["Lives in Bangalore"]),  # should UPDATE 'Lives in Pune'
]

EVENT_ICON = {"ADD": "＋ ADD", "UPDATE": "↻ UPDATE", "DELETE": "✕ DELETE", "NOOP": "· NOOP"}


def run(memory: Memory, user_id: str = "ravi") -> None:
    print("=" * 70)
    print("CONVERSATION")
    print("=" * 70)
    for turn, (text, _facts) in enumerate(CONVERSATION, 1):
        print(f"\n[turn {turn}] user: {text}")
        results = memory.add(user_id, [{"role": "user", "content": text}])
        if not results:
            print("   (no durable facts to remember)")
        for r in results:
            line = f"   {EVENT_ICON.get(r['event'], r['event'])}: {r.get('memory')}"
            if r.get("previous_memory"):
                line += f"   (was: {r['previous_memory']})"
            print(line)

    print("\n" + "=" * 70)
    print("CURRENT MEMORIES")
    print("=" * 70)
    for m in memory.get_all(user_id):
        print(f"   - {m['memory']}")

    print("\n" + "=" * 70)
    print("RECALL TEST  (asking about facts stated several turns ago)")
    print("=" * 70)
    # NOTE: offline mode uses a lexical hash embedder, so queries share words with
    # the stored facts. The --real stack uses sentence-transformers for true
    # semantic recall (e.g. "what does the user eat?" -> "Is vegetarian").
    for query in ["Does the user follow a vegetarian diet?", "Which city does the user live in now?"]:
        print(f"\n? {query}")
        for hit in memory.search(user_id, query, top_k=2):
            print(f"   -> {hit['memory']}  (score={hit['score']})")

    # Prove it: the vegetarian fact was stated in turn 1, many messages ago.
    hits = memory.search(user_id, "Does the user follow a vegetarian diet?", top_k=3)
    recalled = any("vegetarian" in h["memory"].lower() for h in hits)
    moved = {m["memory"] for m in memory.get_all(user_id)}
    print("\n" + "-" * 70)
    print(f"Recalled the early 'vegetarian' fact?  {recalled}")
    print(f"'Lives in Pune' was replaced by 'Lives in Bangalore'?  "
          f"{'Lives in Bangalore' in moved and 'Lives in Pune' not in moved}")


def main() -> None:
    real = "--real" in sys.argv[1:]
    if real:
        print("Using real LLM + Chroma + sentence-transformers "
              f"(MEM0_LLM_PROVIDER={__import__('os').getenv('MEM0_LLM_PROVIDER', 'ollama')})\n")
        memory = Memory.default(persist_dir="./mem0_demo_data")
    else:
        print("Using offline rule-based DemoLLM + hash embeddings (pass --real for the real stack)\n")
        fact_script = [facts for _text, facts in CONVERSATION]
        memory = Memory.in_memory(DemoLLM(fact_script))
    run(memory)


if __name__ == "__main__":
    main()
