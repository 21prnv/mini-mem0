"""LLM abstraction.

Every LLM call in the library goes through the tiny ``BaseLLM`` interface so the
rest of the code never knows which backend it is talking to. Swap between a
hosted API and a local model with one env var:

    MEM0_LLM_PROVIDER = openai | ollama          (default: ollama)
    MEM0_LLM_MODEL    = <model name>
    OPENAI_API_KEY / OPENAI_BASE_URL              (openai backend)
    OLLAMA_HOST       = http://localhost:11434    (ollama backend)

A backend only needs to implement ``chat(messages) -> str``. ``chat_json`` is
provided for free and tolerates models that wrap JSON in prose or code fences.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List


Message = Dict[str, str]  # {"role": "system"|"user"|"assistant", "content": "..."}


class BaseLLM:
    def chat(self, messages: List[Message], temperature: float = 0.1) -> str:
        raise NotImplementedError

    def chat_json(self, messages: List[Message], temperature: float = 0.1) -> Any:
        """Call the model and parse its reply as JSON, best-effort."""
        raw = self.chat(messages, temperature=temperature)
        return extract_json(raw)


class OpenAILLM(BaseLLM):
    """Works with the OpenAI API and any OpenAI-compatible endpoint (set OPENAI_BASE_URL)."""

    def __init__(self, model: str = "gpt-4o-mini", api_key: str = None, base_url: str = None):
        from openai import OpenAI

        self.model = model
        self.client = OpenAI(
            api_key=api_key or os.getenv("OPENAI_API_KEY"),
            base_url=base_url or os.getenv("OPENAI_BASE_URL"),
        )

    def chat(self, messages: List[Message], temperature: float = 0.1) -> str:
        resp = self.client.chat.completions.create(
            model=self.model, messages=messages, temperature=temperature
        )
        return resp.choices[0].message.content or ""


class OllamaLLM(BaseLLM):
    """Local models via Ollama (https://ollama.com)."""

    def __init__(self, model: str = "llama3.1", host: str = None):
        self.model = model
        self.host = (host or os.getenv("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")

    def chat(self, messages: List[Message], temperature: float = 0.1) -> str:
        import requests

        resp = requests.post(
            f"{self.host}/api/chat",
            json={
                "model": self.model,
                "messages": messages,
                "stream": False,
                "format": "json",          # ask Ollama to emit valid JSON
                "options": {"temperature": temperature},
            },
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]


def get_llm() -> BaseLLM:
    """Build the LLM backend selected by environment variables."""
    provider = os.getenv("MEM0_LLM_PROVIDER", "ollama").lower()
    model = os.getenv("MEM0_LLM_MODEL")
    if provider == "openai":
        return OpenAILLM(model=model or "gpt-4o-mini")
    if provider == "ollama":
        return OllamaLLM(model=model or "llama3.1")
    raise ValueError(f"Unknown MEM0_LLM_PROVIDER: {provider!r} (expected 'openai' or 'ollama')")


def extract_json(text: str) -> Any:
    """Pull the first JSON object/array out of a model reply.

    Handles bare JSON, ```json fenced blocks, and JSON embedded in prose.
    """
    if text is None:
        raise ValueError("empty LLM response")
    s = text.strip()
    if s.startswith("```"):
        s = s.strip("`")
        if s.lstrip().lower().startswith("json"):
            s = s.lstrip()[4:]
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    # Fall back to scanning for the first balanced {...} or [...] block.
    for opener, closer in (("{", "}"), ("[", "]")):
        start = s.find(opener)
        if start == -1:
            continue
        depth = 0
        for i in range(start, len(s)):
            if s[i] == opener:
                depth += 1
            elif s[i] == closer:
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(s[start : i + 1])
                    except json.JSONDecodeError:
                        break
    raise ValueError(f"Could not parse JSON from LLM response: {text!r}")
