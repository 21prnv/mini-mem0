"""Embedding backends.

The core memory logic only depends on the small ``Embedder`` protocol below
(anything with ``dim`` and ``embed(texts) -> list[list[float]]``). That keeps the
heavy ``sentence-transformers`` import lazy and lets the tests run with a tiny,
dependency-free ``HashEmbedder`` instead of downloading a model.
"""
from __future__ import annotations

import hashlib
import math
from typing import List


class SentenceTransformerEmbedder:
    """Local embeddings via sentence-transformers (default: all-MiniLM-L6-v2, 384-dim)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        # Imported lazily so importing the package never pulls in torch.
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()

    def embed(self, texts: List[str]) -> List[List[float]]:
        vecs = self.model.encode(
            list(texts), normalize_embeddings=True, convert_to_numpy=True
        )
        return [[float(x) for x in v] for v in vecs]


class HashEmbedder:
    """Deterministic, offline bag-of-words hashing embedder.

    Not semantically smart, but stable and dependency-free - ideal for unit
    tests and for kicking the tyres without downloading a model.
    """

    def __init__(self, dim: int = 256):
        self.dim = dim

    def embed(self, texts: List[str]) -> List[List[float]]:
        return [self._embed_one(t) for t in texts]

    def _embed_one(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        for token in _tokenize(text):
            h = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16)
            vec[h % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


def _tokenize(text: str) -> List[str]:
    return [t for t in "".join(c if c.isalnum() else " " for c in text.lower()).split() if t]
