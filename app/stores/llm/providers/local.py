"""Embeddings that need no API key: a local sentence-transformers model, or a hashing embedder for tests."""

import asyncio
import hashlib
import re

import numpy as np

from ....core.text import normalize_arabic
from ..base import EmbeddingProvider


class SentenceTransformerEmbedding(EmbeddingProvider):
    name = "local"

    def __init__(self, model: str, dim: int):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("EMBEDDING_BACKEND=local needs `pip install -r requirements-local.txt`") from exc
        self._model = SentenceTransformer(model)
        self.model, self.dim = model, dim
        actual = self._model.get_sentence_embedding_dimension()
        if actual != dim:
            raise ValueError(f"{model} produces {actual}-dim vectors but EMBEDDING_DIM={dim}")

    async def embed(self, texts, kind="document"):
        vectors = await asyncio.to_thread(self._model.encode, texts, normalize_embeddings=True, batch_size=32)
        return [v.tolist() for v in vectors]


_TOKEN = re.compile(r"\w+", re.UNICODE)


class HashingEmbedding(EmbeddingProvider):
    """Deterministic feature hashing of words and character trigrams.

    Captures lexical overlap only (no meaning). It exists so tests and offline demos run
    without any model download or key. Do not use it in production.
    """

    name = "hash"
    model = "feature-hashing"

    def __init__(self, dim: int = 384):
        self.dim = dim

    def _features(self, text: str) -> list[str]:
        words = _TOKEN.findall(normalize_arabic(text.lower()))
        feats = [f"w:{w}" for w in words]
        for w in words:
            padded = f"#{w}#"
            feats.extend(f"c:{padded[i:i + 3]}" for i in range(len(padded) - 2))
        return feats

    async def embed(self, texts, kind="document"):
        out = []
        for text in texts:
            vec = np.zeros(self.dim, dtype=np.float32)
            for feat in self._features(text):
                h = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(), "little")
                vec[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
            norm = np.linalg.norm(vec)
            out.append((vec / norm if norm else vec).tolist())
        return out
