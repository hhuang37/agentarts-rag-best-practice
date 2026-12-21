"""Embedder abstractions plus deterministic local and Huawei Cloud MaaS implementations."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import httpx

from agentarts_rag.retrieval.tokenizer import tokenize


@runtime_checkable
class BaseEmbedder(Protocol):
    """Unified dense embedding contract for offline and cloud embedding models."""

    dimension: int

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of document texts into normalized dense vectors."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query text into a normalized dense vector."""
        ...


class DeterministicLocalEmbedder:
    """Zero-cost deterministic hashed bag-of-words + bigram embedder.

    Produces L2-normalized dense vectors in pure Python without downloading any model weights,
    suitable for offline index building, offline A/B experiments, and unit tests.
    """

    def __init__(self, dimension: int = 384) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self.dimension = dimension

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        tokens = tokenize(text, expand_bilingual=True)
        if not tokens:
            return vec

        # Unigrams with slight sublinear tf weighting + signed feature hashing
        tf: dict[str, int] = {}
        for tok in tokens:
            tf[tok] = tf.get(tok, 0) + 1

        for tok, count in tf.items():
            weight = 1.0 + math.log(count)
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dimension
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[bucket] += sign * weight

        # Add adjacent token bigrams for phrase sensitivity
        for idx in range(len(tokens) - 1):
            bigram = f"{tokens[idx]}__{tokens[idx + 1]}"
            digest = hashlib.blake2b(bigram.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dimension
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[bucket] += sign * 0.5

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


class OpenAICompatibleEmbedder:
    """Huawei Cloud MaaS OpenAI-compatible `/v1/embeddings` client (defaults to `bge-m3`)."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str = "bge-m3",
        dimension: int = 1024,
        batch_size: int = 32,
        timeout: float = 30.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        if not base_url.strip():
            raise ValueError("base_url must be non-empty for OpenAICompatibleEmbedder")
        if not api_key.strip():
            raise ValueError("api_key must be non-empty for OpenAICompatibleEmbedder")
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self.model = model
        self.dimension = dimension
        self.batch_size = max(1, batch_size)
        self.timeout = timeout
        self._http_client = http_client

    @property
    def _embeddings_url(self) -> str:
        if self.base_url.endswith("/embeddings"):
            return self.base_url
        return f"{self.base_url}/embeddings"

    def _post_batch(self, batch: Sequence[str]) -> list[list[float]]:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
        }
        payload = {"model": self.model, "input": list(batch)}

        if self._http_client is not None:
            response = self._http_client.post(self._embeddings_url, headers=headers, json=payload)
        else:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(self._embeddings_url, headers=headers, json=payload)

        response.raise_for_status()
        body = response.json()
        data = body.get("data", [])
        ordered = sorted(data, key=lambda item: item.get("index", 0))
        vectors = [[float(x) for x in item["embedding"]] for item in ordered]
        if vectors:
            self.dimension = len(vectors[0])
        return vectors

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        all_vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            all_vectors.extend(self._post_batch(batch))
        return all_vectors

    def embed_query(self, text: str) -> list[float]:
        vectors = self.embed_documents([text])
        return vectors[0] if vectors else [0.0] * self.dimension
