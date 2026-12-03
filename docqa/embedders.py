"""Embedders: text -> L2-normalised vectors.

* HashingTfidfEmbedder (default): deterministic, offline, lexical. Tokens and
  bigrams are hashed into a fixed number of buckets (blake2b, so results are
  identical across processes), weighted by sublinear tf x idf learned in fit().
  It matches WORDS, not MEANING: "holiday" does not match "leave".
* OpenAIEmbedder (optional): any OpenAI-compatible /embeddings endpoint,
  configured through environment variables. No key is stored in the repo.
"""

from __future__ import annotations

import hashlib
import math
import os
from abc import ABC, abstractmethod
from collections import Counter

import numpy as np

from . import http as _http
from .errors import ProviderError
from .text import tokenize


class Embedder(ABC):
    """Small interface every embedder implements."""

    kind: str = "abstract"

    def fit(self, texts: list[str]) -> None:
        """Learn corpus statistics (idf). Default: nothing to learn."""

    @abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray:
        """Return an (n, dim) float32 array of unit-length rows."""

    @abstractmethod
    def to_spec(self) -> dict:
        """JSON-serialisable description, stored inside the index."""

    @staticmethod
    def from_spec(spec: dict) -> Embedder:
        kind = spec.get("type")
        if kind == "hashing":
            return HashingTfidfEmbedder.from_state(spec)
        if kind == "openai":
            return OpenAIEmbedder.from_env(expected_model=spec.get("model"))
        raise ProviderError(f"unknown embedder type in index: {kind!r}")


def _bucket(feature: str, dim: int) -> int:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % dim


def _normalize_rows(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).astype(np.float32)


class HashingTfidfEmbedder(Embedder):
    kind = "hashing"

    def __init__(self, dim: int = 2048, use_bigrams: bool = True, bigram_weight: float = 0.5):
        if dim < 16:
            raise ValueError("dim must be >= 16")
        self.dim = dim
        self.use_bigrams = use_bigrams
        self.bigram_weight = bigram_weight
        self.idf = np.ones(dim, dtype=np.float64)  # neutral until fit()

    def _features(self, text: str) -> Counter:
        toks = tokenize(text)
        feats: Counter = Counter(_bucket(t, self.dim) for t in toks)
        if self.use_bigrams:
            for a, b in zip(toks, toks[1:]):
                feats[_bucket(a + " " + b, self.dim)] += self.bigram_weight
        return feats

    def fit(self, texts: list[str]) -> None:
        df = np.zeros(self.dim, dtype=np.float64)
        for t in texts:
            for b in set(self._features(t)):
                df[b] += 1
        n = len(texts)
        self.idf = np.log((1 + n) / (1 + df)) + 1.0

    def embed(self, texts: list[str]) -> np.ndarray:
        m = np.zeros((len(texts), self.dim), dtype=np.float64)
        for i, t in enumerate(texts):
            for b, tf in self._features(t).items():
                m[i, b] = (1.0 + math.log(tf)) * self.idf[b] if tf >= 1 else tf * self.idf[b]
        return _normalize_rows(m)

    def to_spec(self) -> dict:
        return {
            "type": "hashing",
            "dim": self.dim,
            "use_bigrams": self.use_bigrams,
            "bigram_weight": self.bigram_weight,
            "idf": [round(float(x), 6) for x in self.idf],
        }

    @classmethod
    def from_state(cls, spec: dict) -> HashingTfidfEmbedder:
        try:
            e = cls(spec["dim"], spec["use_bigrams"], spec["bigram_weight"])
            idf = np.asarray(spec["idf"], dtype=np.float64)
        except (KeyError, TypeError, ValueError) as exc:
            raise ProviderError(f"invalid hashing embedder state: {exc}") from exc
        if idf.shape != (e.dim,):
            raise ProviderError("hashing embedder idf has the wrong length")
        e.idf = idf
        return e


class OpenAIEmbedder(Embedder):
    """OpenAI-compatible embeddings endpoint (POST {base}/embeddings)."""

    kind = "openai"
    batch_size = 64

    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    @classmethod
    def from_env(cls, expected_model: str | None = None) -> OpenAIEmbedder:
        base = os.environ.get("EMBED_BASE_URL", "").strip()
        key = os.environ.get("EMBED_API_KEY", "").strip()
        model = os.environ.get("EMBED_MODEL", "").strip()
        missing = [n for n, v in (("EMBED_BASE_URL", base), ("EMBED_API_KEY", key), ("EMBED_MODEL", model)) if not v]
        if missing:
            raise ProviderError(
                "OpenAI-compatible embedder needs these environment variables: " + ", ".join(missing)
            )
        if expected_model and expected_model != model:
            raise ProviderError(
                f"index was built with embedding model {expected_model!r} but EMBED_MODEL is {model!r}; "
                "re-index or fix the variable"
            )
        return cls(base, key, model)

    def embed(self, texts: list[str]) -> np.ndarray:
        rows: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            data = _http.post_json(
                f"{self.base_url}/embeddings",
                {"model": self.model, "input": batch},
                {"Authorization": f"Bearer {self.api_key}"},
                self.timeout,
            )
            try:
                items = sorted(data["data"], key=lambda d: d["index"])
                vecs = [d["embedding"] for d in items]
            except (KeyError, TypeError) as exc:
                raise ProviderError("unexpected response shape from embeddings endpoint") from exc
            if len(vecs) != len(batch):
                raise ProviderError("embeddings endpoint returned the wrong number of vectors")
            rows.extend(vecs)
        if not rows:
            return np.zeros((0, 1), dtype=np.float32)
        return _normalize_rows(np.asarray(rows, dtype=np.float64))

    def to_spec(self) -> dict:
        return {"type": "openai", "model": self.model}


def make_embedder(kind: str | None = None) -> Embedder:
    kind = (kind or os.environ.get("DOCQA_EMBEDDER", "hashing")).lower()
    if kind == "hashing":
        return HashingTfidfEmbedder()
    if kind == "openai":
        return OpenAIEmbedder.from_env()
    raise ProviderError(f"unknown embedder {kind!r} (use 'hashing' or 'openai')")
