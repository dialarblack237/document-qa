"""In-memory vector index (numpy cosine) with JSON persistence.

The index records a SHA-256 of every source PDF, so `stale_files()` can tell
when a PDF changed, disappeared, or a new PDF appeared next to the old ones.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .chunking import Chunk
from .errors import IndexLoadError

FORMAT_VERSION = 1


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class SourceFile:
    name: str  # file name used in citations
    path: str  # absolute path at indexing time
    sha256: str
    pages: int


@dataclass
class Hit:
    chunk: Chunk
    score: float


@dataclass
class Index:
    chunks: list[Chunk]
    vectors: np.ndarray  # (n, dim) unit rows
    embedder_spec: dict
    sources: list[SourceFile] = field(default_factory=list)
    root: str | None = None  # directory that was scanned (None if files were given one by one)
    params: dict = field(default_factory=dict)

    def __post_init__(self):
        if len(self.chunks) != len(self.vectors):
            raise ValueError("chunks and vectors differ in length")

    def __len__(self) -> int:
        return len(self.chunks)

    # ------------------------------------------------------------ search
    def search(self, query_vec: np.ndarray, k: int = 3) -> list[Hit]:
        """Top-k chunks by cosine similarity (vectors are unit length, so a dot product)."""
        if len(self.chunks) == 0 or k <= 0:
            return []
        q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
        if q.shape[0] != self.vectors.shape[1]:
            raise ValueError(f"query dim {q.shape[0]} != index dim {self.vectors.shape[1]}")
        norm = np.linalg.norm(q)
        if norm == 0:
            return [Hit(self.chunks[i], 0.0) for i in range(min(k, len(self.chunks)))]
        scores = self.vectors @ (q / norm)
        order = np.argsort(-scores, kind="stable")[:k]
        return [Hit(self.chunks[i], float(scores[i])) for i in order]

    # ------------------------------------------------------- persistence
    def save(self, path: str | Path) -> None:
        payload = {
            "format": FORMAT_VERSION,
            "embedder": self.embedder_spec,
            "params": self.params,
            "root": self.root,
            "sources": [s.__dict__ for s in self.sources],
            "chunks": [c.__dict__ for c in self.chunks],
            "vectors": [[round(float(x), 6) for x in row] for row in self.vectors],
        }
        path = Path(path)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: str | Path) -> Index:
        path = Path(path)
        if not path.is_file():
            raise IndexLoadError(f"index not found: {path} (run `docqa index` first)")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("format") != FORMAT_VERSION:
                raise IndexLoadError(f"unsupported index format {data.get('format')!r}")
            chunks = [Chunk(**c) for c in data["chunks"]]
            vectors = np.asarray(data["vectors"], dtype=np.float32)
            if len(chunks) == 0:
                vectors = vectors.reshape(0, 1)
            sources = [SourceFile(**s) for s in data["sources"]]
            return cls(chunks, vectors, data["embedder"], sources, data.get("root"), data.get("params", {}))
        except IndexLoadError:
            raise
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise IndexLoadError(f"{path}: corrupt index ({type(exc).__name__}: {exc})") from exc

    # --------------------------------------------------------- staleness
    def stale_files(self) -> list[str]:
        """Human-readable problems: changed, missing, or new source PDFs."""
        problems: list[str] = []
        known = set()
        for s in self.sources:
            known.add(str(Path(s.path).resolve()))
            p = Path(s.path)
            if not p.is_file():
                problems.append(f"{s.name}: source file is missing")
            elif sha256_file(p) != s.sha256:
                problems.append(f"{s.name}: file changed since indexing")
        if self.root and Path(self.root).is_dir():
            for p in sorted(Path(self.root).glob("*.pdf")):
                if str(p.resolve()) not in known:
                    problems.append(f"{p.name}: new PDF not in the index")
        return problems
