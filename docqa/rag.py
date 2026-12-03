"""Glue: build an index from PDFs, answer a question with sources."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from .chunking import chunk_document
from .embedders import Embedder, make_embedder
from .errors import DocQAError, PDFError
from .generators import Generator, make_generator
from .pdf import extract_pages
from .store import Index, SourceFile, sha256_file

DEFAULT_MIN_SCORE = 0.15
DEFAULT_TOP_K = 3
NOT_FOUND = "Not found in the documents."


def default_min_score() -> float:
    try:
        return float(os.environ.get("DOCQA_MIN_SCORE", DEFAULT_MIN_SCORE))
    except ValueError:
        return DEFAULT_MIN_SCORE


@dataclass
class Source:
    file: str
    page: int
    chunk_id: str
    snippet: str
    score: float

    def format(self, n: int | None = None) -> str:
        tag = f"[{n}] " if n else ""
        return f'{tag}{self.file} p.{self.page} (similarity {self.score:.2f}): "{self.snippet}"'


@dataclass
class Answer:
    question: str
    text: str
    mode: str
    label: str
    abstained: bool
    confidence: float  # top cosine similarity; NOT a calibrated probability
    sources: list[Source] = field(default_factory=list)

    def format(self) -> str:
        lines = [f"Q: {self.question}"]
        if self.abstained:
            lines.append(f"A: {self.text}")
            lines.append(f"Best similarity: {self.confidence:.2f}")
            return "\n".join(lines)
        lines.append(f"A: {self.label}")
        lines.append(f"   {self.text}")
        lines.append(f"Confidence (top similarity): {self.confidence:.2f}")
        lines.append("Sources:")
        lines.extend("  " + s.format(i) for i, s in enumerate(self.sources, 1))
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.text,
            "mode": self.mode,
            "abstained": self.abstained,
            "confidence": round(self.confidence, 4),
            "sources": [s.__dict__ for s in self.sources],
        }


def collect_pdfs(path: str | Path) -> tuple[list[Path], str | None]:
    """A directory yields its *.pdf files (sorted); a file yields itself."""
    p = Path(path)
    if p.is_dir():
        return sorted(p.glob("*.pdf")), str(p.resolve())
    return [p], None


def build_index(
    paths: list[str | Path],
    embedder: Embedder | None = None,
    max_chars: int = 500,
    overlap_chars: int = 100,
    skipped: list[str] | None = None,
) -> Index:
    """Index files and/or directories. Unreadable PDFs are skipped and reported in
    `skipped` (if given); if nothing at all could be indexed a DocQAError is raised."""
    embedder = embedder or make_embedder()
    files: list[Path] = []
    root = None
    for p in paths:
        found, r = collect_pdfs(p)
        files.extend(found)
        root = r if len(paths) == 1 else None
    skipped = skipped if skipped is not None else []
    chunks, sources = [], []
    names: set[str] = set()
    for f in files:
        try:
            pages = extract_pages(f)
        except PDFError as exc:
            skipped.append(str(exc))
            continue
        if f.name in names:
            skipped.append(f"{f}: duplicate file name, skipped")
            continue
        names.add(f.name)
        sources.append(SourceFile(f.name, str(f.resolve()), sha256_file(f), len(pages)))
        chunks.extend(chunk_document(f.name, pages, max_chars, overlap_chars))
    if not chunks:
        detail = "; ".join(skipped) if skipped else "no PDF files found"
        raise DocQAError(f"nothing to index ({detail})")
    embedder.fit([c.text for c in chunks])
    vectors = embedder.embed([c.text for c in chunks])
    return Index(
        chunks, vectors, embedder.to_spec(), sources, root,
        {"max_chars": max_chars, "overlap_chars": overlap_chars},
    )


def _snippet(text: str, limit: int = 240) -> str:
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def answer_question(
    question: str,
    index: Index,
    generator: Generator | None = None,
    embedder: Embedder | None = None,
    k: int = DEFAULT_TOP_K,
    min_score: float | None = None,
) -> Answer:
    """Retrieve, abstain if the best similarity is below `min_score`, otherwise generate."""
    generator = generator or make_generator()
    min_score = default_min_score() if min_score is None else min_score
    question = question.strip()
    if not question:
        raise DocQAError("empty question")
    embedder = embedder or Embedder.from_spec(index.embedder_spec)
    hits = index.search(embedder.embed([question])[0], k)
    top = hits[0].score if hits else 0.0
    if not hits or top < min_score:
        return Answer(question, NOT_FOUND, generator.mode, generator.label, True, top, [])
    hits = [h for h in hits if h.score >= min_score]  # weak neighbours are neither cited nor sent to an LLM
    text = generator.generate(question, hits)
    if text.lower().lstrip("\"' ").startswith(("i don't know", "i do not know", "i don’t know")):
        return Answer(question, f"{NOT_FOUND} (The model answered: {text})", generator.mode, generator.label, True, top, [])
    sources = [Source(h.chunk.file, h.chunk.page, h.chunk.id, _snippet(h.chunk.text), h.score) for h in hits]
    return Answer(question, text, generator.mode, generator.label, False, top, sources)
