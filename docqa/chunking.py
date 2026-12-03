"""Sentence-aware, overlapping chunker. A chunk never spans two pages, so a
citation's page number is exact."""

from __future__ import annotations

from dataclasses import dataclass

from .pdf import Page
from .text import split_sentences


@dataclass(frozen=True)
class Chunk:
    id: str
    file: str
    page: int
    text: str


def _hard_split(sentence: str, max_chars: int) -> list[str]:
    """Split an over-long 'sentence' on word boundaries."""
    parts, cur = [], ""
    for word in sentence.split():
        if cur and len(cur) + 1 + len(word) > max_chars:
            parts.append(cur)
            cur = word
        else:
            cur = f"{cur} {word}".strip()
    if cur:
        parts.append(cur)
    return parts


def chunk_page(text: str, max_chars: int = 500, overlap_chars: int = 100) -> list[str]:
    """Greedy sentence packing; the tail sentences of a chunk (up to
    overlap_chars) are repeated at the start of the next one."""
    if max_chars < 50:
        raise ValueError("max_chars must be >= 50")
    if not 0 <= overlap_chars < max_chars:
        raise ValueError("overlap_chars must be >= 0 and < max_chars")
    sentences: list[str] = []
    for s in split_sentences(text):
        sentences.extend(_hard_split(s, max_chars) if len(s) > max_chars else [s])
    chunks: list[str] = []
    cur: list[str] = []
    new_in_cur = 0  # sentences in `cur` not yet emitted in any chunk
    for s in sentences:
        length = sum(len(x) for x in cur) + max(len(cur) - 1, 0) + (1 + len(s) if cur else len(s))
        if cur and length > max_chars:
            chunks.append(" ".join(cur))
            keep: list[str] = []
            size = 0
            for prev in reversed(cur):
                if size + len(prev) + 1 > overlap_chars:
                    break
                keep.insert(0, prev)
                size += len(prev) + 1
            while keep and sum(len(x) + 1 for x in keep) + len(s) > max_chars:
                keep.pop(0)  # overlap must never push a chunk past max_chars
            cur, new_in_cur = keep, 0
        cur.append(s)
        new_in_cur += 1
    if cur and new_in_cur:
        chunks.append(" ".join(cur))
    return chunks


def chunk_document(
    file: str, pages: list[Page], max_chars: int = 500, overlap_chars: int = 100
) -> list[Chunk]:
    """Chunk every page; ids look like '<file-stem>-p<page>-c<n>' (n counts per document)."""
    stem = file.rsplit(".", 1)[0]
    out: list[Chunk] = []
    n = 0
    for page in pages:
        for text in chunk_page(page.text, max_chars, overlap_chars):
            out.append(Chunk(f"{stem}-p{page.number}-c{n}", file, page.number, text))
            n += 1
    return out
