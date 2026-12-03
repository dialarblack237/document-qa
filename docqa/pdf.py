"""PDF text extraction with pypdf. Page numbers (1-based) are always kept."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from .errors import PDFError


@dataclass(frozen=True)
class Page:
    number: int  # 1-based
    text: str


_TERMINAL = (".", "!", "?", ":", ";", ",")


def normalize_text(raw: str) -> str:
    """Join wrapped lines, repair hyphenated line breaks, collapse whitespace.

    Heuristic: a short line (<= 6 words) that does not end in punctuation is
    treated as a heading and terminated with a full stop, so the heading does
    not glue itself onto the next sentence.
    """
    raw = raw.replace("\x00", " ").replace("­", "")
    raw = re.sub(r"(\w)-\n(\w)", r"\1\2", raw)
    out: list[str] = []
    for line in raw.splitlines():
        line = " ".join(line.split())
        if not line:
            continue
        if len(line.split()) <= 6 and not line.endswith(_TERMINAL):
            line += "."
        out.append(line)
    return " ".join(out).strip()


def extract_pages(path: str | Path) -> list[Page]:
    """Return one Page per PDF page (empty pages are kept with empty text).

    Raises PDFError for missing, corrupt or encrypted files, and for files
    with no extractable text at all (e.g. scanned images: OCR is not supported).
    """
    path = Path(path)
    if not path.is_file():
        raise PDFError(f"{path}: file not found")
    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            try:
                ok = reader.decrypt("")
            except Exception as exc:  # e.g. AES without `cryptography` installed
                raise PDFError(f"{path.name}: encrypted PDF could not be opened ({exc})") from exc
            if not ok:
                raise PDFError(f"{path.name}: PDF is password-protected (encrypted)")
        pages = []
        for i, page in enumerate(reader.pages, start=1):
            pages.append(Page(i, normalize_text(page.extract_text() or "")))
    except PDFError:
        raise
    except Exception as exc:
        raise PDFError(f"{path.name}: not a readable PDF ({type(exc).__name__}: {exc})") from exc
    if not pages:
        raise PDFError(f"{path.name}: PDF has no pages")
    if not any(p.text for p in pages):
        raise PDFError(
            f"{path.name}: no extractable text (scanned/image-only PDF? OCR is not supported)"
        )
    return pages
