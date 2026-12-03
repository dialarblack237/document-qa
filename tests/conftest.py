from __future__ import annotations

from pathlib import Path

import pytest
from pypdf import PdfWriter
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"


def make_pdf(path: Path, pages: list[str]) -> Path:
    """Write a PDF with one block of text per page (reportlab)."""
    styles = getSampleStyleSheet()
    flow = []
    for i, text in enumerate(pages):
        if i:
            flow.append(PageBreak())
        flow += [Paragraph(text, styles["BodyText"]), Spacer(1, 6)]
    SimpleDocTemplate(str(path), pagesize=A4).build(flow)
    return path


@pytest.fixture
def samples() -> Path:
    return SAMPLES


@pytest.fixture
def pdf_factory(tmp_path):
    def _make(name: str, pages: list[str]) -> Path:
        return make_pdf(tmp_path / name, pages)

    return _make


@pytest.fixture
def blank_pdf(tmp_path) -> Path:
    w = PdfWriter()
    w.add_blank_page(200, 200)
    p = tmp_path / "blank.pdf"
    with open(p, "wb") as fh:
        w.write(fh)
    return p


@pytest.fixture
def corrupt_pdf(tmp_path) -> Path:
    p = tmp_path / "corrupt.pdf"
    p.write_bytes(b"%PDF-1.4\nthis is not really a pdf \x00\x01\x02")
    return p


@pytest.fixture
def encrypted_pdf(tmp_path, pdf_factory) -> Path:
    src = pdf_factory("plain.pdf", ["Secret text about quarterly numbers."])
    from pypdf import PdfReader

    w = PdfWriter(clone_from=PdfReader(str(src)))
    w.encrypt("hunter2")
    p = tmp_path / "locked.pdf"
    with open(p, "wb") as fh:
        w.write(fh)
    return p
