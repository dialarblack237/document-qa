import pytest

from docqa.chunking import chunk_document, chunk_page
from docqa.errors import PDFError
from docqa.pdf import Page, extract_pages, normalize_text
from docqa.text import split_sentences, tokenize


# ------------------------------------------------------------- extraction
def test_extract_keeps_page_numbers(pdf_factory):
    p = pdf_factory("a.pdf", ["Alpha page text here.", "Beta page text here.", "Gamma page text here."])
    pages = extract_pages(p)
    assert [pg.number for pg in pages] == [1, 2, 3]
    assert "Alpha" in pages[0].text and "Beta" in pages[1].text and "Gamma" in pages[2].text


def test_extract_sample_pdf_page_counts(samples):
    assert len(extract_pages(samples / "leave_policy.pdf")) == 4
    assert len(extract_pages(samples / "shipping_faq.pdf")) == 3


def test_samples_are_labelled_fictional(samples):
    text = " ".join(p.text for p in extract_pages(samples / "airpure_manual.pdf"))
    assert "FICTIONAL SAMPLE DOCUMENT" in text


def test_missing_file_raises(tmp_path):
    with pytest.raises(PDFError, match="not found"):
        extract_pages(tmp_path / "nope.pdf")


def test_corrupt_pdf_raises_clean_error(corrupt_pdf):
    with pytest.raises(PDFError, match="not a readable PDF"):
        extract_pages(corrupt_pdf)


def test_encrypted_pdf_raises_clean_error(encrypted_pdf):
    with pytest.raises(PDFError, match="password|encrypted"):
        extract_pages(encrypted_pdf)


def test_pdf_without_text_raises(blank_pdf):
    with pytest.raises(PDFError, match="no extractable text"):
        extract_pages(blank_pdf)


def test_zero_byte_file_raises(tmp_path):
    p = tmp_path / "empty.pdf"
    p.write_bytes(b"")
    with pytest.raises(PDFError):
        extract_pages(p)


def test_normalize_joins_lines_and_hyphenation():
    assert normalize_text("The quick brown fox jumps happily over\nthe lazy dog and runs away.") == (
        "The quick brown fox jumps happily over the lazy dog and runs away."
    )
    assert "information" in normalize_text("some inform-\nation here is long enough to keep going on")


def test_normalize_terminates_headings():
    out = normalize_text("1. Annual leave\nEmployees get 24 days of leave each year.")
    assert out.startswith("1. Annual leave. Employees")


# --------------------------------------------------------------- chunking
LONG = " ".join(f"Sentence number {i} says something useful about topic {i}." for i in range(30))


def test_chunk_empty_text_gives_no_chunks():
    assert chunk_page("") == []
    assert chunk_page("   \n ") == []


def test_chunk_short_text_single_chunk():
    assert chunk_page("One short sentence.") == ["One short sentence."]


def test_chunks_respect_max_chars():
    chunks = chunk_page(LONG, max_chars=200, overlap_chars=60)
    assert len(chunks) > 3
    assert all(len(c) <= 200 for c in chunks)


def test_chunks_break_on_sentence_boundaries():
    for c in chunk_page(LONG, max_chars=200, overlap_chars=60):
        assert c.startswith("Sentence") and c.endswith(".")


def test_chunks_overlap_and_cover_everything():
    chunks = chunk_page(LONG, max_chars=200, overlap_chars=60)
    for a, b in zip(chunks, chunks[1:]):
        assert split_sentences(a)[-1] in split_sentences(b), "consecutive chunks must share a sentence"
    covered = " ".join(chunks)
    assert all(f"number {i} says" in covered for i in range(30))


def test_zero_overlap_means_no_repeated_sentence():
    chunks = chunk_page(LONG, max_chars=200, overlap_chars=0)
    sents = [s for c in chunks for s in split_sentences(c)]
    assert len(sents) == len(set(sents)) == 30


def test_overlong_sentence_is_hard_split():
    chunks = chunk_page("word " * 200, max_chars=100, overlap_chars=0)
    assert len(chunks) >= 9 and all(len(c) <= 100 for c in chunks)


def test_bad_chunk_parameters_rejected():
    with pytest.raises(ValueError):
        chunk_page("x. y.", max_chars=10)
    with pytest.raises(ValueError):
        chunk_page("x. y.", max_chars=100, overlap_chars=100)


def test_chunk_document_ids_pages_and_empty_doc():
    pages = [Page(1, "First page sentence."), Page(2, ""), Page(3, "Third page sentence.")]
    chunks = chunk_document("report.pdf", pages)
    assert [(c.id, c.page, c.file) for c in chunks] == [
        ("report-p1-c0", 1, "report.pdf"),
        ("report-p3-c1", 3, "report.pdf"),
    ]
    assert chunk_document("x.pdf", [Page(1, "")]) == []


def test_chunk_never_spans_two_pages():
    pages = [Page(1, "Apples are red."), Page(2, "Bananas are yellow.")]
    chunks = chunk_document("f.pdf", pages)
    assert all(("Apples" in c.text) != ("Bananas" in c.text) for c in chunks)


def test_tokenizer_drops_stopwords_and_stems():
    assert tokenize("The Employees are taking holidays") == ["employee", "tak", "holiday"]
    assert tokenize("the of and") == []
