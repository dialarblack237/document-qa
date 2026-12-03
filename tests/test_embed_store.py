import json

import numpy as np
import pytest

from docqa import http as docqa_http
from docqa.chunking import Chunk
from docqa.embedders import Embedder, HashingTfidfEmbedder, OpenAIEmbedder, make_embedder
from docqa.errors import IndexLoadError, ProviderError
from docqa.rag import build_index
from docqa.store import Index, sha256_file

TEXTS = ["the cat sat on the mat", "dogs chase cats in the park", "quarterly revenue grew by ten percent"]


# --------------------------------------------------------------- embedder
def test_embedder_is_deterministic_across_instances():
    a, b = HashingTfidfEmbedder(), HashingTfidfEmbedder()
    a.fit(TEXTS)
    b.fit(TEXTS)
    assert np.array_equal(a.embed(TEXTS), b.embed(TEXTS))


def test_embedder_rows_are_unit_length_and_shape():
    e = HashingTfidfEmbedder(dim=256)
    e.fit(TEXTS)
    m = e.embed(TEXTS)
    assert m.shape == (3, 256) and m.dtype == np.float32
    assert np.allclose(np.linalg.norm(m, axis=1), 1.0, atol=1e-5)


def test_embedder_empty_text_is_zero_vector():
    m = HashingTfidfEmbedder(dim=64).embed([""])
    assert not m.any()


def test_embedder_spec_round_trip_gives_same_vectors():
    e = HashingTfidfEmbedder(dim=128)
    e.fit(TEXTS)
    spec = json.loads(json.dumps(e.to_spec()))
    e2 = Embedder.from_spec(spec)
    assert np.allclose(e.embed(TEXTS), e2.embed(TEXTS), atol=1e-5)


def test_embedder_lexical_not_semantic():
    """Documented limit: synonyms share no tokens, so they do not match."""
    e = HashingTfidfEmbedder()
    e.fit(["holiday allowance", "annual leave"])
    q, d = e.embed(["holiday"])[0], e.embed(["annual leave"])[0]
    assert float(q @ d) == pytest.approx(0.0, abs=1e-6)


def test_unknown_embedder_spec_and_kind():
    with pytest.raises(ProviderError):
        Embedder.from_spec({"type": "magic"})
    with pytest.raises(ProviderError):
        make_embedder("magic")


def test_hashing_state_validation():
    with pytest.raises(ProviderError):
        HashingTfidfEmbedder.from_state({"dim": 32, "use_bigrams": True, "bigram_weight": 0.5, "idf": [1.0]})


# ------------------------------------------------------ OpenAI embedder (mocked)
def _env(monkeypatch, **kw):
    for k in ("EMBED_BASE_URL", "EMBED_API_KEY", "EMBED_MODEL"):
        monkeypatch.delenv(k, raising=False)
    for k, v in kw.items():
        monkeypatch.setenv(k, v)


def test_openai_embedder_refuses_without_env(monkeypatch):
    _env(monkeypatch)
    with pytest.raises(ProviderError, match="EMBED_BASE_URL"):
        OpenAIEmbedder.from_env()


def test_openai_embedder_request_shape_and_ordering(monkeypatch):
    _env(monkeypatch, EMBED_BASE_URL="https://emb.example/v1/", EMBED_API_KEY="k-test", EMBED_MODEL="m1")
    seen = {}

    def fake_post(url, payload, headers, timeout=60.0):
        seen.update(url=url, payload=payload, headers=headers)
        # return rows out of order to prove we sort by index
        return {"data": [{"index": 1, "embedding": [0.0, 2.0]}, {"index": 0, "embedding": [3.0, 0.0]}]}

    monkeypatch.setattr(docqa_http, "post_json", fake_post)
    m = OpenAIEmbedder.from_env().embed(["a", "b"])
    assert seen["url"] == "https://emb.example/v1/embeddings"
    assert seen["payload"] == {"model": "m1", "input": ["a", "b"]}
    assert seen["headers"]["Authorization"] == "Bearer k-test"
    assert np.allclose(m, [[1.0, 0.0], [0.0, 1.0]])


def test_openai_embedder_bad_response(monkeypatch):
    _env(monkeypatch, EMBED_BASE_URL="http://x", EMBED_API_KEY="k", EMBED_MODEL="m")
    monkeypatch.setattr(docqa_http, "post_json", lambda *a, **k: {"oops": 1})
    with pytest.raises(ProviderError, match="unexpected response"):
        OpenAIEmbedder.from_env().embed(["a"])


def test_openai_embedder_model_mismatch_detected(monkeypatch):
    _env(monkeypatch, EMBED_BASE_URL="http://x", EMBED_API_KEY="k", EMBED_MODEL="other")
    with pytest.raises(ProviderError, match="re-index"):
        Embedder.from_spec({"type": "openai", "model": "m1"})


def test_openai_spec_never_contains_key():
    spec = OpenAIEmbedder("http://x", "SECRET-KEY", "m").to_spec()
    assert "SECRET-KEY" not in json.dumps(spec)


# ------------------------------------------------------------ vector store
def _tiny_index():
    chunks = [Chunk("a-p1-c0", "a.pdf", 1, "x"), Chunk("a-p2-c1", "a.pdf", 2, "y"), Chunk("b-p1-c0", "b.pdf", 1, "z")]
    vecs = np.array([[1, 0, 0], [0, 1, 0], [0.6, 0.8, 0]], dtype=np.float32)
    return Index(chunks, vecs, {"type": "hashing", "dim": 3, "use_bigrams": False, "bigram_weight": 0.5, "idf": [1, 1, 1]})


def test_cosine_ranking_on_tiny_case():
    hits = _tiny_index().search(np.array([0, 1, 0]), k=3)
    assert [h.chunk.id for h in hits] == ["a-p2-c1", "b-p1-c0", "a-p1-c0"]
    assert [round(h.score, 2) for h in hits] == [1.0, 0.8, 0.0]


def test_search_normalises_query_and_respects_k():
    hits = _tiny_index().search(np.array([10, 0, 0]), k=1)
    assert len(hits) == 1 and hits[0].chunk.id == "a-p1-c0" and hits[0].score == pytest.approx(1.0)


def test_search_zero_query_and_dim_mismatch():
    ix = _tiny_index()
    assert all(h.score == 0.0 for h in ix.search(np.zeros(3), 2))
    with pytest.raises(ValueError):
        ix.search(np.ones(5), 1)


def test_length_mismatch_rejected():
    with pytest.raises(ValueError):
        Index([Chunk("i", "f", 1, "t")], np.zeros((2, 3), dtype=np.float32), {})


def test_save_load_round_trip(tmp_path, samples):
    ix = build_index([samples])
    ix.save(tmp_path / "i.json")
    back = Index.load(tmp_path / "i.json")
    assert back.chunks == ix.chunks
    assert np.allclose(back.vectors, ix.vectors, atol=1e-5)
    assert [s.sha256 for s in back.sources] == [s.sha256 for s in ix.sources]
    assert back.stale_files() == []


def test_load_missing_and_corrupt_index(tmp_path):
    with pytest.raises(IndexLoadError, match="not found"):
        Index.load(tmp_path / "none.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(IndexLoadError, match="corrupt"):
        Index.load(bad)
    bad.write_text(json.dumps({"format": 99}), encoding="utf-8")
    with pytest.raises(IndexLoadError, match="unsupported"):
        Index.load(bad)
    bad.write_text(json.dumps({"format": 1}), encoding="utf-8")
    with pytest.raises(IndexLoadError, match="corrupt"):
        Index.load(bad)


def test_stale_detects_changed_missing_and_new_pdf(tmp_path, pdf_factory):
    d = tmp_path / "docs"
    d.mkdir()
    from tests.conftest import make_pdf

    make_pdf(d / "one.pdf", ["First document text."])
    make_pdf(d / "two.pdf", ["Second document text."])
    ix = build_index([d])
    assert ix.stale_files() == []
    make_pdf(d / "one.pdf", ["First document text, now edited."])
    (d / "two.pdf").unlink()
    make_pdf(d / "three.pdf", ["Third document text."])
    problems = " | ".join(ix.stale_files())
    assert "one.pdf: file changed" in problems
    assert "two.pdf: source file is missing" in problems
    assert "three.pdf: new PDF" in problems


def test_sha256_is_content_based(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"same")
    b.write_bytes(b"same")
    assert sha256_file(a) == sha256_file(b)
    b.write_bytes(b"different")
    assert sha256_file(a) != sha256_file(b)
