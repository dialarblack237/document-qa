# Architecture

docqa is a pipeline of small modules behind two interfaces (`Embedder`, `Generator`). Each module has one job and can be tested alone.

| Module | Job |
|---|---|
| `pdf.py` | pypdf extraction, one `Page(number, text)` per page; wrapped lines joined, hyphenated breaks repaired, short unpunctuated lines treated as headings. Missing, corrupt, encrypted and text-less PDFs raise `PDFError`. |
| `text.py` | tokenizer (lowercase, stop-words, light suffix stemmer) and regex sentence splitter, shared by chunker, embedder and extractive answerer. |
| `chunking.py` | greedy sentence packing to `max_chars` (500) with `overlap_chars` (100) of repeated tail sentences. A chunk never crosses a page, so its page number is exact. Ids: `<file-stem>-p<page>-c<n>`. |
| `embedders.py` | `HashingTfidfEmbedder` (default): tokens + bigrams hashed with blake2b into 2048 buckets, sublinear tf x idf fitted on the corpus, L2-normalised. Deterministic across processes. `OpenAIEmbedder`: `POST {EMBED_BASE_URL}/embeddings`, batches of 64, rows sorted by `index`. |
| `store.py` | `Index`: numpy matrix of unit vectors, cosine = dot product, JSON persistence (atomic write), per-source SHA-256 for `stale_files()`. |
| `generators.py` | `ExtractiveGenerator`: scores sentences of the retrieved chunks by idf-weighted query overlap and returns the best two with `[file p.N]`. `LLMGenerator`: builds the delimited prompt, calls `/chat/completions` with temperature 0. |
| `rag.py` | `build_index` (skips unreadable PDFs and reports them) and `answer_question` (retrieve, abstain below threshold, generate, build `Source` list). |
| `cli.py`, `app.py` | `docqa index/ask/chat`; Streamlit page. |
| `http.py` | the only place that touches the network (stdlib `urllib`); tests replace `post_json`. |

## Flow of a question

1. The index file records which embedder built it; `Embedder.from_spec` rebuilds it (idf included) so query and chunk vectors live in the same space. For the OpenAI embedder only the model name is stored and it must match `EMBED_MODEL`.
2. The query is embedded and scored against all chunk vectors; the top k are returned.
3. If the best score is below `DOCQA_MIN_SCORE` the pipeline returns "Not found in the documents." and never calls the generator (so no LLM call is made for out-of-scope questions).
4. Chunks scoring below the threshold are dropped before generation, so weak neighbours are neither cited nor sent to an LLM.
5. The generator produces text with citations. An LLM reply starting "I don't know" is converted to an abstention.
6. The answer carries `Source(file, page, chunk_id, snippet, score)` for each used chunk.

## Design decisions

* **Offline first.** The default embedder and generator need nothing but numpy and pypdf, so tests and CI are deterministic and need no network or secrets.
* **Lexical, honestly.** Hashing TF-IDF is a baseline, not semantic search; the README reports its measured limits.
* **Chunks never cross pages** at the cost of slightly worse context at page boundaries, to keep citations exact.
* **Staleness over silence.** Each PDF's SHA-256 is stored, so an outdated index produces a warning instead of wrong citations.
* **Providers are thin.** One JSON POST each; no SDK dependency; keys only from environment variables and never written into the index.

## Prompt-injection model

Documents are untrusted input. Defences in LLM mode: (1) only retrieved chunks are sent, never whole files; (2) each is wrapped in BEGIN/END markers carrying file and page; (3) runs of `=` inside chunk text are collapsed so a chunk cannot forge a closing marker; (4) the system prompt declares chunk content to be data and forbids following instructions inside it; (5) temperature 0 and a citation requirement make deviations easier to spot. These are mitigations only. The tool has no side effects (it only prints text), which limits the damage of a successful injection to a misleading answer. The extractive mode cannot be instructed by documents at all.

## Testing

`pytest` covers extraction page mapping, chunk overlap and boundaries, embedder determinism, cosine ranking, index save/load and staleness, abstention, citations, the extractive answerer, the LLM request shape and refusal without env (HTTP mocked), prompt delimiters and injection handling, corrupt/encrypted/empty PDFs, the CLI end to end (including a real subprocess), the Streamlit page via `AppTest` (skipped if streamlit is not installed) and reproducibility of the evaluation numbers quoted in the README.
