"""Streamlit page for docqa (optional dependency: pip install -r requirements-app.txt).

Run:  streamlit run app.py
Indexes the PDFs in $DOCQA_DOCS (default: samples/) or the PDFs you upload,
then answers questions with sources. Default mode is offline and extractive.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import streamlit as st

from docqa.embedders import HashingTfidfEmbedder
from docqa.errors import DocQAError
from docqa.generators import make_generator
from docqa.rag import DEFAULT_MIN_SCORE, answer_question, build_index

st.set_page_config(page_title="Document Q&A", page_icon=None)


@st.cache_resource(show_spinner=False)
def _index_folder(folder: str):
    skipped: list[str] = []
    index = build_index([folder], HashingTfidfEmbedder(), skipped=skipped)
    return index, skipped


def _index_uploads(files) -> tuple[object, list[str]]:
    tmp = Path(tempfile.mkdtemp(prefix="docqa-upload-"))
    for f in files:
        (tmp / Path(f.name).name).write_bytes(f.getvalue())
    skipped: list[str] = []
    return build_index([tmp], HashingTfidfEmbedder(), skipped=skipped), skipped


st.title("Document Q&A")
st.caption(
    "Ask questions about PDF documents and get the sources. Default mode is offline and "
    "extractive (lexical matching, not an LLM). The bundled sample PDFs are fictional."
)

with st.sidebar:
    uploads = st.file_uploader("Your PDFs (optional)", type=["pdf"], accept_multiple_files=True)
    mode = st.selectbox("Answer mode", ["extractive", "llm"], help="llm needs LLM_* environment variables")
    k = st.slider("Chunks to retrieve", 1, 6, 3)
    min_score = st.slider("Abstain below similarity", 0.0, 0.6, DEFAULT_MIN_SCORE, 0.01)

try:
    if uploads:
        index, skipped = _index_uploads(uploads)
    else:
        index, skipped = _index_folder(os.environ.get("DOCQA_DOCS", "samples"))
except DocQAError as exc:
    st.error(f"Could not build the index: {exc}")
    st.stop()

for s in skipped:
    st.warning(f"Skipped: {s}")
st.write(f"Indexed {len(index.sources)} file(s), {len(index)} chunks: " + ", ".join(s.name for s in index.sources))

question = st.text_input("Your question", key="question")
if question.strip():
    try:
        ans = answer_question(question, index, make_generator(mode), k=k, min_score=min_score)
    except DocQAError as exc:
        st.error(str(exc))
    else:
        if ans.abstained:
            st.info(f"{ans.text} (best similarity {ans.confidence:.2f})")
        else:
            st.caption(ans.label)
            st.write(ans.text)
            st.caption(f"Confidence (top similarity, not a probability): {ans.confidence:.2f}")
            st.subheader("Sources")
            for i, s in enumerate(ans.sources, 1):
                st.markdown(f"**[{i}] {s.file}, page {s.page}** - similarity {s.score:.2f}")
                st.text(s.snippet)
