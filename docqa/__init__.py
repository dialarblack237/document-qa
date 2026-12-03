"""docqa - ask questions about PDF documents, with sources.

A small Retrieval-Augmented Generation (RAG) pipeline built from swappable
parts: PDF extraction, chunking, embedder, vector store, generator.
The default parts run fully offline with no downloads and no API keys.
"""

__version__ = "1.0.0"

from .errors import DocQAError, IndexLoadError, PDFError, ProviderError  # noqa: F401
from .rag import Answer, Source, answer_question, build_index  # noqa: F401
from .store import Index  # noqa: F401
