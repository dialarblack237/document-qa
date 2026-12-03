"""Exception types. All of them derive from DocQAError so callers can catch one."""


class DocQAError(Exception):
    """Base class for every error raised on purpose by docqa."""


class PDFError(DocQAError):
    """A PDF could not be read (corrupt, encrypted, or without extractable text)."""


class IndexLoadError(DocQAError):
    """An index file is missing, unreadable, or has an unsupported format."""


class ProviderError(DocQAError):
    """An optional HTTP provider (embeddings / chat) is misconfigured or failed."""
