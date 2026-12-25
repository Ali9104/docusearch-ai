
"""PDF and TXT document extraction, cleaning and metadata.

Extraction is page-aware: every page keeps its number so that search results
can point to precise locations.

PDF parsing uses PyMuPDF when it is available and falls back to pypdf (pure
Python) otherwise, e.g. when a Windows application-control policy blocks the
PyMuPDF native library.
"""

import io
import logging
import re
import unicodedata
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

PAGE_SEPARATOR = "\n\n"

try:  # pragma: no cover - depends on the local environment
    import pymupdf
except (ImportError, OSError):  # pragma: no cover
    pymupdf = None


FRENCH_MARKERS = frozenset(
    "le la les des une est sont dans pour avec sur par qui que du au aux "
    "ces cette entre lorsque peut être plus".split()
)
ENGLISH_MARKERS = frozenset(
    "the of and to is are in for with on by that this from which can be "
    "when may should".split()
)


def clean_text(text: str) -> str:
    """Normalize extracted text and remove unnecessary characters."""
    if not isinstance(text, str):
        raise TypeError("Text must be a string.")

    text = unicodedata.normalize("NFKC", text)

    # Remove invisible and control characters.
    text = "".join(
        char for char in text
        if not unicodedata.category(char).startswith("C")
        or char in "\n\t\r"
    )

    # Normalize line endings.
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Re-join words hyphenated across line breaks ("infor-\nmation").
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)

    # Normalize spaces while preserving paragraphs.
    text = re.sub(r"[^\S\n]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def detect_language(text: str) -> str:
    """Very small French/English detector based on function words."""
    words = re.findall(r"[a-zà-ÿ]+", text.lower()[:20000])
    if not words:
        return "unknown"

    french = sum(word in FRENCH_MARKERS for word in words)
    english = sum(word in ENGLISH_MARKERS for word in words)

    if french == english == 0:
        return "unknown"
    return "fr" if french >= english else "en"


# ==================== PDF ====================


def _parse_pdf_date(value: str | None) -> str | None:
    """Convert a PDF date (D:YYYYMMDDHHmmSS) to ISO format."""
    if not value:
        return None
    match = re.match(r"D?:?(\d{4})(\d{2})?(\d{2})?", value)
    if not match:
        return None
    year, month, day = match.group(1), match.group(2) or "01", match.group(3) or "01"
    try:
        return datetime(int(year), int(month), int(day)).date().isoformat()
    except ValueError:
        return None


def _extract_pdf_pymupdf(file_bytes: bytes) -> tuple[list[str], dict]:
    try:
        with pymupdf.open(stream=file_bytes, filetype="pdf") as document:
            if document.needs_pass:
                raise ValueError("Password-protected PDFs are not supported.")

            pages = [page.get_text("text", sort=True) for page in document]
            meta = document.metadata or {}

    except pymupdf.FileDataError as exc:
        raise ValueError("Invalid or corrupted PDF file.") from exc

    return pages, {
        "author": (meta.get("author") or "").strip() or None,
        "pdf_title": (meta.get("title") or "").strip() or None,
        "created": _parse_pdf_date(meta.get("creationDate")),
    }


def _extract_pdf_pypdf(file_bytes: bytes) -> tuple[list[str], dict]:
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError

    logging.getLogger("pypdf").setLevel(logging.ERROR)

    try:
        reader = PdfReader(io.BytesIO(file_bytes))
        if reader.is_encrypted:
            raise ValueError("Password-protected PDFs are not supported.")
        pages = [page.extract_text() or "" for page in reader.pages]
        meta = reader.metadata or {}
    except (PyPdfError, ValueError, KeyError, TypeError) as exc:
        if isinstance(exc, ValueError) and "Password" in str(exc):
            raise
        raise ValueError("Invalid or corrupted PDF file.") from exc

    return pages, {
        "author": (str(meta.get("/Author") or "")).strip() or None,
        "pdf_title": (str(meta.get("/Title") or "")).strip() or None,
        "created": _parse_pdf_date(str(meta.get("/CreationDate") or "")),
    }


def extract_pdf_pages(file_bytes: bytes) -> tuple[list[str], dict]:
    """Return the raw text of every PDF page and the PDF metadata."""
    if pymupdf is not None:
        return _extract_pdf_pymupdf(file_bytes)
    return _extract_pdf_pypdf(file_bytes)


def extract_pdf(file_bytes: bytes) -> str:
    """Extract text from a PDF document."""
    pages, _ = extract_pdf_pages(file_bytes)
    return PAGE_SEPARATOR.join(pages)


def pdf_engine() -> str:
    """Name of the PDF engine in use (shown in the interface)."""
    return "PyMuPDF" if pymupdf is not None else "pypdf"


# ==================== TXT ====================


def extract_txt(file_bytes: bytes) -> str:
    """Decode a TXT document using common encodings."""
    encodings = ["utf-8-sig", "cp1252", "latin-1"]

    if file_bytes.startswith((b"\xff\xfe", b"\xfe\xff")):
        encodings.insert(0, "utf-16")

    for encoding in encodings:
        try:
            return file_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue

    raise ValueError("Unable to decode the TXT file.")


def _split_txt_pages(text: str) -> list[str]:
    """TXT files have no pages; form feeds are honoured when present."""
    return text.split("\f") if "\f" in text else [text]


# ==================== PUBLIC API ====================


def _validate(file_bytes: bytes, filename: str) -> str:
    if not isinstance(file_bytes, bytes):
        raise TypeError("File content must be bytes.")

    if not file_bytes:
        raise ValueError("The file is empty.")

    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("Invalid filename.")

    extension = Path(filename).suffix.lower()
    if extension not in (".pdf", ".txt"):
        raise ValueError("Only PDF and TXT files are supported.")
    return extension


def extract_document(file_bytes: bytes, filename: str) -> dict:
    """Extract a document page by page.

    Returns a dictionary with:

    * ``content`` — cleaned full text (pages joined by a blank line);
    * ``pages`` — list of ``{"page": n, "text": str}`` (1-based, non-empty pages);
    * ``page_offsets`` — character offset of every page inside ``content``;
    * ``metadata`` — page count, language, PDF author/title/date.
    """
    extension = _validate(file_bytes, filename)

    if extension == ".pdf":
        raw_pages, pdf_meta = extract_pdf_pages(file_bytes)
    else:
        raw_pages, pdf_meta = _split_txt_pages(extract_txt(file_bytes)), {}

    pages, offsets, parts, cursor = [], [], [], 0

    for number, raw in enumerate(raw_pages, start=1):
        text = clean_text(raw)
        if not text:
            continue

        if parts:
            cursor += len(PAGE_SEPARATOR)
        pages.append({"page": number, "text": text})
        offsets.append(cursor)
        parts.append(text)
        cursor += len(text)

    content = PAGE_SEPARATOR.join(parts)

    if not content:
        raise ValueError("No extractable text found in the document.")

    metadata = {
        "page_count": len(raw_pages),
        "language": detect_language(content),
        **{key: value for key, value in pdf_meta.items() if value},
    }

    return {
        "content": content,
        "pages": pages,
        "page_offsets": offsets,
        "page_numbers": [page["page"] for page in pages],
        "metadata": metadata,
    }


def extract_text(file_bytes: bytes, filename: str) -> str:
    """Extract and clean text from a supported document."""
    return extract_document(file_bytes, filename)["content"]


def pages_from_content(
    content: str,
    page_offsets: list[int] | None,
    page_numbers: list[int] | None = None,
) -> list[dict]:
    """Rebuild the page list of a stored document (used for re-indexing)."""
    if not page_offsets:
        return [{"page": None, "text": content}]

    numbers = page_numbers or list(range(1, len(page_offsets) + 1))
    bounds = list(page_offsets) + [len(content) + len(PAGE_SEPARATOR)]

    pages = []
    for index, number in enumerate(numbers):
        text = content[bounds[index]:bounds[index + 1] - len(PAGE_SEPARATOR)]
        if index == len(numbers) - 1:
            text = content[bounds[index]:]
        if text.strip():
            pages.append({"page": number, "text": text.strip()})
    return pages
