"""Render a PDF page as an image with passages highlighted.

Used to verify citations against the original document: the cited page is
rendered from the stored original file and every sentence of the cited passage
that can be located on the page is highlighted.

Requires PyMuPDF; ``render_page`` returns ``None`` when it is unavailable so
callers can fall back to the extracted text.
"""

import logging
import re

from ai.analysis import split_sentences
from processing import document_loader

logger = logging.getLogger(__name__)

HIGHLIGHT_COLOR = (1.0, 0.85, 0.2)
MAX_SEARCH_WORDS = 12


def is_available() -> bool:
    return document_loader.pymupdf is not None


def _needles(text: str) -> list[str]:
    """Search strings for a passage: sentences, split into short word windows.

    PDF text may differ slightly from the cleaned passage (hyphenation, line
    breaks), so long sentences are searched as windows of a few words.
    """
    needles = []
    for sentence in split_sentences(text):
        words = re.sub(r"\s+", " ", sentence).strip().split(" ")
        if len(words) < 3:
            continue
        for start in range(0, len(words), MAX_SEARCH_WORDS):
            window = words[start:start + MAX_SEARCH_WORDS]
            if len(window) >= 3:
                needles.append(" ".join(window))
    return needles


def render_page(
    pdf_bytes: bytes,
    page_number: int,
    highlights: list[str] | None = None,
    zoom: float = 1.6,
) -> dict | None:
    """Return ``{"png": bytes, "found": int, "searched": int}`` or ``None``.

    ``page_number`` is 1-based. ``found`` counts the highlighted fragments.
    """
    pymupdf = document_loader.pymupdf
    if pymupdf is None:
        return None

    try:
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
            if not 1 <= page_number <= document.page_count:
                return None
            page = document[page_number - 1]
            needles = [n for text in (highlights or []) for n in _needles(text)]
            found = 0
            for needle in needles:
                quads = page.search_for(needle, quads=True)
                if quads:
                    found += 1
                    annotation = page.add_highlight_annot(quads)
                    annotation.set_colors(stroke=HIGHLIGHT_COLOR)
                    annotation.update()
            pixmap = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), annots=True)
            return {"png": pixmap.tobytes("png"), "found": found, "searched": len(needles)}
    except Exception:  # corrupted file, rendering error: fall back to text
        logger.exception("Could not render page %s", page_number)
        return None
