"""Page-aware extraction and chunking."""

import pytest

from processing.chunking import chunk_pages
from processing.document_loader import (
    detect_language,
    extract_document,
    pages_from_content,
)
from tests.pdf_utils import make_pdf


def test_pdf_pages_are_numbered():
    data = make_pdf("Premiere page sur MongoDB.", "", "Troisieme page sur Redis.")
    result = extract_document(data, "test.pdf")

    assert [p["page"] for p in result["pages"]] == [1, 3]
    assert result["metadata"]["page_count"] == 3
    assert result["page_numbers"] == [1, 3]


def test_page_offsets_point_into_content():
    data = make_pdf("Alpha page.", "Beta page.")
    result = extract_document(data, "test.pdf")

    for page, offset in zip(result["pages"], result["page_offsets"]):
        assert result["content"][offset:offset + len(page["text"])] == page["text"]


def test_pages_round_trip():
    data = make_pdf("Alpha page.", "Beta page.", "Gamma page.")
    result = extract_document(data, "test.pdf")
    rebuilt = pages_from_content(result["content"], result["page_offsets"], result["page_numbers"])

    assert rebuilt == result["pages"]


def test_legacy_document_without_offsets():
    assert pages_from_content("Texte ancien", None) == [{"page": None, "text": "Texte ancien"}]


def test_txt_form_feed_creates_pages():
    result = extract_document("Page un.\fPage deux.".encode(), "notes.txt")
    assert [p["page"] for p in result["pages"]] == [1, 2]


def test_language_detection():
    assert detect_language("Le chiffrement protège les données dans une base.") == "fr"
    assert detect_language("The cache stores the results of the queries.") == "en"
    assert detect_language("1234") == "unknown"


def test_chunk_pages_keeps_page_numbers():
    pages = [{"page": 2, "text": "a b c d"}, {"page": 5, "text": "e f"}]
    chunks = chunk_pages(pages, lambda text: text.split(" ")[:2])

    assert [(c["text"], c["page"]) for c in chunks] == [("a", 2), ("b", 2), ("e", 5), ("f", 5)]
    assert [c["position"] for c in chunks] == [0, 1, 0, 1]


def test_chunk_pages_skips_empty():
    assert chunk_pages([{"page": 1, "text": "  "}], lambda t: [t]) == []


def test_unsupported_extension():
    with pytest.raises(ValueError):
        extract_document(b"data", "file.docx")
