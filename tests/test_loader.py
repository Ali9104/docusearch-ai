
"""Unit tests for document extraction and cleaning."""

import pymupdf
import pytest

from processing.document_loader import clean_text, extract_text


def create_pdf(*pages):
    """Generate an in-memory PDF for testing."""
    with pymupdf.open() as document:
        for content in pages:
            page = document.new_page()
            if content:
                page.insert_text((72, 72), content)

        return document.tobytes()


class TestCleanText:

    def test_multiple_spaces(self):
        assert clean_text("Bonjour    monde") == "Bonjour monde"

    def test_empty_text(self):
        assert clean_text("") == ""

    def test_strip_whitespace(self):
        assert clean_text("  Bonjour  ") == "Bonjour"

    def test_control_characters(self):
        assert clean_text("Bon\x00jour") == "Bonjour"

    def test_preserve_paragraphs(self):
        assert clean_text("A\n\n\n\nB") == "A\n\nB"

    def test_normalize_line_endings(self):
        assert clean_text("A\r\nB\rC") == "A\nB\nC"

    def test_unicode(self):
        assert clean_text("Intelligence artificielle et sécurité") == (
            "Intelligence artificielle et sécurité"
        )

    def test_invalid_type(self):
        with pytest.raises(TypeError):
            clean_text(None)


class TestDocumentExtraction:

    def test_txt_utf8(self):
        text = "Recherche documentaire et données."
        assert extract_text(text.encode("utf-8"), "test.txt") == text

    def test_txt_cp1252(self):
        text = "L’intelligence artificielle"
        assert extract_text(text.encode("cp1252"), "test.txt") == text

    def test_txt_utf16(self):
        text = "Sécurité informatique"
        assert extract_text(text.encode("utf-16"), "test.txt") == text

    def test_txt_utf8_bom(self):
        text = "MongoDB"
        assert extract_text(text.encode("utf-8-sig"), "test.txt") == text

    def test_uppercase_extension(self):
        assert extract_text(b"MongoDB", "TEST.TXT") == "MongoDB"

    def test_pdf_single_page(self):
        data = create_pdf("DocuSearch AI")
        assert extract_text(data, "test.pdf") == "DocuSearch AI"

    def test_pdf_multiple_pages(self):
        data = create_pdf("First page", "Second page")
        result = extract_text(data, "test.pdf")

        assert "First page" in result
        assert "Second page" in result

    def test_empty_file(self):
        with pytest.raises(ValueError):
            extract_text(b"", "test.txt")

    def test_whitespace_only_file(self):
        with pytest.raises(ValueError):
            extract_text(b"   \n\t", "test.txt")

    def test_unsupported_extension(self):
        with pytest.raises(ValueError):
            extract_text(b"Content", "test.docx")

    def test_corrupted_pdf(self):
        with pytest.raises(ValueError):
            extract_text(b"Invalid PDF content", "test.pdf")

    def test_pdf_without_text(self):
        data = create_pdf("")

        with pytest.raises(ValueError):
            extract_text(data, "empty.pdf")

    def test_invalid_file_type(self):
        with pytest.raises(TypeError):
            extract_text("Not bytes", "test.txt")

    def test_invalid_filename(self):
        with pytest.raises(ValueError):
            extract_text(b"Content", "")
