
"""PDF and TXT document extraction and text cleaning."""

import re
import unicodedata
from pathlib import Path

import pymupdf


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

    # Normalize spaces while preserving paragraphs.
    text = re.sub(r"[^\S\n]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def extract_pdf(file_bytes: bytes) -> str:
    """Extract text from a PDF document."""
    try:
        with pymupdf.open(
            stream=file_bytes,
            filetype="pdf"
        ) as document:

            if document.needs_pass:
                raise ValueError(
                    "Password-protected PDFs are not supported."
                )

            pages = [
                page.get_text("text", sort=True)
                for page in document
            ]

            return "\n\n".join(pages)

    except pymupdf.FileDataError as exc:
        raise ValueError("Invalid or corrupted PDF file.") from exc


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


def extract_text(file_bytes: bytes, filename: str) -> str:
    """Extract and clean text from a supported document."""
    if not isinstance(file_bytes, bytes):
        raise TypeError("File content must be bytes.")

    if not file_bytes:
        raise ValueError("The file is empty.")

    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("Invalid filename.")

    extension = Path(filename).suffix.lower()

    if extension == ".pdf":
        text = extract_pdf(file_bytes)

    elif extension == ".txt":
        text = extract_txt(file_bytes)

    else:
        raise ValueError("Only PDF and TXT files are supported.")

    text = clean_text(text)

    if not text:
        raise ValueError(
            "No extractable text found in the document."
        )

    return text
