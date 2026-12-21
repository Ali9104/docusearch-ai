"""Embedded store, local full-text search, layout normalization and PDF rendering."""

import uuid
from datetime import datetime, timezone

import gridfs
import pytest

from ai.analysis import split_sentences
from ai.embeddings import normalize_layout
from backend import search
from backend.local_store import EmbeddedClient
from engines.retrieval.text import analyze
from processing import pdf_render
from tests.pdf_utils import make_pdf


# ==================== EMBEDDED STORE ====================


@pytest.fixture
def store_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_DATA_DIR", str(tmp_path))
    return tmp_path


def test_embedded_store_persists_across_restarts(store_dir):
    name = f"db_{uuid.uuid4().hex}"
    created = datetime.now(timezone.utc).replace(microsecond=0)

    client = EmbeddedClient()
    db = client[name]
    db.documents.insert_one({"title": "Doc", "created_at": created, "vector": [0.5, 1.5]})
    file_id = gridfs.GridFS(db, collection="originals").put(b"%PDF data", filename="a.pdf")
    client.commit(name, ("documents", "originals.files", "originals.chunks"))

    reopened = EmbeddedClient()[name]
    document = reopened.documents.find_one({})
    assert document["title"] == "Doc"
    assert document["vector"] == [0.5, 1.5]
    assert document["created_at"] == created and document["created_at"].tzinfo is not None
    assert gridfs.GridFS(reopened, collection="originals").get(file_id).read() == b"%PDF data"


def test_embedded_store_drop_removes_files(store_dir):
    name = f"db_{uuid.uuid4().hex}"
    client = EmbeddedClient()
    client[name].documents.insert_one({"a": 1})
    client.commit(name, ("documents",))
    assert (store_dir / name / "documents.bson").exists()

    client.drop_database(name)
    assert not (store_dir / name).exists()
    assert EmbeddedClient()[name].documents.count_documents({}) == 0


def test_embedded_store_rejects_path_traversal(store_dir):
    with pytest.raises(ValueError):
        EmbeddedClient().commit("../evil", ("documents",))


# ==================== LOCAL $text SEARCH ====================


def test_parse_text_query():
    terms, phrases, negated = search.parse_text_query('Réseau "base de données" -redis IPv6')
    assert phrases == ["base de donnees"]
    assert negated == ["redis"]
    assert {"reseau", "ipv6", "base", "donnees"} <= set(terms)


def test_text_score_weights_title_and_is_accent_insensitive():
    in_title = search.text_score({"title": "Sécurité", "content": "autre chose"}, ["securite"])
    in_content = search.text_score({"title": "Autre", "content": "la sécurité des données"}, ["securite"])
    assert in_title > in_content > 0
    assert search.text_score({"title": "A", "content": "b c"}, ["securite"]) == 0


# ==================== LAYOUT AND SENTENCES ====================


def test_headings_are_not_glued_to_the_next_sentence():
    text = "Principes\nMongoDB stocke des documents.\nLes index occupent de la\nmémoire."
    assert split_sentences(text) == [
        "Principes",
        "MongoDB stocke des documents.",
        "Les index occupent de la mémoire.",
    ]


def test_normalize_layout_keeps_paragraphs_and_joins_wrapped_lines():
    assert normalize_layout("Un   chat\n noir.\n\nFin") == "Un chat noir.\nFin"


def test_french_inversion_is_tokenized():
    assert "lisent" in analyze("Comment les consommateurs lisent-ils les événements ?")
    assert "tcp" in analyze("TCP/IP")


# ==================== PDF RENDERING ====================


@pytest.mark.skipif(not pdf_render.is_available(), reason="PyMuPDF unavailable")
def test_render_page_highlights_the_passage():
    pdf = make_pdf("Les index accelerent les recherches mais occupent de la memoire.")
    rendered = pdf_render.render_page(pdf, 1, ["Les index accelerent les recherches mais occupent de la memoire."])
    assert rendered["png"].startswith(b"\x89PNG")
    assert rendered["found"] >= 1
    assert pdf_render.render_page(pdf, 5, []) is None
