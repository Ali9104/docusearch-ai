"""End-to-end tests of Smart Search, import, indexing and activity logging.

A real (temporary) MongoDB database is used; the embedding model is replaced
by a deterministic hashed bag-of-words so that no model download is needed.
"""

import hashlib
import uuid

import numpy as np
import pytest

from ai import embeddings
from backend import services
from backend.database import get_database
from engines.retrieval import index as retrieval_index
from engines.retrieval.smart_search import smart_search
from engines.retrieval.text import analyze
from tests.pdf_utils import make_pdf

DOCS = {
    "mongodb.txt": ("NoSQL", "MongoDB stocke des documents BSON dans des collections. "
                    "Les index accélèrent les recherches mais augmentent le coût des écritures."),
    "redis.txt": ("NoSQL", "Redis conserve les données en mémoire. "
                  "Une durée de vie peut être associée à une clé pour la mise en cache."),
    "dns.txt": ("Réseaux", "Le DNS associe des noms de domaine à des adresses IP. "
                "Les enregistrements MX indiquent les serveurs de messagerie."),
}


def fake_embed(texts):
    vectors = []
    for text in texts:
        vector = np.zeros(384)
        for term in analyze(text):
            vector[int(hashlib.md5(term.encode()).hexdigest(), 16) % 384] += 1.0
        vector[383] += 0.01
        vectors.append((vector / np.linalg.norm(vector)).tolist())
    return vectors


@pytest.fixture(autouse=True)
def engine_db(monkeypatch):
    name = f"docusearch_test_{uuid.uuid4().hex}"
    monkeypatch.setenv("MONGO_DB_NAME", name)
    monkeypatch.setattr(embeddings, "generate_embeddings", fake_embed)
    monkeypatch.setattr(services, "generate_embeddings", fake_embed)
    monkeypatch.setattr(services, "split_text", lambda text: [text])
    retrieval_index.invalidate()
    services.initialize_application()
    for filename, (category, text) in DOCS.items():
        services.import_document(text.encode("utf-8"), filename, category)
    try:
        yield get_database()
    finally:
        get_database().client.drop_database(name)
        retrieval_index.invalidate()


@pytest.mark.parametrize("method", ["bm25", "semantic", "hybrid", "adaptive", "mongo"])
def test_every_method_finds_exact_term(method):
    response = smart_search("MongoDB", method=method, top_k=3)
    assert response.results[0]["title"] == "mongodb"


def test_adaptive_exposes_profile():
    response = smart_search("enregistrements MX", method="adaptive")
    assert response.profile["identifiers"] == ["MX"]
    assert response.results[0]["title"] == "dns"


def test_passage_results_have_pages():
    response = smart_search("mémoire", method="hybrid", granularity="passage")
    assert response.results[0]["page"] == 1
    assert response.results[0]["rank"] == 1


def test_category_filter():
    response = smart_search("données", method="hybrid", category="Réseaux")
    assert {r["category"] for r in response.results} <= {"Réseaux"}


def test_document_filter():
    response = smart_search("données", method="semantic", granularity="passage",
                            document_ids=[_doc_id("redis")])
    assert {r["title"] for r in response.results} == {"redis"}


def test_index_refreshes_after_import():
    services.import_document(b"Kafka organise les evenements en topics.", "kafka.txt", "Big Data")
    assert smart_search("Kafka", method="bm25").results[0]["title"] == "kafka"


def test_legacy_service_modes():
    assert services.search_documents("MongoDB", mode="adaptive")[0]["title"] == "mongodb"
    with pytest.raises(ValueError):
        services.search_documents("x", mode="unknown")


def test_pdf_pages_are_indexed():
    services.import_document(make_pdf("Intro sans rapport.", "Kafka topics et partitions."), "kafka.pdf", "Big Data")
    result = smart_search("Kafka partitions", method="bm25", granularity="passage").results[0]
    assert result["title"] == "kafka"
    assert result["page"] == 2


def test_original_file_is_stored():
    data, filename, content_type = services.get_original_file(_doc_id("dns"))
    assert data.startswith(b"Le DNS")
    assert content_type == "text/plain"


def test_activity_is_logged():
    services.run_smart_search("MongoDB", method="hybrid")
    assert services.get_activity("search")[0]["method"] == "hybrid"


def test_reindex_preserves_results():
    services.reindex_documents()
    assert smart_search("Redis", method="bm25").results[0]["title"] == "redis"


def _doc_id(title):
    return next(d["_id"] for d in services.list_documents() if d["title"] == title)
