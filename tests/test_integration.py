
"""Integration tests for DocuSearch AI application services."""

import uuid

import pymupdf
import pytest

from backend import services, repository
from backend.database import get_database


@pytest.fixture(autouse=True)
def integration_db(monkeypatch):
    """Use an isolated MongoDB database for each test."""

    database_name = f"docusearch_test_{uuid.uuid4().hex}"

    monkeypatch.setenv("MONGO_DB_NAME", database_name)

    services.initialize_application()

    database = get_database()

    try:
        yield database
    finally:
        database.client.drop_database(database_name)


@pytest.fixture(autouse=True)
def mock_ai(monkeypatch):
    """Simulate embeddings without loading the real model."""

    def fake_split(text):
        return [text]

    def fake_embeddings(texts):
        vectors = []

        for text in texts:
            vector = [0.0] * 384

            if "mongodb" in text.lower():
                vector[0] = 1.0
            else:
                vector[1] = 1.0

            vectors.append(vector)

        return vectors

    def fake_rank(query, chunks, top_k):
        query_vector = fake_embeddings([query])[0]
        results = []

        for chunk in chunks:
            result = {
                key: value
                for key, value in chunk.items()
                if key != "embedding"
            }

            result["score"] = sum(
                a * b
                for a, b in zip(
                    query_vector,
                    chunk["embedding"]
                )
            )

            results.append(result)

        results.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        return results[:top_k]

    monkeypatch.setattr(services, "split_text", fake_split)
    monkeypatch.setattr(
        services, "generate_embeddings", fake_embeddings
    )
    monkeypatch.setattr(services, "rank_chunks", fake_rank)


@pytest.fixture
def imported_document():
    """Import a sample document through the service layer."""

    return services.import_document(
        b"MongoDB is a NoSQL document database. "
        b"It supports collections and indexes.",
        "mongodb.txt",
        "NoSQL"
    )


def test_import_txt(imported_document):
    assert imported_document["status"] == "success"
    assert imported_document["chunk_count"] == 1
    assert imported_document["word_count"] > 0


def test_import_pdf():
    with pymupdf.open() as pdf:
        page = pdf.new_page()

        page.insert_text(
            (72, 72),
            "Cloud computing provides remote resources."
        )

        data = pdf.tobytes()

    result = services.import_document(
        data,
        "cloud.pdf",
        "Cloud"
    )

    assert result["status"] == "success"
    assert result["chunk_count"] == 1


def test_document_content(imported_document):
    document = services.get_document(
        imported_document["document_id"]
    )

    assert "MongoDB" in document["content"]
    assert document["category"] == "NoSQL"
    assert document["summary"]
    assert document["keywords"]


def test_embedding_storage(imported_document):
    chunks = repository.get_document_chunks(
        imported_document["document_id"]
    )

    assert len(chunks) == 1
    assert len(chunks[0]["embedding"]) == 384


def test_duplicate_document():
    data = b"MongoDB stores documents."

    services.import_document(data, "first.txt")

    with pytest.raises(repository.DuplicateDocumentError):
        services.import_document(data, "second.txt")

    assert services.get_statistics()["total_documents"] == 1


def test_invalid_extension():
    with pytest.raises(ValueError):
        services.import_document(b"Content", "test.docx")


def test_empty_file():
    with pytest.raises(ValueError):
        services.import_document(b"", "empty.txt")


def test_oversized_file(monkeypatch):
    monkeypatch.setattr(services, "MAX_FILE_SIZE", 10)

    with pytest.raises(ValueError):
        services.import_document(b"x" * 11, "large.txt")


def test_list_documents(imported_document):
    documents = services.list_documents()

    assert len(documents) == 1
    assert documents[0]["title"] == "mongodb"
    assert "content" not in documents[0]


def test_category_filter(imported_document):
    services.import_document(
        b"Cloud computing and virtual machines.",
        "cloud.txt",
        "Cloud"
    )

    documents = services.list_documents(category="NoSQL")

    assert len(documents) == 1
    assert documents[0]["category"] == "NoSQL"


def test_classical_search(imported_document):
    results = services.search_documents(
        "MongoDB",
        mode="classic"
    )

    assert len(results) == 1
    assert results[0]["title"] == "mongodb"
    assert results[0]["score"] > 0


def test_semantic_search(imported_document):
    services.import_document(
        b"Cloud computing uses remote servers.",
        "cloud.txt",
        "Cloud"
    )

    results = services.search_documents(
        "MongoDB",
        mode="semantic"
    )

    assert len(results) == 2
    assert results[0]["title"] == "mongodb"
    assert results[0]["score"] == 1.0
    assert "matched_text" in results[0]


def test_semantic_category_filter(imported_document):
    results = services.search_documents(
        "MongoDB",
        mode="semantic",
        category="Cloud"
    )

    assert results == []


def test_semantic_grouping(monkeypatch):
    monkeypatch.setattr(
        services,
        "split_text",
        lambda text: [text, text]
    )

    services.import_document(
        b"MongoDB stores documents.",
        "mongodb.txt"
    )

    results = services.search_documents(
        "MongoDB",
        mode="semantic"
    )

    assert len(results) == 1


def test_empty_search():
    assert services.search_documents("   ") == []


def test_invalid_search_mode():
    with pytest.raises(ValueError):
        services.search_documents("MongoDB", mode="invalid")


def test_update_document(imported_document):
    document_id = imported_document["document_id"]

    result = services.update_document(
        document_id,
        {"title": "Introduction to MongoDB"}
    )

    assert result is True

    document = services.get_document(document_id)

    assert document["title"] == "Introduction to MongoDB"


def test_delete_document(imported_document):
    document_id = imported_document["document_id"]

    assert services.delete_document(document_id) is True

    assert services.get_document(document_id) is None

    assert list(
        repository.get_document_chunks(document_id)
    ) == []

    assert services.get_statistics()["total_documents"] == 0


def test_statistics(imported_document):
    stats = services.get_statistics()

    assert stats["total_documents"] == 1
    assert stats["total_chunks"] == 1
    assert stats["total_words"] > 0


def test_import_rollback(monkeypatch):
    """Verify cleanup when chunk insertion fails."""

    def failing_insert(*args, **kwargs):
        raise RuntimeError("Simulated insertion failure")

    monkeypatch.setattr(
        repository,
        "insert_chunks",
        failing_insert
    )

    with pytest.raises(RuntimeError):
        services.import_document(
            b"MongoDB stores documents.",
            "rollback.txt"
        )

    stats = services.get_statistics()

    assert stats["total_documents"] == 0
    assert stats["total_chunks"] == 0
