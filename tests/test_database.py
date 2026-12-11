
"""MongoDB backend integration tests."""

import hashlib
from uuid import uuid4

import pytest

from backend import database, repository, search


@pytest.fixture
def test_db(monkeypatch):
    """Create an isolated database for each test."""
    db_name = f"docusearch_test_{uuid4().hex}"

    monkeypatch.setenv("MONGO_DB_NAME", db_name)

    database.initialize_database()

    yield database.get_database()

    database.get_client().drop_database(db_name)


@pytest.fixture
def sample_document():
    """Return a sample document for testing."""
    content = "MongoDB is a NoSQL document database."

    return {
        "title": "Introduction to MongoDB",
        "filename": "mongodb.txt",
        "format": "txt",
        "content": content,
        "category": "Informatique",
        "keywords": ["MongoDB", "NoSQL"],
        "summary": "Introduction to document databases.",
        "word_count": len(content.split()),
        "file_hash": hashlib.sha256(
            content.encode("utf-8")
        ).hexdigest(),
    }


def test_connection(test_db):
    assert database.check_connection() is True


def test_collections(test_db):
    assert {"documents", "chunks"}.issubset(
        test_db.list_collection_names()
    )


def test_indexes(test_db):
    indexes = test_db.documents.index_information()

    assert "unique_file_hash" in indexes
    assert indexes["unique_file_hash"]["unique"] is True
    assert "document_text_search" in indexes


def test_create_document(test_db, sample_document):
    document_id = repository.create_document(sample_document)

    document = repository.get_document(document_id)

    assert document is not None
    assert document["title"] == sample_document["title"]


def test_duplicate_document(test_db, sample_document):
    repository.create_document(sample_document)

    with pytest.raises(repository.DuplicateDocumentError):
        repository.create_document(sample_document)


def test_find_by_hash(test_db, sample_document):
    repository.create_document(sample_document)

    document = repository.get_document_by_hash(
        sample_document["file_hash"]
    )

    assert document is not None


def test_list_documents(test_db, sample_document):
    repository.create_document(sample_document)

    documents = repository.list_documents()

    assert len(documents) == 1
    assert "content" not in documents[0]


def test_category_filter(test_db, sample_document):
    repository.create_document(sample_document)

    assert len(repository.list_documents("Informatique")) == 1
    assert repository.list_documents("Sport") == []


def test_update_document(test_db, sample_document):
    document_id = repository.create_document(sample_document)

    assert repository.update_document(
        document_id, {"title": "Updated title"}
    )

    document = repository.get_document(document_id)

    assert document["title"] == "Updated title"


def test_invalid_update(test_db, sample_document):
    document_id = repository.create_document(sample_document)

    with pytest.raises(ValueError):
        repository.update_document(
            document_id, {"file_hash": "invalid"}
        )


def test_chunks(test_db, sample_document):
    document_id = repository.create_document(sample_document)

    chunks = [
        {
            "text": "MongoDB is a document database.",
            "embedding": [0.1] * 384,
        }
    ]

    assert repository.insert_chunks(document_id, chunks) == 1

    results = repository.get_document_chunks(document_id)

    assert len(results) == 1
    assert len(results[0]["embedding"]) == 384


def test_delete_document(test_db, sample_document):
    document_id = repository.create_document(sample_document)

    repository.insert_chunks(
        document_id,
        [{"text": "MongoDB", "embedding": [0.1] * 384}],
    )

    assert repository.delete_document(document_id)
    assert repository.get_document(document_id) is None
    assert repository.get_document_chunks(document_id) == []


def test_text_search(test_db, sample_document):
    repository.create_document(sample_document)

    results = search.search_documents("MongoDB")

    assert len(results) == 1
    assert results[0]["score"] > 0


def test_search_without_results(test_db, sample_document):
    repository.create_document(sample_document)

    assert search.search_documents("Football") == []


def test_search_category(test_db, sample_document):
    repository.create_document(sample_document)

    assert len(
        search.search_documents("MongoDB", "Informatique")
    ) == 1

    assert search.search_documents("MongoDB", "Sport") == []


def test_statistics(test_db, sample_document):
    repository.create_document(sample_document)

    stats = repository.get_statistics()

    assert stats["total_documents"] == 1
    assert stats["total_words"] == sample_document["word_count"]
    assert stats["by_category"][0]["category"] == "Informatique"


def test_empty_statistics(test_db):
    stats = repository.get_statistics()

    assert stats["total_documents"] == 0
    assert stats["total_chunks"] == 0
    assert stats["total_words"] == 0


def test_bulk_document_retrieval(test_db, sample_document):
    first_id = repository.create_document(sample_document)

    second_document = {
        **sample_document,
        "title": "Second document",
        "file_hash": "second-document-hash",
    }

    second_id = repository.create_document(second_document)

    results = repository.get_documents_by_ids(
        [first_id, second_id, first_id]
    )

    assert len(results) == 2
    assert all("content" not in doc for doc in results)


def test_empty_bulk_retrieval(test_db):
    assert repository.get_documents_by_ids([]) == []

@pytest.mark.parametrize(
    "invalid_id",
    [None, "", "invalid", 123],
)
def test_invalid_document_id(invalid_id):
    with pytest.raises(ValueError):
        repository.to_object_id(invalid_id)

def test_chunk_projection(test_db, sample_document):
    document_id = repository.create_document(
        sample_document
    )

    repository.insert_chunks(
        document_id,
        [{
            "text": "MongoDB",
            "embedding": [0.1] * 384,
        }],
    )

    chunks = repository.get_all_chunks("Informatique")

    assert len(chunks) == 1

    assert set(chunks[0]) == {
        "document_id",
        "chunk_index",
        "text",
        "embedding",
    }

    assert repository.get_all_chunks("Sport") == []

@pytest.mark.parametrize(
    "embedding",
    [
        [],
        [0.1] * 383,
        [0.1] * 385,
        ["invalid"] * 384,
        [float("nan")] * 384,
        [float("inf")] * 384,
    ],
)
def test_invalid_embedding(embedding):
    with pytest.raises(ValueError):
        repository.validate_embedding(embedding)


def test_valid_embedding():
    repository.validate_embedding([0.1] * 384)