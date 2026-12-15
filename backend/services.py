
"""Application services and business logic for DocuSearch AI."""

import hashlib
import logging
from pathlib import Path

from bson import BSON, ObjectId

from backend import repository, search
from backend.config import MAX_FILE_SIZE, SUPPORTED_FORMATS
from backend.database import check_connection, initialize_database

from processing.document_loader import extract_text

from ai.embeddings import split_text, generate_embeddings
from ai.analysis import summarize, extract_keywords
from ai.semantic_search import rank_chunks


logger = logging.getLogger(__name__)


# ==========================================================
# INITIALIZATION
# ==========================================================

def initialize_application():
    """Initialize MongoDB connection and indexes."""
    check_connection()
    initialize_database()

    logger.info("DocuSearch AI initialized successfully.")


# ==========================================================
# UTILITIES
# ==========================================================

def serialize_data(data):
    """Convert MongoDB ObjectIds into strings."""
    if isinstance(data, ObjectId):
        return str(data)

    if isinstance(data, dict):
        return {
            key: serialize_data(value)
            for key, value in data.items()
        }

    if isinstance(data, list):
        return [serialize_data(item) for item in data]

    return data


def validate_file(file_bytes: bytes, filename: str) -> str:
    """Validate an uploaded document."""
    if not isinstance(file_bytes, bytes):
        raise ValueError("File content must be bytes.")

    if not file_bytes:
        raise ValueError("The file is empty.")

    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("Invalid filename.")

    extension = Path(filename).suffix.lower()

    if extension not in SUPPORTED_FORMATS:
        raise ValueError("Only PDF and TXT files are supported.")

    if len(file_bytes) > MAX_FILE_SIZE:
        raise ValueError(
            f"File exceeds the maximum allowed size "
            f"of {MAX_FILE_SIZE // (1024 * 1024)} MB."
        )

    return extension


def calculate_file_hash(file_bytes: bytes) -> str:
    """Generate a SHA-256 fingerprint."""
    return hashlib.sha256(file_bytes).hexdigest()


def validate_limit(limit):
    """Validate a positive result limit."""
    if (
        isinstance(limit, bool)
        or not isinstance(limit, int)
        or limit <= 0
    ):
        raise ValueError("Limit must be a positive integer.")


# ==========================================================
# DOCUMENT IMPORT
# ==========================================================

def import_document(
    file_bytes: bytes,
    filename: str,
    category: str = "Non classé",
):
    """Extract, analyze, index and store a document."""

    extension = validate_file(file_bytes, filename)

    filename = Path(filename).name

    if not isinstance(category, str):
        raise ValueError("Invalid category.")

    category = category.strip() or "Non classé"

    file_hash = calculate_file_hash(file_bytes)

    existing_document = repository.get_document_by_hash(
        file_hash
    )

    if existing_document is not None:
        raise repository.DuplicateDocumentError(
            "This document already exists."
        )

    # 1. Extract and clean document content.
    content = extract_text(file_bytes, filename)

    # 2. Generate document metadata.
    word_count = len(content.split())

    summary = summarize(content)
    keywords = extract_keywords(content)

    # 3. Split content into passages.
    passages = split_text(content)

    if not passages:
        raise ValueError("No valid passages were generated.")

    # 4. Generate semantic embeddings.
    embeddings = generate_embeddings(passages)

    if len(passages) != len(embeddings):
        raise ValueError(
            "Passage and embedding counts do not match."
        )

    # 5. Prepare MongoDB document.
    document = {
        "title": Path(filename).stem,
        "filename": filename,
        "format": extension.lstrip("."),
        "category": category,
        "content": content,
        "summary": summary,
        "keywords": keywords,
        "word_count": word_count,
        "file_hash": file_hash,
        "file_size": len(file_bytes),
    }

    # Leave room for MongoDB-generated metadata.
    if len(BSON.encode(document)) > 15 * 1024 * 1024:
        raise ValueError(
            "Document exceeds the MongoDB storage limit."
        )

    chunks = [
        {
            "text": passage,
            "embedding": embedding,
        }
        for passage, embedding in zip(passages, embeddings)
    ]

    # 6. Save document and passages.
    document_id = repository.create_document(document)

    try:
        repository.insert_chunks(document_id, chunks)

    except Exception:
        logger.exception(
            "Failed to store chunks for document %s",
            document_id,
        )

        # Attempt to remove incomplete data.
        try:
            repository.delete_document(document_id)

        except Exception:
            logger.exception(
                "Failed to roll back document %s",
                document_id,
            )

        raise

    logger.info(
        "Document imported: %s (%s passages)",
        filename,
        len(chunks),
    )

    return {
        "document_id": str(document_id),
        "title": document["title"],
        "filename": filename,
        "category": category,
        "word_count": word_count,
        "chunk_count": len(chunks),
        "status": "success",
    }


# ==========================================================
# DOCUMENT MANAGEMENT
# ==========================================================

def list_documents(category=None, skip=0, limit=100):
    """Return stored documents without their full content."""
    validate_limit(limit)

    if (
        isinstance(skip, bool)
        or not isinstance(skip, int)
        or skip < 0
    ):
        raise ValueError("Skip must be a non-negative integer.")

    documents = repository.list_documents(
        category=category,
        skip=skip,
        limit=limit,
    )

    return serialize_data(documents)


def get_document(document_id):
    """Retrieve a complete document."""
    document = repository.get_document(document_id)

    return serialize_data(document)


def update_document(document_id, metadata):
    """Update document metadata."""
    return repository.update_document(
        document_id,
        metadata,
    )


def delete_document(document_id):
    """Delete a document and its associated passages."""
    return repository.delete_document(document_id)


# ==========================================================
# CLASSICAL SEARCH
# ==========================================================

def classical_search(query, category=None, limit=10):
    """Search documents using MongoDB text indexes."""
    results = search.search_documents(
        query=query,
        category=category,
        limit=limit,
    )

    return serialize_data(results)


# ==========================================================
# SEMANTIC SEARCH
# ==========================================================

def semantic_search(query, category=None, limit=10):
    """Search documents using semantic similarity."""

    chunks = list(
        repository.get_all_chunks(category=category)
    )

    if not chunks:
        return []

    # Rank all passages before grouping by document.
    ranked_chunks = rank_chunks(
        query=query,
        chunks=chunks,
        top_k=len(chunks),
    )

    best_chunks = {}

    # Keep only the most relevant passage per document.
    for chunk in ranked_chunks:
        document_id = chunk["document_id"]

        if document_id not in best_chunks:
            best_chunks[document_id] = chunk

    selected_chunks = list(best_chunks.values())[:limit]

    document_ids = [
        chunk["document_id"]
        for chunk in selected_chunks
    ]

    # Retrieve document metadata in a single MongoDB query.
    documents = repository.get_documents_by_ids(
        document_ids
    )

    documents_by_id = {
        document["_id"]: document
        for document in documents
    }

    results = []

    for chunk in selected_chunks:
        document = documents_by_id.get(
            chunk["document_id"]
        )

        if document is None:
            continue

        result = dict(document)

        result["score"] = float(chunk["score"])
        result["matched_text"] = chunk["text"]
        result["chunk_index"] = chunk["chunk_index"]

        results.append(result)

    return serialize_data(results)


# ==========================================================
# UNIFIED SEARCH SERVICE
# ==========================================================

def search_documents(
    query,
    mode="classic",
    category=None,
    limit=10,
):
    """Execute classical or semantic document search."""

    if not isinstance(query, str):
        raise ValueError("Query must be a string.")

    query = query.strip()

    validate_limit(limit)

    if mode not in ("classic", "semantic"):
        raise ValueError(
            "Search mode must be 'classic' or 'semantic'."
        )

    if not query:
        return []

    if mode == "classic":
        return classical_search(
            query=query,
            category=category,
            limit=limit,
        )

    return semantic_search(
        query=query,
        category=category,
        limit=limit,
    )


# ==========================================================
# STATISTICS
# ==========================================================

def get_statistics():
    """Return document collection statistics."""
    return serialize_data(
        repository.get_statistics()
    )
