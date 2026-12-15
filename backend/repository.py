
"""Document and chunk persistence operations."""
import math
from backend.config import EMBEDDING_DIMENSION
from datetime import datetime, timezone
from typing import Any

from bson import ObjectId

from pymongo.errors import DuplicateKeyError

from backend.database import get_database


class DuplicateDocumentError(Exception):
    """Raised when a document already exists."""


def to_object_id(document_id: str | ObjectId) -> ObjectId:
    """Validate and convert a MongoDB identifier."""
    if isinstance(document_id, ObjectId):
        return document_id

    if not isinstance(document_id, str):
        raise ValueError("Invalid document identifier.")

    if not ObjectId.is_valid(document_id):
        raise ValueError("Invalid document identifier.")

    return ObjectId(document_id)

# ==================== DOCUMENTS ====================


def create_document(document: dict[str, Any]) -> str:
    """Insert a document and return its identifier."""
    data = document.copy()
    data["created_at"] = datetime.now(timezone.utc)

    try:
        result = get_database().documents.insert_one(data)
        return str(result.inserted_id)
    except DuplicateKeyError as exc:
        raise DuplicateDocumentError(
            "This document has already been imported."
        ) from exc


def get_document(document_id: str) -> dict | None:
    """Retrieve a document by its identifier."""
    return get_database().documents.find_one(
        {"_id": to_object_id(document_id)}
    )

def get_documents_by_ids(
    document_ids: list[str | ObjectId],
) -> list[dict]:
    """Retrieve document metadata in a single query."""
    if not document_ids:
        return []

    object_ids = list({
        to_object_id(document_id)
        for document_id in document_ids
    })

    return list(
        get_database().documents.find(
            {"_id": {"$in": object_ids}},
            {"content": 0},
        )
    )


def get_document_by_hash(file_hash: str) -> dict | None:
    """Find a document using its file fingerprint."""
    return get_database().documents.find_one(
        {"file_hash": file_hash}
    )


def list_documents(
    category: str | None = None,
    skip: int = 0,
    limit: int = 100,
) -> list[dict]:
    """Retrieve documents with optional category filtering."""
    if skip < 0 or limit < 1:
        raise ValueError("Invalid pagination parameters.")

    query = {"category": category} if category else {}

    cursor = (
        get_database()
        .documents.find(query, {"content": 0})
        .sort("created_at", -1)
        .skip(skip)
        .limit(limit)
    )

    return list(cursor)


def update_document(document_id: str, metadata: dict) -> bool:
    """Update authorized document metadata."""
    allowed_fields = {"title", "category"}

    if not metadata:
        return False

    if not set(metadata).issubset(allowed_fields):
        raise ValueError("Unauthorized metadata field.")

    updates = metadata.copy()
    updates["updated_at"] = datetime.now(timezone.utc)

    result = get_database().documents.update_one(
        {"_id": to_object_id(document_id)},
        {"$set": updates},
    )

    return result.matched_count > 0


def delete_document(document_id: str) -> bool:
    """Delete a document and its associated chunks."""
    db = get_database()
    object_id = to_object_id(document_id)

    db.chunks.delete_many({"document_id": object_id})

    result = db.documents.delete_one({"_id": object_id})

    return result.deleted_count > 0


# ====================== CHUNKS ======================
def validate_embedding(embedding: list) -> None:
    """Validate an embedding before database insertion."""
    if not isinstance(embedding, list):
        raise ValueError("Embedding must be a list.")

    if len(embedding) != EMBEDDING_DIMENSION:
        raise ValueError(
            f"Embedding must contain "
            f"{EMBEDDING_DIMENSION} dimensions."
        )

    for value in embedding:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(
                "Embedding must contain finite numeric values."
            )

def insert_chunks(document_id: str, chunks: list[dict]) -> int:
    """Store the text chunks and their embeddings."""
    if not chunks:
        return 0

    object_id = to_object_id(document_id)
    db = get_database()

    if not db.documents.find_one({"_id": object_id}, {"_id": 1}):
        raise ValueError("Document does not exist.")

    # Validate chunks before insertion
    for chunk in chunks:
        if not isinstance(chunk.get("text"), str):
            raise ValueError("Chunk text must be a string.")

        if not chunk["text"].strip():
            raise ValueError("Chunk text cannot be empty.")

        validate_embedding(chunk.get("embedding"))

    records = [
        {
            **chunk,
            "document_id": object_id,
            "chunk_index": index,
        }
        for index, chunk in enumerate(chunks)
    ]

    result = db.chunks.insert_many(records)

    return len(result.inserted_ids)


def get_document_chunks(document_id: str) -> list[dict]:
    """Retrieve all chunks belonging to a document."""
    return list(
        get_database()
        .chunks.find({"document_id": to_object_id(document_id)})
        .sort("chunk_index", 1)
    )


def get_all_chunks(
    category: str | None = None,
) -> list[dict]:
    """Retrieve only fields required for semantic ranking."""
    db = get_database()

    filters = {}

    if category:
        document_ids = db.documents.distinct(
            "_id",
            {"category": category},
        )

        if not document_ids:
            return []

        filters["document_id"] = {
            "$in": document_ids
        }

    projection = {
        "_id": 0,
        "document_id": 1,
        "chunk_index": 1,
        "text": 1,
        "embedding": 1,
    }

    return list(
        db.chunks.find(filters, projection)
    )
# ==================== STATISTICS ====================


def get_statistics() -> dict:
    """Compute document statistics using MongoDB aggregation."""
    db = get_database()

    pipeline = [
        {
            "$facet": {
                "totals": [
                    {
                        "$group": {
                            "_id": None,
                            "total_documents": {"$sum": 1},
                            "total_words": {
                                "$sum": "$word_count"
                            },
                        }
                    }
                ],
                "by_category": [
                    {
                        "$group": {
                            "_id": "$category",
                            "count": {"$sum": 1},
                        }
                    },
                    {"$sort": {"count": -1}},
                ],
                "by_format": [
                    {
                        "$group": {
                            "_id": "$format",
                            "count": {"$sum": 1},
                        }
                    },
                    {"$sort": {"count": -1}},
                ],
            }
        }
    ]

    result = next(db.documents.aggregate(pipeline), {})
    totals = result.get("totals", [])
    totals = totals[0] if totals else {}

    return {
        "total_documents": totals.get("total_documents", 0),
        "total_words": totals.get("total_words", 0),
        "total_chunks": db.chunks.count_documents({}),
        "by_category": [
            {"category": item["_id"], "count": item["count"]}
            for item in result.get("by_category", [])
        ],
        "by_format": [
            {"format": item["_id"], "count": item["count"]}
            for item in result.get("by_format", [])
        ],
    }
