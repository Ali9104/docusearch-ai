
"""Document, chunk, original-file and log persistence operations."""
import functools
import math
from datetime import datetime, timezone
from typing import Any

import gridfs
from bson import ObjectId
from pymongo.errors import DuplicateKeyError

from backend.config import EMBEDDING_DIMENSION
from backend.database import commit, get_database

ORIGINALS = ("originals.files", "originals.chunks")
ALL_DATA = ("documents", "chunks", *ORIGINALS)


def persists(*collections: str):
    """Persist the collections a write touches (embedded store only)."""
    def decorator(function):
        @functools.wraps(function)
        def wrapper(*args, **kwargs):
            try:
                return function(*args, **kwargs)
            finally:
                commit(*collections)
        return wrapper
    return decorator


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


@persists("documents")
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


@persists("documents")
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


@persists(*ALL_DATA)
def delete_document(document_id: str) -> bool:
    """Delete a document, its chunks and its original file."""
    db = get_database()
    object_id = to_object_id(document_id)

    db.chunks.delete_many({"document_id": object_id})

    document = db.documents.find_one({"_id": object_id}, {"file_id": 1})
    if document and document.get("file_id"):
        delete_original_file(document["file_id"])

    result = db.documents.delete_one({"_id": object_id})

    return result.deleted_count > 0


@persists("documents")
def set_document_fields(document_id: str, fields: dict) -> bool:
    """Internal update of computed fields (summary cache, index metadata)."""
    if not fields:
        return False
    result = get_database().documents.update_one(
        {"_id": to_object_id(document_id)},
        {"$set": fields},
    )
    return result.matched_count > 0


def iter_documents_with_content(
    document_ids: list[str] | None = None,
) -> list[dict]:
    """Return full documents (with content), optionally restricted to ids."""
    query = {}
    if document_ids:
        query["_id"] = {"$in": [to_object_id(i) for i in document_ids]}
    return list(get_database().documents.find(query).sort("created_at", 1))


# ================== ORIGINAL FILES (GridFS) ==================


def _fs() -> gridfs.GridFS:
    return gridfs.GridFS(get_database(), collection="originals")


@persists(*ORIGINALS)
def store_original_file(
    file_bytes: bytes,
    filename: str,
    content_type: str,
) -> ObjectId:
    """Keep the original upload so users can verify citations."""
    return _fs().put(file_bytes, filename=filename, contentType=content_type)


def get_original_file(file_id: str | ObjectId) -> bytes | None:
    """Return the original bytes of an uploaded document."""
    try:
        return _fs().get(to_object_id(file_id)).read()
    except gridfs.errors.NoFile:
        return None


@persists(*ORIGINALS)
def delete_original_file(file_id: str | ObjectId) -> None:
    """Remove an original file (ignored when it is missing)."""
    try:
        _fs().delete(to_object_id(file_id))
    except gridfs.errors.NoFile:
        pass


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

@persists("chunks")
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


@persists("chunks")
def replace_chunks(document_id: str, chunks: list[dict]) -> int:
    """Re-index a document: delete its chunks and insert the new ones."""
    get_database().chunks.delete_many(
        {"document_id": to_object_id(document_id)}
    )
    return insert_chunks(document_id, chunks)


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
        "page": 1,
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
                            "total_pages": {
                                "$sum": {"$ifNull": ["$metadata.page_count", 1]}
                            },
                            "total_size": {
                                "$sum": {"$ifNull": ["$file_size", 0]}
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
                "by_language": [
                    {
                        "$group": {
                            "_id": {"$ifNull": ["$metadata.language", "unknown"]},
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
        "total_pages": totals.get("total_pages", 0),
        "total_size": totals.get("total_size", 0),
        "total_chunks": db.chunks.count_documents({}),
        "by_language": [
            {"language": item["_id"], "count": item["count"]}
            for item in result.get("by_language", [])
        ],
        "by_category": [
            {"category": item["_id"], "count": item["count"]}
            for item in result.get("by_category", [])
        ],
        "by_format": [
            {"format": item["_id"], "count": item["count"]}
            for item in result.get("by_format", [])
        ],
    }


def get_corpus_signature() -> tuple:
    """Cheap fingerprint used to invalidate in-memory search indexes."""
    db = get_database()
    last = db.documents.find_one(
        {}, {"_id": 1, "index_version": 1}, sort=[("_id", -1)]
    )
    reindexed = db.documents.find_one(
        {"indexed_at": {"$exists": True}},
        {"indexed_at": 1},
        sort=[("indexed_at", -1)],
    )
    return (
        db.documents.count_documents({}),
        db.chunks.count_documents({}),
        str(last["_id"]) if last else None,
        str(reindexed["indexed_at"]) if reindexed else None,
    )


def count_outdated_documents(index_version: int) -> int:
    """Documents whose passages predate the current indexing scheme."""
    return get_database().documents.count_documents({
        "$or": [
            {"index_version": {"$exists": False}},
            {"index_version": {"$lt": index_version}},
        ]
    })


# ==================== ACTIVITY LOGS ====================


@persists("activity_logs")
def log_event(kind: str, payload: dict) -> None:
    """Record a search / summary / question event for the analytics page."""
    get_database().activity_logs.insert_one({
        "kind": kind,
        "created_at": datetime.now(timezone.utc),
        **payload,
    })


def get_activity(kind: str | None = None, limit: int = 2000) -> list[dict]:
    """Return the most recent activity events."""
    query = {"kind": kind} if kind else {}
    return list(
        get_database()
        .activity_logs.find(query, {"_id": 0})
        .sort("created_at", -1)
        .limit(limit)
    )
