
"""MongoDB full-text search."""

from backend.database import get_database


def search_documents(
    query: str,
    category: str | None = None,
    limit: int = 10,
) -> list[dict]:
    """Search documents using MongoDB text indexes."""
    query = query.strip()

    if not query:
        return []

    if limit < 1:
        raise ValueError("Limit must be positive.")

    filters = {
        "$text": {
            "$search": query,
            "$language": "none",
        }
    }

    if category:
        filters["category"] = category

    projection = {
        "title": 1,
        "filename": 1,
        "category": 1,
        "format": 1,
        "summary": 1,
        "keywords": 1,
        "word_count": 1,
        "created_at": 1,
        "score": {"$meta": "textScore"},
    }

    cursor = (
        get_database()
        .documents.find(filters, projection)
        .sort([("score", {"$meta": "textScore"})])
        .limit(limit)
    )

    return list(cursor)
