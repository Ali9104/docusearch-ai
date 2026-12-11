
"""MongoDB connection and index management."""

import logging
from functools import lru_cache

from pymongo import ASCENDING, DESCENDING, TEXT, MongoClient
from pymongo.database import Database

from backend.config import (
    MONGO_TIMEOUT_MS,
    LOG_LEVEL,
    get_required_env,
)


logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_client() -> MongoClient:
    """Return a shared MongoDB client."""
    return MongoClient(
        get_required_env("MONGO_URI"),
        serverSelectionTimeoutMS=MONGO_TIMEOUT_MS,
        connectTimeoutMS=MONGO_TIMEOUT_MS,
        appname="DocuSearchAI",
        tz_aware=True,
    )


def get_database() -> Database:
    """Return the configured application database."""
    return get_client()[get_required_env("MONGO_DB_NAME")]


def check_connection() -> bool:
    """Check MongoDB server availability."""
    get_client().admin.command("ping")
    return True


def initialize_database() -> None:
    """Initialize collections and indexes."""
    db = get_database()

    db.documents.create_index(
        [("file_hash", ASCENDING)],
        unique=True,
        name="unique_file_hash",
    )

    db.documents.create_index(
        [("title", TEXT), ("content", TEXT)],
        weights={"title": 5, "content": 1},
        default_language="none",
        name="document_text_search",
    )

    db.documents.create_index(
        [("category", ASCENDING)],
        name="document_category",
    )

    db.documents.create_index(
        [("created_at", DESCENDING)],
        name="document_creation_date",
    )

    db.documents.create_index(
        [
            ("category", ASCENDING),
            ("created_at", DESCENDING),
        ],
        name="category_creation_date",
    )

    db.chunks.create_index(
        [
            ("document_id", ASCENDING),
            ("chunk_index", ASCENDING),
        ],
        unique=True,
        name="unique_document_chunk",
    )

    logger.info("Database indexes initialized.")


def close_connection() -> None:
    """Release MongoDB resources."""
    if get_client.cache_info().currsize:
        get_client().close()
        get_client.cache_clear()


if __name__ == "__main__":
    logging.basicConfig(
        level=LOG_LEVEL,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    try:
        check_connection()
        initialize_database()

        print("[OK] MongoDB connection successful.")
        print("[OK] Database initialized successfully.")
        print("[OK] Indexes initialized successfully.")

    finally:
        close_connection()
