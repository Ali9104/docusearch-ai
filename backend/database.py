
"""MongoDB connection and index management."""

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pymongo import ASCENDING, DESCENDING, TEXT, MongoClient
from pymongo.database import Database


# Load environment variables from the project root.
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def get_required_env(name: str) -> str:
    """Return a required environment variable."""
    value = os.getenv(name)

    if not value or not value.strip():
        raise RuntimeError(
            f"Missing environment variable: {name}. "
            "Please check your .env file."
        )

    return value.strip()


@lru_cache(maxsize=1)
def get_client() -> MongoClient:
    """Return a shared MongoDB client."""
    return MongoClient(
        get_required_env("MONGO_URI"),
        serverSelectionTimeoutMS=5000,
        connectTimeoutMS=5000,
    )


def get_database() -> Database:
    """Return the configured application database."""
    return get_client()[get_required_env("MONGO_DB_NAME")]


def check_connection() -> bool:
    """Check MongoDB availability."""
    get_client().admin.command("ping")
    return True


def initialize_database() -> None:
    """Create collections and application indexes."""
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

    db.chunks.create_index(
        [
            ("document_id", ASCENDING),
            ("chunk_index", ASCENDING),
        ],
        unique=True,
        name="unique_document_chunk",
    )


if __name__ == "__main__":
    check_connection()
    initialize_database()

    print("[OK] MongoDB connection successful.")
    print("[OK] Database initialized successfully.")
    print("[OK] Indexes initialized successfully.")
