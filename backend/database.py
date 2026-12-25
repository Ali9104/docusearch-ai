
"""Database connection and index management.

``STORAGE_BACKEND`` selects where data lives:

* ``mongodb``  — a MongoDB server (``MONGO_URI``), e.g. ``docker compose up -d``;
* ``embedded`` — the file-persisted local store of ``backend.local_store``;
* ``auto``     — MongoDB when the server answers, otherwise the embedded store
  (default, so the application always starts locally).
"""

import logging
import os
from functools import lru_cache

from pymongo import ASCENDING, DESCENDING, TEXT, MongoClient
from pymongo.database import Database
from pymongo.errors import PyMongoError

from backend.config import (
    MONGO_TIMEOUT_MS,
    LOG_LEVEL,
    get_required_env,
)


logger = logging.getLogger(__name__)

DEFAULT_DB_NAME = "docusearch"
PROBE_TIMEOUT_MS = 1500


def _storage_setting() -> str:
    value = (os.getenv("STORAGE_BACKEND") or "auto").strip().lower()
    if value not in ("auto", "mongodb", "embedded"):
        raise RuntimeError(
            "STORAGE_BACKEND must be one of: auto, mongodb, embedded."
        )
    return value


def _mongo_client(timeout_ms: int) -> MongoClient:
    return MongoClient(
        get_required_env("MONGO_URI"),
        serverSelectionTimeoutMS=timeout_ms,
        connectTimeoutMS=timeout_ms,
        appname="DocuSearchAI",
        tz_aware=True,
    )


def _embedded_client():
    from backend.local_store import EmbeddedClient

    return EmbeddedClient()


@lru_cache(maxsize=1)
def get_client():
    """Return the shared client (MongoDB or embedded store)."""
    setting = _storage_setting()

    if setting == "embedded":
        return _embedded_client()
    if setting == "mongodb":
        return _mongo_client(MONGO_TIMEOUT_MS)

    # auto: probe the server quickly, fall back to the embedded store.
    if not (os.getenv("MONGO_URI") or "").strip():
        logger.warning("MONGO_URI is not set: using the embedded local store.")
        return _embedded_client()

    probe = _mongo_client(PROBE_TIMEOUT_MS)
    try:
        probe.admin.command("ping")
    except PyMongoError as exc:
        probe.close()
        logger.warning(
            "MongoDB unreachable (%s): using the embedded local store.",
            type(exc).__name__,
        )
        return _embedded_client()
    probe.close()
    return _mongo_client(MONGO_TIMEOUT_MS)


def storage_mode() -> str:
    """``"mongodb"`` or ``"embedded"`` (resolves the client if needed)."""
    return getattr(get_client(), "backend", "mongodb")


def storage_description() -> dict:
    """Human-readable storage information (no credentials)."""
    mode = storage_mode()
    if mode == "embedded":
        from backend.local_store import data_dir

        return {"mode": mode, "label": "Stockage local intégré",
                "location": str(data_dir())}
    return {"mode": mode, "label": "MongoDB", "location": "serveur MongoDB"}


def get_database_name() -> str:
    return (os.getenv("MONGO_DB_NAME") or "").strip() or DEFAULT_DB_NAME


def get_database() -> Database:
    """Return the configured application database."""
    return get_client()[get_database_name()]


def commit(*collections: str) -> None:
    """Persist written collections (no-op on a real MongoDB server)."""
    client = get_client()
    if getattr(client, "backend", None) == "embedded":
        client.commit(get_database_name(), collections)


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

    db.activity_logs.create_index(
        [("kind", ASCENDING), ("created_at", DESCENDING)],
        name="activity_kind_date",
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

        print(f"[OK] Storage: {storage_description()['label']}.")
        print("[OK] Database initialized successfully.")
        print("[OK] Indexes initialized successfully.")

    finally:
        close_connection()
