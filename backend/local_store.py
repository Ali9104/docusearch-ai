"""Embedded, file-persisted document store (fallback when MongoDB is absent).

The application targets MongoDB. When no MongoDB server is reachable (no
Docker on the machine, for example) DocuSearch AI still runs fully locally:
``mongomock`` provides the same pymongo API in memory, and every collection is
persisted to disk as a BSON file after each write.

Layout::

    <LOCAL_DATA_DIR>/<database name>/<collection>.bson

``LOCAL_DATA_DIR`` defaults to ``./data/local_db``. The files use the BSON
format of MongoDB, so a collection can be restored into a real server with
``mongorestore`` (``bsondump`` also reads them).

Limitations compared with a real server: a single process should use the store
at a time, and the ``$text`` operator is replaced by an equivalent local
full-text scorer (see ``backend.search``).
"""

import logging
import os
import shutil
import threading
import time
from pathlib import Path

import bson
import mongomock
import mongomock.gridfs
from bson.codec_options import CodecOptions

from backend.config import BASE_DIR

logger = logging.getLogger(__name__)

_CODEC = CodecOptions(tz_aware=True)
_lock = threading.RLock()

# GridFS must be told to accept mongomock collections.
mongomock.gridfs.enable_gridfs_integration()


def data_dir() -> Path:
    """Root folder of the embedded store (read at call time for tests)."""
    configured = (os.getenv("LOCAL_DATA_DIR") or "").strip()
    return Path(configured) if configured else BASE_DIR / "data" / "local_db"


def _safe_name(name: str) -> str:
    if not name or any(char in name for char in '/\\:*?"<>|') or name.startswith("."):
        raise ValueError(f"Invalid database or collection name: {name!r}")
    return name


class EmbeddedClient(mongomock.MongoClient):
    """mongomock client that loads and saves its databases on disk."""

    backend = "embedded"

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("tz_aware", True)
        super().__init__(*args, **kwargs)
        self._loaded: set[str] = set()

    # ------------------------------------------------------------ loading

    def get_database(self, name=None, *args, **kwargs):
        database = super().get_database(name, *args, **kwargs)
        if database.name not in self._loaded:
            with _lock:
                if database.name not in self._loaded:
                    self._loaded.add(database.name)
                    self._load(database)
        return database

    def __getitem__(self, name):
        return self.get_database(name)

    def _load(self, database) -> None:
        folder = data_dir() / _safe_name(database.name)
        if not folder.is_dir():
            return
        for path in sorted(folder.glob("*.bson")):
            raw = path.read_bytes()
            if not raw:
                continue
            records = bson.decode_all(raw, _CODEC)
            if records:
                database[path.stem].insert_many(records)
        logger.info("Embedded store loaded from %s", folder)

    # ------------------------------------------------------------ saving

    def commit(self, database_name: str, collections: tuple[str, ...]) -> None:
        """Write the given collections of a database to disk."""
        folder = data_dir() / _safe_name(database_name)
        database = super().get_database(database_name)
        with _lock:
            folder.mkdir(parents=True, exist_ok=True)
            for name in collections:
                _safe_name(name)
                payload = b"".join(
                    bson.encode(document, codec_options=_CODEC)
                    for document in database[name].find()
                )
                _atomic_write(folder / f"{name}.bson", payload)

    def drop_database(self, name_or_database):
        name = getattr(name_or_database, "name", name_or_database)
        super().drop_database(name)
        self._loaded.discard(name)
        folder = data_dir() / _safe_name(name)
        with _lock:
            if folder.is_dir():
                shutil.rmtree(folder, ignore_errors=True)


def _atomic_write(path: Path, payload: bytes) -> None:
    """Write then rename, retrying briefly (OneDrive/antivirus file locks)."""
    temporary = path.with_suffix(".bson.tmp")
    temporary.write_bytes(payload)
    for attempt in range(5):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.1 * (attempt + 1))
