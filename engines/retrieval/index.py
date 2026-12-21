"""In-memory corpus index built from MongoDB.

MongoDB stays the source of truth (documents, chunks, embeddings). For fast
retrieval the passages are loaded once into memory:

* a BM25 inverted index (title + passage text);
* a normalized embedding matrix for cosine similarity.

The index is rebuilt automatically when the corpus signature changes
(document added, deleted or re-indexed).
"""

import logging
import threading
import time
from dataclasses import dataclass

import numpy as np

from backend import repository
from backend.database import get_database
from engines.retrieval.bm25 import BM25Index

logger = logging.getLogger(__name__)


@dataclass
class CorpusIndex:
    signature: tuple
    passages: list[dict]
    documents: dict
    bm25: BM25Index
    embeddings: np.ndarray
    build_ms: float

    @property
    def size(self) -> int:
        return len(self.passages)

    def mask_for_category(self, category: str | None) -> np.ndarray | None:
        if not category:
            return None
        return np.array(
            [p["category"] == category for p in self.passages], dtype=bool
        )


_lock = threading.Lock()
_cache: dict[str, CorpusIndex] = {}


def _build(signature: tuple) -> CorpusIndex:
    start = time.perf_counter()

    chunks = repository.get_all_chunks()
    document_ids = list({chunk["document_id"] for chunk in chunks})
    documents = {
        doc["_id"]: doc for doc in repository.get_documents_by_ids(document_ids)
    }

    passages = []
    vectors = []
    for chunk in chunks:
        doc = documents.get(chunk["document_id"])
        if doc is None:
            continue
        passages.append({
            "document_id": str(chunk["document_id"]),
            "chunk_index": chunk["chunk_index"],
            "page": chunk.get("page"),
            "text": chunk["text"],
            "title": doc.get("title", ""),
            "category": doc.get("category", ""),
            "filename": doc.get("filename", ""),
            "format": doc.get("format", ""),
        })
        vectors.append(chunk["embedding"])

    passages_vectors = sorted(
        zip(passages, vectors),
        key=lambda pair: (pair[0]["document_id"], pair[0]["chunk_index"]),
    )
    passages = [p for p, _ in passages_vectors]
    matrix = np.asarray([v for _, v in passages_vectors], dtype=np.float32)

    if matrix.size:
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        matrix = matrix / np.where(norms == 0, 1.0, norms)
    else:
        matrix = np.zeros((0, 1), dtype=np.float32)

    bm25 = BM25Index([f'{p["title"]} {p["text"]}' for p in passages])

    elapsed = (time.perf_counter() - start) * 1000
    logger.info("Corpus index built: %s passages in %.1f ms", len(passages), elapsed)

    return CorpusIndex(
        signature=signature,
        passages=passages,
        documents={str(k): v for k, v in documents.items()},
        bm25=bm25,
        embeddings=matrix,
        build_ms=elapsed,
    )


def get_index(force: bool = False) -> CorpusIndex:
    """Return the cached index, rebuilding it when the corpus changed."""
    signature = repository.get_corpus_signature()
    # One slot per database (tests use isolated databases).
    key = get_database().name

    with _lock:
        current = _cache.get(key)
        if force or current is None or current.signature != signature:
            _cache[key] = _build(signature)
        return _cache[key]


def invalidate() -> None:
    """Drop the cached index (called after imports and deletions)."""
    with _lock:
        _cache.clear()
