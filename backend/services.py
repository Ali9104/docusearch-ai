
"""Application services and business logic for DocuSearch AI."""

import hashlib
import logging
from datetime import datetime, timezone
from pathlib import Path

from bson import BSON, ObjectId

from backend import repository, search
from backend.config import MAX_FILE_SIZE, SUPPORTED_FORMATS
from backend.database import check_connection, initialize_database

from processing.document_loader import extract_document, pages_from_content
from processing.chunking import chunk_pages

from ai.embeddings import split_text, generate_embeddings
from ai.analysis import summarize, extract_keywords
from ai.semantic_search import rank_chunks

from engines.retrieval import smart_search
from engines.retrieval.index import invalidate as invalidate_index

INDEX_VERSION = 3  # 2 = page-aware chunks, 3 = layout-aware (headings, paragraphs)
CONTENT_TYPES = {".pdf": "application/pdf", ".txt": "text/plain"}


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

    # 1. Extract and clean document content, page by page.
    extracted = extract_document(file_bytes, filename)
    content = extracted["content"]

    # 2. Generate document metadata.
    word_count = len(content.split())

    summary = summarize(content)
    keywords = extract_keywords(content)

    # 3. Split every page into passages (page references are preserved).
    chunks = chunk_pages(extracted["pages"], split_text)

    if not chunks:
        raise ValueError("No valid passages were generated.")

    # 4. Generate semantic embeddings.
    embeddings = generate_embeddings([chunk["text"] for chunk in chunks])

    if len(chunks) != len(embeddings):
        raise ValueError(
            "Passage and embedding counts do not match."
        )

    for chunk, embedding in zip(chunks, embeddings):
        chunk["embedding"] = embedding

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
        "metadata": extracted["metadata"],
        "page_offsets": extracted["page_offsets"],
        "page_numbers": extracted["page_numbers"],
        "index_version": INDEX_VERSION,
    }

    # Leave room for MongoDB-generated metadata.
    if len(BSON.encode(document)) > 15 * 1024 * 1024:
        raise ValueError(
            "Document exceeds the MongoDB storage limit."
        )

    # 6. Save the original file, the document and its passages.
    file_id = None
    try:
        file_id = repository.store_original_file(
            file_bytes, filename, CONTENT_TYPES[extension]
        )
        document["file_id"] = file_id
    except Exception:
        logger.exception("Could not store the original file of %s", filename)

    try:
        document_id = repository.create_document(document)
    except Exception:
        if file_id is not None:
            repository.delete_original_file(file_id)
        raise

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
        "page_count": extracted["metadata"].get("page_count"),
        "language": extracted["metadata"].get("language"),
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
    """Delete a document, its passages and its original file."""
    deleted = repository.delete_document(document_id)
    invalidate_index()
    return deleted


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

SEARCH_MODES = ("classic", "semantic", "bm25", "hybrid", "adaptive")


def search_documents(
    query,
    mode="classic",
    category=None,
    limit=10,
):
    """Execute a document search.

    ``classic`` (MongoDB text index) and ``semantic`` keep their original
    behaviour; ``bm25``, ``hybrid`` and ``adaptive`` use Smart Search.
    """

    if not isinstance(query, str):
        raise ValueError("Query must be a string.")

    query = query.strip()

    validate_limit(limit)

    if mode not in SEARCH_MODES:
        raise ValueError(
            "Search mode must be one of: " + ", ".join(SEARCH_MODES) + "."
        )

    if not query:
        return []

    if mode == "classic":
        return classical_search(
            query=query,
            category=category,
            limit=limit,
        )

    if mode == "semantic":
        return semantic_search(
            query=query,
            category=category,
            limit=limit,
        )

    response = smart_search(
        query, method=mode, category=category, top_k=limit
    )
    return [_legacy_result(item) for item in response.results]


def _legacy_result(item: dict) -> dict:
    """Shape a Smart Search result like the historical search results."""
    return {
        "_id": item["document_id"],
        "title": item["title"],
        "category": item["category"],
        "filename": item["filename"],
        "format": item["format"],
        "score": float(item["score"]),
        "matched_text": item.get("text"),
        "chunk_index": item.get("chunk_index"),
        "page": item.get("page"),
    }


# ==========================================================
# SMART SEARCH, SUMMARIZATION AND EVIDENCE ENGINES
# ==========================================================

def run_smart_search(
    query,
    method="adaptive",
    category=None,
    top_k=10,
    granularity="document",
    log=True,
):
    """Run Smart Search and enrich document results with metadata."""
    validate_limit(top_k)
    response = smart_search(
        query, method=method, category=category,
        top_k=top_k, granularity=granularity,
    )

    if granularity == "document" and response.results:
        documents = {
            str(doc["_id"]): doc
            for doc in repository.get_documents_by_ids(
                [r["document_id"] for r in response.results]
            )
        }
        for result in response.results:
            doc = documents.get(result["document_id"], {})
            result["summary"] = doc.get("summary", "")
            result["keywords"] = doc.get("keywords", [])
            result["word_count"] = doc.get("word_count", 0)

    if log and response.query:
        _safe_log("search", {
            "method": method,
            "query": response.query,
            "results": len(response.results),
            "elapsed_ms": round(response.elapsed_ms, 2),
            "query_type": (response.profile or {}).get("query_type"),
        })

    return serialize_data(response.to_dict())


def get_original_file(document_id):
    """Return (bytes, filename, content type) of an uploaded document."""
    document = repository.get_document(document_id)
    if not document or not document.get("file_id"):
        return None
    data = repository.get_original_file(document["file_id"])
    if data is None:
        return None
    extension = "." + document.get("format", "txt")
    return data, document.get("filename", "document" + extension), CONTENT_TYPES.get(extension, "application/octet-stream")


def get_document_pages(document_id):
    """Pages of a stored document with their passages."""
    document = repository.get_document(document_id)
    if not document:
        return []
    return pages_from_content(
        document.get("content", ""),
        document.get("page_offsets"),
        document.get("page_numbers"),
    )


def reindex_documents(document_ids=None, progress=None):
    """Rebuild passages and embeddings (page-aware) for stored documents.

    Existing documents imported before page tracking keep working; their
    passages simply have no page number unless the original file is stored.
    """
    documents = repository.iter_documents_with_content(document_ids)
    done = 0

    for document in documents:
        document_id = str(document["_id"])
        pages = None
        fields = {}

        # Prefer the original file: it gives exact page numbers.
        if document.get("file_id"):
            data = repository.get_original_file(document["file_id"])
            if data:
                extracted = extract_document(data, document["filename"])
                pages = extracted["pages"]
                fields.update({
                    "page_offsets": extracted["page_offsets"],
                    "page_numbers": extracted["page_numbers"],
                    "metadata": extracted["metadata"],
                })

        if pages is None:
            pages = pages_from_content(
                document.get("content", ""),
                document.get("page_offsets"),
                document.get("page_numbers"),
            )

        chunks = chunk_pages(pages, split_text)
        vectors = generate_embeddings([chunk["text"] for chunk in chunks])
        for chunk, vector in zip(chunks, vectors):
            chunk["embedding"] = vector

        repository.replace_chunks(document_id, chunks)
        fields.update({
            "index_version": INDEX_VERSION,
            "indexed_at": datetime.now(timezone.utc),
        })
        repository.set_document_fields(document_id, fields)

        done += 1
        if progress:
            progress(done, len(documents), document.get("title", ""))

    invalidate_index()
    return {"reindexed": done}


def get_system_info(load_model=True):
    """Runtime configuration shown in the interface (no secrets)."""
    from ai.embeddings import get_model_info
    from processing.document_loader import pdf_engine

    try:
        model = get_model_info(load=load_model)
    except Exception as exc:  # model not downloaded / unavailable
        model = {"name": "indisponible", "backend": str(exc), "max_seq_length": None, "loaded": False}

    return {
        "embedding": model,
        "pdf_engine": pdf_engine(),
        "index_version": INDEX_VERSION,
    }


def count_documents_to_reindex():
    """Documents indexed before page-aware chunking."""
    return repository.count_outdated_documents(INDEX_VERSION)


def import_folder(folder, progress=None):
    """Import every PDF/TXT file of a folder (sub-folder name = category)."""
    root = Path(folder)
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in SUPPORTED_FORMATS)
    report = {"imported": 0, "duplicates": 0, "errors": []}
    for index, path in enumerate(files, start=1):
        category = path.parent.name if path.parent != root else "Non classé"
        try:
            import_document(path.read_bytes(), path.name, category)
            report["imported"] += 1
        except repository.DuplicateDocumentError:
            report["duplicates"] += 1
        except Exception as exc:
            report["errors"].append(f"{path.name}: {exc}")
        if progress:
            progress(index, len(files), path.name)
    return report


def get_activity(kind=None, limit=2000):
    """Recent activity events (for analytics)."""
    return serialize_data(repository.get_activity(kind, limit))


def _safe_log(kind, payload):
    try:
        repository.log_event(kind, payload)
    except Exception:
        logger.exception("Could not log %s event", kind)


# ==========================================================
# STATISTICS
# ==========================================================

def get_statistics():
    """Return document collection statistics."""
    return serialize_data(
        repository.get_statistics()
    )


def render_source_page(document_id, page, highlights=None):
    """Original PDF page as a PNG with the cited passages highlighted.

    Returns ``None`` when the document is not a PDF, its original file is not
    stored, the page is unknown or PyMuPDF is unavailable (callers then show
    the extracted text).
    """
    from processing.pdf_render import render_page

    if not page:
        return None
    document = repository.get_document(document_id)
    if not document or document.get("format") != "pdf" or not document.get("file_id"):
        return None
    data = repository.get_original_file(document["file_id"])
    if data is None:
        return None
    return render_page(data, int(page), highlights or [])
