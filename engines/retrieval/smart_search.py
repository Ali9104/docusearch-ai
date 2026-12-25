"""Smart Search orchestrator.

Methods
-------
``mongo``     MongoDB ``$text`` index (the original "classic" search, document level).
``bm25``      Okapi BM25 over passages.
``semantic``  cosine similarity between query and passage embeddings.
``hybrid``    Reciprocal Rank Fusion of BM25 and semantic rankings (equal weights).
``adaptive``  weighted RRF whose weights depend on the query profile.

Passage-level results are always computed; document-level results keep the
best passage of every document (max-pooling) plus its other matching passages.
"""

import time
from dataclasses import dataclass, field

import numpy as np

from ai import embeddings
from backend import search as mongo_search
from engines.retrieval.fusion import DEFAULT_RRF_K, ranks_from_scores, reciprocal_rank_fusion
from engines.retrieval.index import get_index
from engines.retrieval.query_analyzer import analyze_query

METHODS = {
    "mongo": "MongoDB texte (classique)",
    "bm25": "BM25 (lexical)",
    "semantic": "Sémantique (embeddings)",
    "hybrid": "Hybride RRF",
    "adaptive": "Hybride adaptative",
}

# How many candidates of each ranker take part in the fusion.
MIN_FUSION_DEPTH = 50


@dataclass
class SearchResponse:
    query: str
    method: str
    granularity: str
    results: list[dict]
    elapsed_ms: float
    timings: dict = field(default_factory=dict)
    profile: dict | None = None
    best_semantic: float = 0.0
    bm25_hits: int = 0
    corpus_passages: int = 0

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def _query_vector(query: str) -> np.ndarray:
    vector = np.asarray(embeddings.generate_embeddings([query])[0], dtype=np.float32)
    norm = np.linalg.norm(vector)
    return vector / norm if norm else vector


def _mongo(query, category, top_k, start) -> SearchResponse:
    docs = mongo_search.search_documents(query=query, category=category, limit=top_k)
    results = []
    for rank, doc in enumerate(docs, start=1):
        results.append({
            "document_id": str(doc["_id"]),
            "title": doc.get("title", ""),
            "category": doc.get("category", ""),
            "filename": doc.get("filename", ""),
            "format": doc.get("format", ""),
            "score": float(doc.get("score", 0.0)),
            "rank": rank,
            "page": None,
            "text": doc.get("summary", ""),
            "passages": [],
        })
    elapsed = (time.perf_counter() - start) * 1000
    return SearchResponse(
        query=query, method="mongo", granularity="document", results=results,
        elapsed_ms=elapsed, timings={"mongo_ms": elapsed},
    )


def _aggregate_documents(passages: list[dict], top_k: int, per_doc: int = 3) -> list[dict]:
    """Group ranked passages by document (best passage first)."""
    grouped: dict[str, dict] = {}
    for passage in passages:
        doc_id = passage["document_id"]
        if doc_id not in grouped:
            if len(grouped) >= top_k:
                continue
            grouped[doc_id] = {**passage, "passages": []}
        if len(grouped[doc_id]["passages"]) < per_doc:
            grouped[doc_id]["passages"].append({
                "text": passage["text"],
                "page": passage["page"],
                "chunk_index": passage["chunk_index"],
                "score": passage["score"],
            })
    documents = list(grouped.values())
    for rank, doc in enumerate(documents, start=1):
        doc["rank"] = rank
    return documents


def smart_search(
    query: str,
    method: str = "adaptive",
    category: str | None = None,
    top_k: int = 10,
    granularity: str = "document",
    rrf_k: int = DEFAULT_RRF_K,
    document_ids: list[str] | None = None,
) -> SearchResponse:
    """Run one of the Smart Search methods."""
    if not isinstance(query, str):
        raise ValueError("Query must be a string.")
    query = " ".join(query.split())
    if method not in METHODS:
        raise ValueError(f"Unknown search method: {method}")
    if granularity not in ("document", "passage"):
        raise ValueError("granularity must be 'document' or 'passage'.")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer.")

    start = time.perf_counter()

    if not query:
        return SearchResponse(query, method, granularity, [], 0.0)

    if method == "mongo":
        return _mongo(query, category, top_k, start)

    index = get_index()
    timings = {}
    if index.size == 0:
        return SearchResponse(query, method, granularity, [], 0.0)

    mask = index.mask_for_category(category)
    if document_ids:
        allowed = set(document_ids)
        doc_mask = np.array([p["document_id"] in allowed for p in index.passages], dtype=bool)
        mask = doc_mask if mask is None else (mask & doc_mask)
    depth = max(MIN_FUSION_DEPTH, top_k * 5)

    bm25_scores = sem_scores = None
    profile = None

    if method in ("bm25", "hybrid", "adaptive"):
        t = time.perf_counter()
        bm25_scores = index.bm25.scores(query)
        if mask is not None:
            bm25_scores = np.where(mask, bm25_scores, 0.0)
        timings["bm25_ms"] = (time.perf_counter() - t) * 1000

    if method in ("semantic", "hybrid", "adaptive"):
        t = time.perf_counter()
        vector = _query_vector(query)
        timings["embedding_ms"] = (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        sem_scores = index.embeddings @ vector
        if mask is not None:
            sem_scores = np.where(mask, sem_scores, -np.inf)
        timings["semantic_ms"] = (time.perf_counter() - t) * 1000

    t = time.perf_counter()
    bm25_ranks = ranks_from_scores(bm25_scores, min_score=0.0) if bm25_scores is not None else {}
    sem_ranks = (
        ranks_from_scores(sem_scores, min_score=-np.inf) if sem_scores is not None else {}
    )

    if method == "bm25":
        final = {i: float(bm25_scores[i]) for i in bm25_ranks}
    elif method == "semantic":
        final = {i: float(sem_scores[i]) for i in sem_ranks}
    else:
        rankings = {
            "bm25": {i: r for i, r in bm25_ranks.items() if r <= depth},
            "semantic": {i: r for i, r in sem_ranks.items() if r <= depth},
        }
        weights = None
        if method == "adaptive":
            profile = analyze_query(
                query,
                coverage=index.bm25.vocabulary_coverage(query),
                specificity=index.bm25.mean_idf(query),
            )
            weights = profile.weights
        final = reciprocal_rank_fusion(rankings, weights=weights, k=rrf_k)
    timings["fusion_ms"] = (time.perf_counter() - t) * 1000

    ordered = sorted(final.items(), key=lambda item: (-item[1], item[0]))
    limit = top_k if granularity == "passage" else max(depth, top_k * 10)

    ranked = []
    for item, score in ordered[:limit]:
        passage = dict(index.passages[item])
        passage["score"] = score
        passage["bm25_rank"] = bm25_ranks.get(item)
        passage["semantic_rank"] = sem_ranks.get(item)
        if sem_scores is not None and np.isfinite(sem_scores[item]):
            passage["similarity"] = float(sem_scores[item])
        if bm25_scores is not None:
            passage["bm25_score"] = float(bm25_scores[item])
        ranked.append(passage)

    if granularity == "document":
        results = _aggregate_documents(ranked, top_k)
    else:
        results = ranked
        for rank, passage in enumerate(results, start=1):
            passage["rank"] = rank

    best_semantic = 0.0
    if sem_scores is not None and np.isfinite(sem_scores).any():
        best_semantic = float(np.max(sem_scores[np.isfinite(sem_scores)]))

    return SearchResponse(
        query=query,
        method=method,
        granularity=granularity,
        results=results,
        elapsed_ms=(time.perf_counter() - start) * 1000,
        timings=timings,
        profile=profile.to_dict() if profile else None,
        best_semantic=best_semantic,
        bm25_hits=len(bm25_ranks),
        corpus_passages=index.size,
    )
