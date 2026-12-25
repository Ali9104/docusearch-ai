"""Full-text search on whole documents (the original "classic" search).

On MongoDB the ``document_text_search`` index (title weight 5, content weight 1,
language ``none``) and the ``$text`` operator are used.

The embedded store has no ``$text`` operator, so the same semantics are
reproduced locally: case- and diacritic-insensitive terms, no stemming
(language ``none``), OR between terms, ``"exact phrases"`` required, ``-term``
excluded, and MongoDB's per-field score
``weight × (0.5 × occurrences / field tokens + 0.5)`` summed over matched terms.
"""

import re
import unicodedata

from backend.database import get_database, storage_mode

FIELD_WEIGHTS = {"title": 5, "content": 1}
WORD_RE = re.compile(r"\w+")

PROJECTION = {
    "title": 1,
    "filename": 1,
    "category": 1,
    "format": 1,
    "summary": 1,
    "keywords": 1,
    "word_count": 1,
    "created_at": 1,
}


def search_documents(
    query: str,
    category: str | None = None,
    limit: int = 10,
) -> list[dict]:
    """Search documents using full-text matching."""
    query = query.strip()

    if not query:
        return []

    if limit < 1:
        raise ValueError("Limit must be positive.")

    if storage_mode() == "embedded":
        return _local_text_search(query, category, limit)

    filters = {
        "$text": {
            "$search": query,
            "$language": "none",
        }
    }

    if category:
        filters["category"] = category

    projection = {**PROJECTION, "score": {"$meta": "textScore"}}

    cursor = (
        get_database()
        .documents.find(filters, projection)
        .sort([("score", {"$meta": "textScore"})])
        .limit(limit)
    )

    return list(cursor)


# ==================== LOCAL $text EQUIVALENT ====================


def _fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def parse_text_query(query: str) -> tuple[list[str], list[str], list[str]]:
    """Split a ``$text`` query into (terms, phrases, negated terms)."""
    folded = _fold(query)
    phrases = [p.strip() for p in re.findall(r'"([^"]+)"', folded) if p.strip()]
    rest = re.sub(r'"[^"]*"', " ", folded)
    negated, terms = [], []
    for token in rest.split():
        target = negated if token.startswith("-") else terms
        target.extend(WORD_RE.findall(token))
    # Words of the phrases also count as search terms (MongoDB behaviour).
    for phrase in phrases:
        terms.extend(WORD_RE.findall(phrase))
    return list(dict.fromkeys(terms)), phrases, list(dict.fromkeys(negated))


def text_score(fields: dict[str, str], terms: list[str]) -> float:
    """MongoDB-style text score of a document for the given terms."""
    score = 0.0
    for field, weight in FIELD_WEIGHTS.items():
        tokens = WORD_RE.findall(_fold(fields.get(field) or ""))
        if not tokens:
            continue
        counts: dict[str, int] = {}
        for token in tokens:
            counts[token] = counts.get(token, 0) + 1
        for term in terms:
            occurrences = counts.get(term, 0)
            if occurrences:
                score += weight * (0.5 * occurrences / len(tokens) + 0.5)
    return score


def _local_text_search(query: str, category: str | None, limit: int) -> list[dict]:
    terms, phrases, negated = parse_text_query(query)
    if not terms:
        return []

    filters = {"category": category} if category else {}
    results = []
    for document in get_database().documents.find(filters):
        haystack = _fold(f"{document.get('title', '')} {document.get('content', '')}")
        words = set(WORD_RE.findall(haystack))
        if any(term in words for term in negated):
            continue
        if any(phrase not in haystack for phrase in phrases):
            continue
        score = text_score(document, terms)
        if score <= 0:
            continue
        result = {key: document[key] for key in ("_id", *PROJECTION) if key in document}
        result["score"] = score
        results.append(result)

    results.sort(key=lambda item: -item["score"])
    return results[:limit]
