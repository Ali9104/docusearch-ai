"""Page-aware chunking.

Each page is split independently with the token-aware splitter of
``ai.embeddings.split_text`` so that every passage belongs to exactly one page
and can therefore be cited precisely ("document X, page 3").
"""

from collections.abc import Callable


def chunk_pages(
    pages: list[dict],
    splitter: Callable[[str], list[str]],
) -> list[dict]:
    """Split pages into passages that keep their page reference.

    Args:
        pages: ``[{"page": int | None, "text": str}, ...]``.
        splitter: function returning the passages of a text.

    Returns:
        ``[{"text": str, "page": int | None, "position": int}, ...]`` where
        ``position`` is the index of the passage inside its page.
    """
    chunks = []

    for page in pages:
        text = page.get("text") or ""
        if not text.strip():
            continue

        for position, passage in enumerate(splitter(text)):
            passage = passage.strip()
            if passage:
                chunks.append({
                    "text": passage,
                    "page": page.get("page"),
                    "position": position,
                })

    return chunks
