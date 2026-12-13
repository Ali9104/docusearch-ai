"""Recherche sémantique par similarité cosinus."""

import numpy as np

from ai import embeddings


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Similarité cosinus entre deux vecteurs (0 si l'un d'eux est nul)."""
    first = np.asarray(a, dtype=float)
    second = np.asarray(b, dtype=float)

    if first.ndim != 1 or first.shape != second.shape or first.size == 0:
        raise ValueError("Les deux vecteurs doivent avoir la même dimension.")
    if not (np.isfinite(first).all() and np.isfinite(second).all()):
        raise ValueError("Les vecteurs contiennent des valeurs invalides.")

    norm = np.linalg.norm(first) * np.linalg.norm(second)
    return float(first @ second / norm) if norm else 0.0


def rank_chunks(query: str, chunks: list[dict], top_k: int = 5) -> list[dict]:
    """Classe les passages du plus pertinent au moins pertinent.

    Args:
        query: question de l'utilisateur.
        chunks: dictionnaires contenant au moins la clé "embedding".
        top_k: nombre maximal de résultats.

    Returns:
        Des copies des passages, sans "embedding" et avec "score".
        Les autres clés (document_id, chunk_index, text...) sont conservées.
    """
    if not isinstance(query, str):
        raise TypeError("La requête doit être une chaîne de caractères.")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k doit être un entier strictement positif.")

    query = embeddings.clean_text(query)
    if not query or not chunks:
        return []

    query_vector = embeddings.generate_embeddings([query])[0]

    results = []
    for chunk in chunks:
        if "embedding" not in chunk:
            raise ValueError("Chaque passage doit contenir un embedding.")
        result = {k: v for k, v in chunk.items() if k != "embedding"}
        result["score"] = cosine_similarity(query_vector, chunk["embedding"])
        results.append(result)

    results.sort(key=lambda item: item["score"], reverse=True)
    return results[:top_k]
