"""Découpage des textes et génération des embeddings."""

import os
import re
from functools import lru_cache

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_OVERLAP = 20


@lru_cache(maxsize=1)
def get_model():
    """Charge le modèle une seule fois, au premier appel."""
    from sentence_transformers import SentenceTransformer

    # "or" : la variable peut exister dans .env tout en étant vide.
    name = os.getenv("EMBEDDING_MODEL") or DEFAULT_MODEL
    return SentenceTransformer(name, device="cpu")


def clean_text(text: str) -> str:
    """Remplace les suites d'espaces et de retours à la ligne par un espace."""
    if not isinstance(text, str):
        raise TypeError("Le texte doit être une chaîne de caractères.")
    text = text.replace("\x00", " ").replace("­", "")
    return re.sub(r"\s+", " ", text).strip()


def _count_tokens(tokenizer, word: str) -> int:
    return len(tokenizer.tokenize(word))


def _split_long_word(tokenizer, word: str, max_tokens: int) -> list[str]:
    """Coupe en deux un mot trop long (URL, texte sans espaces...)."""
    if len(word) <= 1 or _count_tokens(tokenizer, word) <= max_tokens:
        return [word]
    middle = len(word) // 2
    return (
        _split_long_word(tokenizer, word[:middle], max_tokens)
        + _split_long_word(tokenizer, word[middle:], max_tokens)
    )


def split_text(
    text: str,
    max_tokens: int | None = None,
    overlap: int | None = None,
) -> list[str]:
    """Découpe un texte en passages qui tiennent dans la limite du modèle.

    Args:
        text: texte brut du document.
        max_tokens: taille maximale d'un passage (par défaut : limite du modèle).
        overlap: nombre maximal de tokens repris du passage précédent
            (par défaut : 20, moins pour de très petits passages).

    Returns:
        La liste des passages, vide si le texte est vide.
    """
    text = clean_text(text)
    if not text:
        return []

    model = get_model()
    # 2 tokens sont réservés au début et à la fin de chaque séquence.
    limit = model.max_seq_length - 2
    max_tokens = limit if max_tokens is None else min(max_tokens, limit)

    if max_tokens < 1:
        raise ValueError("max_tokens doit être strictement positif.")
    if overlap is None:
        overlap = min(DEFAULT_OVERLAP, max_tokens // 5)
    if not 0 <= overlap < max_tokens:
        raise ValueError("overlap doit être compris entre 0 et max_tokens - 1.")

    tokenizer = model.tokenizer
    words = [
        piece
        for word in text.split(" ")
        for piece in _split_long_word(tokenizer, word, max_tokens)
    ]
    sizes = [_count_tokens(tokenizer, word) for word in words]

    chunks = []
    start = 0
    covered = 0  # nombre de mots déjà placés dans un passage
    while covered < len(words):
        end, total = start, 0
        while end < len(words) and total + sizes[end] <= max_tokens:
            total += sizes[end]
            end += 1

        # Le chevauchement ne doit pas empêcher d'avancer.
        if end <= covered:
            start = covered
            continue

        # Si possible, on coupe à la fin d'une phrase (2e moitié du passage).
        if end < len(words):
            lowest = max(covered, start + (end - start) // 2)
            for index in range(end - 1, lowest - 1, -1):
                if words[index].endswith((".", "!", "?")):
                    end = index + 1
                    break

        chunks.append(" ".join(words[start:end]))
        covered = end

        # Le passage suivant reprend les derniers mots de celui-ci.
        next_start, repeated = end, 0
        while next_start - 1 > start and repeated + sizes[next_start - 1] <= overlap:
            next_start -= 1
            repeated += sizes[next_start]
        start = next_start

    return chunks


def generate_embeddings(texts: list[str]) -> list[list[float]]:
    """Transforme des textes en vecteurs (listes de float, pour MongoDB).

    Un texte plus long que la limite du modèle est tronqué :
    utilisez split_text() pour les documents.
    """
    if not isinstance(texts, list):
        raise TypeError("texts doit être une liste de chaînes.")
    if any(not isinstance(t, str) or not t.strip() for t in texts):
        raise ValueError("Chaque texte doit être une chaîne non vide.")
    if not texts:
        return []

    vectors = get_model().encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return vectors.tolist()
