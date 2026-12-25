"""Lexical normalization shared by BM25 and the query analyzer.

French and English are both present in the corpus, so the pipeline is
deliberately language-agnostic: lowercase, accent folding, stop-word removal
and a light suffix stemmer (plural / common derivational endings).
"""

import re
import unicodedata
from functools import lru_cache

from ai.analysis import STOP_WORDS

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")

# Order matters: longest suffixes first.
SUFFIXES = (
    "issements", "issement", "ements", "ement", "ations", "ation",
    "itions", "ition", "ements", "ments", "ment", "ities", "ity",
    "ances", "ance", "ences", "ence", "ings", "ing", "ers", "eurs",
    "euse", "eur", "ies", "es", "s",
)


def fold_accents(text: str) -> str:
    """Remove diacritics: "sécurité" -> "securite"."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(char for char in decomposed if not unicodedata.combining(char))


FOLDED_STOP_WORDS = frozenset(fold_accents(word) for word in STOP_WORDS) | frozenset(
    {"d", "l", "j", "qu", "n", "s", "c", "m", "t"}
)


@lru_cache(maxsize=50000)
def stem(token: str) -> str:
    """Light, conservative stemmer (keeps at least 4 characters)."""
    if token.isdigit() or len(token) <= 4:
        return token
    for suffix in SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            return token[: -len(suffix)]
    return token


# French interrogative inversion: "lisent-ils", "peut-on", "est-ce", "a-t-il".
INVERSION_RE = re.compile(r"(?:-t)?-(?:ils?|elles?|on|ce|je|tu|nous|vous)\b")


def raw_tokens(text: str) -> list[str]:
    """Lowercased, accent-folded tokens (no stop-word removal)."""
    text = fold_accents(text.lower()).replace("’", "'")
    text = INVERSION_RE.sub(" ", text)
    return TOKEN_RE.findall(text)


def analyze(text: str) -> list[str]:
    """Tokens used for BM25 indexing and querying."""
    return [
        stem(token)
        for token in raw_tokens(text)
        if token not in FOLDED_STOP_WORDS and (len(token) > 1 or token.isdigit())
    ]
