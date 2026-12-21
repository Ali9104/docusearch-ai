"""Query analysis for adaptive hybrid ranking.

The analyzer extracts interpretable features from the query and turns them
into a lexical share ``λ ∈ [0.15, 0.85]``. The adaptive engine then fuses the
two rankings with weighted RRF using ``w_lex = 2λ`` and ``w_sem = 2(1 − λ)``
(plain hybrid RRF is the special case λ = 0.5).

Heuristics (each one is shown to the user):

* exact phrase in quotes or identifiers (acronyms, codes, digits)
  → lexical matching is more reliable;
* very short keyword queries whose terms are all in the index → lexical;
* natural-language questions / long descriptive queries → semantic;
* query terms missing from the index (vocabulary mismatch, other language)
  → semantic, since BM25 cannot match them;
* highly specific (rare) terms → lexical.
"""

import re
from dataclasses import asdict, dataclass, field

from engines.retrieval.text import FOLDED_STOP_WORDS, analyze, raw_tokens

QUESTION_WORDS = frozenset(
    "comment pourquoi quel quelle quels quelles quoi qui quand ou combien "
    "est-ce what why how which who when where does do is are can should".split()
)

LAMBDA_MIN, LAMBDA_MAX = 0.15, 0.85


@dataclass
class QueryProfile:
    """Features and decision of the adaptive ranker."""

    query: str
    terms: list[str]
    term_count: int
    is_question: bool
    has_quotes: bool
    identifiers: list[str]
    stopword_ratio: float
    coverage: float
    specificity: float
    query_type: str
    lexical_share: float
    weights: dict[str, float]
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _identifiers(query: str) -> list[str]:
    """Acronyms, codes and tokens containing digits (IPv6, TCP/IP, MX, 5G)."""
    found = []
    for token in re.findall(r"[\w/.\-]+", query):
        stripped = token.strip(".-/")
        if len(stripped) < 2:
            continue
        has_digit = any(char.isdigit() for char in stripped)
        is_acronym = sum(char.isupper() for char in stripped) >= 2
        if has_digit or is_acronym or "/" in stripped or "_" in stripped:
            found.append(stripped)
    return found


def analyze_query(query: str, coverage: float, specificity: float) -> QueryProfile:
    """Compute the query profile and its fusion weights.

    Args:
        query: raw user query.
        coverage: share of query terms present in the BM25 vocabulary.
        specificity: mean normalized IDF of the known query terms.
    """
    tokens = raw_tokens(query)
    terms = analyze(query)
    stop_count = sum(token in FOLDED_STOP_WORDS for token in tokens)
    stopword_ratio = stop_count / len(tokens) if tokens else 0.0

    is_question = query.strip().endswith("?") or bool(tokens and tokens[0] in QUESTION_WORDS)
    has_quotes = bool(re.search(r'"[^"]+"|«[^»]+»', query))
    identifiers = _identifiers(query)

    share = 0.5
    reasons = []

    if has_quotes:
        share += 0.25
        reasons.append("Expression exacte entre guillemets → priorité lexicale.")
    if identifiers:
        share += 0.15
        reasons.append(
            "Identifiants / sigles détectés (" + ", ".join(identifiers[:4]) + ") → priorité lexicale."
        )
    if len(terms) <= 2 and not is_question and coverage == 1.0:
        share += 0.15
        reasons.append("Requête courte par mots-clés, tous présents dans l'index → BM25 renforcé.")
    if is_question or len(terms) >= 5 or stopword_ratio >= 0.4:
        share -= 0.2
        reasons.append("Formulation en langage naturel → priorité sémantique.")
    if coverage < 1.0:
        share -= 0.3 * (1.0 - coverage)
        reasons.append(
            f"{round((1 - coverage) * 100)} % des termes absents du vocabulaire indexé "
            "(synonymes, autre langue) → priorité sémantique."
        )
    if coverage > 0 and specificity >= 0.6:
        share += 0.1
        reasons.append("Termes rares et discriminants → BM25 renforcé.")

    share = min(LAMBDA_MAX, max(LAMBDA_MIN, share))

    if share >= 0.6:
        query_type = "lexicale"
    elif share <= 0.4:
        query_type = "sémantique"
    else:
        query_type = "mixte"

    if not reasons:
        reasons.append("Aucun signal dominant → fusion équilibrée.")

    return QueryProfile(
        query=query,
        terms=terms,
        term_count=len(terms),
        is_question=is_question,
        has_quotes=has_quotes,
        identifiers=identifiers,
        stopword_ratio=round(stopword_ratio, 3),
        coverage=round(coverage, 3),
        specificity=round(specificity, 3),
        query_type=query_type,
        lexical_share=round(share, 3),
        weights={"bm25": round(2 * share, 3), "semantic": round(2 * (1 - share), 3)},
        reasons=reasons,
    )
