"""Unit tests for the Smart Search building blocks (no database, no model)."""

import numpy as np
import pytest

from engines.retrieval.bm25 import BM25Index
from engines.retrieval.fusion import min_max, ranks_from_scores, reciprocal_rank_fusion
from engines.retrieval.query_analyzer import LAMBDA_MAX, LAMBDA_MIN, analyze_query
from engines.retrieval.text import analyze, fold_accents, stem

CORPUS = [
    "MongoDB stocke des documents BSON dans des collections.",
    "Redis conserve les données en mémoire pour la mise en cache.",
    "Le DNS associe des noms de domaine à des adresses IP.",
    "Le chiffrement protège les données confidentielles avec une clé.",
]


class TestText:

    def test_accents_are_folded(self):
        assert fold_accents("sécurité réseau") == "securite reseau"

    def test_stop_words_removed(self):
        assert "les" not in analyze("Les données de la base")

    def test_light_stemming_groups_plurals(self):
        assert stem("documents") == stem("document")

    def test_short_tokens_kept(self):
        assert stem("dns") == "dns"

    def test_identifiers_kept(self):
        assert "ipv6" in analyze("Adresse IPv6")


class TestBM25:

    def test_exact_term_ranks_first(self):
        index = BM25Index(CORPUS)
        scores = index.scores("MongoDB")
        assert int(np.argmax(scores)) == 0
        assert scores[1] == scores[2] == scores[3] == 0

    def test_accent_insensitive(self):
        index = BM25Index(CORPUS)
        assert int(np.argmax(index.scores("memoire cache"))) == 1

    def test_unknown_terms_score_zero(self):
        index = BM25Index(CORPUS)
        assert not index.scores("kubernetes").any()

    def test_rare_term_weighs_more(self):
        index = BM25Index(CORPUS)
        assert index.idf[stem("mongodb")] > index.idf[stem("donnees")]

    def test_vocabulary_coverage(self):
        index = BM25Index(CORPUS)
        assert index.vocabulary_coverage("MongoDB kubernetes") == 0.5

    def test_empty_corpus(self):
        index = BM25Index([])
        assert index.scores("test").size == 0

    def test_invalid_parameters(self):
        with pytest.raises(ValueError):
            BM25Index(CORPUS, b=2)


class TestFusion:

    def test_ranks_from_scores(self):
        ranks = ranks_from_scores(np.array([0.1, 0.9, 0.0]), min_score=0.0)
        assert ranks == {1: 1, 0: 2}

    def test_rrf_rewards_agreement(self):
        fused = reciprocal_rank_fusion({
            "bm25": {0: 1, 1: 2},
            "semantic": {1: 1, 2: 2},
        })
        assert max(fused, key=fused.get) == 1

    def test_rrf_formula(self):
        fused = reciprocal_rank_fusion({"a": {7: 1}}, k=60)
        assert fused[7] == pytest.approx(1 / 61)

    def test_weights(self):
        rankings = {"bm25": {0: 1, 1: 2}, "semantic": {1: 1, 0: 2}}
        lexical = reciprocal_rank_fusion(rankings, {"bm25": 1.7, "semantic": 0.3})
        semantic = reciprocal_rank_fusion(rankings, {"bm25": 0.3, "semantic": 1.7})
        assert max(lexical, key=lexical.get) == 0
        assert max(semantic, key=semantic.get) == 1

    def test_invalid_k(self):
        with pytest.raises(ValueError):
            reciprocal_rank_fusion({}, k=0)

    def test_min_max(self):
        assert list(min_max(np.array([2.0, 4.0]))) == [0.0, 1.0]
        assert not min_max(np.array([3.0, 3.0])).any()


class TestQueryAnalyzer:

    def test_keyword_query_is_lexical(self):
        profile = analyze_query("MongoDB", coverage=1.0, specificity=0.8)
        assert profile.query_type == "lexicale"
        assert profile.weights["bm25"] > profile.weights["semantic"]

    def test_question_is_semantic(self):
        profile = analyze_query(
            "Comment protéger les informations confidentielles de l'entreprise ?",
            coverage=0.5, specificity=0.3,
        )
        assert profile.is_question
        assert profile.query_type == "sémantique"

    def test_identifiers_detected(self):
        profile = analyze_query("IPv6 AAAA", coverage=1.0, specificity=0.9)
        assert "IPv6" in profile.identifiers

    def test_quotes_detected(self):
        assert analyze_query('"zero trust"', coverage=1.0, specificity=0.5).has_quotes

    def test_weights_are_bounded(self):
        for query, coverage in [('"A" B12 C', 1.0), ("pourquoi comment quoi ?", 0.0)]:
            profile = analyze_query(query, coverage=coverage, specificity=0.5)
            assert LAMBDA_MIN <= profile.lexical_share <= LAMBDA_MAX
            assert sum(profile.weights.values()) == pytest.approx(2.0)

    def test_reasons_always_present(self):
        assert analyze_query("cloud", coverage=0.0, specificity=0.0).reasons
