"""Tests for the IR evaluation metrics."""

import pytest

from evaluation.metrics import (
    evaluate_ranking,
    latency_stats,
    ndcg_at_k,
    paired_randomization_test,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)

QRELS = {"a": 2, "b": 1}


def test_precision():
    assert precision_at_k(["a", "x", "b"], QRELS, 3) == pytest.approx(2 / 3)


def test_recall():
    assert recall_at_k(["x", "a"], QRELS, 2) == 0.5


def test_reciprocal_rank():
    assert reciprocal_rank(["x", "y", "b"], QRELS) == pytest.approx(1 / 3)
    assert reciprocal_rank(["x"], QRELS) == 0


def test_ndcg_perfect_and_inverted():
    assert ndcg_at_k(["a", "b"], QRELS, 10) == pytest.approx(1.0)
    assert ndcg_at_k(["b", "a"], QRELS, 10) < 1.0


def test_evaluate_ranking_keys():
    result = evaluate_ranking(["a"], QRELS)
    assert {"mrr", "ndcg@10", "p@1", "recall@5", "hit@3"} <= set(result)


def test_latency_stats():
    stats = latency_stats([1, 2, 3, 4, 100])
    assert stats["p50_ms"] == 3
    assert stats["max_ms"] == 100


def test_randomization_identical_samples():
    assert paired_randomization_test([0.5, 0.2], [0.5, 0.2]) == 1.0


def test_randomization_clear_difference():
    a = [1.0] * 20
    b = [0.0] * 20
    assert paired_randomization_test(a, b, rounds=2000) < 0.01


def test_invalid_precision_k():
    with pytest.raises(ValueError):
        precision_at_k([], QRELS, 0)
