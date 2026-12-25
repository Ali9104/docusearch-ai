"""Rank fusion.

Reciprocal Rank Fusion (Cormack, Clarke & Büttcher, SIGIR 2009):

    RRF(d) = Σ_r  w_r / (k + rank_r(d))

``k = 60`` is the value recommended in the original paper. Weights default to
1 (plain RRF); the adaptive engine adjusts them per query.
"""

import numpy as np

DEFAULT_RRF_K = 60


def ranks_from_scores(scores: np.ndarray, min_score: float | None = None) -> dict[int, int]:
    """Map item index -> 1-based rank (items below ``min_score`` are dropped)."""
    order = np.argsort(-scores, kind="stable")
    ranks = {}
    for position, index in enumerate(order, start=1):
        if min_score is not None and scores[index] <= min_score:
            break
        ranks[int(index)] = position
    return ranks


def reciprocal_rank_fusion(
    rankings: dict[str, dict[int, int]],
    weights: dict[str, float] | None = None,
    k: int = DEFAULT_RRF_K,
) -> dict[int, float]:
    """Fuse several rankings into one score per item."""
    if k < 1:
        raise ValueError("k must be positive.")

    weights = weights or {}
    fused: dict[int, float] = {}

    for name, ranking in rankings.items():
        weight = float(weights.get(name, 1.0))
        if weight <= 0:
            continue
        for item, rank in ranking.items():
            fused[item] = fused.get(item, 0.0) + weight / (k + rank)

    return fused


def min_max(scores: np.ndarray) -> np.ndarray:
    """Scale scores to [0, 1] (constant vectors become zeros)."""
    if scores.size == 0:
        return scores
    low, high = float(scores.min()), float(scores.max())
    if high - low < 1e-12:
        return np.zeros_like(scores)
    return (scores - low) / (high - low)
