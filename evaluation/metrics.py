"""Standard information-retrieval metrics.

``ranking`` is the ordered list of retrieved document ids, ``qrels`` maps
relevant document ids to a graded relevance (1 = partially relevant,
2 = highly relevant). Items absent from ``qrels`` are non-relevant.
"""

import math
import statistics


def precision_at_k(ranking: list[str], qrels: dict[str, int], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive.")
    return sum(1 for doc in ranking[:k] if qrels.get(doc, 0) > 0) / k


def recall_at_k(ranking: list[str], qrels: dict[str, int], k: int) -> float:
    relevant = [doc for doc, grade in qrels.items() if grade > 0]
    if not relevant:
        return 0.0
    return sum(1 for doc in ranking[:k] if qrels.get(doc, 0) > 0) / len(relevant)


def hit_at_k(ranking: list[str], qrels: dict[str, int], k: int) -> float:
    return 1.0 if any(qrels.get(doc, 0) > 0 for doc in ranking[:k]) else 0.0


def reciprocal_rank(ranking: list[str], qrels: dict[str, int]) -> float:
    for position, doc in enumerate(ranking, start=1):
        if qrels.get(doc, 0) > 0:
            return 1.0 / position
    return 0.0


def dcg_at_k(gains: list[float], k: int) -> float:
    return sum((2 ** gain - 1) / math.log2(position + 1)
               for position, gain in enumerate(gains[:k], start=1))


def ndcg_at_k(ranking: list[str], qrels: dict[str, int], k: int) -> float:
    gains = [qrels.get(doc, 0) for doc in ranking]
    ideal = sorted(qrels.values(), reverse=True)
    ideal_dcg = dcg_at_k(ideal, k)
    return dcg_at_k(gains, k) / ideal_dcg if ideal_dcg else 0.0


def evaluate_ranking(ranking: list[str], qrels: dict[str, int], ks=(1, 3, 5)) -> dict:
    """All metrics for one query."""
    result = {"mrr": reciprocal_rank(ranking, qrels), "ndcg@10": ndcg_at_k(ranking, qrels, 10)}
    for k in ks:
        result[f"p@{k}"] = precision_at_k(ranking, qrels, k)
        result[f"recall@{k}"] = recall_at_k(ranking, qrels, k)
        result[f"hit@{k}"] = hit_at_k(ranking, qrels, k)
        result[f"ndcg@{k}"] = ndcg_at_k(ranking, qrels, k)
    return result


def mean_metrics(per_query: list[dict]) -> dict:
    if not per_query:
        return {}
    keys = per_query[0].keys()
    return {key: sum(q[key] for q in per_query) / len(per_query) for key in keys}


def latency_stats(values_ms: list[float]) -> dict:
    if not values_ms:
        return {}
    ordered = sorted(values_ms)

    def percentile(p):
        index = min(len(ordered) - 1, max(0, math.ceil(p / 100 * len(ordered)) - 1))
        return ordered[index]

    return {
        "mean_ms": statistics.fmean(ordered),
        "p50_ms": percentile(50),
        "p95_ms": percentile(95),
        "max_ms": ordered[-1],
    }


def paired_randomization_test(a: list[float], b: list[float], rounds: int = 10000, seed: int = 0) -> float:
    """Two-sided paired randomization (permutation) test; returns the p-value."""
    import random

    if len(a) != len(b) or not a:
        raise ValueError("Paired samples of equal, non-zero length are required.")
    diffs = [x - y for x, y in zip(a, b)]
    observed = abs(sum(diffs))
    rng = random.Random(seed)
    extreme = 0
    for _ in range(rounds):
        total = sum(d if rng.random() < 0.5 else -d for d in diffs)
        if abs(total) >= observed - 1e-12:
            extreme += 1
    return (extreme + 1) / (rounds + 1)
