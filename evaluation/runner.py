"""Evaluation runner.

    python -m evaluation.runner [--repeats 3]   # relevance + latency of every search method

Results are written to ``evaluation/results/<kind>_<timestamp>.json`` and
``evaluation/results/latest_<kind>.json`` (read by the Analytics page).
Nothing is simulated: every number comes from running the engines on the
documents currently stored in MongoDB.
"""

import argparse
import json
import platform
import statistics
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from ai.embeddings import get_model_info
from backend import repository
from engines.retrieval.smart_search import METHODS, smart_search
from evaluation.metrics import (
    evaluate_ranking,
    latency_stats,
    mean_metrics,
    paired_randomization_test,
)

BASE = Path(__file__).resolve().parent
DATASETS = BASE / "datasets"
RESULTS = BASE / "results"


def _load(name: str) -> dict:
    return json.loads((DATASETS / name).read_text(encoding="utf-8"))


def _environment() -> dict:
    stats = repository.get_statistics()
    return {
        "date": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "machine": platform.platform(),
        "documents": stats["total_documents"],
        "passages": stats["total_chunks"],
        "embedding": get_model_info(),
    }


def _save(kind: str, payload: dict) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    text = json.dumps(payload, ensure_ascii=False, indent=2, default=str)
    path = RESULTS / f"{kind}_{stamp}.json"
    path.write_text(text, encoding="utf-8")
    (RESULTS / f"latest_{kind}.json").write_text(text, encoding="utf-8")
    return path


def load_latest(kind: str) -> dict | None:
    path = RESULTS / f"latest_{kind}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _titles_in_corpus() -> set[str]:
    return {doc["title"] for doc in repository.list_documents(limit=100000)}


# ==================== SEARCH ====================


def run_search_eval(methods=None, repeats: int = 3, top_k: int = 10, progress=None) -> dict:
    """Relevance (P@k, Recall@k, MRR, nDCG) and latency for every method."""
    dataset = _load("search_queries.json")
    methods = methods or list(METHODS)
    titles = _titles_in_corpus()

    missing = sorted({doc for q in dataset["queries"] for doc in q["relevant"]} - titles)
    queries = [q for q in dataset["queries"] if set(q["relevant"]) <= titles]
    if not queries:
        raise RuntimeError("Aucun document du jeu de test n'est importé : lancez import_dataset.py.")

    smart_search("warm-up", method="semantic", top_k=1)  # load model + index

    per_method = {}
    total_steps = len(methods) * len(queries)
    step = 0

    for method in methods:
        rows = []
        for query in queries:
            timings = []
            response = None
            for _ in range(repeats):
                response = smart_search(query["query"], method=method, top_k=top_k)
                timings.append(response.elapsed_ms)
            ranking = [r["title"] for r in response.results]
            metrics = evaluate_ranking(ranking, query["relevant"])
            rows.append({
                "id": query["id"],
                "type": query["type"],
                "split": query["split"],
                "query": query["query"],
                "ranking": ranking[:5],
                "latency_ms": statistics.median(timings),
                "query_type": (response.profile or {}).get("query_type"),
                "lexical_share": (response.profile or {}).get("lexical_share"),
                **metrics,
            })
            step += 1
            if progress:
                progress(step, total_steps, f"{method} — {query['id']}")

        metric_rows = [{k: v for k, v in r.items() if k.startswith(("p@", "recall@", "hit@", "ndcg@", "mrr"))} for r in rows]
        by_type = defaultdict(list)
        by_split = defaultdict(list)
        for row, metric_row in zip(rows, metric_rows):
            by_type[row["type"]].append(metric_row)
            by_split[row["split"]].append(metric_row)

        per_method[method] = {
            "label": METHODS[method],
            "overall": mean_metrics(metric_rows),
            "by_type": {t: mean_metrics(v) for t, v in by_type.items()},
            "by_split": {s: mean_metrics(v) for s, v in by_split.items()},
            "latency": latency_stats([r["latency_ms"] for r in rows]),
            "queries": rows,
        }

    significance = {}
    if "adaptive" in per_method:
        for baseline in methods:
            if baseline == "adaptive":
                continue
            significance[baseline] = {}
            for metric in ("ndcg@10", "mrr"):
                a = [r[metric] for r in per_method["adaptive"]["queries"]]
                b = [r[metric] for r in per_method[baseline]["queries"]]
                significance[baseline][metric] = {
                    "delta": statistics.fmean(a) - statistics.fmean(b),
                    "p_value": paired_randomization_test(a, b),
                }

    return {
        "kind": "search",
        "environment": _environment(),
        "dataset": {
            "name": dataset["name"],
            "queries": len(queries),
            "missing_documents": missing,
        },
        "settings": {"top_k": top_k, "repeats": repeats},
        "methods": per_method,
        "significance_vs_adaptive": significance,
    }


# ==================== CLI ====================


def _print_search(report: dict) -> None:
    print(f"\n{report['dataset']['queries']} requêtes — corpus {report['environment']['documents']} documents")
    header = f"{'méthode':<12}{'P@1':>7}{'P@3':>7}{'R@5':>7}{'MRR':>7}{'nDCG@10':>9}{'p50 ms':>9}"
    print(header)
    print("-" * len(header))
    for method, data in report["methods"].items():
        o, lat = data["overall"], data["latency"]
        print(f"{method:<12}{o['p@1']:>7.3f}{o['p@3']:>7.3f}{o['recall@5']:>7.3f}"
              f"{o['mrr']:>7.3f}{o['ndcg@10']:>9.3f}{lat['p50_ms']:>9.1f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--search", action="store_true", help="kept for compatibility (default)")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    from backend.services import initialize_application
    initialize_application()

    start = time.perf_counter()
    report = run_search_eval(repeats=args.repeats)
    print("Résultats :", _save("search", report), f"({time.perf_counter() - start:.1f} s)")
    _print_search(report)


if __name__ == "__main__":
    main()
