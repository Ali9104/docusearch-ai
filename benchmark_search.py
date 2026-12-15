
from time import perf_counter
from backend.services import search_documents

queries = [
    ("MongoDB", "mongodb"),
    ("Transformer des phrases en vecteurs numeriques", "embeddings"),
    ("Proteger les informations confidentielles", "chiffrement"),
    ("Repartir les requetes entre plusieurs serveurs", "load_balancing"),
    ("Traduire un nom de domaine en adresse IP", "dns"),
    ("Traiter des flux de donnees en temps reel", "kafka"),
]

scores = {"classic": 0, "semantic": 0}

# Warm up the AI model before measuring search latency.
search_documents("MongoDB", mode="semantic", limit=1)

for query, expected in queries:
    print("\n" + "=" * 65)
    print("Requete :", query)
    print("Document attendu :", expected)

    for mode in ("classic", "semantic"):
        start = perf_counter()

        results = search_documents(
            query,
            mode=mode,
            limit=3
        )

        elapsed = (perf_counter() - start) * 1000

        print(f"\n{mode.upper()} ({elapsed:.2f} ms)")

        for index, result in enumerate(results, 1):
            print(
                f"{index}. {result['title']} | "
                f"Score : {result['score']:.4f}"
            )

        if results and results[0]["title"] == expected:
            scores[mode] += 1

print("\n=== BILAN DE PERTINENCE TOP-1 ===")

for mode, correct in scores.items():
    accuracy = correct / len(queries) * 100
    print(f"{mode}: {correct}/{len(queries)} ({accuracy:.2f} %)")
