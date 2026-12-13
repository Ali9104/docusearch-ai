# Module IA

Fonctionne localement, sur CPU, sans API payante. Indépendant de MongoDB et de Streamlit.

| Fichier | Rôle |
| --- | --- |
| `ai/embeddings.py` | Découpage et vectorisation |
| `ai/semantic_search.py` | Similarité cosinus et classement |
| `ai/analysis.py` | Résumé extractif et mots-clés |

## Modèle

`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` : préentraîné,
multilingue, 384 dimensions, 128 tokens maximum par passage. Il est téléchargé
au premier usage (connexion nécessaire), puis gardé en cache hors du dépôt.
La variable `EMBEDDING_MODEL` permet d'en choisir un autre (il faut alors
recalculer les embeddings stockés).

## Fonctions

| Fonction | Retour |
| --- | --- |
| `split_text(text)` | `list[str]` |
| `generate_embeddings(texts)` | `list[list[float]]` |
| `rank_chunks(query, chunks, top_k=5)` | passages triés, avec `score`, sans `embedding` |
| `summarize(text, max_sentences=3)` | `str` |
| `extract_keywords(text, top_n=10)` | `list[str]` |

## Intégration (exemple pour `backend/services.py`)

```python
from ai.analysis import extract_keywords, summarize
from ai.embeddings import generate_embeddings, split_text
from ai.semantic_search import rank_chunks
from backend import repository


def index_document(document: dict) -> str:
    """document : title, content, file_hash, category, format..."""
    text = document["content"]
    texts = split_text(text)
    if not texts:
        raise ValueError("Aucun texte à indexer.")
    vectors = generate_embeddings(texts)

    document_id = repository.create_document({
        **document,
        "summary": summarize(text),
        "keywords": extract_keywords(text),
        "word_count": len(text.split()),
    })
    repository.insert_chunks(
        document_id,
        [{"text": t, "embedding": v} for t, v in zip(texts, vectors)],
    )
    return document_id


def semantic_search(query: str, category: str | None = None, top_k: int = 5):
    return rank_chunks(query, repository.get_all_chunks(category), top_k)
```

`document_id` est un `ObjectId` : le convertir avec `str()` avant de l'afficher.

## Tests

    python -m pytest tests/test_embeddings.py tests/test_semantic_search.py tests/test_analysis.py tests/test_semantic_relevance.py -v

Les trois premiers utilisent un faux modèle pour la logique.
`test_semantic_relevance.py` utilise le vrai modèle ; il est ignoré (*skipped*)
si le modèle ne peut pas être chargé.

## Limites

- Le résumé reprend des phrases du document, il ne les reformule pas.
- Les mots-clés sont des mots isolés, sans regroupement des variantes (pluriels).
- La recherche compare la requête à tous les passages : adapté à un petit corpus.
- La recherche sémantique peut se tromper. Observé sur 4 requêtes de test :
  « Utiliser des machines distantes sans les acheter » place le document sur le
  pare-feu avant celui sur le cloud (test marqué `xfail`). Les 3 autres
  requêtes placent le bon document en premier.
