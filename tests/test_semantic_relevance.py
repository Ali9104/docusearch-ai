"""Tests avec le VRAI modèle (téléchargement au premier lancement)."""

import pytest

from ai.embeddings import generate_embeddings, get_model, split_text
from ai.semantic_search import rank_chunks

DOCUMENTS = {
    "ia": "Les réseaux de neurones permettent de reconnaître des objets dans des images.",
    "securite": "Un pare-feu filtre le trafic réseau pour bloquer les intrusions.",
    "cloud": "Le cloud computing permet de louer des serveurs à la demande.",
    "medecine": "Le vaccin entraîne le système immunitaire à combattre un virus.",
}

QUERIES = [
    ("Comment une intelligence artificielle peut-elle identifier une voiture sur une photo ?", "ia"),
    ("Protéger mon ordinateur contre les pirates informatiques", "securite"),
    pytest.param(
        "Utiliser des machines distantes sans les acheter",
        "cloud",
        marks=pytest.mark.xfail(
            reason="Limite observée : le modèle classe 'securite' avant 'cloud'."
        ),
    ),
    ("How does the body learn to defend itself against a disease?", "medecine"),
]


@pytest.fixture(scope="module")
def chunks():
    try:
        get_model()
    except (ImportError, OSError) as exc:
        pytest.skip(f"Modèle indisponible : {exc}")
    texts = list(DOCUMENTS.values())
    return [
        {"document_id": key, "text": text, "embedding": vector}
        for key, text, vector in zip(DOCUMENTS, texts, generate_embeddings(texts))
    ]


def test_dimension(chunks):
    assert all(len(c["embedding"]) == 384 for c in chunks)


def test_real_chunks_fit_the_model(chunks):
    model = get_model()
    text = "L'apprentissage automatique analyse de grandes quantités de données. " * 100
    for part in split_text(text):
        assert len(model.tokenizer(part)["input_ids"]) <= model.max_seq_length


@pytest.mark.parametrize("query, expected", QUERIES)
def test_search_by_meaning(chunks, query, expected):
    assert rank_chunks(query, chunks, top_k=1)[0]["document_id"] == expected
