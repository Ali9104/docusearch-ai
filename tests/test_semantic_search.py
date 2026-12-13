import pytest

from ai.embeddings import generate_embeddings
from ai.semantic_search import cosine_similarity, rank_chunks


def make_chunks(texts):
    return [
        {"document_id": f"doc{i}", "chunk_index": 0, "text": t, "embedding": v}
        for i, (t, v) in enumerate(zip(texts, generate_embeddings(texts)))
    ]


def test_cosine_similarity():
    assert cosine_similarity([1, 0], [2, 0]) == pytest.approx(1.0)
    assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)
    assert cosine_similarity([1, 0], [-1, 0]) == pytest.approx(-1.0)
    assert cosine_similarity([0, 0], [1, 1]) == 0.0
    with pytest.raises(ValueError):
        cosine_similarity([1, 0], [1, 0, 0])


def test_ranking_top_k_and_metadata(fake_model):
    chunks = make_chunks(["le chien", "la voiture", "le chat"])
    results = rank_chunks("chat", chunks, top_k=2)

    assert len(results) == 2
    assert results[0]["document_id"] == "doc2"
    assert results[0]["score"] >= results[1]["score"]
    assert "embedding" not in results[0]
    assert "embedding" in chunks[0]  # les données d'entrée ne changent pas


def test_empty_inputs(fake_model):
    assert rank_chunks("   ", make_chunks(["chat"])) == []
    assert rank_chunks("chat", []) == []


@pytest.mark.parametrize("top_k", [0, -1, 2.5, True])
def test_invalid_top_k(fake_model, top_k):
    with pytest.raises(ValueError):
        rank_chunks("chat", make_chunks(["chat"]), top_k=top_k)


def test_missing_embedding(fake_model):
    with pytest.raises(ValueError):
        rank_chunks("chat", [{"text": "chat"}])
