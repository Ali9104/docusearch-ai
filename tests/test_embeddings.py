import math

import pytest

from ai.embeddings import generate_embeddings, split_text

WORDS = [f"m{i}" for i in range(100)]


def test_empty_text(fake_model):
    assert split_text("") == []
    assert split_text("  \n\t ") == []
    assert generate_embeddings([]) == []


def test_short_text_is_one_cleaned_chunk(fake_model):
    assert split_text("Un   chat\n noir.") == ["Un chat noir."]


def test_chunks_respect_limit_and_keep_all_words(fake_model):
    chunks = split_text(" ".join(WORDS), overlap=5)
    assert len(chunks) > 1
    assert all(len(fake_model.tokenizer.tokenize(c)) <= 20 for c in chunks)
    seen = [w for c in chunks for w in c.split()]
    assert list(dict.fromkeys(seen)) == WORDS


def test_chunks_overlap(fake_model):
    chunks = split_text(" ".join(WORDS), overlap=5)
    for previous, current in zip(chunks, chunks[1:]):
        assert previous.split()[-5:] == current.split()[:5]


def test_cut_at_end_of_sentence(fake_model):
    text = "a " * 14 + "fin. " + "b " * 14
    assert split_text(text, overlap=0)[0].endswith("fin.")


def test_very_long_word(fake_model):
    chunks = split_text("x" * 500)
    assert "".join(chunks).replace(" ", "") == "x" * 500
    assert all(len(fake_model.tokenizer.tokenize(c)) <= 20 for c in chunks)


def test_vectors_are_lists_of_finite_floats(fake_model):
    vectors = generate_embeddings(["un chat", "un chien"])
    assert len(vectors) == 2
    for vector in vectors:
        assert isinstance(vector, list)
        assert all(type(v) is float and math.isfinite(v) for v in vector)


@pytest.mark.parametrize("bad", ["texte", None])
def test_texts_must_be_a_list(fake_model, bad):
    with pytest.raises(TypeError):
        generate_embeddings(bad)


@pytest.mark.parametrize("bad", [[""], [3], ["ok", "  "]])
def test_invalid_items(fake_model, bad):
    with pytest.raises(ValueError):
        generate_embeddings(bad)


def test_invalid_parameters(fake_model):
    with pytest.raises(TypeError):
        split_text(None)
    with pytest.raises(ValueError):
        split_text("abc", max_tokens=10, overlap=10)
