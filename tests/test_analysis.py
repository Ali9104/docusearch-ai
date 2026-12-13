import pytest

from ai.analysis import extract_keywords, split_sentences, summarize

TEXT = (
    "La cybersécurité protège les réseaux informatiques. "
    "Les attaques informatiques visent les réseaux des entreprises. "
    "Il faisait beau hier. "
    "Un pare-feu protège les réseaux contre les attaques. "
    "La cantine ferme à midi."
)


def test_summary_is_shorter_and_faithful():
    summary = summarize(TEXT, max_sentences=2)
    kept = split_sentences(summary)
    original = split_sentences(TEXT)

    assert len(kept) == 2
    assert all(s in original for s in kept)  # rien n'est inventé
    assert kept == sorted(kept, key=original.index)  # ordre conservé
    assert "cantine" not in summary


def test_pdf_line_breaks():
    assert split_sentences("Une phrase\ncoupée.\n\nTitre") == ["Une phrase coupée.", "Titre"]


def test_french_keywords():
    keywords = extract_keywords(TEXT, top_n=5)
    assert "réseaux" in keywords
    assert not {"les", "la", "des"} & set(keywords)


def test_english_keywords():
    keywords = extract_keywords("The cloud stores the data. The cloud is scalable.")
    assert keywords[0] == "cloud"
    assert not {"the", "is"} & set(keywords)


def test_elisions():
    assert extract_keywords("L'algorithme d'apprentissage qu'il utilise") == [
        "algorithme", "apprentissage",
    ]


@pytest.mark.parametrize("empty", ["", "   ", "de la le."])
def test_no_useful_words(empty):
    assert extract_keywords(empty) == []


def test_empty_summary():
    assert summarize("") == ""


def test_invalid_inputs():
    with pytest.raises(TypeError):
        summarize(None)
    with pytest.raises(ValueError):
        summarize(TEXT, max_sentences=0)
    with pytest.raises(ValueError):
        extract_keywords(TEXT, top_n=0)
