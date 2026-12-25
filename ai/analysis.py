"""Résumé extractif et extraction de mots-clés (TF-IDF), sans API externe."""

import re

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from ai.embeddings import normalize_layout

FRENCH_STOP_WORDS = """
afin ai ainsi alors après assez au aucun aucune aujourd aussi autre autres aux
avaient avait avant avec avez avoir avons ayant beaucoup bien car ce cela
celle celles celui cependant certain certaine certains ces cet cette ceux chaque
chez ci comme comment contre dans de depuis des deux devrait dire dit divers doit
doivent donc dont du durant elle elles en encore enfin entre environ es est et
étaient était étant été être eu eux fait faire fois font furent grâce hors hui
ici il ils je jusqu la là le les leur leurs lors lorsqu lorsque lui ma mais
malgré me même mêmes mes mettre mis moi moins mon ne ni non nos notre nous on
ont ou où par parce pas pendant permet permettent permettre peu peut peuvent
plus plusieurs plutôt pour pourquoi pouvoir pris puis puisqu qu quand que quel
quelle quelles quels qui quoi sa sans sauf se sera serait seront ses si sien
soit son sont sous souvent suis suivant sur ta tandis te tel telle telles tels
tes toi ton toujours tous tout toute toutes très trop tu un une utilise utiliser
vers via voici voilà vont vos votre vous vu
""".split()

STOP_WORDS = sorted(ENGLISH_STOP_WORDS.union(FRENCH_STOP_WORDS))

# Mots d'au moins 2 caractères contenant au moins une lettre (garde "IA", "5G").
TOKEN_PATTERN = r"(?u)\b(?=\w*[^\W\d_])\w{2,}\b"


def split_sentences(text: str) -> list[str]:
    """Découpe un texte en phrases.

    Un simple retour à la ligne (fréquent dans les PDF) ne coupe pas la
    phrase ; une fin de paragraphe ou de titre la coupe (voir normalize_layout).
    """
    if not isinstance(text, str):
        raise TypeError("Le texte doit être une chaîne de caractères.")
    sentences = []
    for line in normalize_layout(text).split("\n"):
        for sentence in re.split(r"(?<=[.!?])\s+", line):
            if sentence:
                sentences.append(sentence)
    return sentences


def _tfidf(sentences: list[str]):
    """Matrice TF-IDF des phrases, ou None s'il n'y a aucun mot utile."""
    vectorizer = TfidfVectorizer(stop_words=STOP_WORDS, token_pattern=TOKEN_PATTERN)
    try:
        matrix = vectorizer.fit_transform(sentences)
    except ValueError:  # vocabulaire vide
        return None, []
    return matrix, vectorizer.get_feature_names_out()


def summarize(text: str, max_sentences: int = 3) -> str:
    """Résumé extractif : les phrases les plus centrales, dans l'ordre d'origine."""
    if isinstance(max_sentences, bool) or not isinstance(max_sentences, int):
        raise ValueError("max_sentences doit être un entier.")
    if max_sentences < 1:
        raise ValueError("max_sentences doit être strictement positif.")

    sentences = split_sentences(text)
    if len(sentences) <= max_sentences:
        return " ".join(sentences)

    matrix, _ = _tfidf(sentences)
    if matrix is None:
        return " ".join(sentences[:max_sentences])

    # Score = proximité de la phrase avec le "centre" du document.
    centroid = np.asarray(matrix.mean(axis=0)).ravel()
    scores = matrix @ centroid
    best = np.argsort(-scores, kind="stable")[:max_sentences]
    return " ".join(sentences[i] for i in sorted(best))


def extract_keywords(text: str, top_n: int = 10) -> list[str]:
    """Retourne les top_n mots les plus représentatifs du texte."""
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
        raise ValueError("top_n doit être un entier strictement positif.")

    sentences = split_sentences(text)
    if not sentences:
        return []

    matrix, words = _tfidf(sentences)
    if matrix is None:
        return []

    scores = np.asarray(matrix.sum(axis=0)).ravel()
    best = np.argsort(-scores, kind="stable")[:top_n]
    return [str(words[i]) for i in best]
