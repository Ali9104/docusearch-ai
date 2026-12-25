"""Découpage des textes et génération des embeddings.

Deux moteurs d'inférence produisent les mêmes vecteurs (même modèle) :

* ``sentence-transformers`` (PyTorch) — moteur historique du projet ;
* ``fastembed`` (ONNX Runtime) — repli léger, utile lorsque PyTorch est
  indisponible (par exemple bloqué par une stratégie de sécurité Windows).

Le choix est automatique (``EMBEDDING_BACKEND=auto``) ou forcé
(``sentence-transformers`` / ``fastembed``).
"""

import logging
import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_OVERLAP = 20
# Longueur maximale utilisée par sentence-transformers pour ce modèle.
DEFAULT_MAX_SEQ_LENGTH = 128

logger = logging.getLogger(__name__)

# ONNX exports used by fastembed (Hugging Face repository → local folder).
LOCAL_ONNX_DIRS = {
    DEFAULT_MODEL: "paraphrase-multilingual-MiniLM-L12-v2-onnx-Q",
}


class _FastEmbedTokenizer:
    """Expose ``tokenize()`` comme les tokenizers Hugging Face."""

    def __init__(self, tokenizer):
        self._tokenizer = tokenizer

    def tokenize(self, text: str) -> list[str]:
        return self._tokenizer.encode(text, add_special_tokens=False).tokens

    def __call__(self, text: str) -> dict:
        """Hugging Face style call: ids including the special tokens."""
        # fastembed enables padding on its tokenizer; count real tokens only.
        encoding = self._tokenizer.encode(text, add_special_tokens=True)
        ids = [i for i, mask in zip(encoding.ids, encoding.attention_mask) if mask]
        return {"input_ids": ids}


class FastEmbedModel:
    """Adaptateur fastembed offrant l'interface utilisée par le projet."""

    backend = "fastembed"

    def __init__(self, name: str):
        # Hugging Face's Xet transfer can stall on some Windows networks.
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        from fastembed import TextEmbedding

        self.name = name
        cache_dir = Path(os.getenv("EMBEDDING_CACHE_DIR") or (
            Path(__file__).resolve().parent.parent / ".models"
        ))
        # A manually downloaded copy (see README) avoids a slow first download.
        local = cache_dir / LOCAL_ONNX_DIRS.get(name, "")
        kwargs = {}
        if name in LOCAL_ONNX_DIRS and (local / "model_optimized.onnx").exists():
            kwargs["specific_model_path"] = str(local)
        self._model = TextEmbedding(name, cache_dir=str(cache_dir), **kwargs)
        self.max_seq_length = DEFAULT_MAX_SEQ_LENGTH
        self.tokenizer = _FastEmbedTokenizer(self._model.model.tokenizer)

    def encode(self, texts, normalize_embeddings=True, **_kwargs):
        vectors = np.asarray(list(self._model.embed(list(texts))), dtype=np.float32)
        if normalize_embeddings and vectors.size:
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = vectors / np.where(norms == 0, 1.0, norms)
        return vectors


def _load_sentence_transformers(name: str):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(name, device="cpu")
    model.backend = "sentence-transformers"
    model.name = name
    return model


@lru_cache(maxsize=1)
def get_model():
    """Charge le modèle une seule fois, au premier appel."""
    # "or" : la variable peut exister dans .env tout en étant vide.
    name = os.getenv("EMBEDDING_MODEL") or DEFAULT_MODEL
    backend = (os.getenv("EMBEDDING_BACKEND") or "auto").strip().lower()

    if backend == "fastembed":
        return FastEmbedModel(name)
    if backend == "sentence-transformers":
        return _load_sentence_transformers(name)

    try:
        return _load_sentence_transformers(name)
    except (ImportError, OSError) as exc:
        # PyTorch absent ou DLL bloquée : on bascule sur ONNX Runtime.
        logger.warning("sentence-transformers indisponible (%s) : repli sur fastembed.", exc)
        return FastEmbedModel(name)


def configured_backend() -> str:
    """Backend that will be (or has been) used, without loading the model."""
    if get_model.cache_info().currsize:
        return getattr(get_model(), "backend", "inconnu")
    backend = (os.getenv("EMBEDDING_BACKEND") or "auto").strip().lower()
    if backend != "auto":
        return backend
    import importlib.util
    return "auto (sentence-transformers → fastembed)" if importlib.util.find_spec("sentence_transformers") else "fastembed"


def get_model_info(load: bool = True) -> dict:
    """Décrit le modèle (affiché dans l'interface)."""
    if not load and not get_model.cache_info().currsize:
        return {
            "name": os.getenv("EMBEDDING_MODEL") or DEFAULT_MODEL,
            "backend": configured_backend(),
            "max_seq_length": None,
            "loaded": False,
        }
    model = get_model()
    return {
        "name": getattr(model, "name", os.getenv("EMBEDDING_MODEL") or DEFAULT_MODEL),
        "backend": getattr(model, "backend", "inconnu"),
        "max_seq_length": int(model.max_seq_length),
        "loaded": True,
    }


def clean_text(text: str) -> str:
    """Remplace les suites d'espaces et de retours à la ligne par un espace."""
    if not isinstance(text, str):
        raise TypeError("Le texte doit être une chaîne de caractères.")
    text = text.replace("\x00", " ").replace("­", "")
    return re.sub(r"\s+", " ", text).strip()


HEADING_MAX_WORDS = 8


def _is_heading(line: str, next_line: str) -> bool:
    """Ligne courte sans ponctuation finale suivie d'une ligne en majuscule.

    Les titres de PDF (« Principes », « Fiche pédagogique | NoSQL ») ne doivent
    pas être collés à la phrase suivante. Une ligne coupée au milieu d'une
    phrase est en général longue et la suivante commence en minuscule.
    """
    if not line or line[-1] in ".!?;:,-–(" or len(line.split()) > HEADING_MAX_WORDS:
        return False
    first = next_line[:1]
    return bool(first) and (first.isupper() or first.isdigit())


def normalize_layout(text: str) -> str:
    """Normalise les espaces en ne gardant que les retours à la ligne utiles.

    Les lignes coupées au milieu d'une phrase sont recollées ; un retour à la
    ligne est conservé à la fin d'un paragraphe et après un titre, afin que les
    phrases ne débordent jamais d'un bloc à l'autre.
    """
    if not isinstance(text, str):
        raise TypeError("Le texte doit être une chaîne de caractères.")
    text = text.replace("\x00", " ").replace("\u00ad", "").replace("\r\n", "\n")
    blocks = []
    for paragraph in re.split(r"\n\s*\n", text):
        lines = [re.sub(r"\s+", " ", line).strip() for line in paragraph.split("\n")]
        lines = [line for line in lines if line]
        current = []
        for index, line in enumerate(lines):
            current.append(line)
            following = lines[index + 1] if index + 1 < len(lines) else ""
            if following and _is_heading(line, following):
                blocks.append(" ".join(current))
                current = []
        if current:
            blocks.append(" ".join(current))
    return "\n".join(blocks)


def _count_tokens(tokenizer, word: str) -> int:
    return len(tokenizer.tokenize(word))


def _split_long_word(tokenizer, word: str, max_tokens: int) -> list[str]:
    """Coupe en deux un mot trop long (URL, texte sans espaces...)."""
    if len(word) <= 1 or _count_tokens(tokenizer, word) <= max_tokens:
        return [word]
    middle = len(word) // 2
    return (
        _split_long_word(tokenizer, word[:middle], max_tokens)
        + _split_long_word(tokenizer, word[middle:], max_tokens)
    )


def split_text(
    text: str,
    max_tokens: int | None = None,
    overlap: int | None = None,
) -> list[str]:
    """Découpe un texte en passages qui tiennent dans la limite du modèle.

    Args:
        text: texte brut du document.
        max_tokens: taille maximale d'un passage (par défaut : limite du modèle).
        overlap: nombre maximal de tokens repris du passage précédent
            (par défaut : 20, moins pour de très petits passages).

    Returns:
        La liste des passages, vide si le texte est vide.
    """
    # Les fins de paragraphe et de titre restent des retours à la ligne
    # (collés aux mots), pour que les phrases restent délimitées.
    text = normalize_layout(text)
    if not text.strip():
        return []

    model = get_model()
    # 2 tokens sont réservés au début et à la fin de chaque séquence.
    limit = model.max_seq_length - 2
    max_tokens = limit if max_tokens is None else min(max_tokens, limit)

    if max_tokens < 1:
        raise ValueError("max_tokens doit être strictement positif.")
    if overlap is None:
        overlap = min(DEFAULT_OVERLAP, max_tokens // 5)
    if not 0 <= overlap < max_tokens:
        raise ValueError("overlap doit être compris entre 0 et max_tokens - 1.")

    tokenizer = model.tokenizer
    words = [
        piece
        for word in text.replace("\n", "\n ").split(" ")
        if word
        for piece in _split_long_word(tokenizer, word, max_tokens)
    ]
    sizes = [_count_tokens(tokenizer, word) for word in words]

    chunks = []
    start = 0
    covered = 0  # nombre de mots déjà placés dans un passage
    while covered < len(words):
        end, total = start, 0
        while end < len(words) and total + sizes[end] <= max_tokens:
            total += sizes[end]
            end += 1

        # Le chevauchement ne doit pas empêcher d'avancer.
        if end <= covered:
            start = covered
            continue

        # Si possible, on coupe à la fin d'une phrase (2e moitié du passage).
        if end < len(words):
            lowest = max(covered, start + (end - start) // 2)
            for index in range(end - 1, lowest - 1, -1):
                if words[index].endswith((".", "!", "?")):
                    end = index + 1
                    break

        chunks.append(" ".join(words[start:end]).replace("\n ", "\n").strip())
        covered = end

        # Le passage suivant reprend les derniers mots de celui-ci.
        next_start, repeated = end, 0
        while next_start - 1 > start and repeated + sizes[next_start - 1] <= overlap:
            next_start -= 1
            repeated += sizes[next_start]
        start = next_start

    return chunks


def generate_embeddings(texts: list[str]) -> list[list[float]]:
    """Transforme des textes en vecteurs (listes de float, pour MongoDB).

    Un texte plus long que la limite du modèle est tronqué :
    utilisez split_text() pour les documents.
    """
    if not isinstance(texts, list):
        raise TypeError("texts doit être une liste de chaînes.")
    if any(not isinstance(t, str) or not t.strip() for t in texts):
        raise ValueError("Chaque texte doit être une chaîne non vide.")
    if not texts:
        return []

    vectors = get_model().encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return vectors.tolist()
