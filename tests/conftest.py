"""Faux modèle pour tester la logique sans télécharger le vrai."""

import os
import tempfile

import numpy as np
import pytest

# The embedded store (used when no MongoDB server answers) must never write
# test databases into the project folder.
os.environ.setdefault("LOCAL_DATA_DIR", tempfile.mkdtemp(prefix="docusearch_tests_"))

from ai import embeddings


class FakeTokenizer:
    def tokenize(self, text):
        # 1 token par tranche de 6 caractères et par mot.
        return [w[i:i + 6] for w in text.split() for i in range(0, len(w), 6)]


class FakeModel:
    max_seq_length = 22  # soit 20 tokens utiles
    tokenizer = FakeTokenizer()
    vocabulary = ["chat", "chien", "voiture"]

    def encode(self, texts, **kwargs):
        rows = []
        for text in texts:
            row = np.array(
                [text.lower().count(w) for w in self.vocabulary] + [0.1],
                dtype=np.float32,
            )
            rows.append(row / np.linalg.norm(row))
        return np.array(rows)


@pytest.fixture
def fake_model(monkeypatch):
    model = FakeModel()
    monkeypatch.setattr(embeddings, "get_model", lambda: model)
    return model
