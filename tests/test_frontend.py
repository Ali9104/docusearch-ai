"""Tests de démarrage et de navigation de l'interface."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_app_starts_on_home_page():
    app = AppTest.from_file(APP, default_timeout=30).run()

    assert not app.exception
    assert [item.value for item in app.subheader] == [
        "📥 Importer",
        "🔎 Rechercher",
        "📚 Organiser",
    ]


@pytest.mark.parametrize(
    ("page", "title"),
    [
        ("pages/4_Statistiques.py", "Tableau de bord"),
        ("pages/1_Importation.py", "Importation"),
        ("pages/3_Recherche.py", "Recherche"),
        ("pages/2_Bibliotheque.py", "Bibliothèque"),
    ],
)
def test_navigation(page, title):
    app = AppTest.from_file(APP, default_timeout=30).run()
    app.switch_page(page).run()

    assert not app.exception
    assert app.title[0].value == title
