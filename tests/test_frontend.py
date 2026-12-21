"""Tests de démarrage et de navigation de l'interface."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_app_starts_on_home_page():
    app = AppTest.from_file(APP, default_timeout=30).run()

    assert not app.exception
    assert [item.value for item in app.subheader] == [
        "🔎 Smart Search",
        "📚 Bibliothèque",
        "📊 Analytics",
    ]


@pytest.mark.parametrize(
    ("page", "title"),
    [
        ("pages/1_Importation.py", "Importation"),
        ("pages/2_Bibliotheque.py", "Bibliothèque"),
        ("pages/3_Recherche.py", "Smart Search"),
        ("pages/7_Analytics.py", "Analytics & évaluation"),
        ("pages/8_Parametres.py", "Paramètres & diagnostic"),
    ],
)
def test_navigation(page, title):
    app = AppTest.from_file(APP, default_timeout=30).run()
    app.switch_page(page).run()

    assert not app.exception
    assert app.title[0].value == title
