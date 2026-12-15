# Interface Streamlit

## Prérequis

Python 3.11 et Git.

## Installation (Windows PowerShell)

    py -3.11 -m venv .venv
    .\.venv\Scripts\python -m pip install streamlit pandas plotly pytest

## Installation (Linux / macOS)

    python3.11 -m venv .venv
    .venv/bin/python -m pip install streamlit pandas plotly pytest

`requirements.txt` contient les dépendances du projet complet (IA, MongoDB).

## Démarrage

Depuis la racine du dépôt :

    .\.venv\Scripts\python -m streamlit run app.py

## Tests

    .\.venv\Scripts\python -m pytest tests/test_frontend.py

## Organisation

| Fichier | Rôle |
| --- | --- |
| `app.py` | Configuration et navigation |
| `pages/` | Une page par fonctionnalité |
| `frontend/home.py` | Page d'accueil |
| `frontend/components.py` | Composants partagés |
| `frontend/assets/style.css` | Styles personnalisés |
| `.streamlit/config.toml` | Thème (couleurs, police) |
| `tests/test_frontend.py` | Tests de l'interface |
