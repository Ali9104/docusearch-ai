"""Composants visuels partagés entre les pages."""

from html import escape
from pathlib import Path

import streamlit as st

STYLE_PATH = Path(__file__).parent / "assets" / "style.css"


def load_css() -> None:
    """Injecte la feuille de style de l'application."""
    css = STYLE_PATH.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def hero(title: str, subtitle: str) -> None:
    """Affiche la bannière d'en-tête (le texte est échappé)."""
    st.markdown(
        f'<div class="ds-hero"><h1>{escape(title)}</h1>'
        f"<p>{escape(subtitle)}</p></div>",
        unsafe_allow_html=True,
    )


def coming_soon(title: str, description: str) -> None:
    """Page en attente de développement."""
    st.title(title)
    st.caption(description)
    st.info("Cette page sera développée dans une prochaine étape.")
