"""Composants visuels partagés entre les pages."""

import re
from html import escape
from pathlib import Path

import streamlit as st

from engines.retrieval.text import FOLDED_STOP_WORDS, fold_accents, stem

STYLE_PATH = Path(__file__).parent / "assets" / "style.css"

# Palette cohérente pour les méthodes de recherche (graphiques et badges).
METHOD_COLORS = {
    "mongo": "#94A3B8",
    "bm25": "#0EA5E9",
    "semantic": "#14B8A6",
    "hybrid": "#818CF8",
    "adaptive": "#4F46E5",
}
CHART_COLORS = ["#4F46E5", "#0EA5E9", "#14B8A6", "#F59E0B", "#EC4899", "#818CF8", "#64748B"]

STATUS_STYLES = {
    "answered": ("Réponse étayée", "success"),
    "partial": ("Réponse partielle", "warning"),
    "insufficient": ("Preuves insuffisantes", "danger"),
}
CONFIDENCE_TONES = {"élevée": "success", "moyenne": "warning", "faible": "danger", "aucune": "neutral"}


def load_css() -> None:
    """Injecte la feuille de style de l'application."""
    css = STYLE_PATH.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def hero(title: str, subtitle: str, eyebrow: str | None = None) -> None:
    """Affiche la bannière d'en-tête (le texte est échappé)."""
    eyebrow_html = f'<span class="ds-eyebrow">{escape(eyebrow)}</span>' if eyebrow else ""
    st.markdown(
        f'<div class="ds-hero">{eyebrow_html}<h1>{escape(title)}</h1>'
        f"<p>{escape(subtitle)}</p></div>",
        unsafe_allow_html=True,
    )


def page_header(title: str, subtitle: str, eyebrow: str | None = None) -> None:
    """En-tête standard d'une page (titre Streamlit + sous-titre)."""
    if eyebrow:
        st.markdown(f'<span class="ds-eyebrow ds-eyebrow-dark">{escape(eyebrow)}</span>', unsafe_allow_html=True)
    st.title(title)
    st.caption(subtitle)


def badge(text: str, tone: str = "neutral") -> str:
    """Petite étiquette HTML (tone : neutral, primary, success, warning, danger, info)."""
    return f'<span class="ds-badge ds-badge-{tone}">{escape(str(text))}</span>'


def badges(items: list[tuple[str, str]]) -> None:
    st.markdown(" ".join(badge(text, tone) for text, tone in items), unsafe_allow_html=True)


def chips(words: list[str]) -> None:
    if words:
        st.markdown(
            '<div class="ds-chips">' + "".join(f'<span class="ds-chip">{escape(w)}</span>' for w in words) + "</div>",
            unsafe_allow_html=True,
        )


def _query_stems(query: str) -> set[str]:
    words = re.findall(r"\w+", fold_accents(query.lower()))
    return {stem(w) for w in words if w not in FOLDED_STOP_WORDS and len(w) > 1}


def highlight(text: str, query: str) -> str:
    """Échappe le texte et surligne les mots de la requête (insensible aux accents)."""
    stems = _query_stems(query)
    if not stems:
        return escape(text)

    # re.split with a capture group alternates separators (even) and words (odd).
    parts = re.split(r"(\w+)", text)
    output = []
    for index, part in enumerate(parts):
        if index % 2 and stem(fold_accents(part.lower())) in stems:
            output.append(f"<mark>{escape(part)}</mark>")
        else:
            output.append(escape(part))
    return "".join(output)


def passage_box(text: str, query: str = "", reference: str = "") -> None:
    ref = f'<div class="ds-passage-ref">{escape(reference)}</div>' if reference else ""
    st.markdown(
        f'<div class="ds-passage">{ref}{highlight(text, query)}</div>',
        unsafe_allow_html=True,
    )


def page_reference(page) -> str:
    return f"p. {page}" if page else "page non disponible"


def format_ms(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value:.0f} ms" if value >= 10 else f"{value:.1f} ms"


def empty_state(title: str, text: str, button: str | None = None, page: str | None = None) -> None:
    with st.container(border=True):
        st.markdown(f"#### {title}")
        st.caption(text)
        if button and page and st.button(button, type="primary", key=f"empty_{page}"):
            st.switch_page(page)


def coming_soon(title: str, description: str) -> None:
    """Page en attente de développement."""
    st.title(title)
    st.caption(description)
    st.info("Cette page sera développée dans une prochaine étape.")


@st.cache_data(show_spinner=False, max_entries=64)
def _rendered_page(document_id: str, page: int, highlight: str):
    from backend.services import render_source_page

    return render_source_page(document_id, page, [highlight] if highlight else [])


def source_viewer(document_id: str, page, passage: str = "", query: str = "", title: str = "") -> None:
    """Show the cited page: original PDF rendering when possible, else the text.

    The passage ``passage`` is highlighted on the rendered page so the user
    can check the citation against the original document.
    """
    from backend.services import get_document_pages

    rendered = _rendered_page(document_id, page, passage) if page else None
    if rendered:
        caption = f"{title} — page {page} du fichier original"
        if passage:
            caption += (
                " · passage surligné" if rendered["found"]
                else " · passage non localisé visuellement (mise en page du PDF)"
            )
        st.image(rendered["png"], caption=caption, width="stretch")
        return

    pages = get_document_pages(document_id)
    target = next((p for p in pages if p["page"] == page), pages[0] if pages else None)
    if target is None:
        st.caption("Texte de la page indisponible.")
        return
    text = target["text"]
    reference = f"{title} — {page_reference(target['page'])} (texte extrait)"
    match = re.search(r"\s+".join(map(re.escape, passage.split())), text) if passage.strip() else None
    if match:
        before, cited, after = text[:match.start()], match.group(0), text[match.end():]
        st.markdown(
            f'<div class="ds-passage"><div class="ds-passage-ref">{escape(reference)}</div>'
            f"{highlight(before, query)}<mark class='ds-cited'>{escape(cited)}</mark>"
            f"{highlight(after, query)}</div>",
            unsafe_allow_html=True,
        )
    else:
        passage_box(text, query, reference)
