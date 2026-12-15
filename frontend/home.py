
"""Page d'accueil de DocuSearch AI."""

import streamlit as st

from frontend.components import hero
from backend.services import get_statistics

hero(
    "DocuSearch AI",
    "Plateforme intelligente de recherche et d'analyse documentaire",
)

# Statistiques réelles de MongoDB
try:
    stats = get_statistics()
except Exception:
    st.error("Impossible de récupérer les statistiques.")
    st.stop()

st.markdown("### Votre espace documentaire")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Documents indexés",
    stats["total_documents"],
    border=True,
)

col2.metric(
    "Mots analysés",
    f"{stats['total_words']:,}".replace(",", " "),
    border=True,
)

col3.metric(
    "Passages vectorisés",
    stats["total_chunks"],
    border=True,
)

col4.metric(
    "Catégories",
    len(stats["by_category"]),
    border=True,
)

st.divider()

st.markdown("### Que souhaitez-vous faire ?")

features = [
    (
        "📥 Importer",
        "Ajoutez vos documents PDF et TXT. "
        "Le contenu est automatiquement extrait, analysé et indexé.",
        "Importer des documents",
        "pages/1_Importation.py",
    ),
    (
        "🔎 Rechercher",
        "Retrouvez vos documents grâce aux mots-clés "
        "ou à la compréhension sémantique.",
        "Lancer une recherche",
        "pages/3_Recherche.py",
    ),
    (
        "📚 Organiser",
        "Consultez vos documents, leurs résumés "
        "et leurs mots-clés.",
        "Ouvrir la bibliothèque",
        "pages/2_Bibliotheque.py",
    ),
]

for column, (title, text, button, page) in zip(
    st.columns(3), features
):
    with column.container(border=True):
        st.subheader(title)
        st.write(text)

        if st.button(
            button,
            key=page,
            use_container_width=True,
        ):
            st.switch_page(page)

st.divider()

st.markdown("### Comment fonctionne DocuSearch AI ?")

steps = [
    ("01 — Importation", "Documents PDF et TXT"),
    ("02 — Analyse", "Extraction, résumé et mots-clés"),
    ("03 — Indexation", "MongoDB et embeddings"),
    ("04 — Recherche", "Mots-clés et similarité sémantique"),
]

for column, (title, description) in zip(
    st.columns(4), steps
):
    with column.container(border=True):
        st.markdown(f"**{title}**")
        st.caption(description)

st.info(
    "DocuSearch AI utilise un modèle multilingue préentraîné "
    "pour comprendre le sens des documents. "
    "Le traitement IA est effectué localement, sans API externe.",
    icon="💡",
)

st.caption(
    "Projet académique NoSQL — Groupe 5 | "
    "Master Big Data & Intelligence Artificielle"
)
