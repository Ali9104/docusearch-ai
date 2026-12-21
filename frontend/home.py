"""Tableau de bord de DocuSearch AI."""

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from backend.services import (
    count_documents_to_reindex,
    get_activity,
    get_statistics,
    get_system_info,
    import_folder,
    list_documents,
)
from backend.database import storage_description
from evaluation.runner import load_latest
from frontend.components import CHART_COLORS, badge, hero

DATASET = Path(__file__).resolve().parent.parent / "dataset"

hero(
    "DocuSearch AI",
    "Importez, organisez et retrouvez l'information de vos documents PDF et TXT : "
    "recherche hybride adaptative, résumé et mots-clés automatiques, références de page.",
    eyebrow="Plateforme d'intelligence documentaire",
)

try:
    stats = get_statistics()
except Exception as exc:
    st.error(f"Impossible de récupérer les statistiques : {exc}")
    st.stop()

# ---------------------------------------------------------------- KPIs
cols = st.columns(5)
cols[0].metric("Documents indexés", stats["total_documents"], border=True)
cols[1].metric("Pages", stats.get("total_pages", 0), border=True)
cols[2].metric("Passages vectorisés", stats["total_chunks"], border=True)
cols[3].metric("Mots analysés", f"{stats['total_words']:,}".replace(",", " "), border=True)
cols[4].metric("Catégories", len(stats["by_category"]), border=True)

# ---------------------------------------------------------------- Empty state
if stats["total_documents"] == 0:
    with st.container(border=True):
        st.markdown("#### Votre bibliothèque est vide")
        st.caption(
            "Importez vos propres PDF/TXT, ou chargez le corpus fourni avec le projet "
            f"(dossier `dataset/`, {sum(1 for p in DATASET.rglob('*') if p.suffix in ('.pdf', '.txt'))} fichiers)."
        )
        left, right = st.columns(2)
        if left.button("Importer le corpus du projet", type="primary", width="stretch"):
            bar = st.progress(0.0)
            report = import_folder(DATASET, progress=lambda i, n, name: bar.progress(i / n, text=name))
            st.success(f"{report['imported']} document(s) importé(s), {report['duplicates']} doublon(s).")
            for error in report["errors"]:
                st.error(error)
            st.rerun()
        if right.button("Importer mes documents", width="stretch"):
            st.switch_page("pages/1_Importation.py")

# ---------------------------------------------------------------- Capabilities
st.markdown("### Fonctionnalités")

features = [
    ("🔎 Smart Search",
     "BM25, embeddings multilingues, fusion RRF et pondération adaptative selon la requête.",
     "Rechercher", "pages/3_Recherche.py"),
    ("📚 Bibliothèque",
     "Consultez chaque document : résumé, mots-clés, pages, passages et fichier original.",
     "Parcourir", "pages/2_Bibliotheque.py"),
    ("📊 Analytics",
     "Statistiques de la collection et comparaison mesurée des méthodes de recherche.",
     "Analyser", "pages/7_Analytics.py"),
]

for column, (title, text, button, page) in zip(st.columns(3), features):
    with column.container(border=True):
        st.subheader(title)
        st.write(text)
        if st.button(button, key=page, width="stretch", type="primary"):
            st.switch_page(page)

if stats["total_documents"] == 0:
    st.stop()

# ---------------------------------------------------------------- Collection
st.markdown("### Votre collection")
left, right = st.columns([3, 2])

with left.container(border=True):
    st.markdown("**Documents par catégorie**")
    df = pd.DataFrame(stats["by_category"])
    fig = px.bar(df, x="count", y="category", orientation="h", text="count",
                 color_discrete_sequence=[CHART_COLORS[0]],
                 labels={"count": "Documents", "category": ""})
    fig.update_layout(height=300, margin=dict(l=0, r=10, t=10, b=0), yaxis={"categoryorder": "total ascending"})
    fig.update_xaxes(dtick=1)
    st.plotly_chart(fig, width="stretch")

with right.container(border=True):
    st.markdown("**Langues et formats**")
    lang = pd.DataFrame(stats.get("by_language") or [])
    if not lang.empty:
        lang["language"] = lang["language"].map({"fr": "Français", "en": "Anglais"}).fillna("Indéterminée")
        fig = px.pie(lang, names="language", values="count", hole=0.6, color_discrete_sequence=CHART_COLORS)
        fig.update_layout(height=220, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h"))
        st.plotly_chart(fig, width="stretch")
    st.markdown(" ".join(
        badge(f"{item['format'].upper()} · {item['count']}", "primary") for item in stats["by_format"]
    ), unsafe_allow_html=True)

# ---------------------------------------------------------------- Recent + status
left, right = st.columns([3, 2])

with left.container(border=True):
    st.markdown("**Derniers documents importés**")
    recent = list_documents(limit=6)
    st.dataframe(
        [{
            "Titre": d["title"],
            "Catégorie": d["category"],
            "Pages": (d.get("metadata") or {}).get("page_count", "—"),
            "Langue": (d.get("metadata") or {}).get("language", "—"),
            "Mots": d["word_count"],
        } for d in recent],
        hide_index=True, width="stretch",
    )

with right.container(border=True):
    st.markdown("**État de la plateforme**")
    info = get_system_info(load_model=False)
    st.markdown(
        f"{badge(storage_description()['label'], 'success')} {badge(info['pdf_engine'], 'info')} "
        f"{badge(info['embedding']['backend'], 'info')}",
        unsafe_allow_html=True,
    )
    outdated = count_documents_to_reindex()
    if outdated:
        st.warning(f"{outdated} document(s) indexé(s) avec un ancien découpage : ré-indexez-les depuis la page Importation.")

    searches = get_activity("search", limit=500)
    c1, c2 = st.columns(2)
    c1.metric("Recherches", len(searches))
    c2.metric("Formats", len(stats["by_format"]))

    latest = load_latest("search")
    if latest:
        adaptive = latest["methods"].get("adaptive", {}).get("overall", {})
        mongo = latest["methods"].get("mongo", {}).get("overall", {})
        if adaptive and mongo:
            st.caption(
                f"Dernière évaluation : nDCG@10 adaptative {adaptive['ndcg@10']:.3f} "
                f"vs recherche classique {mongo['ndcg@10']:.3f}."
            )
