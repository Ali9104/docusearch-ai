
"""Tableau de bord analytique de DocuSearch AI."""

import pandas as pd
import plotly.express as px
import streamlit as st

from backend.services import get_statistics

st.title("Tableau de bord")
st.caption("Analyse et suivi de votre bibliothèque documentaire.")

if st.button(
    "Actualiser les statistiques",
    icon=":material/refresh:",
):
    st.rerun()

try:
    stats = get_statistics()
except Exception as exc:
    st.error(f"Impossible de charger les statistiques : {exc}")
    st.stop()

total_documents = stats["total_documents"]
total_words = stats["total_words"]
total_chunks = stats["total_chunks"]
total_categories = len(stats["by_category"])

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Documents indexés",
    total_documents,
    border=True,
)

col2.metric(
    "Mots analysés",
    f"{total_words:,}".replace(",", " "),
    border=True,
)

col3.metric(
    "Passages vectorisés",
    total_chunks,
    border=True,
)

col4.metric(
    "Catégories",
    total_categories,
    border=True,
)

if total_documents == 0:
    st.info("Importez des documents pour afficher les statistiques.")
    st.stop()

st.divider()

st.markdown("### Répartition documentaire")

left, right = st.columns(2)

colors = [
    "#4F46E5",
    "#818CF8",
    "#0EA5E9",
    "#14B8A6",
    "#F59E0B",
    "#EC4899",
]

category_df = pd.DataFrame(stats["by_category"])
format_df = pd.DataFrame(stats["by_format"])

with left:

    with st.container(border=True):

        st.markdown("#### Documents par catégorie")

        fig = px.bar(
            category_df,
            x="category",
            y="count",
            color="category",
            text="count",
            color_discrete_sequence=colors,
            labels={
                "category": "Catégorie",
                "count": "Documents",
            },
        )

        fig.update_layout(
            showlegend=False,
            height=350,
            margin=dict(l=10, r=10, t=20, b=10),
        )

        fig.update_yaxes(
            rangemode="tozero",
            dtick=1,
        )

        fig.update_traces(textposition="outside")

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

with right:

    with st.container(border=True):

        st.markdown("#### Documents par format")

        format_df["format"] = (
            format_df["format"].str.upper()
        )

        fig = px.pie(
            format_df,
            names="format",
            values="count",
            hole=0.55,
            color_discrete_sequence=colors,
        )

        fig.update_traces(
            textinfo="label+percent",
        )

        fig.update_layout(
            height=350,
            margin=dict(l=10, r=10, t=20, b=10),
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

st.divider()

st.markdown("### Indicateurs d'indexation")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Mots par document",
    f"{total_words / total_documents:.1f}",
    border=True,
)

col2.metric(
    "Passages par document",
    f"{total_chunks / total_documents:.2f}",
    border=True,
)

col3.metric(
    "Dimensions des embeddings",
    384,
    border=True,
)

st.divider()

st.markdown("### Détail par catégorie")

details = category_df.copy()

details["Part (%)"] = (
    details["count"] / total_documents * 100
).round(2)

details = details.rename(
    columns={
        "category": "Catégorie",
        "count": "Documents",
    }
)

st.dataframe(
    details,
    hide_index=True,
    use_container_width=True,
)

st.download_button(
    "Exporter les statistiques (CSV)",
    data=details.to_csv(index=False).encode("utf-8-sig"),
    file_name="statistiques_docusearch.csv",
    mime="text/csv",
    icon=":material/download:",
)

st.divider()

st.success(
    "Les statistiques sont calculées dynamiquement "
    "à partir des collections MongoDB."
)

st.caption(
    "Agrégations MongoDB • Visualisation Plotly • "
    "DocuSearch AI"
)
