"""Page d'accueil."""

import streamlit as st

from frontend.components import hero

hero(
    "DocuSearch AI",
    "Plateforme intelligente de recherche et d'analyse documentaire",
)

features = [
    ("📥 Importer", "Ajoutez vos documents PDF et TXT."),
    ("🔎 Rechercher", "Recherche par mots-clés ou par le sens."),
    ("📚 Organiser", "Consultez et gérez votre bibliothèque."),
]

for column, (title, text) in zip(st.columns(len(features)), features):
    with column.container(border=True):
        st.subheader(title)
        st.write(text)
