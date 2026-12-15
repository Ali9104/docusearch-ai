"""Point d'entrée de DocuSearch AI : configuration et navigation."""

import streamlit as st

from frontend.components import load_css

st.set_page_config(page_title="DocuSearch AI", page_icon="📄", layout="wide")
load_css()

navigation = st.navigation(
    [
        st.Page("frontend/home.py", title="Accueil", icon="🏠", default=True),
        st.Page("pages/4_Statistiques.py", title="Tableau de bord", icon="📊"),
        st.Page("pages/1_Importation.py", title="Importation", icon="📥"),
        st.Page("pages/3_Recherche.py", title="Recherche", icon="🔎"),
        st.Page("pages/2_Bibliotheque.py", title="Bibliothèque", icon="📚"),
    ]
)

st.sidebar.markdown("### 📄 DocuSearch AI")
navigation.run()
