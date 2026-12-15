
"""Point d'entrée de DocuSearch AI."""

import streamlit as st

from backend.services import initialize_application
from frontend.components import load_css


st.set_page_config(
    page_title="DocuSearch AI",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_css()


@st.cache_resource(show_spinner=False)
def initialize_backend():
    """Initialise MongoDB une seule fois par processus."""
    initialize_application()
    return True


try:
    initialize_backend()
except Exception as exc:
    st.error("Impossible de se connecter à MongoDB.")
    st.info("Vérifiez que Docker et le conteneur MongoDB sont démarrés.")

    with st.expander("Détails techniques"):
        st.code(str(exc))

    if st.button("Réessayer"):
        st.rerun()

    st.stop()


navigation = st.navigation(
    [
        st.Page(
            "frontend/home.py",
            title="Accueil",
            icon=":material/home:",
            default=True,
        ),
        st.Page(
            "pages/4_Statistiques.py",
            title="Tableau de bord",
            icon=":material/dashboard:",
        ),
        st.Page(
            "pages/1_Importation.py",
            title="Importation",
            icon=":material/upload_file:",
        ),
        st.Page(
            "pages/3_Recherche.py",
            title="Recherche",
            icon=":material/search:",
        ),
        st.Page(
            "pages/2_Bibliotheque.py",
            title="Bibliothèque",
            icon=":material/folder_open:",
        ),
    ]
)

with st.sidebar:
    st.markdown("## 📄 DocuSearch AI")
    st.caption("Recherche documentaire intelligente")

    st.divider()

    st.success("MongoDB initialisé")

    st.caption("Technologies")
    st.markdown(
        "- MongoDB\n"
        "- Sentence Transformers\n"
        "- Streamlit\n"
        "- Python"
    )

    st.divider()

    st.caption("Master Big Data & Intelligence Artificielle")
    st.caption("Projet NoSQL — Groupe 5")
    st.caption("2026–2027")

navigation.run()
