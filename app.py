"""Point d'entrée de DocuSearch AI."""

import streamlit as st

from backend.database import storage_description
from backend.services import get_system_info, initialize_application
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
    st.error("Impossible d'initialiser le stockage des documents.")
    st.info(
        "Avec STORAGE_BACKEND=mongodb, vérifiez que MongoDB est démarré (docker compose up -d). "
        "Avec STORAGE_BACKEND=auto (par défaut), le stockage local intégré est utilisé "
        "lorsque MongoDB est absent."
    )

    with st.expander("Détails techniques"):
        st.code(str(exc))

    if st.button("Réessayer"):
        st.rerun()

    st.stop()


navigation = st.navigation(
    {
        "Accueil": [
            st.Page("frontend/home.py", title="Tableau de bord", icon=":material/dashboard:", default=True),
        ],
        "Documents": [
            st.Page("pages/1_Importation.py", title="Importation", icon=":material/upload_file:"),
            st.Page("pages/2_Bibliotheque.py", title="Bibliothèque", icon=":material/folder_open:"),
        ],
        "Recherche": [
            st.Page("pages/3_Recherche.py", title="Smart Search", icon=":material/manage_search:"),
        ],
        "Analyse": [
            st.Page("pages/7_Analytics.py", title="Analytics & évaluation", icon=":material/monitoring:"),
            st.Page("pages/8_Parametres.py", title="Paramètres & diagnostic", icon=":material/settings:"),
        ],
    }
)

with st.sidebar:
    st.markdown("## 📄 DocuSearch AI")
    st.caption("Gestion documentaire et recherche hybride adaptative")

    st.divider()

    info = get_system_info(load_model=False)
    storage = storage_description()
    st.markdown(
        '<div class="ds-status">'
        f"{'🟢' if storage['mode'] == 'mongodb' else '🟦'} {storage['label']}<br>"
        f"🧠 Embeddings : {info['embedding']['backend']}<br>"
        f"📑 PDF : {info['pdf_engine']}"
        "</div>",
        unsafe_allow_html=True,
    )

    st.divider()

    st.caption("Master Big Data & Intelligence Artificielle")
    st.caption("Projet NoSQL — Groupe 5 · 2026–2027")

navigation.run()
