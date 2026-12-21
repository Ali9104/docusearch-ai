"""Paramètres et diagnostic de la plateforme (aucun secret n'est affiché)."""

import streamlit as st

from backend.database import storage_description
from backend.services import (
    INDEX_VERSION,
    count_documents_to_reindex,
    get_statistics,
    get_system_info,
)
from engines.retrieval.index import get_index
from frontend.components import badge, format_ms, page_header

page_header(
    "Paramètres & diagnostic",
    "Configuration active, état du stockage, du modèle d'embeddings et de l'index. "
    "Les réglages se modifient dans le fichier .env puis en relançant l'application.",
    eyebrow="Système",
)

stats = get_statistics()
storage = storage_description()

# ---------------------------------------------------------------- storage
with st.container(border=True):
    st.markdown("#### 🗄️ Stockage")
    tone = "success" if storage["mode"] == "mongodb" else "info"
    st.markdown(badge(storage["label"], tone) + badge(f"{stats['total_documents']} documents", "neutral")
                + badge(f"{stats['total_chunks']} passages", "neutral"), unsafe_allow_html=True)
    if storage["mode"] == "embedded":
        st.write(
            "Aucun serveur MongoDB n'a répondu au démarrage : les données sont conservées dans le "
            f"stockage local intégré (`{storage['location']}`), au format BSON de MongoDB."
        )
        st.caption(
            "Pour utiliser MongoDB : `docker compose up -d`, puis relancez l'application "
            "(`STORAGE_BACKEND=auto` ou `mongodb` dans `.env`). Les fichiers `.bson` du stockage local "
            "peuvent être restaurés dans MongoDB avec `mongorestore`."
        )
    else:
        st.write("Connecté au serveur MongoDB configuré par `MONGO_URI`.")
    st.code(
        "STORAGE_BACKEND=auto   # auto | mongodb | embedded\n"
        "MONGO_URI=mongodb://127.0.0.1:27017\nMONGO_DB_NAME=docusearch\n"
        "# LOCAL_DATA_DIR=./data/local_db",
        language="bash",
    )

# ---------------------------------------------------------------- embeddings
with st.container(border=True):
    st.markdown("#### 🧠 Embeddings et extraction")
    system = get_system_info(load_model=False)
    model = system["embedding"]
    st.markdown(
        badge(model["name"].split("/")[-1], "primary") + badge(model["backend"], "neutral")
        + badge(f"PDF : {system['pdf_engine']}", "neutral"),
        unsafe_allow_html=True,
    )
    st.caption("Modèle multilingue (français/anglais), 384 dimensions, exécuté localement.")
    if st.button("Charger le modèle et vérifier", icon=":material/memory:"):
        with st.spinner("Chargement du modèle…"):
            loaded = get_system_info(load_model=True)["embedding"]
        if loaded.get("loaded"):
            st.success(f"Modèle prêt ({loaded['backend']}, {loaded['max_seq_length']} tokens par passage).")
        else:
            st.error(f"Modèle indisponible : {loaded['backend']}")

# ---------------------------------------------------------------- index
with st.container(border=True):
    st.markdown("#### 🔎 Index de recherche")
    outdated = count_documents_to_reindex()
    cols = st.columns(4)
    cols[0].metric("Version du découpage", INDEX_VERSION)
    cols[1].metric("Documents à ré-indexer", outdated)
    if st.button("Reconstruire l'index en mémoire", icon=":material/refresh:"):
        index = get_index(force=True)
        st.session_state["index_build"] = (index.size, index.build_ms)
    built = st.session_state.get("index_build")
    if built:
        cols[2].metric("Passages indexés", built[0])
        cols[3].metric("Temps de construction", format_ms(built[1]))
    if outdated:
        st.warning("Des documents utilisent un ancien découpage : ré-indexez-les depuis la page Importation.")
    st.caption(
        "BM25 : k1 = 1,5 ; b = 0,75 · Fusion RRF : k = 60 · Hybride adaptative : poids BM25 = 2λ, "
        "sémantique = 2(1 − λ), λ ∈ [0,15 ; 0,85] selon le profil de la requête. "
        "L'index est reconstruit automatiquement après chaque import, suppression ou ré-indexation."
    )
