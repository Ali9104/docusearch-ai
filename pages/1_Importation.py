
"""Page d'importation documentaire."""

import streamlit as st

from pathlib import Path

from backend.services import (
    INDEX_VERSION,
    count_documents_to_reindex,
    get_statistics,
    import_document,
    import_folder,
    reindex_documents,
)
from backend.repository import DuplicateDocumentError
from backend.config import MAX_FILE_SIZE
from frontend.components import page_header

DATASET = Path(__file__).resolve().parent.parent / "dataset"

page_header(
    "Importation",
    "Enrichissez votre bibliothèque : extraction page par page, découpage, embeddings et indexation.",
    eyebrow="Documents",
)

# Catégories disponibles
default_categories = {
    "NoSQL",
    "IA",
    "Cloud",
    "Sécurité",
    "Big Data",
    "Réseaux",
    "Non classé",
}

try:
    stats = get_statistics()
    default_categories.update(
        item["category"] for item in stats["by_category"]
    )
except Exception:
    st.warning("Impossible de récupérer les catégories existantes.")

categories = sorted(default_categories)

with st.container(border=True):

    st.markdown("### Sélection des documents")

    files = st.file_uploader(
        "Déposez vos fichiers PDF ou TXT",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        help="Taille maximale : 10 Mo par fichier.",
    )

    category = st.selectbox(
        "Catégorie des documents",
        categories + ["Nouvelle catégorie"],
    )

    if category == "Nouvelle catégorie":
        category = st.text_input(
            "Nom de la nouvelle catégorie"
        ).strip()

    if files:
        st.caption(
            f"{len(files)} fichier(s) sélectionné(s)"
        )

        st.dataframe(
            [
                {
                    "Fichier": file.name,
                    "Format": file.name.rsplit(".", 1)[-1].upper(),
                    "Taille (Ko)": round(file.size / 1024, 2),
                }
                for file in files
            ],
            hide_index=True,
            width="stretch",
        )

    submitted = st.button(
        "Importer et analyser",
        type="primary",
        width="stretch",
        disabled=not files or not category,
        icon=":material/upload_file:",
    )

if submitted and files:

    results = []
    success = 0
    duplicates = 0
    errors = 0

    progress = st.progress(0)
    status = st.empty()

    for index, file in enumerate(files, 1):

        status.info(
            f"Traitement de {file.name} "
            f"({index}/{len(files)})..."
        )

        try:
            if file.size > MAX_FILE_SIZE:
                raise ValueError(
                    "Le fichier dépasse la taille maximale de 10 Mo."
                )

            result = import_document(
                file_bytes=file.getvalue(),
                filename=file.name,
                category=category,
            )

            success += 1

            results.append({
                "Document": file.name,
                "Statut": "Importé",
                "Mots": result["word_count"],
                "Pages": result.get("page_count") or "—",
                "Passages": result["chunk_count"],
                "Langue": result.get("language") or "—",
                "Détails": "Indexation réussie",
            })

        except DuplicateDocumentError:

            duplicates += 1

            results.append({
                "Document": file.name,
                "Statut": "Doublon",
                "Mots": 0,
                "Passages": 0,
                "Détails": "Document déjà présent",
            })

        except Exception as exc:

            errors += 1

            results.append({
                "Document": file.name,
                "Statut": "Erreur",
                "Mots": 0,
                "Passages": 0,
                "Détails": str(exc),
            })

        progress.progress(index / len(files))

    status.empty()

    st.session_state["import_report"] = {
        "results": results,
        "success": success,
        "duplicates": duplicates,
        "errors": errors,
    }

report = st.session_state.get("import_report")

if report:

    st.divider()
    st.markdown("### Résultats de l'importation")

    col1, col2, col3 = st.columns(3)

    col1.metric("Importés", report["success"], border=True)
    col2.metric("Doublons", report["duplicates"], border=True)
    col3.metric("Erreurs", report["errors"], border=True)

    if report["success"]:
        st.success("Documents importés avec succès.")

    if report["duplicates"]:
        st.warning("Les documents déjà présents ont été ignorés.")

    if report["errors"]:
        st.error("Certains documents n'ont pas pu être importés.")

    st.dataframe(
        report["results"],
        hide_index=True,
        width="stretch",
    )

    if st.button("Consulter la bibliothèque"):
        st.switch_page("pages/2_Bibliotheque.py")

st.divider()

with st.expander("Comment sont traités mes documents ?"):
    st.markdown(
        """
        1. Validation du format et de la taille.
        2. Détection des doublons par empreinte SHA-256.
        3. Extraction **page par page** et nettoyage du texte (normalisation Unicode,
           césures, espaces) ; détection de la langue et des métadonnées PDF.
        4. Résumé extractif et mots-clés TF-IDF.
        5. Découpage de chaque page en passages adaptés au modèle (chevauchement de 20 tokens) :
           chaque passage garde son **numéro de page**.
        6. Embeddings multilingues de 384 dimensions.
        7. Stockage dans MongoDB (documents, passages, fichier original dans GridFS)
           et mise à jour de l'index BM25 / vectoriel en mémoire.
        """
    )

    st.caption(
        "Les PDF scannés sans couche textuelle ne sont "
        "pas pris en charge. Le système n'utilise pas d'OCR."
    )


st.markdown("### Maintenance de l'index")
left, right = st.columns(2)

with left.container(border=True):
    st.markdown("**Ré-indexer la bibliothèque**")
    outdated = count_documents_to_reindex()
    st.caption(
        f"{outdated} document(s) indexé(s) avec un ancien découpage (sans numéros de page "
        "ou sans séparation des titres et paragraphes). "
        "La ré-indexation reconstruit les passages et les embeddings ; les métadonnées sont conservées."
    )
    scope = st.radio("Portée", ["Documents à mettre à jour", "Toute la bibliothèque"], horizontal=True)
    if st.button("Ré-indexer", disabled=scope == "Documents à mettre à jour" and not outdated,
                 icon=":material/sync:"):
        from backend import repository
        ids = None
        if scope == "Documents à mettre à jour":
            ids = [str(d["_id"]) for d in repository.iter_documents_with_content()
                   if d.get("index_version", 1) < INDEX_VERSION]
        bar = st.progress(0.0)
        result = reindex_documents(ids, progress=lambda i, n, t: bar.progress(i / n, text=t))
        st.success(f"{result['reindexed']} document(s) ré-indexé(s).")

with right.container(border=True):
    st.markdown("**Corpus de démonstration**")
    st.caption("Importe les fichiers du dossier `dataset/` (le nom du sous-dossier devient la catégorie).")
    if st.button("Importer le corpus du projet", icon=":material/library_add:"):
        bar = st.progress(0.0)
        report = import_folder(DATASET, progress=lambda i, n, t: bar.progress(i / n, text=t))
        st.success(f"{report['imported']} importé(s), {report['duplicates']} doublon(s).")
        for error in report["errors"]:
            st.error(error)
