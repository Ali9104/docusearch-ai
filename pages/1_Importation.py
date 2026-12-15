
"""Page d'importation documentaire."""

import streamlit as st

from backend.services import import_document, get_statistics
from backend.repository import DuplicateDocumentError
from backend.config import MAX_FILE_SIZE


st.title("Importation")
st.caption("Enrichissez votre bibliothèque documentaire.")

st.info(
    "Chaque document est automatiquement analysé, résumé, "
    "découpé en passages et indexé dans MongoDB."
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
            use_container_width=True,
        )

    submitted = st.button(
        "Importer et analyser",
        type="primary",
        use_container_width=True,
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
                "Passages": result["chunk_count"],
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
        use_container_width=True,
    )

    if st.button("Consulter la bibliothèque"):
        st.switch_page("pages/2_Bibliotheque.py")

st.divider()

with st.expander("Comment sont traités mes documents ?"):
    st.markdown(
        """
        1. Validation du format et de la taille.
        2. Détection des doublons par empreinte SHA-256.
        3. Extraction et nettoyage du texte.
        4. Génération du résumé et des mots-clés.
        5. Découpage en passages.
        6. Génération des embeddings de 384 dimensions.
        7. Stockage et indexation dans MongoDB.
        """
    )

    st.caption(
        "Les PDF scannés sans couche textuelle ne sont "
        "pas pris en charge. Le système n'utilise pas d'OCR."
    )
