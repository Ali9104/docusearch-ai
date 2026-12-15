
"""Page de gestion de la bibliothèque documentaire."""

import streamlit as st

from backend.services import (
    list_documents,
    get_document,
    update_document,
    delete_document,
    get_statistics,
)

st.title("Bibliothèque")
st.caption("Consultez et gérez vos documents indexés.")

try:
    stats = get_statistics()

    categories = sorted(
        item["category"]
        for item in stats["by_category"]
    )

    col1, col2 = st.columns(2)

    category = col1.selectbox(
        "Filtrer par catégorie",
        ["Toutes les catégories"] + categories,
    )

    keyword = col2.text_input(
        "Filtrer par titre",
        placeholder="Exemple : MongoDB",
    )

    documents = list_documents(
        category=None if category == "Toutes les catégories"
        else category,
        limit=max(1, stats["total_documents"]),
    )

except Exception as exc:
    st.error(f"Impossible de charger la bibliothèque : {exc}")
    st.stop()

if keyword:
    documents = [
        doc for doc in documents
        if keyword.lower() in doc["title"].lower()
    ]

message = st.session_state.pop("library_message", None)

if message:
    st.success(message)

st.metric("Documents affichés", len(documents))

if not documents:
    st.info("Aucun document trouvé.")
    st.stop()

st.dataframe(
    [
        {
            "Titre": doc["title"],
            "Catégorie": doc["category"],
            "Format": doc["format"].upper(),
            "Mots": doc["word_count"],
            "Fichier": doc["filename"],
        }
        for doc in documents
    ],
    hide_index=True,
    use_container_width=True,
)

st.divider()
st.markdown("### Consulter un document")

document_map = {
    doc["_id"]: doc for doc in documents
}

selected_id = st.selectbox(
    "Sélectionnez un document",
    options=list(document_map),
    format_func=lambda doc_id: (
        f"{document_map[doc_id]['title']} — "
        f"{document_map[doc_id]['category']}"
    ),
)

try:
    document = get_document(selected_id)
except Exception as exc:
    st.error(f"Impossible de charger le document : {exc}")
    st.stop()

if not document:
    st.warning("Ce document n'existe plus.")
    st.stop()

with st.container(border=True):

    st.subheader(document["title"])

    col1, col2, col3 = st.columns(3)

    col1.metric("Format", document["format"].upper())
    col2.metric("Catégorie", document["category"])
    col3.metric("Nombre de mots", document["word_count"])

    tab1, tab2, tab3 = st.tabs([
        "Résumé et mots-clés",
        "Texte intégral",
        "Gestion du document",
    ])

    with tab1:

        st.markdown("#### Résumé automatique")

        st.write(
            document.get("summary")
            or "Aucun résumé disponible."
        )

        st.markdown("#### Mots-clés")

        keywords = document.get("keywords", [])

        if keywords:
            st.write(" • ".join(keywords))
        else:
            st.caption("Aucun mot-clé disponible.")

    with tab2:

        content = document.get("content", "")

        st.text_area(
            "Texte extrait du document",
            value=content,
            height=350,
            disabled=True,
            key=f"content_{selected_id}",
        )

        st.download_button(
            "Télécharger le texte extrait",
            data=content.encode("utf-8"),
            file_name=f"{document['title']}.txt",
            mime="text/plain",
        )

    with tab3:

        st.markdown("#### Modifier les informations")

        with st.form(f"edit_{selected_id}"):

            new_title = st.text_input(
                "Titre",
                value=document["title"],
            )

            new_category = st.text_input(
                "Catégorie",
                value=document["category"],
            )

            submitted = st.form_submit_button(
                "Enregistrer les modifications",
                type="primary",
            )

        if submitted:

            if not new_title.strip() or not new_category.strip():
                st.warning("Les champs ne doivent pas être vides.")

            else:
                try:
                    updated = update_document(
                        selected_id,
                        {
                            "title": new_title.strip(),
                            "category": new_category.strip(),
                        },
                    )

                    if updated:
                        st.session_state["library_message"] = (
                            "Document modifié avec succès."
                        )
                        st.rerun()
                    else:
                        st.warning("Document non modifié.")

                except Exception as exc:
                    st.error(str(exc))

        st.divider()
        st.markdown("#### Supprimer le document")

        st.warning(
            "La suppression efface le document "
            "et ses passages vectorisés de MongoDB."
        )

        confirmed = st.checkbox(
            "Je confirme la suppression définitive",
            key=f"confirm_{selected_id}",
        )

        if st.button(
            "Supprimer le document",
            disabled=not confirmed,
            key=f"delete_{selected_id}",
        ):
            try:
                if delete_document(selected_id):
                    st.session_state["library_message"] = (
                        "Document supprimé avec succès."
                    )
                    st.rerun()
                else:
                    st.warning("Document introuvable.")

            except Exception as exc:
                st.error(str(exc))
