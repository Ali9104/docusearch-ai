
"""Page de gestion de la bibliothèque documentaire."""

import streamlit as st

from backend import repository
from backend.services import (
    list_documents,
    get_document,
    get_document_pages,
    get_original_file,
    update_document,
    delete_document,
    get_statistics,
)
from backend.services import INDEX_VERSION
from frontend.components import badge, chips, page_header, page_reference, passage_box, source_viewer

page_header(
    "Bibliothèque",
    "Consultez vos documents page par page, leurs passages indexés et leurs fichiers originaux.",
    eyebrow="Documents",
)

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
        "Filtrer par titre ou mot-clé",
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
    needle = keyword.lower()
    documents = [
        doc for doc in documents
        if needle in doc["title"].lower()
        or any(needle in kw.lower() for kw in doc.get("keywords", []))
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
            "Pages": (doc.get("metadata") or {}).get("page_count", "—"),
            "Langue": (doc.get("metadata") or {}).get("language", "—"),
            "Mots": doc["word_count"],
            "Index": "à jour" if doc.get("index_version", 1) >= INDEX_VERSION else "à ré-indexer",
            "Fichier": doc["filename"],
        }
        for doc in documents
    ],
    hide_index=True,
    width="stretch",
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

    metadata = document.get("metadata") or {}
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Format", document["format"].upper())
    col2.metric("Catégorie", document["category"])
    col3.metric("Nombre de mots", document["word_count"])
    col4.metric("Pages", metadata.get("page_count", "—"))

    details = [badge(f"langue : {metadata.get('language', '—')}", "neutral"),
               badge(f"{document.get('file_size', 0) / 1024:.1f} Ko", "neutral")]
    if metadata.get("author"):
        details.append(badge(f"auteur : {metadata['author']}", "neutral"))
    if metadata.get("created"):
        details.append(badge(f"créé le {metadata['created']}", "neutral"))
    st.markdown(" ".join(details), unsafe_allow_html=True)

    tab1, tab_pages, tab2, tab3 = st.tabs([
        "Résumé et mots-clés",
        "Pages et passages",
        "Texte intégral et original",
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
            chips(keywords)
        else:
            st.caption("Aucun mot-clé disponible.")

    with tab_pages:
        pages = get_document_pages(selected_id)
        chunks = repository.get_document_chunks(selected_id)
        st.caption(f"{len(pages)} page(s) avec du texte · {len(chunks)} passage(s) indexé(s)")
        if pages:
            numbers = [p["page"] for p in pages]
            chosen = st.select_slider("Page", options=numbers, value=numbers[0],
                                      format_func=lambda n: page_reference(n)) if len(numbers) > 1 else numbers[0]
            page = next(p for p in pages if p["page"] == chosen)
            view = "text"
            if document["format"] == "pdf" and document.get("file_id") and chosen:
                view = st.segmented_control(
                    "Affichage", ["original", "text"], default="original",
                    format_func={"original": "Page originale", "text": "Texte extrait"}.get,
                    key=f"view_{selected_id}",
                ) or "original"
            if view == "original":
                source_viewer(selected_id, chosen, "", "", document["title"])
            else:
                passage_box(page["text"], "", f"Page {page['page'] or '—'}")
            page_chunks = [c for c in chunks if c.get("page") == chosen] or (chunks if chosen is None else [])
            with st.expander(f"{len(page_chunks)} passage(s) indexé(s) sur cette page"):
                for chunk in page_chunks:
                    st.markdown(badge(f"passage #{chunk['chunk_index']}", "info"), unsafe_allow_html=True)
                    st.write(chunk["text"])

    with tab2:

        content = document.get("content", "")

        st.text_area(
            "Texte extrait du document",
            value=content,
            height=350,
            disabled=True,
            key=f"content_{selected_id}",
        )

        left, right = st.columns(2)
        left.download_button(
            "Télécharger le texte extrait",
            data=content.encode("utf-8"),
            file_name=f"{document['title']}.txt",
            mime="text/plain",
        )

        original = get_original_file(selected_id)
        if original:
            data, filename, mime = original
            right.download_button(
                "Télécharger le fichier original",
                data=data, file_name=filename, mime=mime,
                icon=":material/download:",
            )
        else:
            right.caption("Fichier original non conservé (document importé avant cette version).")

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
            "La suppression efface le document, ses passages vectorisés "
            "et son fichier original de MongoDB."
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
