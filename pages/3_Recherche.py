
"""Page de recherche documentaire intelligente."""

from time import perf_counter

import streamlit as st

from backend.services import (
    search_documents,
    get_statistics,
    get_document,
)

st.title("Recherche")
st.caption("Retrouvez les documents pertinents dans votre bibliothèque.")

try:
    stats = get_statistics()
    categories = sorted(
        item["category"]
        for item in stats["by_category"]
    )
except Exception as exc:
    st.error(f"Impossible de charger les catégories : {exc}")
    st.stop()

with st.container(border=True):

    query = st.text_input(
        "Que recherchez-vous ?",
        placeholder="Exemple : protéger des informations confidentielles",
    )

    mode = st.radio(
        "Mode de recherche",
        [
            "Classique",
            "Sémantique",
            "Comparer les deux",
        ],
        horizontal=True,
    )

    descriptions = {
        "Classique": (
            "Recherche par mots-clés avec les index textuels MongoDB."
        ),
        "Sémantique": (
            "Recherche par le sens avec les embeddings "
            "et la similarité cosinus."
        ),
        "Comparer les deux": (
            "Comparez les résultats et les temps de réponse "
            "des deux moteurs."
        ),
    }

    st.caption(descriptions[mode])

    col1, col2 = st.columns(2)

    category = col1.selectbox(
        "Catégorie",
        ["Toutes les catégories"] + categories,
    )

    limit = col2.slider(
        "Nombre maximal de résultats",
        min_value=1,
        max_value=20,
        value=5,
    )

    submitted = st.button(
        "Rechercher",
        type="primary",
        use_container_width=True,
        disabled=not query.strip(),
        icon=":material/search:",
    )


def execute_search(search_mode):

    start = perf_counter()

    results = search_documents(
        query=query,
        mode=search_mode,
        category=None if category == "Toutes les catégories"
        else category,
        limit=limit,
    )

    elapsed = (perf_counter() - start) * 1000

    return {
        "results": results,
        "elapsed": elapsed,
    }


if submitted:

    st.session_state.pop("search_report", None)

    try:
        with st.spinner("Recherche en cours..."):

            report = {
                "query": query,
                "mode": mode,
            }

            if mode in ("Classique", "Comparer les deux"):
                report["classic"] = execute_search("classic")

            if mode in ("Sémantique", "Comparer les deux"):
                report["semantic"] = execute_search("semantic")

            st.session_state["search_report"] = report

    except Exception as exc:
        st.error(f"Erreur pendant la recherche : {exc}")


def display_results(data, search_mode):

    results = data["results"]

    col1, col2 = st.columns(2)

    col1.metric("Résultats", len(results))
    col2.metric(
        "Temps de réponse",
        f"{data['elapsed']:.2f} ms",
    )

    if not results:
        st.info("Aucun document trouvé.")
        return

    for rank, doc in enumerate(results, 1):

        with st.container(border=True):

            st.subheader(f"{rank}. {doc['title']}")

            st.caption(
                f"{doc['category']} | "
                f"{doc['format'].upper()} | "
                f"{doc['word_count']} mots"
            )

            score = float(doc["score"])

            if search_mode == "semantic":
                st.markdown(
                    f"**Similarité cosinus :** {score:.4f}"
                )

                st.progress(max(0.0, min(1.0, score)))

            else:
                st.markdown(
                    f"**Score textuel MongoDB :** {score:.4f}"
                )

            st.write(
                doc.get("summary")
                or "Aucun résumé disponible."
            )

            keywords = doc.get("keywords", [])

            if keywords:
                st.caption(
                    "Mots-clés : " + " • ".join(keywords)
                )

            if doc.get("matched_text"):

                with st.expander("Passage le plus pertinent"):
                    st.write(doc["matched_text"])

            with st.expander("Consulter le texte intégral"):

                try:
                    full_document = get_document(doc["_id"])

                    if full_document:
                        st.write(full_document.get("content", ""))
                    else:
                        st.warning("Document introuvable.")

                except Exception as exc:
                    st.error(str(exc))


report = st.session_state.get("search_report")

if report:

    st.divider()

    st.markdown("### Résultats de recherche")
    st.caption(f"Requête exécutée : {report['query']}")

    if report["mode"] == "Comparer les deux":

        left, right = st.columns(2)

        with left:
            st.markdown("### Recherche classique")
            display_results(report["classic"], "classic")

        with right:
            st.markdown("### Recherche sémantique")
            display_results(report["semantic"], "semantic")

        st.info(
            "Les scores textuels MongoDB et les scores "
            "de similarité cosinus utilisent des échelles "
            "différentes et ne sont pas directement comparables."
        )

    elif report["mode"] == "Classique":

        display_results(report["classic"], "classic")

    else:

        display_results(report["semantic"], "semantic")
