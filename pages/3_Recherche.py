"""Smart Search — recherche hybride adaptative."""

from html import escape

import pandas as pd
import plotly.express as px
import streamlit as st

from backend.services import get_statistics, run_smart_search
from engines.retrieval.smart_search import METHODS
from frontend.components import (
    METHOD_COLORS,
    badge,
    chips,
    format_ms,
    page_header,
    page_reference,
    passage_box,
    source_viewer,
)

page_header(
    "Smart Search",
    "Recherche lexicale, sémantique, hybride (RRF) et adaptative sur vos passages indexés.",
    eyebrow="Recherche",
)

try:
    stats = get_statistics()
except Exception as exc:
    st.error(f"Impossible de charger les catégories : {exc}")
    st.stop()

if stats["total_documents"] == 0:
    st.info("Aucun document indexé. Importez des documents pour lancer une recherche.")
    st.stop()

categories = sorted(item["category"] for item in stats["by_category"])
METHOD_ORDER = ["adaptive", "hybrid", "semantic", "bm25", "mongo"]
METHOD_HELP = {
    "adaptive": "Fusion RRF pondérée selon le profil de la requête (mots-clés, sigles, question, langue).",
    "hybrid": "Reciprocal Rank Fusion à poids égaux des classements BM25 et sémantique (k = 60).",
    "semantic": "Similarité cosinus entre la requête et les passages (modèle multilingue, 384 dimensions).",
    "bm25": "Okapi BM25 sur les passages (k1 = 1,5 ; b = 0,75), insensible aux accents.",
    "mongo": "Index textuel MongoDB d'origine ($text), au niveau document.",
    "compare": "Exécute les cinq méthodes sur la même requête et compare classements et temps de réponse.",
}

with st.container(border=True):
    query = st.text_input(
        "Que recherchez-vous ?",
        placeholder="Ex. : protéger des informations confidentielles · IPv6 AAAA · How does Kafka scale consumers?",
    )
    choice = st.segmented_control(
        "Méthode",
        options=METHOD_ORDER + ["compare"],
        format_func=lambda m: "⚖️ Comparer" if m == "compare" else METHODS[m],
        default="adaptive",
    ) or "adaptive"
    st.caption(METHOD_HELP[choice])

    c1, c2, c3 = st.columns([2, 2, 1])
    category = c1.selectbox("Catégorie", ["Toutes les catégories"] + categories)
    granularity = c2.radio(
        "Résultats", ["document", "passage"], horizontal=True,
        format_func=lambda g: "Par document" if g == "document" else "Par passage",
        disabled=choice in ("mongo", "compare"),
    )
    top_k = c3.number_input("Top k", min_value=1, max_value=30, value=5)

    submitted = st.button("Rechercher", type="primary", width="stretch",
                          disabled=not query.strip(), icon=":material/search:")

category_filter = None if category == "Toutes les catégories" else category

if submitted:
    try:
        with st.spinner("Recherche en cours…"):
            if choice == "compare":
                st.session_state["smart_report"] = {
                    "mode": "compare",
                    "query": query,
                    "responses": {
                        m: run_smart_search(query, method=m, category=category_filter, top_k=int(top_k))
                        for m in METHOD_ORDER
                    },
                }
            else:
                st.session_state["smart_report"] = {
                    "mode": "single",
                    "query": query,
                    "response": run_smart_search(
                        query, method=choice, category=category_filter, top_k=int(top_k),
                        granularity="document" if choice == "mongo" else granularity,
                    ),
                }
    except Exception as exc:
        st.error(f"Erreur pendant la recherche : {exc}")


def adaptive_panel(profile: dict) -> None:
    share = profile["lexical_share"]
    tone = {"lexicale": "info", "sémantique": "success", "mixte": "primary"}[profile["query_type"]]
    with st.container(border=True):
        st.markdown("**🧭 Décision du moteur adaptatif**")
        st.markdown(
            badge(f"Requête {profile['query_type']}", tone)
            + badge(f"poids BM25 {profile['weights']['bm25']:.2f}", "info")
            + badge(f"poids sémantique {profile['weights']['semantic']:.2f}", "success")
            + badge(f"couverture lexicale {profile['coverage']:.0%}", "neutral"),
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="ds-gauge"><div class="ds-gauge-marker" style="left:calc({share * 100:.0f}% - 2px)"></div></div>'
            '<div class="ds-gauge-labels"><span>← sémantique</span><span>équilibré</span><span>lexical →</span></div>',
            unsafe_allow_html=True,
        )
        for reason in profile["reasons"]:
            st.markdown(f"- {escape(reason)}")


def timings_line(response: dict) -> str:
    labels = {"bm25_ms": "BM25", "embedding_ms": "encodage", "semantic_ms": "similarité",
              "fusion_ms": "fusion", "mongo_ms": "MongoDB"}
    parts = [f"{labels.get(k, k)} {format_ms(v)}" for k, v in response["timings"].items()]
    return " · ".join(parts)


def show_result(result: dict, query: str, method: str, granularity: str) -> None:
    with st.container(border=True):
        top = st.columns([6, 2])
        top[0].markdown(f"**{result['rank']}. {escape(result['title'])}**")
        score_label = "score RRF" if method in ("hybrid", "adaptive") else (
            "cosinus" if method == "semantic" else "score")
        top[1].markdown(badge(f"{score_label} {result['score']:.4f}", "primary"), unsafe_allow_html=True)

        meta = [badge(result.get("category", ""), "neutral"), badge(result.get("format", "").upper(), "neutral")]
        if result.get("page"):
            meta.append(badge(page_reference(result["page"]), "info"))
        if result.get("bm25_rank"):
            meta.append(badge(f"rang BM25 #{result['bm25_rank']}", "info"))
        if result.get("semantic_rank"):
            meta.append(badge(f"rang sémantique #{result['semantic_rank']}", "success"))
        if result.get("similarity") is not None and method != "semantic":
            meta.append(badge(f"cosinus {result['similarity']:.3f}", "neutral"))
        st.markdown(" ".join(meta), unsafe_allow_html=True)

        if method == "mongo":
            st.write(result.get("text") or "Aucun résumé.")
        else:
            passage_box(result["text"], query, f"Passage le plus pertinent — {page_reference(result.get('page'))}")
            if granularity == "document" and len(result.get("passages", [])) > 1:
                with st.expander(f"{len(result['passages']) - 1} autre(s) passage(s) correspondant(s)"):
                    for passage in result["passages"][1:]:
                        passage_box(passage["text"], query, page_reference(passage.get("page")))

        if result.get("keywords"):
            chips(result["keywords"][:8])

        if method != "mongo":
            with st.expander("Vérifier dans le document original"):
                source_viewer(result["document_id"], result.get("page"), result.get("text", ""),
                              query, result["title"])


report = st.session_state.get("smart_report")

if report and report["mode"] == "single":
    response = report["response"]
    st.divider()
    head = st.columns(4)
    head[0].metric("Résultats", len(response["results"]))
    head[1].metric("Temps total", format_ms(response["elapsed_ms"]))
    head[2].metric("Passages indexés", response.get("corpus_passages") or "—")
    head[3].metric("Meilleur cosinus", f"{response['best_semantic']:.3f}" if response.get("best_semantic") else "—")
    if response["timings"]:
        st.caption("Détail : " + timings_line(response))

    if response.get("profile"):
        adaptive_panel(response["profile"])

    if not response["results"]:
        st.info("Aucun résultat pour cette requête.")
    for result in response["results"]:
        show_result(result, response["query"], response["method"], response["granularity"])

elif report and report["mode"] == "compare":
    responses = report["responses"]
    st.divider()
    st.markdown(f"### Comparaison des méthodes — « {escape(report['query'])} »")

    latency = pd.DataFrame([
        {"Méthode": METHODS[m], "key": m, "Temps (ms)": r["elapsed_ms"]} for m, r in responses.items()
    ])
    left, right = st.columns([2, 3])
    with left.container(border=True):
        st.markdown("**Temps de réponse**")
        fig = px.bar(latency, x="Temps (ms)", y="Méthode", orientation="h", color="key",
                     color_discrete_map=METHOD_COLORS, text_auto=".1f")
        fig.update_layout(height=280, showlegend=False, margin=dict(l=0, r=10, t=10, b=0))
        st.plotly_chart(fig, width="stretch")

    with right.container(border=True):
        st.markdown("**Classements (top k)**")
        depth = max(len(r["results"]) for r in responses.values())
        table = {
            METHODS[m]: [res["title"] for res in r["results"]] + [""] * (depth - len(r["results"]))
            for m, r in responses.items()
        }
        st.dataframe(pd.DataFrame(table, index=range(1, depth + 1)), width="stretch")

    ref = [r["title"] for r in responses["adaptive"]["results"]]
    overlap = []
    for m, r in responses.items():
        titles = [res["title"] for res in r["results"]]
        union = set(ref) | set(titles)
        overlap.append({
            "Méthode": METHODS[m],
            "Top-1": titles[0] if titles else "—",
            "Accord top-1 avec l'adaptative": "✅" if titles[:1] == ref[:1] else "—",
            "Jaccard avec l'adaptative": round(len(set(ref) & set(titles)) / len(union), 2) if union else 0,
        })
    st.dataframe(overlap, hide_index=True, width="stretch")

    if responses["adaptive"].get("profile"):
        adaptive_panel(responses["adaptive"]["profile"])

    st.info(
        "Les scores des méthodes utilisent des échelles différentes (score BM25, cosinus, score RRF) "
        "et ne sont pas directement comparables : comparez les classements. "
        "La pertinence mesurée sur un jeu annoté figure dans Analytics & évaluation."
    )
