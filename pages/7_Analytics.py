"""Analytics & évaluation."""

import json

import pandas as pd
import plotly.express as px
import streamlit as st

from backend.services import get_activity, get_statistics, list_documents
from engines.retrieval.smart_search import METHODS
from evaluation.runner import _save, load_latest, run_search_eval
from frontend.components import CHART_COLORS, METHOD_COLORS, page_header

page_header(
    "Analytics & évaluation",
    "Statistiques de la collection, usage de la plateforme et comparaison mesurée des moteurs.",
    eyebrow="Analyse",
)

stats = get_statistics()


tab_collection, tab_usage, tab_eval = st.tabs(["📚 Collection", "📈 Utilisation", "🧪 Évaluation"])

# ================================================================ COLLECTION
with tab_collection:
    if stats["total_documents"] == 0:
        st.info("Importez des documents pour afficher les statistiques.")
    else:
        c = st.columns(4)
        c[0].metric("Documents", stats["total_documents"], border=True)
        c[1].metric("Mots par document", f"{stats['total_words'] / stats['total_documents']:.0f}", border=True)
        c[2].metric("Passages par document", f"{stats['total_chunks'] / stats['total_documents']:.1f}", border=True)
        c[3].metric("Volume stocké", f"{stats.get('total_size', 0) / 1024:.0f} Ko", border=True)

        docs = pd.DataFrame([{
            "Titre": d["title"], "Catégorie": d["category"], "Format": d["format"].upper(),
            "Mots": d["word_count"], "Pages": (d.get("metadata") or {}).get("page_count", 1),
            "Langue": (d.get("metadata") or {}).get("language", "—"),
        } for d in list_documents(limit=100000)])

        left, right = st.columns(2)
        with left.container(border=True):
            st.markdown("**Documents par catégorie et format**")
            fig = px.histogram(docs, x="Catégorie", color="Format", color_discrete_sequence=CHART_COLORS)
            fig.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0), bargap=0.3)
            fig.update_yaxes(dtick=1, title="Documents")
            st.plotly_chart(fig, width="stretch")
        with right.container(border=True):
            st.markdown("**Longueur des documents (mots)**")
            fig = px.box(docs, x="Catégorie", y="Mots", points="all", color_discrete_sequence=[CHART_COLORS[0]])
            fig.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig, width="stretch")

        st.dataframe(docs, hide_index=True, width="stretch")
        st.download_button("Exporter (CSV)", docs.to_csv(index=False).encode("utf-8-sig"),
                           file_name="collection_docusearch.csv", mime="text/csv", icon=":material/download:")

# ================================================================ USAGE
with tab_usage:
    searches = pd.DataFrame(get_activity("search"))

    c = st.columns(3)
    c[0].metric("Recherches", len(searches), border=True)
    if not searches.empty:
        c[1].metric("Temps de réponse médian", f"{searches['elapsed_ms'].median():.0f} ms", border=True)
        c[2].metric("Méthodes utilisées", searches["method"].nunique(), border=True)

    if searches.empty:
        st.info("Aucune activité enregistrée pour le moment : lancez une recherche dans Smart Search.")
    if not searches.empty:
        left, right = st.columns(2)
        with left.container(border=True):
            st.markdown("**Recherches par méthode**")
            counts = searches["method"].value_counts().rename_axis("method").reset_index(name="n")
            counts["Méthode"] = counts["method"].map(METHODS)
            fig = px.bar(counts, x="Méthode", y="n", color="method", color_discrete_map=METHOD_COLORS)
            fig.update_layout(height=300, showlegend=False, margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig, width="stretch")
        with right.container(border=True):
            st.markdown("**Temps de réponse observés (ms)**")
            searches["Méthode"] = searches["method"].map(METHODS)
            fig = px.box(searches, x="Méthode", y="elapsed_ms", color="method", color_discrete_map=METHOD_COLORS)
            fig.update_layout(height=300, showlegend=False, margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig, width="stretch")

# ================================================================ EVALUATION
with tab_eval:
    st.markdown(
        "Les métriques sont calculées en exécutant réellement les moteurs sur les documents importés, "
        "à partir du jeu annoté `evaluation/datasets/search_queries.json` (42 requêtes avec jugements "
        "de pertinence). Aucun résultat n'est saisi à la main."
    )

    if st.button("▶ Évaluer la recherche", type="primary"):
        bar = st.progress(0.0)
        try:
            report = run_search_eval(progress=lambda i, n, t: bar.progress(i / n, text=t))
            _save("search", report)
            st.success("Évaluation de la recherche terminée.")
        except Exception as exc:
            st.error(str(exc))

    # ------------------------------------------------ search results
    search = load_latest("search")
    st.markdown("### Pertinence et temps de réponse de la recherche")
    if not search:
        st.info("Aucune évaluation enregistrée. Lancez « Évaluer la recherche » ou `python -m evaluation.runner --search`.")
    else:
        env = search["environment"]
        st.caption(
            f"{search['dataset']['queries']} requêtes · {env['documents']} documents / {env['passages']} passages · "
            f"embeddings {env['embedding']['backend']} · {env['date'][:16].replace('T', ' ')} UTC · "
            f"latence médiane de {search['settings']['repeats']} exécutions"
        )
        if search["dataset"].get("missing_documents"):
            st.warning("Documents du jeu de test absents : " + ", ".join(search["dataset"]["missing_documents"]))

        rows = []
        for method, data in search["methods"].items():
            o, lat = data["overall"], data["latency"]
            rows.append({
                "Méthode": data["label"], "key": method, "P@1": o["p@1"], "P@3": o["p@3"],
                "Recall@5": o["recall@5"], "MRR": o["mrr"], "nDCG@10": o["ndcg@10"],
                "Latence p50 (ms)": lat["p50_ms"], "Latence p95 (ms)": lat["p95_ms"],
            })
        table = pd.DataFrame(rows)
        st.dataframe(
            table.drop(columns="key").style.format(precision=3).highlight_max(
                subset=["P@1", "P@3", "Recall@5", "MRR", "nDCG@10"], color="#E0E7FF"),
            hide_index=True, width="stretch",
        )

        left, right = st.columns(2)
        with left.container(border=True):
            st.markdown("**nDCG@10 et MRR par méthode**")
            melted = table.melt(id_vars=["Méthode", "key"], value_vars=["nDCG@10", "MRR"], var_name="Métrique")
            fig = px.bar(melted, x="Méthode", y="value", color="Métrique", barmode="group",
                         color_discrete_sequence=[CHART_COLORS[0], CHART_COLORS[1]])
            fig.update_layout(height=330, margin=dict(l=0, r=0, t=10, b=0), yaxis_range=[0, 1])
            st.plotly_chart(fig, width="stretch")
        with right.container(border=True):
            st.markdown("**nDCG@10 par type de requête**")
            by_type = pd.DataFrame([
                {"Méthode": data["label"], "key": method, "Type": t, "nDCG@10": m["ndcg@10"]}
                for method, data in search["methods"].items() for t, m in data["by_type"].items()
            ])
            fig = px.bar(by_type, x="Type", y="nDCG@10", color="key", barmode="group",
                         color_discrete_map=METHOD_COLORS, labels={"key": "Méthode"})
            fig.update_layout(height=330, margin=dict(l=0, r=0, t=10, b=0), yaxis_range=[0, 1])
            st.plotly_chart(fig, width="stretch")

        sig = search.get("significance_vs_adaptive") or {}
        if sig:
            st.markdown("**Hybride adaptative vs chaque méthode** — test de randomisation apparié (10 000 permutations)")
            st.dataframe(
                [{"Comparée à": METHODS[b], "Δ nDCG@10": v["ndcg@10"]["delta"], "p (nDCG@10)": v["ndcg@10"]["p_value"],
                  "Δ MRR": v["mrr"]["delta"], "p (MRR)": v["mrr"]["p_value"]} for b, v in sig.items()],
                hide_index=True, width="stretch",
                column_config={k: st.column_config.NumberColumn(format="%.3f") for k in
                               ["Δ nDCG@10", "p (nDCG@10)", "Δ MRR", "p (MRR)"]},
            )
            st.caption("Δ > 0 : l'adaptative fait mieux. p < 0,05 : différence statistiquement significative sur ce jeu.")

        splits = pd.DataFrame([
            {"Méthode": data["label"], "Split": s, "nDCG@10": m["ndcg@10"], "MRR": m["mrr"]}
            for data in search["methods"].values() for s, m in data["by_split"].items()
        ])
        with st.expander("Résultats par split (dev / test)"):
            st.dataframe(splits.pivot(index="Méthode", columns="Split", values=["nDCG@10", "MRR"]).round(3),
                         width="stretch")
        with st.expander("Détail par requête"):
            method = st.selectbox("Méthode", list(search["methods"]), format_func=METHODS.get)
            st.dataframe(
                [{"Id": q["id"], "Type": q["type"], "Requête": q["query"], "Top-3": " · ".join(q["ranking"][:3]),
                  "MRR": q["mrr"], "nDCG@10": q["ndcg@10"], "Latence (ms)": q["latency_ms"],
                  "Profil adaptatif": q.get("query_type") or ""} for q in search["methods"][method]["queries"]],
                hide_index=True, width="stretch",
            )
        st.download_button("Télécharger les résultats (JSON)", json.dumps(search, ensure_ascii=False, indent=2),
                           file_name="evaluation_search.json", mime="application/json")
