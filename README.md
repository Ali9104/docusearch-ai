
# DocuSearch AI

## Plateforme de gestion documentaire et de recherche intelligente

Mini-projet du module NoSQL réalisé dans le cadre du Master Big Data, Intelligence Artificielle et Applications Avancées.

**Groupe 5 — Année universitaire 2026-2027**

## 1. Présentation

DocuSearch AI importe des documents PDF et TXT, les découpe en passages qui gardent leur numéro de page, les vectorise localement et les indexe. On peut ensuite :

- **gérer** une bibliothèque de documents (métadonnées, résumé et mots-clés automatiques, page originale, téléchargement, modification, suppression) ;
- **rechercher** avec BM25, des embeddings sémantiques, une fusion hybride RRF ou une fusion adaptative selon la requête, et vérifier chaque passage trouvé sur la page du PDF original ;
- **mesurer** la qualité des méthodes de recherche sur un jeu de requêtes annoté.

Tout fonctionne localement, sans service externe ni modèle génératif.

## 2. Démarrage rapide

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (Linux/macOS : source .venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env            # Linux/macOS : cp .env.example .env
streamlit run app.py
```

Depuis le tableau de bord, le bouton **« Importer le corpus du projet »** charge les 18 documents de `dataset/`.

**MongoDB est facultatif pour démarrer.** Avec `STORAGE_BACKEND=auto` (valeur par défaut), l'application utilise MongoDB s'il répond. Sinon, elle bascule sur un **stockage local intégré** qui conserve les données dans `data/local_db/` au format BSON. Pour utiliser MongoDB :

```bash
docker compose up -d              # MongoDB 7 sur 127.0.0.1:27017
```

La barre latérale et la page **Paramètres & diagnostic** indiquent le stockage actif.

## 3. Fonctionnalités

| Espace | Contenu |
|---|---|
| Tableau de bord | Indicateurs (documents, pages, passages, mots, catégories), répartition par catégorie, langue et format, derniers imports, état de la plateforme |
| Importation | Import multiple PDF/TXT, catégories, détection des doublons (SHA-256), rapport d'import, ré-indexation, import du corpus de démonstration |
| Bibliothèque | Filtres, fiche document (métadonnées, résumé, mots-clés), **page originale rendue** ou texte extrait page par page, passages indexés, téléchargement de l'original, modification et suppression |
| Smart Search | 5 méthodes, résultats par document ou par passage, explication de la décision adaptative, temps par étape, comparaison des méthodes, vérification sur la page originale |
| Analytics & évaluation | Statistiques de la collection, usage de la recherche, évaluation reproductible des cinq méthodes |
| Paramètres & diagnostic | Stockage actif, modèle d'embeddings, état de l'index |

## 4. Architecture

```
Streamlit (app.py, frontend/, pages/)
        │
backend/services.py ─────────── orchestration, validation, journal d'activité
   │            │
   │            ├── processing/   extraction page par page, nettoyage, découpage, rendu PDF
   │            ├── ai/           embeddings (sentence-transformers ou fastembed/ONNX), TF-IDF
   │            └── engines/      Smart Search (BM25, sémantique, RRF, adaptative)
   │
backend/repository.py ── backend/database.py ── MongoDB  ou  stockage local intégré
```

- **MongoDB reste la source de vérité** : collections `documents`, `chunks` (texte, page, embedding de 384 dimensions), `activity_logs` et fichiers originaux dans GridFS (`originals`).
- **Index en mémoire** (`engines/retrieval/index.py`) : un index inversé BM25 et une matrice d'embeddings normalisés sont construits à partir de la base, puis reconstruits automatiquement quand le corpus change.
- **Stockage local intégré** (`backend/local_store.py`) : même API pymongo (via `mongomock`), persistance après chaque écriture dans `data/local_db/<base>/<collection>.bson`. L'opérateur `$text`, absent de ce mode, est remplacé par un équivalent local qui reproduit les mêmes règles : poids titre 5 / contenu 1, insensibilité à la casse et aux accents, expressions exactes, exclusions.

## 5. Traitement des documents

1. Validation (format, taille, fichier vide) et détection des doublons par SHA-256.
2. Extraction **page par page** : PyMuPDF, avec repli sur pypdf ; les TXT sont décodés en UTF-8, cp1252 ou latin-1.
3. Nettoyage : normalisation Unicode, caractères de contrôle, césures en fin de ligne, espaces. Les titres et les fins de paragraphe sont conservés comme séparateurs pour ne jamais coller un titre à la phrase suivante.
4. Métadonnées : nombre de pages, langue (français/anglais), auteur, titre et date du PDF.
5. Découpage de chaque page en passages adaptés au modèle (128 tokens, chevauchement de 20) : chaque passage garde sa **page**.
6. Embeddings multilingues `paraphrase-multilingual-MiniLM-L12-v2`, calculés localement.
7. Stockage du document, des passages et du fichier original, puis invalidation de l'index en mémoire.

Les PDF scannés sans couche texte ne sont pas pris en charge (pas d'OCR).

## 6. Moteur de recherche

### Smart Search (`engines/retrieval/`)

| Méthode | Principe |
|---|---|
| `mongo` | Recherche plein texte d'origine, au niveau document (`$text`) |
| `bm25` | Okapi BM25 sur les passages (k1 = 1,5 ; b = 0,75), sans accents, mots vides retirés, racinisation légère |
| `semantic` | Similarité cosinus entre la requête et les passages |
| `hybrid` | Reciprocal Rank Fusion à poids égaux (k = 60) |
| `adaptive` | RRF pondérée : le profil de la requête (guillemets, sigles, question en langage naturel, couverture du vocabulaire, rareté des termes) fixe la part lexicale λ ∈ [0,15 ; 0,85]. La décision est expliquée dans l'interface. |

Le résumé et les mots-clés affichés dans la Bibliothèque sont calculés à l'import par `ai/analysis.py` : résumé extractif (phrases du document les plus centrales selon TF-IDF) et mots-clés TF-IDF. Aucun modèle génératif n'est utilisé.

## 7. Évaluation

Les mesures sont produites en exécutant réellement chaque méthode sur les documents importés, à partir du jeu annoté `evaluation/datasets/search_queries.json` :

```bash
python -m evaluation.runner            # pertinence et latence des cinq méthodes
```

Résultats sur le corpus du projet (18 documents, 42 requêtes annotées, stockage local intégré, embeddings fastembed/ONNX) :

| Méthode | P@1 | Recall@5 | MRR | nDCG@10 | Latence p50 |
|---|---:|---:|---:|---:|---:|
| Plein texte (`$text` local) | 0,619 | 0,615 | 0,662 | 0,645 | 2,5 ms |
| BM25 | 0,810 | 0,819 | 0,851 | 0,823 | 0,5 ms |
| Sémantique | 0,762 | 0,897 | 0,856 | 0,860 | 4,9 ms |
| Hybride RRF | 0,857 | 0,915 | 0,917 | 0,906 | 5,3 ms |
| Hybride adaptative | 0,857 | 0,915 | 0,913 | 0,903 | 5,4 ms |

Selon un test de randomisation apparié, l'hybride adaptative dépasse nettement la recherche plein texte (Δ nDCG@10 = +0,26 ; p < 0,001) et BM25 (+0,08 ; p = 0,03). Elle ne se distingue pas significativement de la recherche sémantique (p = 0,13), ni de l'hybride RRF simple (Δ = −0,003 ; p = 0,81) : sur ce petit corpus, la pondération adaptative n'apporte pas de gain mesurable par rapport à la fusion à poids égaux.

Les résultats complets sont consultables dans la page **Analytics & évaluation** (`evaluation/results/latest_search.json`).

## 8. Tests

```bash
python -m pytest -q
```

Les tests couvrent l'extraction, le découpage, BM25, la fusion RRF, l'analyseur de requêtes, les métriques, le stockage (MongoDB ou stockage local), la recherche de bout en bout, le rendu PDF et le démarrage de chaque page. Sans serveur MongoDB, les tests utilisent automatiquement le stockage local dans un dossier temporaire.

## 9. Structure du projet

```
app.py                     point d'entrée Streamlit et navigation
frontend/                  tableau de bord, composants partagés, style
pages/                     Importation, Bibliothèque, Smart Search, Analytics,
                           Paramètres
backend/                   configuration, base de données, stockage local,
                           dépôt, recherche plein texte, services
processing/                extraction, découpage par page, rendu des pages PDF
ai/                        embeddings, TF-IDF, résumé extractif et mots-clés
engines/                   retrieval/ (BM25, sémantique, fusion, profil de requête)
evaluation/                jeux annotés, métriques, exécution, résultats
dataset/                   corpus de démonstration (18 documents, 6 catégories)
tests/                     tests automatisés
```

## 10. Configuration

| Variable | Défaut | Rôle |
|---|---|---|
| `STORAGE_BACKEND` | `auto` | `auto`, `mongodb` ou `embedded` |
| `MONGO_URI`, `MONGO_DB_NAME` | `mongodb://127.0.0.1:27017`, `docusearch` | Serveur MongoDB |
| `LOCAL_DATA_DIR` | `./data/local_db` | Dossier du stockage local |
| `EMBEDDING_MODEL`, `EMBEDDING_BACKEND` | MiniLM multilingue, `auto` | Modèle d'embeddings (ré-indexer après tout changement) |
| `MAX_FILE_SIZE_MB` | `10` | Taille maximale d'un fichier |

## 11. Limites

- Pas d'OCR : les PDF scannés sans couche texte ne sont pas pris en charge.
- La recherche vectorielle est exacte et calculée en mémoire. C'est adapté à quelques dizaines de milliers de passages ; au-delà, il faudrait un index vectoriel dédié (Atlas Vector Search, HNSW).
- Le stockage local intégré convient à un seul processus et à un volume modéré ; MongoDB reste recommandé au-delà.
- Le jeu d'évaluation est petit (42 requêtes) : les écarts entre méthodes proches ne sont pas significatifs.
- Pas de gestion des utilisateurs.

## 12. Équipe du projet

Groupe 5

- Ali Nouar
- Souhail El Bettachi
- Youssef Benayed
- Mohamed Bakkouri

Master Big Data, Intelligence Artificielle et Applications Avancées — Module NoSQL — 2026-2027.
