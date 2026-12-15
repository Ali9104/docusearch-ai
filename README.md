
# DocuSearch AI

## Plateforme intelligente de recherche et d'analyse documentaire basée sur l'intelligence artificielle

Mini-projet du module NoSQL réalisé dans le cadre du Master Big Data, Intelligence Artificielle et Applications Avancées.

**Groupe 5 — Année universitaire 2026-2027**

## 1. Présentation

DocuSearch AI est une application de gestion et de recherche documentaire permettant d'importer, d'analyser, d'indexer et de rechercher des documents PDF et TXT.

L'objectif est de faciliter l'accès à l'information sans devoir consulter manuellement chaque document.

La plateforme combine une recherche textuelle basée sur MongoDB et une recherche sémantique utilisant un modèle d'intelligence artificielle préentraîné.

## 2. Fonctionnalités

- Importation de documents PDF et TXT.
- Extraction et nettoyage automatique du texte.
- Détection des doublons par empreinte SHA-256.
- Génération automatique de résumés extractifs.
- Extraction de mots-clés par TF-IDF.
- Découpage des documents en passages.
- Génération de vecteurs de 384 dimensions.
- Stockage des documents et des embeddings dans MongoDB.
- Recherche textuelle classique.
- Recherche sémantique par similarité cosinus.
- Comparaison des deux méthodes de recherche.
- Gestion des documents : création, consultation, modification et suppression.
- Filtrage par catégorie.
- Tableau de bord interactif.
- Exportation des statistiques au format CSV.

## 3. Technologies utilisées

| Technologie | Utilisation |
|---|---|
| Python 3.11 | Langage principal |
| MongoDB 7 | Base de données NoSQL |
| PyMongo | Communication avec MongoDB |
| Streamlit | Interface utilisateur |
| Sentence Transformers | Vectorisation sémantique |
| PyMuPDF | Extraction du texte des PDF |
| Scikit-learn | Analyse textuelle et TF-IDF |
| NumPy | Calcul de similarité |
| Pandas | Manipulation des données |
| Plotly | Visualisation des statistiques |
| Docker Compose | Déploiement de MongoDB |
| Pytest | Tests automatisés |
| Git et GitHub | Gestion des versions |

## 4. Architecture

```mermaid
flowchart TD
    A[Utilisateur] --> B[Interface Streamlit]
    B --> C[Services applicatifs]
    C --> D[Extraction PDF et TXT]
    D --> E[Analyse textuelle]
    E --> F[Découpage et vectorisation]
    F --> G[(MongoDB)]
    C --> H[Recherche classique]
    C --> I[Recherche sémantique]
    H --> G
    I --> G
    H --> J[Résultats]
    I --> J
    J --> B
    C --> K[Statistiques]
    K --> G
```

L'application repose sur une architecture modulaire séparant l'interface utilisateur, la logique métier, le traitement documentaire, l'intelligence artificielle et la persistance des données.

## 5. Structure du projet

```text
docusearch-ai/
├── ai/
│   ├── analysis.py
│   ├── embeddings.py
│   └── semantic_search.py
├── backend/
│   ├── config.py
│   ├── database.py
│   ├── repository.py
│   ├── search.py
│   └── services.py
├── processing/
│   └── document_loader.py
├── frontend/
│   ├── assets/
│   ├── components.py
│   └── home.py
├── pages/
│   ├── 1_Importation.py
│   ├── 2_Bibliotheque.py
│   ├── 3_Recherche.py
│   └── 4_Statistiques.py
├── dataset/
│   ├── pdf/
│   └── txt/
├── docs/
├── tests/
├── .streamlit/
├── .env.example
├── .gitignore
├── app.py
├── import_dataset.py
├── benchmark_search.py
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## 6. Base de données MongoDB

La base de données utilise principalement deux collections.

### Collection documents

Contient les métadonnées et le contenu des documents :

- Identifiant unique
- Titre et nom du fichier
- Format et catégorie
- Texte intégral
- Résumé automatique
- Mots-clés
- Nombre de mots
- Taille du fichier
- Empreinte SHA-256
- Date de création
- Date de modification

### Collection chunks

Contient les passages vectorisés :

- Identifiant du document associé
- Position du passage
- Contenu textuel
- Embedding de 384 dimensions

### Indexation

Plusieurs index MongoDB sont utilisés :

- Index unique sur l'empreinte SHA-256.
- Index textuel pondéré sur le titre et le contenu.
- Index sur la catégorie.
- Index sur la date de création.
- Index composé sur la catégorie et la date.
- Index unique composé sur le document et la position du passage.

Cette organisation permet de séparer les métadonnées documentaires des représentations vectorielles.

## 7. Intelligence artificielle

Le modèle utilisé est :

`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`

Il s'agit d'un modèle préentraîné multilingue produisant des embeddings de 384 dimensions.

Le modèle fonctionne localement sur CPU et ne nécessite aucune API externe pour effectuer les recherches.

Aucun entraînement supplémentaire n'a été réalisé.

La recherche sémantique repose sur le calcul de similarité cosinus entre le vecteur de la requête et les vecteurs des passages stockés dans MongoDB.

Le classement vectoriel est effectué en Python.

## 8. Installation

### Prérequis

- Python 3.11
- Git
- Docker Desktop
- Connexion Internet pour l'installation des dépendances et le téléchargement initial du modèle

### Cloner le dépôt

```powershell
git clone https://github.com/Ali9104/docusearch-ai.git
cd docusearch-ai
```

L'accès au dépôt nécessite les autorisations appropriées.

### Créer un environnement virtuel

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Installer les dépendances

```powershell
python -m pip install -r requirements.txt
```

### Configurer les variables d'environnement

```powershell
Copy-Item .env.example .env
```

Renseigner le fichier `.env` avec une configuration locale :

```env
MONGO_URI=mongodb://localhost:27017/
MONGO_DB_NAME=docusearch
EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
```

Le fichier `.env` est exclu du dépôt Git.

### Démarrer MongoDB

```powershell
docker compose up -d
```

### Initialiser la base de données

```powershell
python -m backend.database
```

### Importer le corpus documentaire

```powershell
python import_dataset.py
```

### Lancer l'application

```powershell
python -m streamlit run app.py
```

L'application est accessible à l'adresse :

http://localhost:8501

## 9. Corpus documentaire

Le corpus pédagogique a été constitué pour tester les fonctionnalités de la plateforme.

| Indicateur | Valeur |
|---|---:|
| Documents | 18 |
| Fichiers PDF | 12 |
| Fichiers TXT | 6 |
| Catégories | 6 |
| Mots analysés | 1 341 |
| Passages vectorisés | 22 |
| Dimensions des embeddings | 384 |

Les catégories représentées sont :

- Big Data
- Cloud
- Intelligence artificielle
- NoSQL
- Réseaux
- Sécurité

Le corpus contient des documents en français et en anglais.

## 10. Interface utilisateur

L'application comporte cinq pages principales :

### Accueil

Présentation de la plateforme, indicateurs principaux et accès aux fonctionnalités.

### Importation

Sélection des fichiers, catégorisation, analyse automatique, indexation et détection des doublons.

### Bibliothèque

Consultation des documents, résumés, mots-clés et textes intégraux. Modification et suppression des documents.

### Recherche

Recherche classique, recherche sémantique et comparaison des résultats avec mesure du temps de réponse.

### Tableau de bord

Visualisation des statistiques, répartition par catégorie et format, indicateurs documentaires et exportation CSV.

## 11. Tests automatisés

Exécuter la suite complète :

```powershell
python -m pytest tests/ -v --tb=short
```

### Résultats obtenus le 15 décembre 2026

| Module | Tests exécutés | Réussis |
|---|---:|---:|
| Backend MongoDB | 31 | 31 |
| Intelligence artificielle | 37 | 36 |
| Extraction documentaire | 22 | 22 |
| Intégration applicative | 20 | 20 |
| Interface Streamlit | 5 | 5 |
| Total | 115 | 114 |

```text
114 passed, 1 xfailed in 28.96s
```

- Taux de réussite : 99,13 %.
- Aucun échec inattendu.
- Un échec attendu concernant la pertinence du classement sémantique d'une requête liée au Cloud Computing.

Les tests d'intégration utilisent des bases MongoDB temporaires et des composants IA simulés pour vérifier la logique applicative de manière reproductible.

Des tests distincts utilisent également le véritable modèle préentraîné.

## 12. Benchmark des recherches

Exécuter :

```powershell
python benchmark_search.py
```

Six requêtes ont été utilisées pour comparer les deux méthodes.

| Indicateur | Recherche classique | Recherche sémantique |
|---|---:|---:|
| Document attendu en première position | 5/6 | 4/6 |
| Précision Top-1 | 83,33 % | 66,67 % |
| Document attendu dans les trois premiers | 6/6 | 5/6 |
| Temps moyen de réponse | 4,00 ms | 46,68 ms |

La recherche classique présente de meilleures performances globales sur ce petit corpus.

Cependant, la recherche sémantique apporte un avantage sur certaines formulations exprimant une idée sans reprendre directement les mots du document attendu.

Par exemple, pour la requête « Transformer des phrases en vecteurs numériques », la recherche sémantique classe le document sur les embeddings en première position, contrairement à la recherche classique.

Ces résultats restent propres au corpus et aux conditions expérimentales utilisés.

## 13. Validation fonctionnelle

Un scénario complet a été réalisé depuis l'interface :

1. Importation d'un document TXT sur Docker.
2. Détection d'une seconde importation identique.
3. Consultation du résumé et des mots-clés.
4. Modification du titre en « Introduction à Docker ».
5. Recherche du document modifié.
6. Suppression du document et de ses passages.
7. Vérification des statistiques finales.

| Indicateur | Avant | Après importation | Après suppression |
|---|---:|---:|---:|
| Documents | 18 | 19 | 18 |
| Mots | 1 341 | 1 366 | 1 341 |
| Passages | 22 | 23 | 22 |

La recherche textuelle du document modifié a été réalisée en 3,06 ms.

Le retour aux statistiques initiales confirme la cohérence des opérations réalisées.

## 14. Limites et perspectives

### Limites actuelles

- Corpus expérimental de taille réduite.
- Taille maximale de 10 Mo par fichier.
- Absence de reconnaissance optique de caractères pour les PDF numérisés.
- Pertinence sémantique dépendante du modèle préentraîné.
- Calcul de similarité vectorielle effectué en Python.
- Absence de système d'authentification multi-utilisateur.
- Temps de chargement initial du modèle supérieur aux recherches suivantes.

### Perspectives d'amélioration

- Intégration d'une recherche hybride.
- Utilisation d'un index vectoriel spécialisé.
- Ajout de la reconnaissance optique de caractères.
- Extension du corpus documentaire.
- Gestion des utilisateurs et des permissions.
- Évaluation sur un corpus plus volumineux.

## 15. Équipe du projet

Groupe 5

- Ali Nouar
- Souhail El Bettachi
- Youssef Benayed
- Mohamed Bakkouri

Master Big Data, Intelligence Artificielle et Applications Avancées.

Module : NoSQL.

Année universitaire : 2026-2027.

## 16. Conclusion

DocuSearch AI illustre l'intégration d'une base de données NoSQL avec des techniques de traitement automatique du langage naturel.

Le projet met en évidence la flexibilité du modèle documentaire de MongoDB, l'intérêt de l'indexation textuelle et les possibilités offertes par les représentations vectorielles.

La plateforme constitue un prototype fonctionnel de recherche et de gestion documentaire intelligente.
