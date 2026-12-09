# 🎬 Content-Based Movie Recommendation Engine

[![CI](https://github.com/Dheeraj23qw/movie-recommendation-system/actions/workflows/ci.yml/badge.svg)](https://github.com/Dheeraj23qw/movie-recommendation-system/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.12%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.9-orange.svg)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-FF4B4B.svg)](https://streamlit.io/)
[![Status](https://img.shields.io/badge/Status-Completed-success.svg)](https://github.com/Dheeraj23qw/movie-recommendation-system)

> An intelligent Content-Based Movie Recommendation System leveraging NLP feature engineering, TF-IDF vectorization, Cosine Similarity matrix indexing, and an interactive Streamlit UI across an enriched corpus of 110+ iconic titles.

📑 **[Technical Architecture & System Specification](./docs/ARCHITECTURE.md)**: Deep dive into vector space models, TF-IDF mathematics, cosine geometry, and engineering tradeoffs.

---

## 📌 1. Problem Overview & Objective

Users frequently look for new movie recommendations that align closely with themes, genres, directors, and aesthetics of films they already love. Unlike collaborative filtering (which requires huge user interaction matrices and suffers from cold-start problems), content-based recommendation leverages item metadata to provide instantaneous, explainable recommendations.

**Objective:**
Build an NLP-driven content recommendation engine that processes multi-attribute metadata ("Metadata Soup") across 110+ curated films spanning sci-fi, drama, animation, horror, romance, war, and classics, returning the Top-$K$ most semantically similar films via Cosine Similarity ranking.

---

## 🧠 2. ML & NLP Concepts Demonstrated

* **Text Preprocessing**: Lowercasing, regex cleaning, non-alphanumeric token stripping, stop-word removal.
* **Metadata Soup Construction**: Engineered weighted token assembly:
  $$\text{Soup} = 2 \times \text{Genres} + 2 \times \text{Director} + \text{Cast} + \text{Keywords} + \text{Overview}$$
* **TF-IDF Vectorization**: Sublinear term-frequency scaling with unigram and bigram extraction (`ngram_range=(1, 2)`).
* **Cosine Similarity Ranking**: Pairwise cosine similarity matrix computation:
  $$\text{Similarity}(u, v) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\| \|\mathbf{v}\|}$$
* **Title Resolution**: exact match first, then a unique substring; ambiguous or unknown titles return "did you mean" suggestions instead of unrelated results.
* **Free-Text Search**: describe a movie ("heist thriller with a twist") and rank the catalog against it with the same TF-IDF space.
* **Offline Evaluation**: genre precision@5, same-director recall@5 and catalog coverage, each against a random baseline.
* **Interactive Streamlit UI**: Instant autocomplete movie search, top-$N$ recommendation cards with match percentages, director/cast credits, and cosine similarity charts.

---

## 🏗️ 3. Architecture & Data Flow

```mermaid
flowchart LR
    A[Movie Metadata Corpus (110+ Titles)] --> B[Text Cleaning & Normalization]
    B --> C[Weighted Metadata Soup Assembly]
    C --> D[TF-IDF Vectorizer]
    D --> E[Cosine Similarity Matrix]
    E --> F[Top-K Nearest Neighbors Indexing]
    F --> G[Streamlit Discovery UI]
```

---

## 🎯 4. Recommendation Showcase (Example: Interstellar)

```text
User selects: Interstellar (2014)

Recommendations:
1. Dune: Part Two (2024) — Sci-Fi / Adventure / Denis Villeneuve
2. Inception (2010) — Sci-Fi / Adventure / Christopher Nolan
3. The Martian (2015) — Sci-Fi / Adventure / Space Survival
4. The Prestige (2006) — Sci-Fi / Mystery / Christopher Nolan
5. Guardians of the Galaxy (2014) — Sci-Fi / Adventure / Space
```

---

## 🖥️ 5. Streamlit App Features

* **🍿 Interactive Discovery**: Choose from curated showcase titles or search any movie in the database.
* **🌟 Selected Film Spotlight**: Displays director, ratings, release year, cast, and storyline overview.
* **✨ Recommendation Grid**: Displays recommended titles with cosine-similarity badges, genre tags, and synopses.
* **🧠 NLP Mechanics**: Interactive Plotly bar chart illustrating the cosine proximity distribution.

---

## 📏 6. Offline Evaluation (k = 5, 112 movies)

| Metric | Recommender | Random baseline |
|:--|--:|--:|
| Genre precision@5 (recommendation shares a genre with the query) | **0.98** | 0.67 |
| Same-director recall@5 (another film by the director is recommended) | **0.98** | 0.08 |
| Catalog coverage@5 (share of movies that appear in some list) | 0.97 | — |

Genres and directors are part of the TF-IDF text, so these numbers confirm the weighting behaves as designed; they are not a measure of user satisfaction, which would need interaction data. `python -m movie_recommender.build` recomputes them and CI fails if they regress.

---

## 🚀 7. How to Run

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dashboard,dev]"
```

| Task | Command |
|:--|:--|
| Build the index and evaluation | `python -m movie_recommender.build` |
| HTTP API | `uvicorn movie_recommender.api:app --port 8000` → docs at `/docs` |
| Dashboard | `streamlit run app.py` |
| Tests and lint | `pytest` · `ruff check src tests app.py` |
| Container | `docker build -t movie-recommender . && docker run -p 8000:8000 movie-recommender` |

### API

| Method | Path | Purpose |
|:--|:--|:--|
| `GET` | `/health` | Liveness |
| `GET` | `/v1/model` | Index version and offline evaluation |
| `GET` | `/v1/recommendations?title=Inception&top_n=5` | Similar movies (optional `year` to pick between same-title films); `404` with suggestions for unknown or ambiguous titles |
| `GET` | `/v1/search?q=heist thriller with a twist` | Free-text search over the catalog |

---

## 🛠️ 8. Production Engineering

* **Scales with the catalog** — the index is a sparse, L2-normalised TF-IDF matrix (`.npz`); similarity is computed for the queried row only. The old dense N × N matrix grows quadratically (≈ 200 MB at 5,000 movies).
* **No pickled DataFrame** — the catalog ships as CSV; only the vectorizer is pickled, and scikit-learn is pinned to the version that built it.
* **Honest misses** — an unknown title used to return top-rated films labelled as recommendations; it now returns `404` with "did you mean" suggestions, and ambiguous titles ("Star Wars") return the choices instead of an arbitrary pick.
* **Better features** — cast members are single tokens (`mattdamon`), so actors who share a first name no longer look similar; missing ratings and dates stay missing instead of being invented (7.5 / 2020).
* **Deterministic** — stable ranking, ties broken by catalog order; no network access at build time (the curated corpus ships in `data/raw/movies.csv`).
* **Safe rendering** — the dashboard escapes every corpus field before inserting it into HTML.
* **Traceable artifacts** — `models/model_metadata.json` records the index version, corpus SHA-256 and library versions; a test fails if they drift apart.
* **Container and CI** — slim, non-root, health-checked image; ruff, formatting and 28 tests on Python 3.12–3.13, plus a Docker build with a smoke test.

---

## 📂 9. Project Structure

```text
movie-recommendation-system/
├── src/movie_recommender/
│   ├── config.py           # Paths (env-overridable), limits
│   ├── data_loader.py      # Curated corpus, cleaning, de-duplication
│   ├── preprocessor.py     # Text cleaning, metadata soup, TF-IDF
│   ├── build.py            # Builds the index, evaluation and metadata
│   ├── evaluate.py         # Offline metrics vs a random baseline
│   ├── recommender.py      # Title resolution, ranking, free-text search
│   └── api.py              # FastAPI service
├── tests/                  # Preprocessing, recommender, evaluation gate, API
├── data/raw/movies.csv     # 112-movie curated corpus
├── models/                 # catalog.csv, tfidf_matrix.npz, tfidf_vectorizer.joblib, evaluation.json, metadata
├── notebooks/              # NLP preprocessing and evaluation
├── app.py                  # Streamlit dashboard
├── Dockerfile
├── pyproject.toml
└── .github/workflows/ci.yml
```
