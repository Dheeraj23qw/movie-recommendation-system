# 🎬 Project 3: Content-Based Movie Recommendation Engine

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.4%2B-orange.svg)](https://scikit-learn.org/)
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
* **Cold-Start & Fallback Handling**: Graceful fallback to critically acclaimed high-rated titles if an unseen/unrecognized query is supplied.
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
1. The Martian (2015) — Sci-Fi / Adventure / Space Survival
2. The Prestige (2006) — Sci-Fi / Mystery / Christopher Nolan
3. Dune: Part Two (2024) — Sci-Fi / Adventure / Denis Villeneuve
4. Inception (2010) — Sci-Fi / Adventure / Christopher Nolan
5. Guardians of the Galaxy (2014) — Sci-Fi / Adventure / Space
```

---

## 🖥️ 5. Streamlit App Features

* **🍿 Interactive Discovery**: Choose from curated showcase titles or search any movie in the database.
* **🌟 Selected Film Spotlight**: Displays director, ratings, release year, cast, and storyline overview.
* **✨ Recommendation Grid**: Displays recommended titles with similarity percentage badges (e.g. `91.2% Match`), genre tags, and synopses.
* **🧠 NLP Mechanics**: Interactive Plotly bar chart illustrating the cosine proximity distribution.

---

## 🚀 6. How to Run Locally

```bash
cd 03-movie-recommendation-system
pip install -r requirements.txt
python src/recommender.py
streamlit run app.py
```

---

## 📂 7. Project Structure

```text
03-movie-recommendation-system/
├── data/
│   ├── raw/                      # Ingested movie datasets
│   └── processed/                # Cleaned movie corpus
├── notebooks/
│   ├── 01_nlp_preprocessing.ipynb
│   └── 02_recommendation_evaluation.ipynb
├── src/
│   ├── __init__.py
│   ├── data_loader.py            # Data ingestion & schema normalization
│   ├── preprocessor.py           # NLP cleaning, Metadata Soup & TF-IDF
│   └── recommender.py            # Similarity computation & ranking
├── models/
│   ├── movies_df.joblib
│   ├── similarity_matrix.joblib
│   └── tfidf_vectorizer.joblib
├── app.py                        # Streamlit web application
├── requirements.txt
└── README.md
```
