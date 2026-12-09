"""Text preprocessing and TF-IDF feature extraction pipeline for Movie Recommendation System."""

import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def clean_text(text: str) -> str:
    """Normalizes and cleans raw text string."""
    if not isinstance(text, str):
        return ""
    # Lowercase and strip special characters except spaces
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def person_tokens(names: str) -> str:
    """'Matt Damon, Jessica Chastain' -> 'mattdamon jessicachastain': one token per person,
    so two actors who share only a first name do not look similar."""
    return " ".join(clean_text(n).replace(" ", "") for n in str(names).split(",") if clean_text(n))


def create_metadata_soup(df: pd.DataFrame) -> pd.Series:
    """Combines weighted metadata tokens: Genres (x2), Director (x2), Cast, Keywords, and Overview."""
    soup = []
    for _, row in df.iterrows():
        genres = clean_text(str(row.get("genres", "")))
        director = clean_text(str(row.get("director", ""))).replace(" ", "")
        cast = person_tokens(row.get("cast", ""))
        keywords = clean_text(str(row.get("keywords", "")))
        overview = clean_text(str(row.get("overview", "")))

        # Weighted combination: giving higher emphasis to genre & director matching
        combined = f"{genres} {genres} {director} {director} {cast} {keywords} {overview}"
        soup.append(combined)

    return pd.Series(soup, index=df.index)


def fit_tfidf(df: pd.DataFrame):
    """Fits the TF-IDF vectorizer on the metadata soup. Rows of the returned sparse matrix are
    L2-normalised, so a dot product between two rows is their cosine similarity."""
    tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=5000, sublinear_tf=True)
    matrix = tfidf.fit_transform(create_metadata_soup(df))
    return tfidf, matrix


def compute_tfidf_similarity_matrix(df: pd.DataFrame) -> tuple[TfidfVectorizer, object]:
    """Dense N x N similarity, for analysis in the notebooks only (the service computes one row at a time)."""
    tfidf, matrix = fit_tfidf(df)
    return tfidf, cosine_similarity(matrix, matrix)
