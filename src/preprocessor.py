"""Text preprocessing and TF-IDF feature extraction pipeline for Movie Recommendation System."""

import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from typing import Tuple, List


def clean_text(text: str) -> str:
    """Normalizes and cleans raw text string."""
    if not isinstance(text, str):
        return ""
    # Lowercase and strip special characters except spaces
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def create_metadata_soup(df: pd.DataFrame) -> pd.Series:
    """Combines weighted metadata tokens: Genres (x2), Director (x2), Cast, Keywords, and Overview."""
    soup = []
    for _, row in df.iterrows():
        genres = clean_text(str(row.get("genres", "")))
        director = clean_text(str(row.get("director", ""))).replace(" ", "")
        cast = clean_text(str(row.get("cast", "")))
        keywords = clean_text(str(row.get("keywords", "")))
        overview = clean_text(str(row.get("overview", "")))
        
        # Weighted combination: giving higher emphasis to genre & director matching
        combined = f"{genres} {genres} {director} {director} {cast} {keywords} {overview}"
        soup.append(combined)
        
    return pd.Series(soup, index=df.index)


def compute_tfidf_similarity_matrix(df: pd.DataFrame) -> Tuple[TfidfVectorizer, object]:
    """Generates TF-IDF vectorizer and cosine similarity matrix."""
    df["soup"] = create_metadata_soup(df)
    
    tfidf = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=5000,
        sublinear_tf=True
    )
    
    tfidf_matrix = tfidf.fit_transform(df["soup"])
    similarity_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)
    
    return tfidf, similarity_matrix
