"""Recommendation engine, inference, and serialization for Content-Based Movie Recommender."""

import os
import sys
import joblib
import pandas as pd
from typing import List, Dict, Any

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_loader import load_raw_movies_data, clean_and_prepare_movies
from preprocessor import compute_tfidf_similarity_matrix

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
SIMILARITY_PATH = os.path.join(MODELS_DIR, "similarity_matrix.joblib")
MOVIES_PATH = os.path.join(MODELS_DIR, "movies_df.joblib")
TFIDF_PATH = os.path.join(MODELS_DIR, "tfidf_vectorizer.joblib")

_MOVIES_DF = None
_SIMILARITY_MATRIX = None


def load_recommender_assets():
    """Loads precomputed similarity matrix and movies database."""
    global _MOVIES_DF, _SIMILARITY_MATRIX
    if _MOVIES_DF is None or _SIMILARITY_MATRIX is None:
        if not os.path.exists(SIMILARITY_PATH) or not os.path.exists(MOVIES_PATH):
            print("Building recommender assets on first launch...", flush=True)
            build_and_save_recommender()
        _MOVIES_DF = joblib.load(MOVIES_PATH)
        _SIMILARITY_MATRIX = joblib.load(SIMILARITY_PATH)
    return _MOVIES_DF, _SIMILARITY_MATRIX


def build_and_save_recommender():
    """Builds TF-IDF similarity matrix and exports artifacts."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    df_raw = load_raw_movies_data()
    df_clean = clean_and_prepare_movies(df_raw)
    
    print(f"Fitting TF-IDF on {len(df_clean)} movie metadata documents...", flush=True)
    tfidf, sim_matrix = compute_tfidf_similarity_matrix(df_clean)
    
    joblib.dump(df_clean, MOVIES_PATH)
    joblib.dump(sim_matrix, SIMILARITY_PATH)
    joblib.dump(tfidf, TFIDF_PATH)
    print(f"Saved recommendation assets to: {MODELS_DIR}", flush=True)


def get_recommendations(movie_title: str, top_n: int = 5) -> Dict[str, Any]:
    """Retrieves top N content-based recommendations for the given movie."""
    movies_df, sim_matrix = load_recommender_assets()
    
    # Case-insensitive search
    match = movies_df[movies_df["title"].str.lower() == movie_title.strip().lower()]
    
    # Fallback to partial substring search
    if match.empty:
        match = movies_df[movies_df["title"].str.lower().str.contains(movie_title.strip().lower(), regex=False)]
        
    if match.empty:
        # Fallback to top-rated movies across popular genres
        top_fallback = movies_df.sort_values(by="vote_average", ascending=False).head(top_n)
        return {
            "query_movie": movie_title,
            "status": "fallback_not_found",
            "message": f"Movie '{movie_title}' not found in database. Showing critically acclaimed top recommendations.",
            "recommendations": top_fallback.to_dict(orient="records")
        }
        
    idx = match.index[0]
    matched_movie = movies_df.iloc[idx].to_dict()
    
    # Get pairwise similarity scores for this movie
    sim_scores = list(enumerate(sim_matrix[idx]))
    
    # Sort descending by similarity score
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    
    # Explicitly exclude the query movie instead of assuming it's at index 0
    sim_scores = [s for s in sim_scores if s[0] != idx]
    top_indices = [i for i, score in sim_scores[:top_n]]
    scores = [float(score) for i, score in sim_scores[:top_n]]
    
    recs = []
    for i, rank_idx in enumerate(top_indices):
        m = movies_df.iloc[rank_idx].to_dict()
        m["similarity_score"] = round(scores[i], 3)
        m["similarity_pct"] = f"{scores[i] * 100:.1f}%"
        recs.append(m)
        
    return {
        "query_movie": matched_movie["title"],
        "query_details": matched_movie,
        "status": "success",
        "recommendations": recs
    }


if __name__ == "__main__":
    build_and_save_recommender()
    print("\nTesting Recommendations for 'Interstellar':")
    results = get_recommendations("Interstellar", top_n=5)
    for idx, rec in enumerate(results["recommendations"], 1):
        print(f"{idx}. {rec['title']} ({rec.get('year', '')}) — Similarity: {rec.get('similarity_pct', 'N/A')} | Genres: {rec.get('genres', '')}")
