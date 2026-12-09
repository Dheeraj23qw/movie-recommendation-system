"""Inference: resolve a title, rank the catalog by cosine similarity, or search by free text.

Similarity is computed for the one queried row against the sparse TF-IDF matrix (O(N) per request)
instead of loading a precomputed dense N x N matrix (O(N^2) memory).
"""

import difflib
import json
from functools import lru_cache
from typing import Any

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import config

CARD_FIELDS = ["title", "year", "genres", "director", "cast", "vote_average", "overview"]


class MovieNotFoundError(LookupError):
    """The title does not resolve to exactly one movie. `suggestions` lists likely matches."""

    def __init__(self, query: str, suggestions: list[str]):
        self.query = query
        self.suggestions = suggestions
        hint = f" Did you mean: {', '.join(suggestions)}?" if suggestions else ""
        super().__init__(f"'{query}' is not in the catalog.{hint}")


class IndexNotBuiltError(FileNotFoundError):
    pass


@lru_cache(maxsize=1)
def load_index():
    """Loads (catalog, sparse TF-IDF matrix, vectorizer) once per process."""
    paths = [config.CATALOG_PATH, config.TFIDF_MATRIX_PATH, config.TFIDF_VECTORIZER_PATH]
    if not all(p.exists() for p in paths):
        raise IndexNotBuiltError("Recommendation index not found. Run `python -m movie_recommender.build` first.")
    catalog = pd.read_csv(config.CATALOG_PATH, keep_default_na=False, dtype={"year": str})
    catalog["vote_average"] = pd.to_numeric(catalog["vote_average"], errors="coerce")
    matrix = sp.load_npz(config.TFIDF_MATRIX_PATH).tocsr()
    if matrix.shape[0] != len(catalog):
        raise ValueError(f"index has {matrix.shape[0]} rows but the catalog has {len(catalog)}")
    return catalog, matrix, joblib.load(config.TFIDF_VECTORIZER_PATH)


@lru_cache(maxsize=1)
def model_metadata() -> dict[str, Any]:
    p = config.MODEL_METADATA_PATH
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def load_recommender_assets():
    """(catalog, matrix) for the dashboard."""
    catalog, matrix, _ = load_index()
    return catalog, matrix


def _card(row: pd.Series) -> dict[str, Any]:
    out = {k: row[k] for k in CARD_FIELDS}
    out["vote_average"] = None if pd.isna(out["vote_average"]) else float(out["vote_average"])
    return out


def resolve_title(query: str, year: str | None = None) -> int:
    """Returns the catalog position of `query`: exact title (case-insensitive), narrowed by year;
    otherwise a unique substring match. Anything ambiguous or unknown raises MovieNotFoundError."""
    catalog, _, _ = load_index()
    q = query.strip().lower()
    if not q:
        raise MovieNotFoundError(query, [])
    titles = catalog["title"].str.lower()
    exact = catalog.index[titles == q]
    if year:
        exact = [i for i in exact if catalog.at[i, "year"] == str(year)]
    if len(exact) == 1:
        return int(exact[0])
    if len(exact) > 1:
        raise MovieNotFoundError(query, [f"{catalog.at[i, 'title']} ({catalog.at[i, 'year']})" for i in exact])
    partial = catalog.index[titles.str.contains(q, regex=False)]
    if len(partial) == 1:
        return int(partial[0])
    names = catalog["title"].tolist()
    suggestions = [names[i] for i in partial[:5]] or difflib.get_close_matches(query.strip(), names, n=5, cutoff=0.5)
    raise MovieNotFoundError(query, suggestions)


def _rank(scores: np.ndarray, exclude: int | None, top_n: int) -> list[tuple[int, float]]:
    if exclude is not None:
        scores = scores.copy()
        scores[exclude] = -np.inf
    # Stable sort: ties are broken by catalog order, so results are deterministic.
    order = np.argsort(-scores, kind="stable")[:top_n]
    return [(int(i), float(scores[i])) for i in order if np.isfinite(scores[i])]


def _check_top_n(top_n: int) -> None:
    if not 1 <= top_n <= config.MAX_TOP_N:
        raise ValueError(f"top_n must be between 1 and {config.MAX_TOP_N}")


def get_recommendations(movie_title: str, top_n: int = 5, year: str | None = None) -> dict[str, Any]:
    """Top-N most similar movies to `movie_title` (the movie itself is excluded)."""
    _check_top_n(top_n)
    catalog, matrix, _ = load_index()
    idx = resolve_title(movie_title, year)
    scores = (matrix @ matrix[idx].T).toarray().ravel()
    recs = []
    for i, s in _rank(scores, idx, top_n):
        card = _card(catalog.iloc[i])
        card["similarity_score"] = round(s, 3)
        card["similarity_pct"] = f"{s * 100:.1f}%"
        recs.append(card)
    q = _card(catalog.iloc[idx])
    return {"query_movie": q["title"], "query_details": q, "status": "success", "recommendations": recs}


def search(text: str, top_n: int = 5) -> list[dict[str, Any]]:
    """Movies whose metadata best matches a free-text description ("heist thriller with a twist")."""
    _check_top_n(top_n)
    catalog, matrix, vectorizer = load_index()
    from .preprocessor import clean_text

    vec = vectorizer.transform([clean_text(text)])
    if vec.nnz == 0:
        return []
    scores = (matrix @ vec.T).toarray().ravel()
    out = []
    for i, s in _rank(scores, None, top_n):
        if s <= 0:
            break
        card = _card(catalog.iloc[i])
        card["similarity_score"] = round(s, 3)
        out.append(card)
    return out
