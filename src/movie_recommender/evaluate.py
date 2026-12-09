"""Offline evaluation of the recommender, with a random baseline for comparison.

There are no user ratings in the corpus, so relevance is approximated from metadata the ranking
can only partly see: a recommendation counts as relevant when it shares a genre with the query.
"""

import numpy as np
import pandas as pd


def _genres(s: str) -> set[str]:
    return set(str(s).split())


def evaluate(catalog: pd.DataFrame, matrix, k: int = 5, seed: int = 0) -> dict:
    n = len(catalog)
    genres = [_genres(g) for g in catalog["genres"]]
    directors = catalog["director"].tolist()
    sims = (matrix @ matrix.T).toarray()
    np.fill_diagonal(sims, -np.inf)
    top = np.argsort(-sims, axis=1, kind="stable")[:, :k]

    rng = np.random.default_rng(seed)
    rand = np.array([rng.choice([j for j in range(n) if j != i], size=k, replace=False) for i in range(n)])

    def genre_precision(lists):
        return float(np.mean([np.mean([bool(genres[i] & genres[j]) for j in row]) for i, row in enumerate(lists)]))

    def director_recall(lists):
        # Of queries whose director has another film in the catalog, how often one is recommended.
        hits = [any(directors[j] == directors[i] for j in row) for i, row in enumerate(lists) if directors.count(directors[i]) > 1]
        return float(np.mean(hits)) if hits else None

    return {
        "k": k,
        "movies": n,
        "genre_precision_at_k": genre_precision(top),
        "genre_precision_at_k_random": genre_precision(rand),
        "same_director_recall_at_k": director_recall(top),
        "same_director_recall_at_k_random": director_recall(rand),
        "catalog_coverage_at_k": float(len(set(top.ravel())) / n),
    }
