"""Builds the recommendation index and its evaluation.

Run: python -m movie_recommender.build
"""

import json
import platform
from datetime import UTC, datetime

import joblib
import scipy.sparse as sp
import sklearn

from . import config
from .data_loader import clean_and_prepare_movies, load_raw_movies_data, sha256_file
from .evaluate import evaluate
from .preprocessor import fit_tfidf
from .recommender import CARD_FIELDS


def build_and_save_recommender() -> dict:
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    catalog = clean_and_prepare_movies(load_raw_movies_data())
    print(f"Fitting TF-IDF on {len(catalog)} movies...", flush=True)
    vectorizer, matrix = fit_tfidf(catalog)

    catalog[CARD_FIELDS].to_csv(config.CATALOG_PATH, index=False)
    sp.save_npz(config.TFIDF_MATRIX_PATH, matrix.tocsr())
    joblib.dump(vectorizer, config.TFIDF_VECTORIZER_PATH)

    metrics = evaluate(catalog, matrix)
    config.METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    meta = {
        "model_version": sha256_file(config.TFIDF_MATRIX_PATH)[:12],
        "corpus_sha256": sha256_file(config.RAW_MOVIES_PATH),
        "movies": len(catalog),
        "vocabulary": len(vectorizer.vocabulary_),
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
    }
    config.MODEL_METADATA_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)
    print(f"Saved index to {config.MODELS_DIR} (version {meta['model_version']})", flush=True)
    return metrics


if __name__ == "__main__":
    build_and_save_recommender()
