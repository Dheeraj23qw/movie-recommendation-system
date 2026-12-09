"""Filesystem locations and limits, overridable through environment variables for container deployments."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODELS_DIR = Path(os.environ.get("MOVIES_MODELS_DIR", PROJECT_ROOT / "models"))
DATA_DIR = Path(os.environ.get("MOVIES_DATA_DIR", PROJECT_ROOT / "data"))

RAW_MOVIES_PATH = DATA_DIR / "raw" / "movies.csv"
PROCESSED_DATA_PATH = DATA_DIR / "processed" / "cleaned_movies.csv"

# Index artifacts: no pickled DataFrame and no dense N x N matrix.
CATALOG_PATH = MODELS_DIR / "catalog.csv"
TFIDF_MATRIX_PATH = MODELS_DIR / "tfidf_matrix.npz"
TFIDF_VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.joblib"
METRICS_PATH = MODELS_DIR / "evaluation.json"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"

MAX_TOP_N = 50
