"""Quality gate on the offline evaluation written by `python -m movie_recommender.build`."""

import json

from movie_recommender import config
from movie_recommender.data_loader import sha256_file
from tests.conftest import requires_index

pytestmark = requires_index


def _m():
    return json.loads(config.METRICS_PATH.read_text(encoding="utf-8"))


def test_beats_random_on_genre_precision():
    m = _m()
    assert m["genre_precision_at_k"] >= 0.9
    assert m["genre_precision_at_k"] - m["genre_precision_at_k_random"] >= 0.2


def test_finds_same_director_films():
    assert _m()["same_director_recall_at_k"] >= 0.8


def test_recommendations_are_not_a_popularity_list():
    assert _m()["catalog_coverage_at_k"] >= 0.8


def test_metadata_matches_index():
    meta = json.loads(config.MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    assert meta["model_version"] == sha256_file(config.TFIDF_MATRIX_PATH)[:12]
