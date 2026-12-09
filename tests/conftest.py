import pytest

from movie_recommender import config

requires_index = pytest.mark.skipif(not config.CATALOG_PATH.exists(), reason="index not built")
