import numpy as np
import pandas as pd

from movie_recommender.data_loader import CURATED_MOVIES, clean_and_prepare_movies
from movie_recommender.preprocessor import clean_text, create_metadata_soup, fit_tfidf, person_tokens


def test_clean_text():
    assert clean_text("  Sci-Fi: The MOVIE!! ") == "sci fi the movie"
    assert clean_text(None) == ""


def test_people_are_single_tokens():
    # Regression: names were split, so every "Matt" looked similar to every other "Matt".
    assert person_tokens("Matt Damon, Jessica Chastain") == "mattdamon jessicachastain"
    assert person_tokens("") == ""


def test_soup_weights_genre_and_director():
    df = pd.DataFrame([{"genres": "Drama", "director": "Jane Doe", "cast": "A B", "keywords": "k", "overview": "o"}])
    soup = create_metadata_soup(df).iloc[0].split()
    assert soup.count("drama") == 2
    assert soup.count("janedoe") == 2


def test_missing_metadata_is_not_invented():
    df = clean_and_prepare_movies(pd.DataFrame([{"title": "X", "genres": "Drama"}]))
    assert pd.isna(df.loc[0, "vote_average"])
    assert df.loc[0, "year"] == ""


def test_duplicates_by_title_and_year_dropped():
    rows = [
        {"title": "A", "release_date": "2000-01-01"},
        {"title": "A", "release_date": "2000-05-01"},
        {"title": "A", "release_date": "2020-01-01"},
    ]
    assert len(clean_and_prepare_movies(pd.DataFrame(rows))) == 2


def test_tfidf_rows_are_unit_length():
    _, m = fit_tfidf(clean_and_prepare_movies(pd.DataFrame(CURATED_MOVIES[:20])))
    norms = np.asarray(m.multiply(m).sum(axis=1)).ravel()
    assert np.allclose(norms, 1.0)
