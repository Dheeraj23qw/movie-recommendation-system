import pytest

from movie_recommender.recommender import MovieNotFoundError, get_recommendations, resolve_title, search
from tests.conftest import requires_index

pytestmark = requires_index


def titles(res):
    return [r["title"] for r in res["recommendations"]]


def test_recommendations_exclude_query_and_are_sorted():
    res = get_recommendations("Interstellar", top_n=8)
    assert "Interstellar" not in titles(res)
    scores = [r["similarity_score"] for r in res["recommendations"]]
    assert scores == sorted(scores, reverse=True)
    assert len(scores) == 8


def test_same_director_ranks_high():
    assert {"Inception", "The Prestige", "The Dark Knight"} & set(titles(get_recommendations("Interstellar")))


def test_case_insensitive_exact_match():
    assert get_recommendations("  interstellar ")["query_movie"] == "Interstellar"


def test_unique_substring_resolves():
    assert get_recommendations("Interstel")["query_movie"] == "Interstellar"


def test_ambiguous_substring_is_not_guessed():
    # "Star Wars" matches two films: the caller gets choices, not an arbitrary pick.
    with pytest.raises(MovieNotFoundError) as e:
        resolve_title("Star Wars")
    assert len(e.value.suggestions) == 2


def test_exact_title_beats_longer_titles():
    # "The Dark Knight" is also a substring of "The Dark Knight Rises".
    assert get_recommendations("The Dark Knight")["query_movie"] == "The Dark Knight"


def test_unknown_title_suggests_and_does_not_fake_results():
    # Regression: unknown titles used to return top-rated movies as "recommendations".
    with pytest.raises(MovieNotFoundError) as e:
        get_recommendations("Interstelar")
    assert "Interstellar" in e.value.suggestions


def test_deterministic():
    assert get_recommendations("Toy Story") == get_recommendations("Toy Story")


@pytest.mark.parametrize("n", [0, 51])
def test_top_n_bounds(n):
    with pytest.raises(ValueError):
        get_recommendations("Interstellar", top_n=n)


def test_free_text_search():
    assert "Interstellar" in [m["title"] for m in search("astronaut wormhole black hole space", top_n=3)]


def test_search_with_no_known_words_is_empty():
    assert search("zzzzqqq") == []
