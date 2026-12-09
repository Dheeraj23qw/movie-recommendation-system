import pytest
from fastapi.testclient import TestClient

from movie_recommender.api import app
from tests.conftest import requires_index

pytestmark = requires_index


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_model_info(client):
    body = client.get("/v1/model").json()
    assert body["model_version"] != "unversioned"
    assert body["evaluation"]["k"] == 5


def test_recommendations(client):
    r = client.get("/v1/recommendations", params={"title": "Inception", "top_n": 3})
    assert r.status_code == 200
    assert len(r.json()["recommendations"]) == 3
    assert r.headers["x-request-id"]


def test_unknown_title_404_with_suggestions(client):
    r = client.get("/v1/recommendations", params={"title": "Incepshun"})
    assert r.status_code == 404
    assert "Inception" in r.json()["detail"]["suggestions"]


def test_bad_params_rejected(client):
    assert client.get("/v1/recommendations", params={"title": "Inception", "top_n": 0}).status_code == 422
    assert client.get("/v1/recommendations", params={"title": "Inception", "year": "20x0"}).status_code == 422
    assert client.get("/v1/recommendations").status_code == 422


def test_search(client):
    r = client.get("/v1/search", params={"q": "mafia family crime"})
    assert r.status_code == 200
    assert r.json()["results"]
