"""HTTP API for movie recommendations.

Run: uvicorn movie_recommender.api:app --host 0.0.0.0 --port 8000
"""

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query, Request

from . import config
from .recommender import MovieNotFoundError, get_recommendations, load_index, model_metadata, search

log = logging.getLogger("movie_recommender.api")
logging.basicConfig(level=logging.INFO, format='{"ts":"%(asctime)s","level":"%(levelname)s","msg":%(message)s}')


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_index()  # fail at startup, not on the first request
    yield


app = FastAPI(title="Movie Recommendation Engine", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def access_log(request: Request, call_next):
    # Logs method, path, status and latency only: never query strings.
    rid = request.headers.get("x-request-id") or uuid.uuid4().hex
    start = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - start) * 1000
    response.headers["x-request-id"] = rid
    log.info('"%s %s %d %.1fms rid=%s"', request.method, request.url.path, response.status_code, ms, rid)
    return response


def _version() -> str:
    return model_metadata().get("model_version", "unversioned")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/v1/model")
def model_info():
    import json

    metrics = json.loads(config.METRICS_PATH.read_text(encoding="utf-8")) if config.METRICS_PATH.exists() else None
    return {"model_version": _version(), "evaluation": metrics, "metadata": model_metadata()}


@app.get("/v1/recommendations")
def recommendations(
    title: str = Query(min_length=1, max_length=200),
    year: str | None = Query(default=None, pattern=r"^\d{4}$"),
    top_n: int = Query(default=5, ge=1, le=config.MAX_TOP_N),
):
    try:
        res = get_recommendations(title, top_n=top_n, year=year)
    except MovieNotFoundError as e:
        raise HTTPException(status_code=404, detail={"message": str(e), "suggestions": e.suggestions}) from e
    return {"movie": res["query_details"], "recommendations": res["recommendations"], "model_version": _version()}


@app.get("/v1/search")
def search_movies(q: str = Query(min_length=2, max_length=300), top_n: int = Query(default=5, ge=1, le=config.MAX_TOP_N)):
    return {"results": search(q, top_n=top_n), "model_version": _version()}
