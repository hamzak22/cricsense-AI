"""CricSense API: FastAPI app, model loading at startup, request logging, ops endpoints.

Run:   uvicorn api.main:app --reload --port 8000      then open http://127.0.0.1:8000/app/
                                                      (API docs: /docs)
"""

import mimetypes
import os
import secrets
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from api.deps import TASKS, ModelStore, get_store, log
from api.routers import matchups, meta, players, predict, recommend, upload
from cricket.config import ROOT

FRONTEND_DIR = ROOT / "frontend"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: load every production model once. Requests reuse the in-memory objects."""
    t0 = time.perf_counter()
    app.state.store = ModelStore()
    app.state.loaded_at = time.time()
    log.info("Models loaded in %.2fs: %s", time.perf_counter() - t0,
             {t: m["version"] for t, m in app.state.store.meta.items()})
    yield
    log.info("Shutting down")


app = FastAPI(
    title="CricSense: Cricket Match Intelligence API",
    description=(
        "PSL ball-by-ball machine learning: live win probability (classification), "
        "projected total (regression), next-over runs (time series), player roles "
        "(PCA + K-Means), matchup rules (Apriori) and a fantasy XI recommender.\n\n"
        "Input types: JSON bodies, numeric query parameters and file uploads."),
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def request_logging(request: Request, call_next):
    """One log line per request (id, method, path, status, latency) + tracing headers."""
    rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:8]
    t0 = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        log.exception("rid=%s %s %s -> unhandled error", rid, request.method, request.url.path)
        raise
    ms = (time.perf_counter() - t0) * 1000
    log.info("rid=%s %s %s -> %d (%.1f ms)", rid, request.method, request.url.path,
             response.status_code, ms)
    response.headers["X-Request-ID"] = rid
    response.headers["X-Process-Time-ms"] = f"{ms:.1f}"
    return response


@app.exception_handler(ValidationError)
async def pydantic_error(_: Request, exc: ValidationError):
    """A schema built inside an endpoint (e.g. /quick, CSV rows) failed: 422, not 500."""
    return JSONResponse(status_code=422, content={"detail": exc.errors(include_url=False,
                                                                       include_context=False)})


for r in (predict.router, upload.router, players.router, matchups.router, recommend.router,
          meta.router):
    app.include_router(r)

# The web page. Optional: an image built without frontend/ still serves the API.
if FRONTEND_DIR.is_dir():
    # Some Windows registries map .js to text/plain, which browsers refuse to run.
    mimetypes.add_type("text/javascript", ".js")
    app.mount("/app", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")


@app.get("/", include_in_schema=False)
def root():
    return {"name": app.title, "app": "/app/", "docs": "/docs", "health": "/health",
            "models": "/models"}


@app.get("/health", tags=["ops"], summary="Liveness and which models are loaded")
def health(store: ModelStore = Depends(get_store)):
    loaded = sorted(store.bundles)
    return {"status": "ok", "models_loaded": loaded,
            "models_missing": [t for t in TASKS if t not in store.bundles]}


@app.get("/models", tags=["ops"], summary="Version, metrics and lineage of every production model")
def models(store: ModelStore = Depends(get_store)):
    keys = ("version", "model_name", "metrics", "created_at", "git_sha", "data_hash", "libs")
    return {t: {k: m.get(k) for k in keys} for t, m in store.meta.items()}


@app.post("/admin/reload", tags=["ops"], summary="Hot-reload production models (needs token)")
def reload_models(request: Request, x_admin_token: str = Header(...)):
    expected = os.getenv("ADMIN_TOKEN", "")
    # No token configured = endpoint disabled. compare_digest avoids timing attacks.
    if not expected or not secrets.compare_digest(x_admin_token, expected):
        raise HTTPException(status_code=403, detail="Forbidden")
    request.app.state.store = ModelStore()
    return {"reloaded": sorted(request.app.state.store.bundles),
            "versions": {t: m["version"] for t, m in request.app.state.store.meta.items()}}
