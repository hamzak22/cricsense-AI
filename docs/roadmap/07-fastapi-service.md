# Module 7 — Model Serving with FastAPI

**Brief objective covered:** Objective 1. Serve real-time predictions, handle different input types (JSON, file uploads, numeric features), and provide efficient model loading, logging and a maintainable structure.
**Time budget:** Day 8
**Depends on:** production models in `models/` (Module 5/6)

---

## 1. Endpoint design

| Method | Path | Input type | Task |
|---|---|---|---|
| GET | `/health` | — | Liveness + which models are loaded (used by Docker HEALTHCHECK and CI smoke test) |
| GET | `/models` | — | Version, metrics and created date of every production model |
| POST | `/predict/win-probability` | **JSON body** | Classification |
| GET | `/predict/win-probability/quick?target=180&score=120&wickets=4&balls_bowled=90&venue=...` | **Numeric query params** | Classification |
| POST | `/predict/final-score` | JSON body | Regression |
| POST | `/predict/next-overs` | JSON body (list of runs per over) | Time series |
| GET | `/players/search?q=babar` | Query | Fuzzy name lookup |
| GET | `/players/{name}/role` | Path param | Clustering result + PCA coordinates |
| GET | `/players/roles?kind=bat&role=Finisher` | Query | Players in a cluster |
| GET | `/matchups/rules?phase=death&outcome=wicket&limit=10` | Query | Association rules |
| GET | `/matchups/head-to-head?batter=...&bowler=...` | Query | Raw pair statistics (≥ 20 balls) |
| POST | `/recommend/fantasy-xi` | JSON body | Recommender |
| POST | `/upload/match` | **File upload** (Cricsheet JSON) | Parses a match and returns the ball-by-ball win-probability curve |
| POST | `/upload/score-batch` | **File upload** (CSV) | Batch final-score predictions |
| POST | `/admin/reload` | Header token | Hot-reload models after retraining (Compose) |

Swagger UI is generated automatically at `/docs`. It doubles as your demo front-end in the viva.

---

## 2. Implementation guide

### 2.1 Model store and dependency injection: `api/deps.py`
```python
import json
from datetime import datetime, timezone
from pathlib import Path

from fastapi import HTTPException, Request

from cricket.config import MODELS_DIR, VENUE_ALIASES
from cricket.logging_utils import get_logger
from cricket.models.registry import load_production

log = get_logger("api")
TASKS = ["win_prob", "final_score", "timeseries", "clustering", "association", "recommender"]
PRED_LOG = Path("logs/predictions.jsonl")

class ModelStore:
    """Loads every production bundle ONCE. Requests only read from memory."""
    def __init__(self, models_dir: Path = MODELS_DIR):
        self.bundles, self.meta = {}, {}
        for t in TASKS:
            try:
                self.bundles[t], self.meta[t] = load_production(t, models_dir)
            except FileNotFoundError:
                log.warning("No production model for '%s'; its endpoints will return 503", t)

    def get(self, task: str) -> dict:
        if task not in self.bundles:
            raise HTTPException(status_code=503, detail=f"Model '{task}' is not available")
        return self.bundles[task]

    def version(self, task: str) -> str:
        return self.meta.get(task, {}).get("version", "none")

def get_store(request: Request) -> ModelStore:
    return request.app.state.store

def normalise_venue(v: str) -> str:
    return VENUE_ALIASES.get(v.strip(), v.strip())

def log_prediction(endpoint: str, inputs: dict, output: dict, version: str) -> None:
    """Append-only log of predictions: the raw material for future monitoring/drift checks."""
    PRED_LOG.parent.mkdir(exist_ok=True)
    with PRED_LOG.open("a") as f:
        f.write(json.dumps({"ts": datetime.now(timezone.utc).isoformat(), "endpoint": endpoint,
                            "version": version, "inputs": inputs, "output": output}) + "\n")
```

### 2.2 Request/response schemas: `api/schemas.py` (Pydantic v2)
```python
from datetime import date
from typing import Literal
from pydantic import BaseModel, Field, model_validator

class ChaseState(BaseModel):
    target: int = Field(..., ge=1, le=400, examples=[181])
    score: int = Field(..., ge=0, le=400, examples=[120])
    wickets: int = Field(..., ge=0, le=9, examples=[4])
    balls_bowled: int = Field(..., ge=0, le=119, examples=[90])
    venue: str = Field(..., min_length=3, examples=["Gaddafi Stadium, Lahore"])

    @model_validator(mode="after")
    def chase_not_finished(self):
        if self.score >= self.target:
            raise ValueError("score must be below target (the chase is already won)")
        return self

class WinProbResponse(BaseModel):
    win_probability: float
    runs_needed: int
    balls_left: int
    required_run_rate: float
    venue_known: bool
    model_version: str

class ScoreState(BaseModel):
    overs_done: int = Field(..., ge=5, le=19)
    runs: int = Field(..., ge=0, le=300)
    wickets: int = Field(..., ge=0, le=9)
    runs_last3: int = Field(..., ge=0, le=110)
    wkts_last3: int = Field(..., ge=0, le=9)
    venue: str
    year: int = Field(default_factory=lambda: date.today().year, ge=2016, le=2100)

class ScoreResponse(BaseModel):
    projected_total: float
    heuristic_total: float          # CRR × 20, shown for comparison
    model_version: str

class NextOversRequest(BaseModel):
    runs_per_over: list[int] = Field(..., min_length=3, max_length=19)
    wickets: int = Field(..., ge=0, le=9)
    innings: Literal[1, 2] = 1
    year: int = Field(default_factory=lambda: date.today().year)

class FantasyRequest(BaseModel):
    venue: str
    team1: str
    team2: str
    squad1: list[str] = Field(..., min_length=11, max_length=11)
    squad2: list[str] = Field(..., min_length=11, max_length=11)
```
**Why the schemas matter:** invalid input (11 wickets, negative runs, a chase already won) is rejected with a **422** and a clear message *before* it reaches the model. Models silently return garbage for out-of-range inputs.

### 2.3 App, lifespan and logging middleware: `api/main.py`
```python
import os
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Request

from api.deps import ModelStore, get_store, log
from api.routers import matchups, players, predict, recommend, upload

@asynccontextmanager
async def lifespan(app: FastAPI):
    t0 = time.perf_counter()
    app.state.store = ModelStore()
    log.info("Models loaded in %.2fs: %s", time.perf_counter() - t0,
             {t: m["version"] for t, m in app.state.store.meta.items()})
    yield
    log.info("Shutting down")

app = FastAPI(
    title="Cricket Match Intelligence API",
    description="PSL ball-by-ball ML: win probability, score projection, run-rate forecasting, "
                "player roles, matchup rules and fantasy XI recommendations.",
    version="1.0.0",
    lifespan=lifespan,
)

@app.middleware("http")
async def request_logging(request: Request, call_next):
    rid = request.headers.get("X-Request-ID", uuid.uuid4().hex[:8])
    t0 = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - t0) * 1000
    log.info("rid=%s %s %s -> %d (%.1f ms)", rid, request.method, request.url.path,
             response.status_code, ms)
    response.headers["X-Request-ID"] = rid
    response.headers["X-Process-Time-ms"] = f"{ms:.1f}"
    return response

for r in (predict.router, players.router, matchups.router, recommend.router, upload.router):
    app.include_router(r)

@app.get("/health", tags=["ops"])
def health(store: ModelStore = Depends(get_store)):
    return {"status": "ok", "models_loaded": sorted(store.bundles)}

@app.get("/models", tags=["ops"])
def models(store: ModelStore = Depends(get_store)):
    return {t: {k: m[k] for k in ("version", "model_name", "metrics", "created_at", "git_sha")}
            for t, m in store.meta.items()}

@app.post("/admin/reload", tags=["ops"])
def reload_models(request: Request, x_admin_token: str = Header(...)):
    if x_admin_token != os.getenv("ADMIN_TOKEN", ""):
        raise HTTPException(status_code=403, detail="Forbidden")
    request.app.state.store = ModelStore()
    return {"reloaded": sorted(request.app.state.store.bundles)}
```

### 2.4 Prediction router: `api/routers/predict.py`
```python
import pandas as pd
from fastapi import APIRouter, Depends, Query

from api.deps import ModelStore, get_store, log_prediction, normalise_venue
from api.schemas import (ChaseState, NextOversRequest, ScoreResponse, ScoreState,
                         WinProbResponse)
from cricket.features.score import score_features
from cricket.features.timeseries import project_innings
from cricket.features.win_prob import chase_features

router = APIRouter(prefix="/predict", tags=["predictions"])

def _win_prob(req: ChaseState, store: ModelStore) -> WinProbResponse:
    b = store.get("win_prob")
    venue = normalise_venue(req.venue)
    X = chase_features(req.target, req.score, req.wickets, req.balls_bowled, venue)
    p = float(b["model"].predict_proba(X[b["features"]])[0, 1])
    out = WinProbResponse(
        win_probability=round(p, 4), runs_needed=int(X.runs_needed[0]),
        balls_left=int(X.balls_left[0]), required_run_rate=round(float(X.required_rr[0]), 2),
        venue_known=venue in b.get("venues", []), model_version=store.version("win_prob"))
    log_prediction("win_prob", req.model_dump(), out.model_dump(), out.model_version)
    return out

@router.post("/win-probability", response_model=WinProbResponse)
def win_probability(req: ChaseState, store: ModelStore = Depends(get_store)):
    return _win_prob(req, store)

@router.get("/win-probability/quick", response_model=WinProbResponse)
def win_probability_quick(target: int = Query(..., ge=1), score: int = Query(..., ge=0),
                          wickets: int = Query(..., ge=0, le=9),
                          balls_bowled: int = Query(..., ge=0, le=119),
                          venue: str = Query("Gaddafi Stadium, Lahore"),
                          store: ModelStore = Depends(get_store)):
    return _win_prob(ChaseState(target=target, score=score, wickets=wickets,
                                balls_bowled=balls_bowled, venue=venue), store)

@router.post("/final-score", response_model=ScoreResponse)
def final_score(req: ScoreState, store: ModelStore = Depends(get_store)):
    b = store.get("final_score")
    X = score_features(req.overs_done, req.runs, req.wickets, req.runs_last3, req.wkts_last3,
                       normalise_venue(req.venue), req.year)
    pred = float(b["model"].predict(X[b["features"]])[0])
    return ScoreResponse(projected_total=round(pred, 1),
                         heuristic_total=round(req.runs / req.overs_done * 20, 1),
                         model_version=store.version("final_score"))

@router.post("/next-overs")
def next_overs(req: NextOversRequest, store: ModelStore = Depends(get_store)):
    b = store.get("timeseries")
    curve = project_innings(b["model"], req.runs_per_over, req.wickets, req.innings, req.year)
    n = len(req.runs_per_over)
    return {"actual": curve[:n], "forecast": [round(x, 2) for x in curve[n:]],
            "projected_total": round(sum(curve), 1), "model_version": store.version("timeseries")}
```
> Endpoints are plain `def`, not `async def`, because prediction is CPU-bound. FastAPI runs `def` endpoints in a thread pool, so one slow request doesn't block the event loop. `async def` is for I/O waits (DB, HTTP calls).

The `ChaseState(...)` call inside `/quick` can raise a Pydantic `ValidationError` (e.g. score ≥ target). Register a handler in `main.py` that converts it to a 422:
```python
from fastapi.responses import JSONResponse
from pydantic import ValidationError

@app.exception_handler(ValidationError)
async def pydantic_error(_, exc: ValidationError):
    return JSONResponse(status_code=422, content={"detail": exc.errors(include_url=False)})
```

### 2.5 File upload router: `api/routers/upload.py`
```python
import io
import json

import pandas as pd
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from api.deps import ModelStore, get_store
from cricket.features.win_prob import build_win_prob_dataset
from cricket.ingest.parser import parse_match

router = APIRouter(prefix="/upload", tags=["file upload"])
MAX_BYTES = 2_000_000

async def _read_limited(file: UploadFile) -> bytes:
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="File too large (max 2 MB)")
    return data

@router.post("/match")
async def upload_match(file: UploadFile = File(...), store: ModelStore = Depends(get_store)):
    """Upload a Cricsheet match JSON → ball-by-ball win probability of the chasing team."""
    raw = await _read_limited(file)
    try:
        data = json.loads(raw)
        match, rows, _ = parse_match(data, match_id=0)
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Not valid JSON")
    except (KeyError, TypeError, IndexError) as e:
        raise HTTPException(status_code=422, detail=f"Not a Cricsheet match file: missing {e}")
    if match["n_innings"] < 2:
        raise HTTPException(status_code=422, detail="Match has no second innings to analyse")

    b = store.get("win_prob")
    m = pd.DataFrame([{**match, "is_clean": True}])   # analyse even if the result was unusual
    ds = build_win_prob_dataset(pd.DataFrame(rows), m)
    ds["p"] = b["model"].predict_proba(ds[b["features"]])[:, 1]
    per_over = (ds.assign(over=(120 - ds.balls_left) // 6)
                  .groupby("over").p.last().round(3).reset_index().to_dict("records"))
    return {"teams": [match["team1"], match["team2"]], "venue": match["venue"],
            "actual_winner": match["winner"], "chasing_team": rows[-1]["batting_team"],
            "win_prob_by_over": per_over, "model_version": store.version("win_prob")}

@router.post("/score-batch")
async def score_batch(file: UploadFile = File(...), store: ModelStore = Depends(get_store)):
    """CSV with columns overs_done,runs,wickets,runs_last3,wkts_last3,venue,year."""
    raw = await _read_limited(file)
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception:
        raise HTTPException(status_code=400, detail="Could not parse CSV")
    b = store.get("final_score")
    missing = set(b["features"]) - set(df.columns) - {"current_rr"}
    if missing:
        raise HTTPException(status_code=422, detail=f"Missing columns: {sorted(missing)}")
    df["current_rr"] = df.runs / df.overs_done
    df["projected_total"] = b["model"].predict(df[b["features"]]).round(1)
    return df.to_dict("records")
```

### 2.6 Other routers (short versions)

`api/routers/players.py`
```python
import difflib
from fastapi import APIRouter, Depends, HTTPException, Query
from api.deps import ModelStore, get_store

router = APIRouter(prefix="/players", tags=["players (clustering)"])

@router.get("/search")
def search(q: str = Query(..., min_length=2), store: ModelStore = Depends(get_store)):
    names = store.get("clustering")["roles"].name.dropna().tolist()
    return difflib.get_close_matches(q, names, n=10, cutoff=0.4) or \
        [n for n in names if q.lower() in n.lower()][:10]

@router.get("/{name}/role")
def role(name: str, store: ModelStore = Depends(get_store)):
    roles = store.get("clustering")["roles"]
    hit = roles[roles.name.str.lower() == name.lower()]
    if hit.empty:
        raise HTTPException(404, f"No role for '{name}' (fewer than 120 balls, or unknown). Try /players/search")
    row = hit.iloc[0].astype(object)
    return row.where(row.notna(), None).to_dict()      # NaN is not valid JSON → None

@router.get("/roles")
def players_in_role(kind: str = Query("bat", pattern="^(bat|bowl)$"), role: str | None = None,
                    store: ModelStore = Depends(get_store)):
    roles = store.get("clustering")["roles"]
    col = f"{kind}_role"
    df = roles[roles[col].notna()]
    if role:
        df = df[df[col] == role]
    return df[["name", col]].to_dict("records")
```

`api/routers/matchups.py`: filter `bundle["rules"]` with `phase=` and `outcome=` (check membership in the antecedents/consequents lists) and return the top `limit` by lift. `head-to-head` looks up `bundle["head_to_head"]` by names and returns 404 with "insufficient sample (< 20 balls)" when the pair is missing.

`api/routers/recommend.py`: validate that the 22 names are unique, then call `recommend(...)` from Module 4 and return the XI with captain/VC flags and predicted points. Convert `ValueError` to 422.

### 2.7 Run and try it
```powershell
uvicorn api.main:app --reload --port 8000
# open http://127.0.0.1:8000/docs
curl -X POST http://127.0.0.1:8000/predict/win-probability -H "Content-Type: application/json" `
  -d '{"target":181,"score":120,"wickets":4,"balls_bowled":90,"venue":"Gaddafi Stadium, Lahore"}'
curl -F "file=@tests/fixtures/1075987.json" http://127.0.0.1:8000/upload/match
```

### 2.8 Latency benchmark (for the report)
```python
# scripts/benchmark_api.py
import statistics, time, httpx
body = {"target": 181, "score": 120, "wickets": 4, "balls_bowled": 90, "venue": "Gaddafi Stadium, Lahore"}
with httpx.Client(base_url="http://127.0.0.1:8000") as c:
    times = []
    for _ in range(300):
        t0 = time.perf_counter(); c.post("/predict/win-probability", json=body)
        times.append((time.perf_counter() - t0) * 1000)
times.sort()
print(f"p50={statistics.median(times):.1f}ms  p95={times[int(.95 * len(times))]:.1f}ms")
```
Also compare against a version that loads the model **inside** the endpoint on every request. The difference (roughly milliseconds vs hundreds of milliseconds) is your evidence for "efficient model loading".

---

## 3. Testing guide (Module 7)

### 3.1 Unit-level API tests with fake models: `tests/api/test_endpoints.py`
These run without any trained model, using **dependency overrides**:
```python
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.deps import get_store
from api.main import app

class FakeClassifier:
    def predict_proba(self, X):
        return np.tile([0.3, 0.7], (len(X), 1))

class FakeRegressor:
    def predict(self, X):
        return np.full(len(X), 170.0)

class FakeStore:
    def __init__(self):
        from cricket.features.win_prob import NUM_FEATURES
        self.bundles = {
            "win_prob": {"model": FakeClassifier(), "features": NUM_FEATURES, "venues": ["Gaddafi Stadium, Lahore"]},
            "final_score": {"model": FakeRegressor(), "features": ["overs_done", "runs", "wickets", "runs_last3", "wkts_last3", "current_rr", "year"]},
        }
        self.meta = {k: {"version": "test"} for k in self.bundles}
    def get(self, t):
        from fastapi import HTTPException
        if t not in self.bundles:
            raise HTTPException(503, "missing")
        return self.bundles[t]
    def version(self, t):
        return "test"

@pytest.fixture
def client():
    app.dependency_overrides[get_store] = lambda: FakeStore()
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()

VALID = {"target": 181, "score": 120, "wickets": 4, "balls_bowled": 90, "venue": "Gaddafi Stadium, Lahore"}

def test_win_prob_ok(client):
    r = client.post("/predict/win-probability", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["win_probability"] <= 1 and body["runs_needed"] == 61 and body["balls_left"] == 30
```

| Test | Request | Expected |
|---|---|---|
| `test_health` | GET /health | 200, `status == "ok"` |
| `test_win_prob_ok` | valid JSON | 200; runs_needed 61, balls_left 30 |
| `test_win_prob_quick_query_params` | GET with query params | 200, same result as the POST |
| `test_wickets_out_of_range` | wickets = 10 | 422 |
| `test_score_not_below_target` | score = target | 422 with "already won" |
| `test_missing_field` | no `venue` | 422 |
| `test_wrong_type` | `"wickets": "four"` | 422 |
| `test_unknown_venue_flagged` | venue = "Lord's" | 200, `venue_known == False` |
| `test_karachi_alias` | old Karachi name | `venue_known == True` |
| `test_model_missing_503` | call `/predict/next-overs` (not in FakeStore) | 503 |
| `test_upload_valid_match` | fixture 1075987.json | 200, `win_prob_by_over` non-empty, values in [0, 1] |
| `test_upload_no_result` | fixture 1075994.json | 422 "no second innings" |
| `test_upload_not_json` | bytes `b"hello"` | 400 |
| `test_upload_wrong_json` | `{"foo": 1}` | 422 |
| `test_upload_too_large` | 2.1 MB file | 413 |
| `test_score_batch_csv` | 3-row CSV | 200, 3 predictions |
| `test_score_batch_missing_column` | CSV without `venue` | 422 |
| `test_timing_header` | any request | `X-Process-Time-ms` header present |
| `test_reload_requires_token` | POST /admin/reload with a wrong token | 403 |
| `test_openapi_available` | GET /openapi.json | 200 and all paths listed |

Upload test example:
```python
def test_upload_valid_match(client):
    with open("tests/fixtures/1075987.json", "rb") as f:
        r = client.post("/upload/match", files={"file": ("m.json", f, "application/json")})
    assert r.status_code == 200
    probs = [x["p"] for x in r.json()["win_prob_by_over"]]
    assert probs and all(0 <= p <= 1 for p in probs)
```

### 3.2 Integration tests with real models: `tests/api/test_integration.py` (`@pytest.mark.integration`)
Use the real `TestClient(app)` (no overrides) after training:
- `/models` lists all 6 tasks
- `/players/search?q=...` finds a known player; `/players/{name}/role` returns a role
- `/recommend/fantasy-xi` with the real XIs of a 2026 match → 11 players, exactly one captain and one VC, ≤ 7 per team
- `/matchups/rules?phase=death` → every rule contains `phase=death` in its antecedents

---

## 4. Definition of done
- [ ] All endpoints in the table work in Swagger UI
- [ ] Three input types demonstrated: JSON body, query params, file upload (JSON and CSV)
- [ ] Request log lines show method, path, status and latency
- [ ] Latency benchmark numbers recorded
- [ ] All API tests pass

---

## 5. Viva concepts (Module 7)

**Learn these:** REST principles (resources, statelessness) · HTTP methods and status codes (200, 400, 403, 404, 413, 422, 503) · ASGI vs WSGI · FastAPI = Starlette + Pydantic · request validation and serialisation · `def` vs `async def` and the thread pool · dependency injection · lifespan events · OpenAPI/Swagger · multipart/form-data uploads · middleware · latency percentiles (p50/p95) · throughput, Uvicorn workers · CORS · API versioning · **training–serving skew** · online vs batch inference.

**Likely questions and short answers:**
1. *Why FastAPI over Flask?* Built-in validation and typed schemas through Pydantic, automatic OpenAPI docs, native async support and high performance on ASGI.
2. *How do you load models efficiently?* Once, at startup, in the `lifespan` handler. They live in `app.state` and every request reuses the in-memory objects. Loading per request would add hundreds of milliseconds of disk I/O and deserialisation.
3. *What's the difference between 400 and 422?* 400 means the request couldn't be parsed at all (e.g. a file that isn't JSON). 422 means it parsed fine but violates the schema or business rules (e.g. 10 wickets).
4. *How do you prevent training–serving skew?* The API imports the same `chase_features` / `score_features` functions used to build training data, and a unit test checks that the scalar and vectorised outputs match.
5. *Why dependency injection?* Endpoints ask for `get_store` instead of reaching for a global. In tests I swap in a fake store with `dependency_overrides`, so API logic is tested without trained models.
6. *How would you scale this?* Run several Uvicorn workers or containers behind a load balancer. The service is stateless (models are read-only), so it scales horizontally.
7. *Why log predictions?* They're the input for monitoring. Comparing the live input distribution with training data reveals drift after deployment.
