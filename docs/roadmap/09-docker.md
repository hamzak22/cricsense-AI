# Module 9 — Containerisation with Docker & Docker Compose

**Brief objective covered:** Objective 5. Create a Dockerfile for the FastAPI service, build and optimise the image, and run all services in containers. Bonus: Docker Compose for API + Prefect + database.
**Time budget:** Day 10

---

## 1. Goal

| Container | Image | Role |
|---|---|---|
| `api` | `docker/Dockerfile.api` (multi-stage, slim, non-root) | Serves FastAPI on :8000 |
| `trainer` | `docker/Dockerfile.train` | Runs the Prefect flow on a schedule (`--serve`) |
| `prefect-server` | `prefecthq/prefect:3-python3.11` | Orchestration API and UI on :4200 |
| `postgres` | `postgres:16-alpine` | Prefect's metadata database (persistent volume) |

```mermaid
flowchart LR
    subgraph compose["docker compose network"]
        PG[(postgres:5432)] <-- metadata --> PS[prefect-server:4200]
        TR[trainer<br/>flow.serve] -- PREFECT_API_URL --> PS
        TR -- writes --> VOL[(./models volume)]
        VOL -- read-only --> API[api:8000]
        TR -. POST /admin/reload .-> API
    end
    U((Browser)) --> API
    U --> PS
    DATA[(./data bind mount)] --> TR
```

---

## 2. Implementation guide

### 2.1 `.dockerignore` (keeps the build context small and the images clean)
```
.git
.venv
.github
__pycache__/
*.pyc
.pytest_cache
.coverage
data/
mlruns/
mlruns.db
reports/
logs/
notebooks/
docs/
tests/
.env
```
`models/` is **not** ignored: the API image bakes the trained models in (see §2.4).

### 2.2 API image: `docker/Dockerfile.api` (optimised)
```dockerfile
# syntax=docker/dockerfile:1

# ---------- stage 1: build dependencies ----------
FROM python:3.11-slim AS builder
WORKDIR /build
# copy ONLY requirement files first → this layer is cached until requirements change
COPY requirements/base.txt requirements/api.txt requirements/
RUN pip install --no-cache-dir --prefix=/install -r requirements/api.txt

# ---------- stage 2: runtime ----------
FROM python:3.11-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src:/app \
    MODELS_DIR=/app/models
# LightGBM needs the OpenMP runtime, which slim images don't include
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home --uid 1000 appuser
WORKDIR /app
COPY --from=builder /install /usr/local
COPY src/ src/
COPY api/ api/
COPY models/ models/
RUN mkdir -p logs && chown -R appuser:appuser /app
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import os,urllib.request,sys; sys.exit(0 if urllib.request.urlopen(f'http://localhost:{os.getenv(\"PORT\",\"8000\")}/health').status==200 else 1)"
# shell form so cloud hosts can inject PORT / WEB_CONCURRENCY (Render free tier: 512 MB → 1 worker)
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers ${WEB_CONCURRENCY:-1}"]
```

**Optimisation choices (each is a viva answer):**
| Choice | Effect |
|---|---|
| `python:3.11-slim` (not `python:3.11`, not `alpine`) | ~120 MB base instead of ~1 GB. Alpine uses musl libc, so numpy/pandas/LightGBM wheels don't apply and must compile from source: slower builds, often bigger images. |
| Multi-stage build | Pip caches and build tools stay in the builder stage; only installed packages are copied over |
| Requirements copied before code | Editing Python code doesn't invalidate the dependency layer, so rebuilds take seconds |
| `api.txt` only (no Prefect, MLflow, DeepChecks, statsmodels) | The serving image carries only serving dependencies, which cuts hundreds of MB |
| `--no-cache-dir`, `rm -rf /var/lib/apt/lists/*` | No caches left in the layers |
| `.dockerignore` | Data, venv and git history never enter the build context |
| Non-root `appuser` | A compromised process can't modify the system |
| `HEALTHCHECK` | Docker/Compose know when the API is actually ready, not just started |
| `PYTHONUNBUFFERED=1` | Logs appear immediately in `docker logs` |

### 2.3 Trainer image: `docker/Dockerfile.train`
```dockerfile
FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src:/app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements/ requirements/
RUN pip install --no-cache-dir -r requirements/train.txt
COPY src/ src/
COPY flows/ flows/
CMD ["python", "-m", "flows.training_flow", "--serve"]
```

### 2.4 Baked-in models vs mounted models
| Approach | Used where | Pros | Cons |
|---|---|---|---|
| **Bake** (`COPY models/`) | CI/CD → registry → cloud | Image is a complete, immutable, versioned artifact; what was tested is exactly what's deployed | A new model needs a new image |
| **Mount** (volume) | Docker Compose | The trainer's new model is picked up via `/admin/reload` without rebuilding | The container's behaviour depends on external state |

Use both: deploy baked images, and run Compose with a volume to demonstrate continuous retraining.

### 2.5 `docker-compose.yml` (bonus)
```yaml
services:
  postgres:
    image: postgres:16-alpine
    environment:
      POSTGRES_USER: prefect
      POSTGRES_PASSWORD: ${POSTGRES_PASSWORD:-prefect}
      POSTGRES_DB: prefect
    volumes:
      - pgdata:/var/lib/postgresql/data
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U prefect"]
      interval: 5s
      retries: 10

  prefect-server:
    image: prefecthq/prefect:3-python3.11
    command: prefect server start --host 0.0.0.0
    environment:
      PREFECT_API_DATABASE_CONNECTION_URL: postgresql+asyncpg://prefect:${POSTGRES_PASSWORD:-prefect}@postgres:5432/prefect
      PREFECT_UI_API_URL: http://localhost:4200/api
    ports:
      - "4200:4200"
    depends_on:
      postgres:
        condition: service_healthy

  trainer:
    build:
      context: .
      dockerfile: docker/Dockerfile.train
    environment:
      PREFECT_API_URL: http://prefect-server:4200/api
      DISCORD_WEBHOOK_URL: ${DISCORD_WEBHOOK_URL:-}
      MLFLOW_TRACKING_URI: sqlite:////app/reports/mlruns.db
    volumes:
      - ./data:/app/data:ro
      - ./models:/app/models
      - ./reports:/app/reports
    depends_on:
      - prefect-server
    restart: unless-stopped

  api:
    build:
      context: .
      dockerfile: docker/Dockerfile.api
    environment:
      ADMIN_TOKEN: ${ADMIN_TOKEN:-change-me}
    ports:
      - "8000:8000"
    volumes:
      - ./models:/app/models:ro
    restart: unless-stopped

volumes:
  pgdata:
```

`.env.example` (commit this; copy it to `.env` and fill in values, never commit `.env`):
```
DISCORD_WEBHOOK_URL=
ADMIN_TOKEN=change-me
POSTGRES_PASSWORD=prefect
```

Optional: at the end of `training_pipeline`, if `API_RELOAD_URL` is set (`http://api:8000/admin/reload`), POST to it with the admin token, so a promoted model goes live automatically. Containers reach each other by **service name** on the Compose network.

### 2.6 Commands
```powershell
# build and run the API image alone
docker build -f docker/Dockerfile.api -t cricket-api:local .
docker run --rm -p 8000:8000 cricket-api:local
docker images cricket-api          # record the SIZE for the report

# full stack
copy .env.example .env
docker compose up -d --build
docker compose ps                  # all services "running", api "healthy"
docker compose run --rm trainer python -m flows.training_flow   # first training run immediately
docker compose logs -f trainer
# UIs: http://localhost:8000/docs  and  http://localhost:4200
docker compose down                # add -v to also delete the postgres volume
```

### 2.7 Image-optimisation experiment (for the report)
Write a deliberately **naive** `docker/Dockerfile.naive`:
```dockerfile
FROM python:3.11
WORKDIR /app
COPY . .
RUN pip install -r requirements/dev.txt
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```
Measure both and fill in this table:

| Metric | Naive | Optimised |
|---|---|---|
| Image size (`docker images`) | | |
| Cold build time | | |
| Rebuild after editing one `.py` file | | |
| Runs as root? | yes | no |
| Healthcheck | no | yes |

Measure build time in PowerShell with `Measure-Command { docker build --no-cache -f docker/Dockerfile.api -t t . }`. Expect the naive image to be several times larger. The code-only rebuild is where layer caching shows the most dramatic gain.

---

## 3. Testing guide (Module 9)

| Test | How | Expected |
|---|---|---|
| Image builds | `docker build -f docker/Dockerfile.api .` | Exit 0 |
| Container smoke | Run the container, then `python scripts/smoke_test.py http://localhost:8000` | `/health` 200 with 6 models loaded; one prediction 200 |
| Healthcheck | `docker inspect --format '{{.State.Health.Status}}' <id>` after ~30 s | `healthy` |
| Non-root | `docker exec <id> whoami` | `appuser` |
| Size budget | CI step: fail if the image > 1 GB | Passes |
| Compose config valid | `docker compose config -q` | Exit 0 |
| Stack up | `docker compose up -d` then `docker compose ps` | All running; API healthy; Prefect UI reachable |
| Retrain → reload | Run the trainer, then `POST /admin/reload` | `/models` shows the new version |

`scripts/smoke_test.py` (also used by CI and after deployment):
```python
import sys
import time

import httpx

base = sys.argv[1].rstrip("/")
for attempt in range(30):                       # wait for startup / cold start
    try:
        r = httpx.get(f"{base}/health", timeout=10)
        if r.status_code == 200:
            break
    except httpx.HTTPError:
        pass
    time.sleep(5)
else:
    sys.exit("API never became healthy")

health = r.json()
assert len(health["models_loaded"]) == 6, health
p = httpx.post(f"{base}/predict/win-probability", timeout=10, json={
    "target": 181, "score": 120, "wickets": 4, "balls_bowled": 90,
    "venue": "Gaddafi Stadium, Lahore"}).json()
assert 0 <= p["win_probability"] <= 1, p
print("Smoke test passed:", p)
```

---

## 4. Definition of done
- [ ] `cricket-api` image builds, is healthy, runs as non-root, and passes the smoke test
- [ ] Naive vs optimised table filled in
- [ ] `docker compose up` runs all 4 services; screenshots of `docker compose ps`, the Prefect UI and Swagger
- [ ] Retrain-in-Compose → reload → new version visible at `/models`

---

## 5. Viva concepts (Module 9)

**Learn these:** containers vs virtual machines (shared kernel vs full guest OS) · image vs container · layers and the build cache · multi-stage builds · base image choice (slim vs alpine vs full; glibc vs musl) · `.dockerignore` · `ENTRYPOINT` vs `CMD` · non-root users · `HEALTHCHECK` · volumes vs bind mounts · Compose networking and service-name DNS · `depends_on` with health conditions · environment-based configuration (12-factor) and secrets · image registries and tags (immutable `:sha` vs moving `:latest`).

**Likely questions and short answers:**
1. *Why Docker at all?* "Works on my machine" disappears. The image contains the exact Python, libraries and models that were tested, and it runs the same on a laptop, in CI and in the cloud.
2. *How did you make the image smaller?* Slim base, multi-stage build, serving-only requirements, no caches, a strict `.dockerignore`. Mention your measured before/after sizes.
3. *Why copy requirements before the code?* Docker caches layers in order. Dependencies change rarely and code changes often, so putting dependencies first means code edits don't trigger a full reinstall.
4. *Why not Alpine?* Scientific Python wheels target glibc. On musl they compile from source, which is slow and fragile, and the result is often larger.
5. *How do the containers find each other?* Compose creates a private network with DNS. The trainer reaches `http://prefect-server:4200` by service name.
6. *What does the database do?* PostgreSQL stores Prefect's metadata (flow runs, states, logs, deployments) persistently in a volume, so run history survives restarts. The default SQLite isn't suited to concurrent access.
7. *Why both `:sha` and `:latest` tags?* `:sha` is immutable and traceable to an exact commit (used for deployment and rollback). `:latest` is a convenience pointer.
