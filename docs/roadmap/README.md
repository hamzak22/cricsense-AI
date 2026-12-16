# Cricket Match Intelligence — Implementation Roadmap

**Course:** CS351 Artificial Intelligence — Semester Project
**Domain:** Entertainment & Media (sports analytics)
**Dataset:** Cricsheet PSL ball-by-ball JSON — 357 matches, ~84k deliveries, 2016–2026
**Deadline:** Friday 18 December 2026 (today is Friday 4 December → 14 days)

This roadmap covers building the whole project from an empty folder. There is one file per module. Each module file has the same four parts:

1. **Goal**: what the module delivers and which part of the brief it covers
2. **Implementation guide**: step by step, with the code you need
3. **Testing guide**: the test cases to write and how to run them
4. **Viva concepts**: what to learn, with likely questions and short answers

| # | File | Module | Brief objective |
|---|------|--------|-----------------|
| 0 | this file | Overview, architecture, setup, schedule | — |
| 1 | [01-data-pipeline.md](01-data-pipeline.md) | JSON parsing, cleaning, validation | Data ingestion, data validation |
| 2 | [02-supervised-models.md](02-supervised-models.md) | Win probability (classification), final score (regression), run-rate forecasting (time series) | Obj. 1, 6 |
| 3 | [03-unsupervised-models.md](03-unsupervised-models.md) | PCA + player-role clustering, association rules | Obj. 1, 6 |
| 4 | [04-recommender.md](04-recommender.md) | Fantasy XI recommender | Obj. 1, 6 |
| 5 | [05-experiments-and-registry.md](05-experiments-and-registry.md) | Experiment tracking, model versioning, champion/challenger | Obj. 3, 6 |
| 6 | [06-prefect-orchestration.md](06-prefect-orchestration.md) | Prefect flow, retries, notifications, scheduling | Obj. 3 |
| 7 | [07-fastapi-service.md](07-fastapi-service.md) | REST API: JSON, file upload, numeric inputs | Obj. 1 |
| 8 | [08-testing-and-deepchecks.md](08-testing-and-deepchecks.md) | Unit, data, ML, API tests + DeepChecks gate | Obj. 4 |
| 9 | [09-docker.md](09-docker.md) | Dockerfiles, image optimisation, Docker Compose (bonus) | Obj. 5 |
| 10 | [10-cicd-github-actions.md](10-cicd-github-actions.md) | GitHub Actions CI/CD and deployment | Obj. 2 |
| 11 | [11-report-and-viva.md](11-report-and-viva.md) | Report structure, diagrams, observations, viva prep | Deliverable 2 |

---

## 1. What you are building

One system that turns raw ball-by-ball JSON into six ML capabilities, served through one API and kept up to date by an automated pipeline.

| ML task (brief) | Your feature | Model (baseline → improved) |
|---|---|---|
| Classification | Live win probability for the chasing team | Logistic Regression (core → engineered chase features) |
| Regression | Projected 1st-innings final score | Run-rate heuristic → Linear Reg → LightGBM |
| Time series | Next-over runs and projected run-rate curve; season scoring trend | Naive / moving average → ARIMA → LightGBM with lags |
| Dimensionality reduction | PCA on player statistic vectors | PCA (keep 90% variance) |
| Clustering | Player roles (batting and bowling) | K-Means → compared with Agglomerative / GMM |
| Association | Role-vs-role matchup patterns (phase, roles → outcome) | Apriori / FP-Growth |
| Recommendation | Fantasy XI picker with captain and vice-captain | Form ranking → LightGBM points model + constrained selection |

### System architecture

```mermaid
flowchart LR
    subgraph Data
        RAW[(Cricsheet JSON<br/>data/raw/psl)]
        PROC[(Parquet tables<br/>data/processed)]
    end
    subgraph Orchestration["Prefect flow (trainer container)"]
        ING[Ingest + clean] --> VAL[Validate - pandera]
        VAL --> FE[Feature engineering]
        FE --> TR[Train 6 tasks]
        TR --> EV[Evaluate + DeepChecks]
        EV --> REG[Version + promote]
    end
    subgraph Serving["FastAPI (api container)"]
        API[REST endpoints]
    end
    RAW --> ING
    ING --> PROC
    REG --> MODELS[(models/ registry)]
    MODELS --> API
    TR --> MLF[(MLflow experiments)]
    REG -. success/failure .-> DISCORD[Discord webhook]
    PG[(PostgreSQL)] --- PS[Prefect server UI :4200]
    Orchestration --- PS
    USER((User / Swagger UI)) --> API
    GHA[GitHub Actions CI/CD] -->|test, train, build, push| GHCR[(GHCR image)]
    GHCR -->|deploy hook| CLOUD[Render / cloud host]
```

---

## 2. Tech stack, with the reason for each choice

| Concern | Tool | Why this one (you may be asked) |
|---|---|---|
| Language | **Python 3.11** | DeepChecks and some ML libraries are not reliable on 3.13 yet. 3.11 is the safe choice. |
| Data | pandas, pyarrow (Parquet) | Parquet is columnar, typed and compressed: much faster than re-parsing 357 JSON files |
| Validation | pandera | Declarative DataFrame schemas that fail loudly in CI |
| ML | scikit-learn, LightGBM, statsmodels, mlxtend | Standard, well documented, fast on CPU |
| Experiment tracking | MLflow (SQLite backend) + CSV log | Compare runs in a UI; the CSV is easy to put in the report |
| Orchestration | Prefect 3 | Pure Python decorators, retries, UI, scheduling |
| ML testing | DeepChecks (Evidently as fallback) | Integrity, drift and performance suites with pass/fail conditions |
| API | FastAPI + Pydantic v2 + Uvicorn | Async, auto-generated Swagger docs, typed validation |
| Tests | pytest, pytest-cov, httpx (TestClient) | Industry standard |
| Lint/format | ruff | One fast tool replaces flake8, isort and black |
| Containers | Docker, Docker Compose | Reproducible environment; bonus marks for Compose |
| CI/CD | GitHub Actions + GHCR + Render deploy hook | Free for public repos, native to GitHub |
| Notifications | Discord webhook | One HTTP POST, no SMTP setup |

---

## 3. Final repository layout

Create this structure on Day 1 (empty files are fine). Every later module fills in its part.

```
cricket-intel/                      # rename CS351_Project → git repo root
├── data/
│   ├── raw/psl/                    # move the 357 JSON + README/LICENSE here
│   └── processed/                  # parquet outputs (git-ignored)
├── src/cricket/                    # installable package: `import cricket`
│   ├── __init__.py
│   ├── config.py                   # paths, constants, split dates
│   ├── logging_utils.py
│   ├── ingest/
│   │   ├── __init__.py
│   │   └── parser.py               # JSON → matches / deliveries / squads
│   ├── validation/
│   │   ├── __init__.py
│   │   ├── schemas.py              # pandera schemas
│   │   └── run.py                  # `python -m cricket.validation.run`
│   ├── features/
│   │   ├── __init__.py
│   │   ├── common.py               # time_split, phase helpers
│   │   ├── win_prob.py
│   │   ├── score.py
│   │   ├── timeseries.py
│   │   ├── players.py              # batting/bowling aggregates
│   │   ├── matchups.py             # transactions for association rules
│   │   └── fantasy.py              # fantasy points + form features
│   ├── models/
│   │   ├── __init__.py
│   │   ├── train_win_prob.py
│   │   ├── train_score.py
│   │   ├── train_timeseries.py
│   │   ├── train_clustering.py
│   │   ├── train_association.py
│   │   ├── train_recommender.py
│   │   ├── selection.py            # constrained XI selection
│   │   └── registry.py             # save / load / promote versions
│   └── evaluation/
│       ├── __init__.py
│       ├── metrics.py
│       ├── tracking.py             # MLflow + CSV logging
│       └── deepchecks_suite.py
├── flows/
│   ├── __init__.py
│   └── training_flow.py            # Prefect flow
├── api/
│   ├── __init__.py
│   ├── main.py                     # FastAPI app, lifespan, middleware
│   ├── deps.py                     # dependency injection of models
│   ├── schemas.py                  # Pydantic request/response models
│   └── routers/
│       ├── __init__.py
│       ├── predict.py
│       ├── players.py
│       ├── matchups.py
│       ├── recommend.py
│       └── upload.py
├── tests/
│   ├── conftest.py
│   ├── fixtures/                   # 4 sample match JSON files
│   ├── unit/
│   ├── data/
│   ├── ml/
│   └── api/
├── models/                         # registry output (git-ignored, built in CI)
├── reports/                        # experiments.csv, deepchecks html, figures
├── notebooks/                      # EDA only, never imported by code
├── docker/
│   ├── Dockerfile.api
│   └── Dockerfile.train
├── docker-compose.yml
├── .github/workflows/ci-cd.yml
├── requirements/
│   ├── base.txt                    # shared, EXACT pins (pickle compatibility)
│   ├── api.txt
│   ├── train.txt
│   └── dev.txt
├── pyproject.toml
├── .dockerignore
├── .gitignore
├── .env.example
└── README.md
```

**The design rule to remember for the viva:** all logic lives in `src/cricket/`. The Prefect flow, the API and the tests are thin layers that call into it. This is how you avoid **training–serving skew**: the API calls the exact same feature functions that training used.

---

## 4. Environment setup (Day 1, about 1 hour)

### 4.1 Install tools
1. **Python 3.11** from python.org (only 3.13 is on your machine now). Tick "Add to PATH". Check with `py -3.11 --version`.
2. **Git** and a **GitHub** account. Create a public repo named `cricket-intel`.
3. **Docker Desktop** (WSL2 backend). Check with `docker run hello-world`.
4. **VS Code extensions:** Python, Ruff, Docker, GitHub Actions.

### 4.2 Create the virtual environment (PowerShell)
```powershell
cd D:\Development\CS351_Project
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 4.3 Move the data into place
```powershell
New-Item -ItemType Directory -Force data\raw\psl, data\processed
Move-Item data\*.json data\raw\psl\
Move-Item data\*.txt data\raw\psl\
```

### 4.4 Requirements files

`requirements/base.txt`: shared by the API and training. Pin **exact** versions after your first install (`pip freeze`), because a model pickled with one scikit-learn/LightGBM version may not load in another.
```
numpy
pandas>=2.2,<3          # pandas 3 changes string/datetime dtypes; DeepChecks & pandera are safest on 2.x
pyarrow
scikit-learn
lightgbm
joblib
```

`requirements/api.txt`
```
-r base.txt
fastapi
uvicorn[standard]
python-multipart        # needed for UploadFile
pydantic>=2
```

`requirements/train.txt`
```
-r base.txt
prefect>=3
mlflow
statsmodels
mlxtend>=0.23.2         # association_rules() needs num_itemsets
pandera
deepchecks
matplotlib
requests
```

`requirements/dev.txt`
```
-r api.txt
-r train.txt
pytest
pytest-cov
httpx
ruff
```

Install and then freeze the exact versions:
```powershell
pip install -r requirements/dev.txt
pip freeze > requirements/lock.txt   # copy the exact versions of base.txt packages back into base.txt
```
> If `deepchecks` causes a dependency conflict, install it first in a clean venv and let pip choose the numpy/pandas versions, or pin `numpy<2`. If it still fails, use **Evidently**. The brief accepts "DeepChecks or an equivalent".

### 4.5 `pyproject.toml`
```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "cricket-intel"
version = "0.1.0"
requires-python = ">=3.11"

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
pythonpath = ["src", "."]
testpaths = ["tests"]
markers = [
  "integration: needs trained models in models/",
  "slow: runs on the full dataset",
]

[tool.ruff]
line-length = 100
target-version = "py311"

[tool.ruff.lint]
select = ["E", "F", "I", "B", "UP"]
```
Then run `pip install -e .`, so `import cricket` works everywhere.

### 4.6 `.gitignore`
```
.venv/
__pycache__/
data/processed/
models/
mlruns/
mlruns.db
reports/deepchecks/
.env
*.egg-info/
.pytest_cache/
.coverage
```

### 4.7 First commit
```powershell
git init; git add .; git commit -m "Project skeleton and PSL raw data"
git branch -M main
git remote add origin https://github.com/<your-username>/cricket-intel.git
git push -u origin main
```
Commit the raw JSON (30 MB across 357 small files is fine for Git), so CI can access the data.

---

## 5. Day-by-day schedule

| Date | Day | Work | Module |
|---|---|---|---|
| Fri 4 Dec | 1 | Setup, repo skeleton, parser, cleaning, parquet output | 0, 1 |
| Sat 5 Dec | 2 | pandera validation, parser unit tests, EDA notebook (figures for the report) | 1, 8 |
| Sun 6 Dec | 3 | Win probability: features, logistic-regression experiments | 2 |
| Mon 7 Dec | 4 | Final score regression + time series | 2 |
| Tue 8 Dec | 5 | Player aggregates, PCA, clustering, cluster naming; association rules | 3 |
| Wed 9 Dec | 6 | Fantasy points, recommender model, XI selection | 4 |
| Thu 10 Dec | 7 | Registry, MLflow tracking, Prefect flow with retries and Discord | 5, 6 |
| Fri 11 Dec | 8 | FastAPI: all routers, file upload, logging | 7 |
| Sat 12 Dec | 9 | ML tests, API tests, DeepChecks gate, coverage | 8 |
| Sun 13 Dec | 10 | Dockerfiles, image optimisation, Docker Compose | 9 |
| Mon 14 Dec | 11 | GitHub Actions CI/CD, GHCR push, Render deploy | 10 |
| Tue 15 Dec | 12 | Report: intro, experiments, diagrams | 11 |
| Wed 16 Dec | 13 | Report: observations, limitations, screenshots; README | 11 |
| Thu 17 Dec | 14 | Buffer, end-to-end dry run, viva rehearsal | 11 |
| **Fri 18 Dec** | — | **Submit** | — |

**If you fall behind,** cut in this order: time series Part B, then Docker Compose (bonus), then the MLflow UI (keep the CSV log). Never cut tests, CI or the DeepChecks gate. Those are required objectives.

---

## 6. Requirement traceability (check every box before submitting)

| Brief requirement | Where it is met |
|---|---|
| Domain stated in intro | Report §1: "Entertainment & Media" |
| Classification, regression, dim. reduction, recommendation, time series, clustering, association | Modules 2, 3, 4 |
| FastAPI real-time predictions | Module 7 |
| JSON / file upload / numeric inputs | `/predict/*` (JSON), `/upload/match` and `/upload/score-batch` (files), query params (numeric) |
| Efficient model loading, logging, structure | `lifespan` loading once at startup, request-logging middleware, `src/` layout |
| CI: code checks, unit + ML tests, data validation, training trigger, image build, deployment | Module 10 jobs: `quality`, `tests`, `data-validation`, `train`, `ml-tests`, `docker`, `deploy` |
| Prefect: ingestion → features → training → evaluation → versioning | Module 6 |
| Error handling, retries, notifications | Module 6 (`retries=`, `on_failure`, Discord) |
| DeepChecks: integrity, drift, performance, CI gate | Module 8 |
| Dockerfile, optimised image, all services in containers | Module 9 |
| Docker Compose API + Prefect + database (bonus) | Module 9 |
| Multiple experiments, logged metrics, baseline vs improved | Module 5, `reports/experiments.csv` |
| Observations: best model, data quality, over/underfitting, CI/CD speed, Prefect reliability | Module 11 |
| Report: architecture, containerisation, CI/CD, Prefect, methodology diagrams | Module 11 (Mermaid sources included) |
