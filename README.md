# CricSense AI: Cricket Match Intelligence

[![ci-cd](https://github.com/hamzak22/cricsense-AI/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/hamzak22/cricsense-AI/actions/workflows/ci-cd.yml)

Machine learning for the Pakistan Super League (PSL): live win probability, projected totals,
player roles and fantasy team selection. All of it is trained by one automated
pipeline and served through one API.

Semester project for **CS351 Artificial Intelligence**, Ghulam Ishaq Khan Institute (GIKI).
Domain: **Entertainment & Media** (sports analytics).

- **Report:** [report/main.tex](report/main.tex)
- **Viva guide (PDF):** [docs/viva/CricSense_Viva_Guide.pdf](docs/viva/CricSense_Viva_Guide.pdf)

## Group members

| Name | Registration No. | Responsibilities |
|---|---|---|
| Hamza Khan | 2024208 | Data cleaning, CI/CD and deployment, fantasy XI recommender, player-role clustering |
| Deepak Kumar | 2024149 | Run-rate time series, FastAPI backend |
| Faseeh Ansary | 2024172 | Web front-end, win probability (classification) |
| Hamza Ali | 2024204 | Final score (LightGBM regression), testing |

### Responsibilities and contributions

**Hamza Khan: data cleaning, CI/CD and deployment, recommender, clustering**
- Cricsheet parser and cleaning rules (legal balls, super overs, D/L and reduced matches, venue
  aliases) and pandera validation: [src/cricket/ingest/](src/cricket/ingest/),
  [src/cricket/validation/](src/cricket/validation/)
- GitHub Actions pipeline, Docker images, GHCR push and Render deployment:
  [.github/workflows/ci-cd.yml](.github/workflows/ci-cd.yml), [docker/](docker/),
  [docker-compose.yml](docker-compose.yml), [scripts/smoke_test.py](scripts/smoke_test.py)
- Player roles with PCA + K-Means (choice of k, stability fix, role naming):
  [src/cricket/features/players.py](src/cricket/features/players.py),
  [src/cricket/models/train_clustering.py](src/cricket/models/train_clustering.py),
  [notebooks/05_player_roles.ipynb](notebooks/05_player_roles.ipynb)
- Fantasy XI recommender (point-in-time form features, Ridge scorer, team rules):
  [src/cricket/features/fantasy.py](src/cricket/features/fantasy.py),
  [src/cricket/models/train_recommender.py](src/cricket/models/train_recommender.py),
  [notebooks/06_fantasy_recommender.ipynb](notebooks/06_fantasy_recommender.ipynb)

**Deepak Kumar: run-rate time series, FastAPI backend**
- Next-over runs with lag features and LightGBM, and the season run-rate trend (ADF/KPSS, ARIMA,
  walk-forward evaluation): [src/cricket/features/timeseries.py](src/cricket/features/timeseries.py),
  [src/cricket/models/train_timeseries.py](src/cricket/models/train_timeseries.py),
  [notebooks/04_run_rate_timeseries.ipynb](notebooks/04_run_rate_timeseries.ipynb)
- FastAPI service: model loading at startup, request schemas, routers, file uploads, logging and
  hot reload: [api/](api/), [scripts/benchmark_api.py](scripts/benchmark_api.py)

**Faseeh Ansary: web front-end, win probability**
- Web page served at `/app/` (live chase, innings projection, fantasy XI, players):
  [frontend/](frontend/)
- Win-probability classifier (chase features, logistic regression ladder, late-wickets fix, rule
  layer for decided states): [src/cricket/features/win_prob.py](src/cricket/features/win_prob.py),
  [src/cricket/models/train_win_prob.py](src/cricket/models/train_win_prob.py),
  [src/cricket/models/predict.py](src/cricket/models/predict.py),
  [notebooks/02_win_prob.ipynb](notebooks/02_win_prob.ipynb)

**Hamza Ali: final score, testing**
- Final-score regression (TV heuristic baseline, LightGBM ladder, linear leaves, wicket gate,
  conformal prediction range): [src/cricket/features/score.py](src/cricket/features/score.py),
  [src/cricket/models/train_score.py](src/cricket/models/train_score.py),
  [notebooks/03_final_score.ipynb](notebooks/03_final_score.ipynb)
- pytest suite (unit, API, data and ML tests, including behavioural tests): [tests/](tests/)

All members reviewed the whole system and can explain every part of it; the viva guide is the shared
study material.

## Results

Trained on 357 matches (83,749 deliveries, 2016–2026). Models learn from 2016–2024, are chosen on
2025 and tested on 2026.

| Task | Type | Selected model | Result |
|---|---|---|---|
| Win probability | Classification | Logistic regression on 8 chase features | Test ROC-AUC **0.917**, log loss 0.374 |
| Final score | Regression | LightGBM with linear leaves | Test MAE **13.99 runs** (baseline 16.85) |
| Next-over runs | Time series | LightGBM with lag features | Test MAE **3.56 runs** |
| Player roles | PCA + clustering | K-Means, 4 batting and 4 bowling roles | Stability (ARI) **0.998** batting, **0.972** bowling |
| Fantasy XI | Recommendation | Ridge regression + team rules | **0.706** of possible points captured (recent form 0.677) |

## Architecture

```mermaid
flowchart LR
    RAW[(Cricsheet JSON)] --> ING

    subgraph Pipeline["Prefect training pipeline"]
        ING[Ingest] --> VAL[Validate<br/>pandera] --> TR[Train 6 tasks] --> GATE[Quality gate<br/>DeepChecks] --> REG[Register<br/>promote if better]
    end

    VAL --> PQ[(Parquet tables)]
    TR --> EXP[(MLflow + CSV<br/>experiment log)]
    REG --> MODELS[(Model registry)]
    Pipeline -. success, failure, drift .-> DISCORD[Discord]
    MODELS --> API[FastAPI service]
    USER((User)) <--> API
```

Training and serving share only the model registry. If validation, training or the quality gate
fails, nothing is registered and the API keeps serving the last approved models.

## Quick start

### Prerequisites

- Python 3.11 and Git
- Docker with Docker Compose (only for the container route below)
- About 2 GB of free disk space for the dependencies

The raw data (357 Cricsheet match files) is included in the repository. Trained models are not,
so run the pipeline once before starting the API.

```bash
git clone https://github.com/hamzak22/cricsense-AI.git
cd cricsense-AI
```

### Local setup

Windows (PowerShell):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements/dev.txt
pip install -e .

python -m flows.training_flow            # ingest, validate, train, check, register (about 3 min)
uvicorn api.main:app --port 8000         # then open http://127.0.0.1:8000/app/
```

Check that it works:

```bash
curl http://127.0.0.1:8000/health        # "status": "ok" and 5 models loaded
python scripts/smoke_test.py http://127.0.0.1:8000
```

On macOS or Linux, create the environment with `python3.11 -m venv .venv` and activate it with
`source .venv/bin/activate`. The other commands are the same.

To install the exact versions used in development, add `-c requirements/lock.txt` to the first
`pip install -r` command.

## Docker

No local Python needed. The full stack is the API, the Prefect server, PostgreSQL (Prefect's
database) and a trainer that retrains every Monday at 03:00:

```bash
cp .env.example .env                                   # optional: set ADMIN_TOKEN etc.
docker compose up -d --build --wait
docker compose run --rm trainer python -m flows.training_flow   # first training run
docker compose ps                                      # all services up, api "healthy"
```

Then open http://localhost:8000/app/ (web page), http://localhost:8000/docs (API) and
http://localhost:4200 (Prefect UI). In Compose, `./models` is mounted into the API. After each
run the trainer calls `POST /admin/reload`, so a newly promoted model goes live without a
restart. To retrain now: `docker compose exec trainer prefect deployment run
'cricket-training-pipeline/weekly-retrain'`. To stop: `docker compose down` (add `-v` to also
delete Prefect's database).

The API image on its own (trained models are copied in, so train first):

```bash
docker build -f docker/Dockerfile.api -t cricket-api:local .
docker run --rm -p 8000:8000 cricket-api:local
python scripts/smoke_test.py http://localhost:8000      # health, 5 models, one prediction
```

`docker/Dockerfile.naive` is a deliberately unoptimised image, kept only for the size and
build-time comparison in the report.

## Using the web page

Open `/app/` on the running API to try the models without writing any code. It has four screens:
live chase, innings projection, fantasy XI and players. The page is plain HTML, CSS and
JavaScript in `frontend/`, so there is nothing to build or install.

## Using the API

Interactive documentation is at `/docs`. The main endpoints are:

| Endpoint | Purpose | Input |
|---|---|---|
| `POST /predict/win-probability` | Chance that the chasing team wins | JSON |
| `GET /predict/win-probability/quick` | The same prediction | Query parameters |
| `POST /predict/final-score` | Projected total with an 80% range | JSON |
| `POST /predict/next-overs` | Runs expected in each remaining over | JSON |
| `POST /upload/match` | Win-probability curve for a whole match | Cricsheet JSON file |
| `POST /upload/score-batch` | Many score projections at once | CSV file |
| `GET /players/search` | Find a player by name | Query parameters |
| `GET /players/roles` | Players in a role | Query parameters |
| `GET /players/{name}/role` | One player's roles | Path |
| `POST /recommend/fantasy-xi` | Best eleven with captain and vice-captain | JSON |
| `GET /meta` | Venues, teams and squads for the web page | None |
| `GET /health`, `GET /models` | Service status and model versions | None |
| `POST /admin/reload` | Load newly promoted models | `X-Admin-Token` header |

Example: 120 for 4 after 15 overs, chasing 181.

```bash
curl "http://127.0.0.1:8000/predict/win-probability/quick?target=181&score=120&wickets=4&balls_bowled=90"
```

To try a file upload, send `tests/fixtures/1075987.json` to `POST /upload/match`.

## Training pipeline

```powershell
python -m flows.training_flow                  # one full run
python -m flows.training_flow --serve          # keep running and retrain every Monday at 03:00
mlflow ui --backend-store-uri sqlite:///mlruns.db     # compare experiments
```

Individual steps can also be run alone:

```powershell
python -m cricket.validation.run               # check the raw data against the schemas
python -m cricket.ingest.parser                # raw JSON to data/processed/*.parquet
python -m cricket.models.train_win_prob        # train a single task
```

### Configuration

All settings are optional environment variables. The training pipeline also reads them from a `.env`
file if `python-dotenv` is installed; copy [.env.example](.env.example) to start one.

| Variable | Purpose |
|---|---|
| `DISCORD_WEBHOOK_URL` | Send pipeline results and drift warnings to Discord |
| `MLFLOW_TRACKING_URI` | Where experiments are stored (default `sqlite:///mlruns.db`) |
| `MLFLOW_DISABLE` | Set to `1` to log experiments to CSV only |
| `ADMIN_TOKEN` | Enables `POST /admin/reload`; the endpoint is disabled without it |
| `RAW_DIR`, `PROCESSED_DIR`, `MODELS_DIR`, `REPORTS_DIR` | Override the default folders |

## Tests

```powershell
pytest -m "not integration and not slow" --cov     # fast: no trained models needed
pytest -m slow                                     # data checks on all 357 matches
pytest -m integration                              # model quality and API; needs trained models
ruff check .                                       # lint
```

There are 318 tests, with 91% line coverage for the full suite. They include behavioural tests, for
example that losing a wicket always lowers the projected score late in an innings.

## CI/CD

[.github/workflows/ci-cd.yml](.github/workflows/ci-cd.yml) runs on every push and pull request to
`main`, every Monday at 03:00 UTC (scheduled retraining) and on demand (`workflow_dispatch`). Each job
starts only if the jobs before it passed:

```text
quality (ruff) -> tests (coverage >= 70%) || data-validation (pandera, 357 matches)
  -> train (Prefect flow + DeepChecks gate) -> ml-tests (on the trained models)
  -> docker (build, smoke test, non-root, < 1 GB, push to GHCR with the commit SHA tag)
  -> deploy (Render deploy of that exact image + live smoke test) -> notify (Discord)
```

Pull requests run everything except the image push and the deploy. The deploy needs the
`RENDER_DEPLOY_HOOK_URL` secret and the `PROD_URL` variable; Discord needs `DISCORD_WEBHOOK_URL`.
Without them those steps are skipped, not failed.

## Project structure

```text
api/                 FastAPI app, request schemas and one router per feature
frontend/            Web page served by the API at /app/
flows/               Prefect training pipeline
src/cricket/
  ingest/            Cricsheet JSON parser and cleaning
  validation/        pandera schemas and data-quality report
  features/          Feature engineering for each task
  models/            Training, prediction rules and model registry
  evaluation/        Metrics, experiment tracking and DeepChecks gate
notebooks/           Exploration and scenario tests for each task
tests/               unit, api, data and ml tests, plus fixture matches
reports/             Result tables, experiment log and figures
scripts/             Container smoke test, API latency and reliability experiments
docker/              API and trainer images (plus a naive one for comparison)
data/raw/psl/        Cricsheet match files
docs/                Roadmap, findings log and viva guide (docs/viva/)
report/              Project report (LaTeX) with diagrams and screenshots
```

## Data and licence

Match data comes from [Cricsheet](https://cricsheet.org/) and is available under the
[Open Data Commons Attribution License (ODC-By 1.0)](https://opendatacommons.org/licenses/by/1-0/).
The licence text is in [data/raw/psl/LICENSE.txt](data/raw/psl/LICENSE.txt).
