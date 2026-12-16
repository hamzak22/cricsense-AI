# Module 11 — Project Report, Diagrams & Viva Preparation

**Brief deliverable covered:** Deliverable 2 (Project Report) plus a polished GitHub repository
**Time budget:** Days 12–14 (15–17 Dec), then submit on 18 Dec

---

## 1. Report structure (maps 1:1 to the brief)

Target length: 15–25 pages including figures. Every section below is **mandatory** in the brief.

| § | Section | Content | Source in your project |
|---|---|---|---|
| 1 | **Introduction & problem statement** | State the domain ("**Entertainment & Media**: sports analytics for the Pakistan Super League"). Who benefits: broadcasters (live win probability), team analysts (roles, matchups), fantasy players (XI picks). Objectives. Dataset: Cricsheet, 357 matches, 2016–2026, ODC-By licence (attribute Cricsheet). | README, Module 1 |
| 2 | Dataset & data quality | Format, grain, the 3 tables, EDA figures, the data-quality table (12 issues with actions) | `reports/data_quality.csv`, EDA notebook |
| 3 | **Complete methodology flow diagram** | Raw JSON → features → 6 tasks → evaluation → serving (diagram A below) | §2 below |
| 4 | **ML experiments & comparison** | Per task: framing, features, baseline vs improved table, best model, figures | `reports/experiments.csv`, Modules 2–4 |
| 5 | **System architecture diagram** | Components and data flow | README diagram |
| 6 | **Prefect orchestration flow** | Flow graph, retries, hooks, reliability experiment | Module 6 + UI screenshots |
| 7 | Testing & ML validation | Test pyramid, behavioural tests, DeepChecks gate policy, drift findings | Module 8 + HTML report screenshots |
| 8 | **Containerization workflow** | Dockerfiles, optimisation table, Compose stack | Module 9 (diagram C) |
| 9 | **CI/CD pipeline explanation** | Job graph, triggers, gates, deployment, speed table | Module 10 |
| 10 | API | Endpoint table, input types, sample requests/responses, latency | Module 7 |
| 11 | **Final observations** | The 5 required observations (§3 below) | — |
| 12 | **Limitations & future work** | §4 below | — |
| 13 | References | Cricsheet, library docs, CheckList paper, Google MLOps maturity | — |
| App. | Appendix | Full experiment tables, extra screenshots | — |

---

## 2. Diagrams (Mermaid sources: render at mermaid.live → export PNG/SVG)

The architecture diagram is in [README.md](README.md), the Prefect flow in [Module 6](06-prefect-orchestration.md), the CI/CD graph in [Module 10](10-cicd-github-actions.md) and the Compose topology in [Module 9](09-docker.md). Two more are needed.

### A. Complete methodology flow diagram
```mermaid
flowchart TD
    A[Cricsheet PSL JSON<br/>357 matches] --> B[Parse & clean<br/>legal balls, extras, super overs,<br/>D/L & reduced matches, venue aliases]
    B --> C[(matches · deliveries · squads<br/>Parquet)]
    C --> V{Validate<br/>pandera}
    V -- fail --> STOP[Stop + alert]
    V -- pass --> F[Feature engineering]
    F --> F1[Chase state per ball]
    F --> F2[Innings checkpoints per over]
    F --> F3[Over series with lags]
    F --> F4[Player batting/bowling profiles]
    F --> F5[Fantasy points + point-in-time form]
    F1 --> M1[Classification<br/>LogReg: core → chase features]
    F2 --> M2[Regression<br/>Heuristic → LightGBM]
    F3 --> M3[Time series<br/>Naive → ARIMA → LightGBM]
    F4 --> M4[PCA → K-Means roles]
    M4 --> M5[Association rules<br/>role × phase → outcome]
    M4 --> M6[Recommender<br/>points model + constrained XI]
    F5 --> M6
    M1 & M2 & M3 & M4 & M5 & M6 --> E[Evaluate on time split<br/>train ≤2024 · valid 2025 · test 2026]
    E --> G{DeepChecks gate<br/>+ ML tests}
    G -- fail --> STOP
    G -- pass --> R[Version + champion/challenger]
    R --> S[FastAPI in Docker]
    S --> U((Users))
```

### B. Containerization workflow
```mermaid
flowchart LR
    SRC[Source + requirements] --> B1[Builder stage<br/>pip install --prefix]
    MOD[models/ artifact from CI] --> RT
    B1 --> RT[Runtime stage<br/>python:3.11-slim + libgomp1<br/>non-root, HEALTHCHECK]
    RT --> IMG[(cricket-api:sha)]
    IMG --> SMOKE[Smoke test in CI]
    SMOKE --> GHCR[(GHCR registry)]
    GHCR --> RENDER[Render web service]
    IMG -. local .-> COMPOSE[docker compose:<br/>api · trainer · prefect-server · postgres]
```

### Screenshot checklist
- [ ] Swagger UI `/docs` with the endpoint list, plus one executed request per input type (JSON, query, upload)
- [ ] Prefect UI: flow-run graph, a run with a retry, a failed run, the deployment with its schedule
- [ ] Discord: ✅ summary, ❌ failure, ⚠️ drift warning, CI notification
- [ ] MLflow comparison view (or a CSV-derived table)
- [ ] DeepChecks: drift report (2026 vs earlier), a performance check passing
- [ ] GitHub Actions: green run graph, a blocked PR, a manual dispatch run
- [ ] `docker compose ps` with all services healthy; `docker images` sizes
- [ ] Render dashboard + the live `/docs` URL
- [ ] Figures: win-prob worm, calibration curve, MAE-by-over, PCA biplot, elbow/silhouette, top rules table, "our XI vs best XI"

---

## 3. The five required observations: how to write each one

Write each as **claim → evidence (your number or figure) → explanation**.

1. **Best-performing model** (per task): "Logistic regression on eight chase features was best for win probability: test ROC-AUC 0.917 and log loss 0.374. Its gain over the 3-feature baseline comes from engineered features such as `runs_per_wicket`, which let a linear model capture the interaction between wickets in hand and runs needed."
2. **Data-quality issues:** the 12-row table from Module 1, plus their impact. "Excluding 11 reduced-over matches removed 3% of matches but eliminated rows whose `balls_left` was wrong by up to 60 balls."
3. **Overfitting/underfitting patterns:** train-vs-valid gaps per experiment. Adding venue to the win-probability model overfits (better train, worse validation). The 3-feature logistic model underfits (S-shaped calibration). K-Means with large k overfits noise (silhouette drops). Recommender: `form5` is noisy (high variance) and `career_mean` is stale (high bias), and the model blends both.
4. **Deployment speed improvements with CI/CD:** the speed table from Module 10 (manual steps vs one push; minutes from commit to production; cold vs warm cache).
5. **Reliability improvements via Prefect:** the 3 demos from Module 6 (recovered transient failure; bad data stopped before promotion; 30% failure rate → ~1% with 3 retries; the API never served a model from a failed run).

---

## 4. Limitations & future work (honest, specific)

**Limitations**
- Small dataset (357 matches, about 343 clean); 2026 test season has 43 matches, so the test metrics have wide confidence intervals.
- No player attributes (bowling style, batting hand, age) or match context (pitch, weather, dew, toss impact at night).
- Win probability is for the 2nd innings only.
- The fantasy scoring system is simplified; roles carry slight future information into the recommender (see Module 4).
- Champion/challenger compares metrics across possibly different test sets.
- Free-tier hosting has cold starts and 512 MB RAM; no authentication or rate limiting on the public API.
- Drift is detected but not acted on automatically.

**Future work**
- Add IPL/BBL Cricsheet data (same format) for 5× more training data; transfer learning across leagues.
- First-innings win probability; Bayesian or calibrated models with uncertainty.
- Live ingestion from ball-by-ball feeds; streaming predictions.
- Production monitoring: compare `logs/predictions.jsonl` with training distributions on a schedule (Evidently), alert and trigger retraining (MLOps level 2).
- DVC for data versioning; an MLflow model registry server.
- ILP team selection (PuLP); SHAP explanations per prediction; a Streamlit dashboard front-end.
- Kubernetes deployment with autoscaling; API keys and rate limiting.

---

## 5. Repository README (what the examiner sees first)

The repo `README.md` should contain, in order:
1. Title, one-line pitch, domain, CI badge (`![ci-cd](https://github.com/<user>/cricket-intel/actions/workflows/ci-cd.yml/badge.svg)`), live API link
2. Architecture diagram
3. The six ML tasks with their best metric each (one table)
4. Quick start: `docker compose up -d --build` → URLs
5. Local development: venv, `pip install -r requirements/dev.txt`, `pip install -e .`, `python -m flows.training_flow`, `uvicorn api.main:app`
6. Running tests (the three pytest commands)
7. Project structure tree
8. Data attribution: "Data from Cricsheet (cricsheet.org), ODC-By 1.0"

---

## 6. Viva preparation

### 6.1 The 60-second pitch (memorise it)
> "I built Cricket Match Intelligence, an end-to-end MLOps system in the Entertainment & Media domain using ten seasons of PSL ball-by-ball data from Cricsheet. One Prefect pipeline ingests and validates 84,000 deliveries and trains six models: a live win-probability classifier, a final-score regressor, a run-rate forecaster, PCA plus K-Means player roles, association rules for role matchups, and a fantasy XI recommender. Every model is compared against a baseline on a time-based split, tested with behavioural tests and gated by DeepChecks before it is versioned. A FastAPI service in a slim Docker image serves them, and GitHub Actions lints, tests, validates, retrains, builds, smoke-tests and deploys on every push and every week. Failures are retried, blocked and reported to Discord."

### 6.2 Live demo script (about 8 minutes, rehearse twice)
1. **Repo tour** (1 min): structure, `src/` vs thin layers, green CI badge.
2. **Swagger** (3 min): win probability via JSON → same via query params → upload `1075987.json` and read the per-over curve → player role → death-overs rules → fantasy XI.
3. **Prefect UI** (1.5 min): latest flow graph, a retried run, a failed run and its Discord alert.
4. **GitHub Actions** (1.5 min): job graph, the blocked PR, the artifact → image → deploy chain; open the live Render URL.
5. **DeepChecks drift report** (1 min): 2026 scoring inflation.

Backup plan: if the internet or Render is down, run `docker compose up` locally before the viva, and keep screenshots of everything in a folder.

### 6.3 Numbers to know by heart
| Fact | Value |
|---|---|
| Matches / deliveries / players | 357 / ~84k / 420 batters, 300 bowlers |
| Seasons | 2016 – 2026 (12 season labels) |
| Clean matches used for supervised tasks | ~343 |
| Excluded and why | 3 no-result, 4 ties (super over), 11 reduced-over incl. 4 D/L |
| Scoring inflation | 1st-innings average 147 (2016) → 191 (2023) |
| Median balls per batter–bowler pair | 5 (only 288 pairs ≥ 30 balls) |
| Split | train ≤ 2024 · valid 2025 · test 2026 |
| Your best metrics | fill in: WP AUC, FS MAE, TS MAE, silhouette, top-rule lift, NDCG@11 / points captured |
| Image size naive → optimised | fill in |
| CI duration cold → warm | fill in |

### 6.4 Cross-cutting rapid-fire questions
Each module file ends with module-specific questions. These span the whole system:

1. **What is MLOps?** Applying DevOps practices (automation, testing, versioning, monitoring) to ML, where data and models change as well as code.
2. **Walk me through what happens when you push a commit.** Lint → unit tests and data validation in parallel → Prefect training with the DeepChecks gate → ML tests on the trained artifact → Docker build, smoke test, push → Render deploy → live smoke test → Discord summary.
3. **Where could data leakage enter your system, and how did you stop it?** Random splits of ball-level rows (I use a season split instead), future form in recommender features (`shift(1)`, plus a tamper test), and leaky features generally (the DeepChecks PPS check).
4. **Why six models instead of one?** The brief requires several ML task types, and in cricket they answer different questions for different users. They share one data pipeline, which is the real-world pattern.
5. **Which component would fail first under real traffic?** The free-tier single instance (512 MB, cold starts). Fix with more workers or replicas behind a load balancer. The service is stateless, so it scales horizontally.
6. **What would you monitor in production?** Latency and error rate (ops), input distributions against training (drift), prediction distributions, and once results are known, live accuracy and calibration.
7. **How is your system reproducible?** Pinned dependencies, fixed seeds, data fingerprint and git SHA in each model's metadata, an immutable image tag per commit.
8. **What was the hardest bug?** Prepare a true story, e.g. counting balls by list position before realising wides and no-balls aren't legal deliveries, or the 121-ball innings breaking a validation rule.
9. **If you had two more weeks?** IPL data, production drift monitoring with automatic retraining, ILP team selection, SHAP explanations.
10. **Which tools are open-source substitutes allowed by the brief?** All of them: pandera, MLflow, Prefect, DeepChecks (Evidently fallback), FastAPI, Docker, GitHub Actions, Render free tier.

### 6.5 Concept checklist (tick when you can explain each in two sentences)
- [ ] Legal delivery, extras, phases, D/L
- [ ] Data grain, Parquet, schema validation, data fingerprint
- [ ] Time-based split, group leakage, point-in-time features
- [ ] Logistic regression, gradient boosting, LightGBM parameters
- [ ] ROC-AUC, log loss, Brier, calibration, MAE/RMSE/R², NDCG, precision@k, silhouette
- [ ] Overfitting/underfitting diagnosis and fixes
- [ ] Stationarity, ADF, ACF/PACF, ARIMA, walk-forward, recursive forecasting
- [ ] PCA (standardisation, explained variance, loadings)
- [ ] K-Means, choosing k, label switching; GMM/hierarchical alternatives
- [ ] Support, confidence, lift; Apriori vs FP-Growth
- [ ] Recommender types, cold start, learning to rank
- [ ] Experiment tracking, registry, champion/challenger, rollback
- [ ] Prefect flows/tasks/states, retries, transient vs deterministic failures, hooks
- [ ] FastAPI, Pydantic, DI, lifespan, status codes, def vs async def
- [ ] Testing pyramid, MFT/INV/DIR, coverage limits
- [ ] Data drift vs concept drift, drift metrics, gate policy
- [ ] Docker layers, multi-stage builds, slim vs alpine, Compose networking
- [ ] CI vs CD, GitHub Actions anatomy, artifacts, secrets, branch protection, DORA, MLOps maturity levels

---

## 7. Final submission checklist (17 Dec)
- [ ] Fresh clone → `docker compose up -d --build` works on a clean machine (or ask a friend to try)
- [ ] CI green on the final commit; live URL works
- [ ] Repo contains: FastAPI app, Prefect flow, Dockerfiles + Compose, training scripts, tests, workflow file (deliverable 1 list)
- [ ] No secrets committed (`git log -p | Select-String "webhook"` returns nothing sensitive)
- [ ] Report: every mandatory section, domain named in the introduction, all diagrams, filled-in numbers
- [ ] Cricsheet attribution in the README and report
- [ ] Demo rehearsed twice, backup screenshots ready
