# Module 10 — CI/CD with GitHub Actions

**Brief objective covered:** Objective 2. Automate code checks, unit and ML tests, data validation, model-training triggers, container image building and the deployment pipeline: CI and CD for the full ML system.
**Time budget:** Day 11
**Depends on:** everything else (this module wires it all together)

---

## 1. Pipeline design

```mermaid
flowchart LR
    T{{push / PR / weekly cron / manual}} --> Q[quality<br/>ruff lint + format]
    Q --> UT[tests<br/>unit + mocked API<br/>coverage ≥ 70%]
    Q --> DV[data-validation<br/>pandera on 357 matches]
    UT --> TR[train<br/>Prefect flow<br/>+ DeepChecks gate]
    DV --> TR
    TR --> ML[ml-tests<br/>thresholds, behavioural,<br/>API integration]
    ML --> DK[docker<br/>build · smoke test ·<br/>size budget · push GHCR]
    DK --> DP[deploy<br/>Render hook ·<br/>live smoke test]
    Q & UT & DV & TR & ML & DK & DP -. any failure .-> N[notify<br/>Discord ❌]
```

| Requirement in brief | Job |
|---|---|
| Code checks | `quality` |
| Unit tests and ML tests | `tests`, `ml-tests` |
| Data validation | `data-validation` |
| Model training triggers | `train`, run on every push to main, **weekly cron**, and **manual dispatch** |
| Container image building | `docker` |
| Deployment pipeline | `deploy` |

On **pull requests** the pipeline runs everything except pushing and deploying, so a PR proves it is deployable without touching production.

---

## 2. Implementation: `.github/workflows/ci-cd.yml`
```yaml
name: ci-cd

on:
  push:
    branches: [main]
  pull_request:
    branches: [main]
  schedule:
    - cron: "0 3 * * 1"            # continuous training: every Monday 03:00 UTC
  workflow_dispatch:
    inputs:
      deploy:
        description: "Deploy after training"
        type: boolean
        default: true

concurrency:                         # a newer push cancels an older run on the same branch
  group: ci-cd-${{ github.ref }}
  cancel-in-progress: true

permissions:
  contents: read

env:
  PYTHON_VERSION: "3.11"
  PYTHONPATH: ${{ github.workspace }}/src:${{ github.workspace }}
  MLFLOW_DISABLE: "1"

jobs:
  quality:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: ${{ env.PYTHON_VERSION }}
      - run: pip install ruff
      - run: ruff check .
      - run: ruff format --check .

  tests:
    needs: quality
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: ${{ env.PYTHON_VERSION }}
          cache: pip
          cache-dependency-path: requirements/*.txt
      - run: pip install -r requirements/dev.txt
      - name: Unit + mocked API tests
        run: >
          pytest -m "not integration and not slow"
          --cov=src --cov=api --cov-report=xml --cov-report=term --cov-fail-under=70
      - uses: actions/upload-artifact@v4
        with:
          name: coverage
          path: coverage.xml

  data-validation:
    needs: quality
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: ${{ env.PYTHON_VERSION }}
          cache: pip
          cache-dependency-path: requirements/*.txt
      - run: pip install -r requirements/dev.txt
      - name: Schema + business-rule validation
        run: python -m cricket.validation.run
      - name: Full-dataset data tests
        run: pytest -m slow
      - uses: actions/upload-artifact@v4
        if: always()
        with:
          name: data-quality
          path: reports/data_quality.csv

  train:
    needs: [tests, data-validation]
    runs-on: ubuntu-latest
    timeout-minutes: 30
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: ${{ env.PYTHON_VERSION }}
          cache: pip
          cache-dependency-path: requirements/*.txt
      - run: pip install -r requirements/train.txt
      - name: Run Prefect training flow (ephemeral Prefect API, includes DeepChecks gate)
        run: python -m flows.training_flow
        env:
          DISCORD_WEBHOOK_URL: ${{ secrets.DISCORD_WEBHOOK_URL }}
      - uses: actions/upload-artifact@v4
        with:
          name: models
          path: models/
          retention-days: 30
      - uses: actions/upload-artifact@v4
        if: always()
        with:
          name: training-reports
          path: |
            reports/experiments.csv
            reports/deepchecks/

  ml-tests:
    needs: train
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: ${{ env.PYTHON_VERSION }}
          cache: pip
          cache-dependency-path: requirements/*.txt
      - run: pip install -r requirements/dev.txt
      - uses: actions/download-artifact@v4
        with:
          name: models
          path: models/
      - run: python -m cricket.ingest.parser        # rebuild processed tables (seconds)
      - name: ML + integration tests
        run: pytest -m integration

  docker:
    needs: ml-tests
    runs-on: ubuntu-latest
    permissions:
      contents: read
      packages: write                 # push to GitHub Container Registry
    steps:
      - uses: actions/checkout@v4
      - uses: actions/download-artifact@v4
        with:
          name: models
          path: models/
      - name: Image name (GHCR requires lowercase)
        run: echo "IMAGE=ghcr.io/${GITHUB_REPOSITORY,,}/cricket-api" >> "$GITHUB_ENV"
      - uses: docker/setup-buildx-action@v3
      - name: Build
        uses: docker/build-push-action@v6
        with:
          context: .
          file: docker/Dockerfile.api
          load: true
          tags: ${{ env.IMAGE }}:${{ github.sha }}
          cache-from: type=gha
          cache-to: type=gha,mode=max
      - uses: actions/setup-python@v5
        with:
          python-version: ${{ env.PYTHON_VERSION }}
      - name: Container smoke test
        run: |
          docker run -d --name api -p 8000:8000 "$IMAGE:${{ github.sha }}"
          pip install httpx
          python scripts/smoke_test.py http://localhost:8000
      - name: Image size budget (< 1 GB)
        run: |
          SIZE=$(docker image inspect "$IMAGE:${{ github.sha }}" --format '{{.Size}}')
          echo "Image size: $((SIZE / 1024 / 1024)) MB" | tee -a "$GITHUB_STEP_SUMMARY"
          test "$SIZE" -lt 1073741824
      - name: Log in to GHCR
        if: github.event_name != 'pull_request'
        uses: docker/login-action@v3
        with:
          registry: ghcr.io
          username: ${{ github.actor }}
          password: ${{ secrets.GITHUB_TOKEN }}
      - name: Push (immutable sha tag + latest)
        if: github.event_name != 'pull_request'
        run: |
          docker tag "$IMAGE:${{ github.sha }}" "$IMAGE:latest"
          docker push "$IMAGE:${{ github.sha }}"
          docker push "$IMAGE:latest"

  deploy:
    needs: docker
    if: >
      github.ref == 'refs/heads/main' && github.event_name != 'pull_request' &&
      (github.event_name != 'workflow_dispatch' || inputs.deploy)
    runs-on: ubuntu-latest
    environment:
      name: production
      url: ${{ vars.PROD_URL }}
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: ${{ env.PYTHON_VERSION }}
      - name: Trigger Render deploy of this exact image
        run: |
          IMAGE="ghcr.io/${GITHUB_REPOSITORY,,}/cricket-api:${{ github.sha }}"
          ENCODED=$(python -c "import urllib.parse,sys;print(urllib.parse.quote(sys.argv[1], safe=''))" "$IMAGE")
          curl -fsS -X POST "${{ secrets.RENDER_DEPLOY_HOOK_URL }}&imgURL=${ENCODED}"
      - name: Live smoke test (waits for cold start)
        run: |
          pip install httpx
          sleep 60
          python scripts/smoke_test.py "${{ vars.PROD_URL }}"

  notify:
    needs: [quality, tests, data-validation, train, ml-tests, docker, deploy]
    if: always()
    runs-on: ubuntu-latest
    steps:
      - name: Discord summary
        env:
          WEBHOOK: ${{ secrets.DISCORD_WEBHOOK_URL }}
          RESULT: ${{ contains(needs.*.result, 'failure') && '❌ FAILED' || '✅ passed' }}
          RUN_URL: ${{ github.server_url }}/${{ github.repository }}/actions/runs/${{ github.run_id }}
        run: |
          [ -z "$WEBHOOK" ] && exit 0
          MSG="CI/CD ${RESULT} on ${GITHUB_REF_NAME} (${GITHUB_SHA::7}, ${GITHUB_EVENT_NAME}) ${RUN_URL}"
          curl -fsS -H "Content-Type: application/json" -X POST "$WEBHOOK" \
            -d "$(python3 -c 'import json,sys;print(json.dumps({"content":sys.argv[1]}))' "$MSG")"
```

### Why each design decision (viva material)
| Decision | Reason |
|---|---|
| `needs:` chain | Expensive jobs (training, Docker) run only when cheap ones pass: **fail fast** |
| `tests` and `data-validation` in parallel | Independent, so the wall-clock time is shorter |
| pip cache and Docker `type=gha` cache | Warm runs are much faster than cold ones. Measure this. |
| Models passed as an **artifact** from `train` → `ml-tests` → `docker` | The image contains exactly the model that passed the tests |
| `:${{ github.sha }}` tag | Immutable and traceable: production image ↔ commit ↔ model metadata. Rollback = redeploy an old sha. |
| `permissions:` minimal by default, `packages: write` only in `docker` | Least privilege for `GITHUB_TOKEN` |
| `concurrency` | Two quick pushes don't race each other to deploy |
| `environment: production` | Shows deployments in the GitHub UI; you can add a required reviewer (manual approval = continuous *delivery*) |
| Weekly `schedule` + `workflow_dispatch` | **Model-training triggers**: retrain on a schedule or on demand, not only when code changes |

---

## 3. One-time setup

### 3.1 GitHub
1. Push the repo (public, so Actions minutes are free).
2. **Secrets** (Settings → Secrets and variables → Actions → Secrets): `DISCORD_WEBHOOK_URL`, `RENDER_DEPLOY_HOOK_URL`.
3. **Variables** (same page → Variables): `PROD_URL` = your Render URL, e.g. `https://cricket-api-xxxx.onrender.com`.
4. **Branch protection** (Settings → Branches → Add rule for `main`): require a pull request and require status checks `tests`, `data-validation`, `ml-tests`, `docker` to pass. Now broken code **cannot** reach main.
5. After the first successful push: Profile → Packages → `cricket-api` → Package settings → change visibility to **Public** (so Render can pull without credentials).

### 3.2 Render (free hosting for a Docker image)
1. render.com → New → **Web Service** → "Existing image" → `ghcr.io/<user>/cricket-intel/cricket-api:latest`.
2. Instance type: Free. Environment variable `PORT=8000` (the Dockerfile CMD honours `$PORT`). Health check path: `/health`.
3. Settings → **Deploy Hook** → copy the URL → save it as the GitHub secret `RENDER_DEPLOY_HOOK_URL`.
4. Free-tier caveat: the service sleeps after about 15 minutes idle, and the first request takes 30–60 s (cold start). The smoke test's retry loop handles this. Mention it as a limitation.

**Alternatives** if Render is unavailable: Hugging Face Spaces (Docker SDK; listen on port 7860 by setting `PORT=7860`), Railway, Google Cloud Run or Azure Container Apps (student credits). The workflow only changes in the `deploy` job.

### 3.3 Lint before your first push
```powershell
ruff check . --fix
ruff format .
```

---

## 4. Testing the pipeline itself

| Check | How | Evidence for the report |
|---|---|---|
| Green run on main | Push | Screenshot of the job graph, all green |
| PR is blocked when broken | Open a PR that breaks a feature (e.g. `balls_left = 120 + b`) | Screenshot: red `tests`/`ml-tests`, merge button disabled |
| Data validation blocks bad data | PR that edits one JSON file to an impossible value | Red `data-validation` |
| DeepChecks gate blocks a bad model | PR that sets the win-prob model to `DummyClassifier` | Red `train` + Discord ❌ |
| Scheduled retraining | Actions tab → *Run workflow* (manual dispatch) | Run labelled `workflow_dispatch` |
| Rollback | Re-run the Render deploy hook with an older `sha` image | Older version visible at `/models` |
| Workflow syntax | `actionlint` (optional, local) | — |

### Measuring "deployment speed improvements with CI/CD" (required observation)
Record these numbers:

| Measure | Manual process | CI/CD |
|---|---|---|
| Steps a human performs to ship a change | ~10 (lint, test, validate, train, check metrics, build, tag, push, deploy, verify) | 1 (`git push`) |
| Time from commit to production | Time yourself doing it by hand once | Duration of the Actions run (cold and warm cache) |
| Pipeline duration, cold vs warm cache | — | e.g. pip + Docker cache saves X min |
| Chance of skipping a check | Human-dependent | 0: enforced by branch protection |

Use the **DORA metrics** vocabulary: deployment frequency, lead time for changes, change failure rate, time to restore service.

---

## 5. Definition of done
- [ ] Workflow green on main; image in GHCR; Render serving `/docs`
- [ ] Branch protection on; one blocked PR screenshotted
- [ ] Manual dispatch run done (training trigger)
- [ ] Discord shows CI ✅/❌ and training-summary messages
- [ ] Speed table filled in with real numbers

---

## 6. Viva concepts (Module 10)

**Learn these:** continuous integration vs continuous delivery vs continuous deployment · workflow → jobs → steps → actions; runners · triggers (`push`, `pull_request`, `schedule`, `workflow_dispatch`) · job dependency graph (`needs`) · artifacts vs caches · secrets vs variables; `GITHUB_TOKEN` and least privilege · environments and approvals · branch protection and required checks · container registries · immutable tags and rollback · DORA metrics · **MLOps maturity levels** (Google: level 0 manual → level 1 automated continuous training → level 2 automated CI/CD of the pipeline itself) · **continuous training (CT)** as the ML-specific addition to CI/CD.

**Likely questions and short answers:**
1. *Delivery vs deployment?* Continuous delivery means every passing commit is *ready* to release, and a human approves. Continuous deployment releases automatically. Mine is continuous deployment on main, and it becomes delivery if I add a required reviewer on the `production` environment.
2. *What's different about CI/CD for ML?* Besides code, the data and the model must be tested. My pipeline validates the data, retrains, gates the model with DeepChecks and behavioural tests, and retrains on a schedule (continuous training), not only on code changes.
3. *How do you guarantee the deployed model is the one you tested?* `train` uploads `models/` as an artifact. `ml-tests` and `docker` download that same artifact, and the image is tagged with the commit SHA. One lineage from commit to model to image to deployment.
4. *How would you roll back?* Trigger the deploy hook with the previous `:sha` image. No rebuild or retrain, about a minute.
5. *Why artifacts instead of committing models to git?* Models are build outputs. Committing them bloats the history and invites stale binaries. Artifacts are tied to the run that produced and tested them.
6. *Where does your project sit on the MLOps maturity scale?* Level 1 going on 2: automated training pipeline with continuous training, plus CI/CD that tests and deploys the pipeline and its model. Missing for full level 2: automated production monitoring that triggers retraining.
