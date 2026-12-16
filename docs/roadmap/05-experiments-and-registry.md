# Module 5 — Experiment Tracking & Model Registry (Versioning)

**Brief objectives covered:** "Saving and versioning the model" (Prefect), "Run multiple ML experiments, log results, compare model versions (baseline vs improved)"
**Time budget:** Day 7 (morning). Write the `log_experiment` stub on Day 3 so earlier modules can call it.

---

## 1. Goal

1. Every training run of every candidate model is **logged** with its parameters and train/valid/test metrics, both to a CSV (easy to drop into the report) and to MLflow (a UI for comparing runs).
2. Every final model is **saved as an immutable, versioned bundle** with metadata: metrics, data fingerprint, git commit, library versions.
3. A **champion/challenger rule** decides whether a new version replaces the production model.
4. The API loads only the version marked **production**.

```
models/
└── win_prob/
    ├── v20261210-031500/
    │   ├── bundle.joblib        # model + feature list + any lookup tables
    │   └── metadata.json        # metrics, data_hash, git_sha, lib versions, created_at
    ├── v20261214-030000/
    │   └── ...
    └── production.json          # {"version": "v20261214-030000", "metric": "roc_auc", "metric_value": 0.86}
```

---

## 2. Implementation guide

### 2.1 Experiment logging: `src/cricket/evaluation/tracking.py`
```python
import csv
import os
import uuid
from datetime import datetime, timezone

from cricket.config import REPORTS_DIR
from cricket.logging_utils import get_logger

log = get_logger(__name__)
EXPERIMENTS_CSV = REPORTS_DIR / "experiments.csv"
FIELDS = ["timestamp", "run_id", "task", "model", "metric", "value"]

def log_experiment(task: str, model_name: str, params: dict, metrics: dict) -> str:
    run_id = uuid.uuid4().hex[:8]
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    new = not EXPERIMENTS_CSV.exists()
    with EXPERIMENTS_CSV.open("a", newline="") as f:          # long format: one row per metric
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for k, v in metrics.items():
            w.writerow({"timestamp": ts, "run_id": run_id, "task": task,
                        "model": model_name, "metric": k, "value": round(float(v), 5)})
    _log_mlflow(task, model_name, params, metrics)
    log.info("[%s] %s %s", task, model_name, {k: round(v, 4) for k, v in metrics.items()})
    return run_id

def _log_mlflow(task, model_name, params, metrics):
    if os.getenv("MLFLOW_DISABLE") == "1":
        return
    try:
        import mlflow
        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlruns.db"))
        mlflow.set_experiment(f"cricket-{task}")
        with mlflow.start_run(run_name=model_name):
            mlflow.log_params({k: str(v)[:500] for k, v in params.items()})
            mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
    except Exception as e:                                     # tracking must never break training
        log.warning("MLflow logging skipped: %s", e)
```
View the runs with `mlflow ui --backend-store-uri sqlite:///mlruns.db` → http://127.0.0.1:5000. Take screenshots of the comparison view for the report.

Turn the CSV into report tables:
```python
df = pd.read_csv("reports/experiments.csv")
latest = df.sort_values("timestamp").groupby(["task", "model", "metric"]).last().reset_index()
table = latest[latest.task == "win_prob"].pivot(index="model", columns="metric", values="value")
print(table.round(3).to_markdown())
```

### 2.2 Registry: `src/cricket/models/registry.py`
```python
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import joblib
import lightgbm
import pandas as pd
import sklearn

from cricket.config import MODELS_DIR

def _git_sha() -> str:
    if os.getenv("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"][:7]
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"

def save_bundle(task: str, bundle: dict, metrics: dict, data_hash: str,
                models_dir: Path = MODELS_DIR) -> str:
    version = datetime.now(timezone.utc).strftime("v%Y%m%d-%H%M%S")
    out = models_dir / task / version
    out.mkdir(parents=True, exist_ok=False)                    # versions are immutable
    joblib.dump(bundle, out / "bundle.joblib", compress=3)
    meta = {
        "task": task, "version": version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_name": bundle.get("model_name"), "features": bundle.get("features"),
        "metrics": metrics, "data_hash": data_hash, "git_sha": _git_sha(),
        "libs": {"sklearn": sklearn.__version__, "lightgbm": lightgbm.__version__,
                 "pandas": pd.__version__},
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))
    return version

def promote_if_better(task: str, version: str, metric: str | None, higher_is_better: bool = True,
                      tolerance: float = 0.0, models_dir: Path = MODELS_DIR) -> bool:
    """Champion/challenger: the new version replaces production only if it is at least as good."""
    prod_file = models_dir / task / "production.json"
    meta = json.loads((models_dir / task / version / "metadata.json").read_text())
    new_val = meta["metrics"].get(metric) if metric else None
    if prod_file.exists() and metric:
        cur = json.loads(prod_file.read_text())
        cur_val = cur["metric_value"]
        better = (new_val >= cur_val - tolerance) if higher_is_better else (new_val <= cur_val + tolerance)
        if not better:
            return False
    prod_file.write_text(json.dumps({
        "version": version, "metric": metric, "metric_value": new_val,
        "promoted_at": datetime.now(timezone.utc).isoformat()}, indent=2))
    return True

def load_production(task: str, models_dir: Path = MODELS_DIR) -> tuple[dict, dict]:
    prod = json.loads((models_dir / task / "production.json").read_text())
    path = models_dir / task / prod["version"]
    return joblib.load(path / "bundle.joblib"), json.loads((path / "metadata.json").read_text())

def rollback(task: str, to_version: str, models_dir: Path = MODELS_DIR) -> None:
    meta = json.loads((models_dir / task / to_version / "metadata.json").read_text())
    (models_dir / task / "production.json").write_text(json.dumps({
        "version": to_version, "metric": None, "metric_value": None,
        "promoted_at": datetime.now(timezone.utc).isoformat(), "rollback": True,
        "metrics": meta["metrics"]}, indent=2))
```

### 2.3 What goes in each bundle

| Task | Bundle keys | Promotion metric |
|---|---|---|
| `win_prob` | model, features, model_name, venues (list for API validation) | test `log_loss` ↓ |
| `final_score` | model, features, model_name | test `mae` ↓ |
| `timeseries` | model, features, model_name, arima_summary | test `mae` ↓ |
| `clustering` | bat/bowl pipelines, cluster-name maps, roles table, PCA coordinates | silhouette ↑ |
| `association` | rules DataFrame, head_to_head DataFrame | none (descriptive, always promote) |
| `recommender` | model, features, snapshot, venue_means, opp_means, prior | test `points_captured` ↑ |

**Never put training DataFrames in bundles.** The API image would bloat, and you'd be shipping data you don't need at serving time.

### 2.4 The honest caveat (say it before the examiner does)
Comparing a challenger's test metric with a champion's is only fair if both were scored on the **same test set**. When new data arrives, the test season changes. The robust fix is to **re-score the champion on the new test set** before comparing. Implement this if you have time: load the champion bundle in the flow and evaluate it on the current test split. Otherwise list it as a limitation.

In CI, the `models/` folder starts empty on every run, so the first model is always promoted. **In CI the quality gate is the fixed metric thresholds** (ML tests + DeepChecks). Champion/challenger operates in the long-running Prefect deployment (Docker Compose), where `models/` is a persistent volume.

---

## 3. The experiment matrix (your report's "ML experiments & comparison" section)

| Task | Baseline | Improved | Selection metric | Other metrics logged |
|---|---|---|---|---|
| Win probability | WP1 logistic (3 features) | WP2 logistic (8 chase features) | valid log loss | ROC-AUC, Brier, accuracy, F1 (train and valid) |
| Final score | FS0 CRR heuristic | FS4 LightGBM | valid MAE | RMSE, R², MAE by over |
| Next-over runs | TS0 naive | TS3 LightGBM lags | valid MAE | RMSE |
| Season trend | naive / rolling-20 | ARIMA | walk-forward MAE | AIC |
| Clustering | CL1 K-Means without PCA | CL2 PCA + K-Means | silhouette | Davies–Bouldin, explained variance |
| Association | AR1 Apriori | AR2 FP-Growth | runtime, #rules | support sweep |
| Recommender | RS1 form5 ranking | RS3 LightGBM | valid NDCG@11 | precision@11, points captured, RMSE |

**Minimum count:** 25+ logged runs, which is clearly "multiple experiments".

### Observation templates (fill in with your numbers)
- **Best-performing model:** "For win probability, the logistic regression on all eight chase features (WP2) achieved the lowest validation log loss (0.320 vs 0.352 for the 3-feature baseline), a 9% improvement…"
- **Overfitting:** "Adding venue (WP3) improved train log loss (0.414 → 0.389) but worsened validation (0.320 → 0.378): with few matches per ground, the venue weights fit noise, so venue was left out."
- **Underfitting:** "The 3-feature logistic regression underfits late-chase states: its calibration curve is S-shaped because it cannot model the interaction between runs needed and balls left."
- **Data quality:** quote `reports/data_quality.csv` (11 excluded matches, 1 renamed venue, 2 miscounted overs, 2 new teams).
- **Drift:** "2026 first-innings scores average x higher than the training seasons; DeepChecks flagged drift in `runs`, `current_rr`…"

---

## 4. Testing guide (Module 5)

`tests/unit/test_registry.py`. Use pytest's `tmp_path` so tests never touch the real `models/`.

| Test | Assertion |
|---|---|
| `test_save_creates_files` | `bundle.joblib` and `metadata.json` exist; metadata has `data_hash`, `git_sha`, `libs` |
| `test_round_trip` | `load_production` returns a model whose predictions equal the original's |
| `test_first_model_always_promoted` | Empty registry → `promote_if_better` returns True |
| `test_worse_model_not_promoted` | Champion AUC 0.85, challenger 0.80 → False; `production.json` unchanged |
| `test_better_model_promoted` | Challenger 0.87 → True; `production.json` points to the new version |
| `test_lower_is_better_metric` | MAE: 18 → 16 promoted; 16 → 19 rejected |
| `test_versions_immutable` | Saving twice within the same second raises (exist_ok=False), or the versions differ |
| `test_rollback` | After rollback, `load_production` returns the older version |
| `test_log_experiment_appends` | Two calls → CSV has a header once and the right number of rows |
| `test_mlflow_failure_does_not_crash` | With `MLFLOW_TRACKING_URI=invalid://x`, `log_experiment` still returns a run id |

```python
def test_worse_model_not_promoted(tmp_path):
    from cricket.models.registry import promote_if_better, save_bundle
    v1 = save_bundle("t", {"model": 1}, {"auc": 0.85}, "h", models_dir=tmp_path)
    assert promote_if_better("t", v1, "auc", True, models_dir=tmp_path)
    import time; time.sleep(1.1)
    v2 = save_bundle("t", {"model": 2}, {"auc": 0.80}, "h", models_dir=tmp_path)
    assert not promote_if_better("t", v2, "auc", True, models_dir=tmp_path)
    assert json.loads((tmp_path / "t" / "production.json").read_text())["version"] == v1
```

---

## 5. Viva concepts (Module 5)

**Learn these:** experiment tracking (params, metrics, artifacts, run lineage) · reproducibility (random seeds, pinned library versions, data fingerprint, git SHA) · model registry · model versioning strategies (timestamp vs semantic) · champion/challenger · shadow deployment · A/B testing · canary releases · rollback · serialisation with pickle/joblib and **its security risk** (never unpickle untrusted files) · model cards.

**Likely questions and short answers:**
1. *How would you reproduce the model in production from three months ago?* Its `metadata.json` has the git SHA (code), the data hash (data), the library versions (environment) and the seed is fixed. Check out the commit, verify the data hash, install the pinned versions and retrain.
2. *Why store library versions?* A joblib/pickle file holds Python objects that depend on library internals. Loading a model pickled with scikit-learn 1.5 in 1.7 can fail or behave subtly differently, so the API image pins the same versions as training.
3. *What is champion/challenger?* The current production model (champion) is replaced only if a newly trained model (challenger) is at least as good on the same evaluation. That prevents silent regressions from automated retraining.
4. *How do you roll back?* Point `production.json` at an earlier immutable version and restart or reload the API. Nothing is retrained.
5. *Why both a CSV and MLflow?* MLflow gives an interactive comparison UI. The CSV is a durable, dependency-free record I can pivot into the report and commit.
6. *Is joblib safe?* Only for files you created. Unpickling can execute arbitrary code, so the API never accepts model files from users.
