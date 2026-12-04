# Module 8 — Automated Testing & ML Validation with DeepChecks

**Brief objective covered:** Objective 4. Test data integrity, identify drift, validate performance metrics and catch issues automatically in CI/CD before deployment. Also "Unit tests and ML tests" in Objective 2.
**Time budget:** Day 9 (but write unit tests *alongside* each module from Day 1)

---

## 1. Testing strategy (the whole picture)

Earlier modules each list their own test cases. This module ties them into one strategy and adds the DeepChecks gate.

| Layer | Folder | Tool | Needs trained models? | Runs in CI job | Purpose |
|---|---|---|---|---|---|
| Unit | `tests/unit/` | pytest | No | `tests` | Parser, features, fantasy points, selection, registry, flow hooks |
| Data | `tests/data/` + `cricket.validation.run` | pytest + pandera | No | `data-validation` | Full-dataset schema and business rules |
| API (mocked) | `tests/api/test_endpoints.py` | TestClient + dependency overrides | No | `tests` | Validation, status codes, upload handling |
| ML | `tests/ml/` (`@integration`) | pytest | Yes | `ml-tests` | Thresholds, baselines, behavioural tests |
| DeepChecks gate | inside the Prefect flow | deepchecks | Yes | `train` | Integrity, leakage, drift, performance conditions |
| API (integration) | `tests/api/test_integration.py` | TestClient | Yes | `ml-tests` | Real models behind real endpoints |
| Container smoke | `scripts/smoke_test.py` | httpx | Yes (in image) | `docker`, `deploy` | The built image actually serves |

```mermaid
flowchart LR
    U[Unit + mocked API] --> D[Data validation]
    D --> T[Train via Prefect<br/>+ DeepChecks gate]
    T --> M[ML tests + API integration]
    M --> C[Container smoke test]
    C --> P[Deploy + live smoke test]
```
Each stage only runs if the previous one passed. Cheap, fast tests come first, so most bugs fail the pipeline within about a minute.

### pytest configuration recap (`pyproject.toml`)
```toml
[tool.pytest.ini_options]
pythonpath = ["src", "."]
testpaths = ["tests"]
markers = ["integration: needs trained models in models/", "slow: runs on the full dataset"]
addopts = "-ra"
```
Commands:
```powershell
pytest -m "not integration and not slow" --cov=src --cov=api --cov-report=term-missing   # fast
pytest -m slow                      # full-data validation
pytest -m integration               # after training
```
Coverage target: **≥ 70%** on `src/` and `api/` (`--cov-fail-under=70` in CI). Coverage shows which lines ran, not whether they're correct. Behavioural tests are what check correctness.

### The ML-testing taxonomy (examiners like this)
From Ribeiro et al., *"Beyond Accuracy: Behavioral Testing of NLP Models with CheckList"* (ACL 2020), adapted to tabular data:
| Type | Meaning | Your examples |
|---|---|---|
| **Minimum Functionality Test (MFT)** | Obvious cases must be right | Need 1 off 30 balls with 9 wickets in hand → P(win) > 0.95 |
| **Invariance (INV)** | Irrelevant changes must not change the output | Old vs new Karachi venue name → same prediction |
| **Directional Expectation (DIR)** | A change must move the output in a known direction | More runs needed → lower P(win); more wickets lost → lower projected score |
Plus: **performance thresholds**, **beats-baseline**, **determinism** and **no-leakage** tests.

---

## 2. DeepChecks: what to check

| Brief requirement | DeepChecks check | Blocking? | Why |
|---|---|---|---|
| Data integrity | `MixedNulls`, `IsSingleValue`, `StringMismatch` | **Yes** | Broken data must never train a production model |
| Leakage (integrity) | `FeatureLabelCorrelation` (PPS < 0.9) | **Yes** | A feature that almost perfectly predicts the label signals leakage |
| Performance | `SingleDatasetPerformance` with a threshold | **Yes** | Minimum quality bar on the test season |
| Overfitting | `TrainTestPerformance` relative degradation < 15% | **Yes** | Large train→test drop means overfitting |
| Drift | `FeatureDrift`, `LabelDrift`, `PredictionDrift` | **Warn** (report + Discord) | Drift *is* expected (scoring inflation, new teams). Blocking on it would stop every retrain. It's surfaced for a human decision instead. |
| Evidence for the report | Full `data_integrity()`, `train_test_validation()`, `model_evaluation()` suites | No | HTML reports and screenshots |

> **Policy decision to defend in the viva:** drift is a *warning*, not a blocker, because retraining on recent data is the *cure* for drift. Blocking deployment on drift would keep the stale model in production. Integrity, leakage and performance failures block, because they mean the new model is broken.

---

## 3. Implementation: `src/cricket/evaluation/deepchecks_suite.py`
```python
from pathlib import Path

from deepchecks.tabular import Dataset, Suite
from deepchecks.tabular.checks import (FeatureDrift, FeatureLabelCorrelation, IsSingleValue,
                                       LabelDrift, MixedNulls, PredictionDrift,
                                       SingleDatasetPerformance, StringMismatch,
                                       TrainTestPerformance)

from cricket.config import REPORTS_DIR
from cricket.logging_utils import get_logger

log = get_logger(__name__)

# Thresholds: set ~0.03 below what your best model achieves, so the gate catches regressions.
PERF = {
    "win_prob": (["roc_auc"], 0.75),
    "final_score": (["r2"], 0.50),
}

def blocking_suite(task: str) -> Suite:
    scorers, threshold = PERF[task]
    return Suite(
        f"{task} - blocking gate",
        MixedNulls().add_condition_different_nulls_less_equal_to(1),
        IsSingleValue().add_condition_not_single_value(),
        StringMismatch().add_condition_no_variants(),
        FeatureLabelCorrelation().add_condition_feature_pps_less_than(0.9),
        SingleDatasetPerformance(scorers=scorers).add_condition_greater_than(threshold),
        TrainTestPerformance().add_condition_train_test_relative_degradation_less_than(0.15),
    )

def drift_suite(task: str) -> Suite:
    return Suite(
        f"{task} - drift (warning)",
        FeatureDrift().add_condition_drift_score_less_than(
            max_allowed_categorical_score=0.2, max_allowed_numeric_score=0.2),
        LabelDrift().add_condition_drift_score_less_than(0.2),
        PredictionDrift().add_condition_drift_score_less_than(0.2),
    )

def _datasets(r: dict):
    feats, label = r["features"], r["label"]
    cat = [f for f in feats if r["train_df"][f].dtype == object]
    tr = Dataset(r["train_df"][feats + [label]], label=label, cat_features=cat)
    te = Dataset(r["test_df"][feats + [label]], label=label, cat_features=cat)
    return tr, te

def run_gate(results: list[dict], out_dir: Path = REPORTS_DIR / "deepchecks") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    blocking_failures, drift_warnings = {}, {}
    for r in results:
        if r["task"] not in PERF:
            continue
        tr, te = _datasets(r)
        gate = blocking_suite(r["task"]).run(train_dataset=tr, test_dataset=te, model=r["model"])
        drift = drift_suite(r["task"]).run(train_dataset=tr, test_dataset=te, model=r["model"])
        gate.save_as_html(str(out_dir / f"{r['task']}_gate.html"))
        drift.save_as_html(str(out_dir / f"{r['task']}_drift.html"))
        failed = [c.get_header() for c in gate.get_not_passed_checks()]
        drifted = [c.get_header() for c in drift.get_not_passed_checks()]
        if failed:
            blocking_failures[r["task"]] = failed
        if drifted:
            drift_warnings[r["task"]] = drifted
            log.warning("Drift detected for %s: %s", r["task"], drifted)
    if blocking_failures:
        raise RuntimeError(f"DeepChecks gate failed: {blocking_failures}")
    return {"drift_warnings": drift_warnings}
```
Notes:
- The Prefect `deepchecks_gate` task calls `run_gate`. An exception fails the flow, the Discord ❌ hook fires and **nothing is registered**.
- For drift warnings, send a Discord ⚠️ message from the flow (`send_discord` with the returned `drift_warnings`).
- Check method names against the DeepChecks docs for your installed version (checks were renamed around 0.12–0.14, e.g. `TrainTestFeatureDrift` became `FeatureDrift`). If you hit an `AttributeError`, look up the current name.
- **Expect `ConflictingLabels` to fire** if you run the full integrity suite on win-probability data: identical match states (e.g. "need 30 off 24, 5 down") have different outcomes. That isn't a bug, it's the irreducible randomness of sport. Explain it in the report.

### Full suites for the report (run once locally)
```python
from deepchecks.tabular.suites import data_integrity, model_evaluation, train_test_validation
tr, te = _datasets(win_prob_result)
data_integrity().run(tr).save_as_html("reports/deepchecks/full_integrity.html")
train_test_validation().run(tr, te).save_as_html("reports/deepchecks/full_drift.html")
model_evaluation().run(tr, te, win_prob_result["model"]).save_as_html("reports/deepchecks/full_eval.html")
```
Screenshot the drift report: `runs`, `current_rr`, `target_runs` and `year` should show drift between ≤2025 and 2026. That is the scoring-inflation story backed by a tool.

### Fallback: Evidently (if DeepChecks won't install)
```python
from evidently import Report
from evidently.presets import DataDriftPreset, DataSummaryPreset
report = Report([DataDriftPreset(), DataSummaryPreset()])
snapshot = report.run(reference_data=train_df[feats], current_data=test_df[feats])
snapshot.save_html("reports/evidently_drift.html")
```
(The Evidently API changed in 0.7. Check the docs for your version.) Pair it with your pytest ML tests for the performance gate.

---

## 4. Testing the tests: `tests/ml/test_deepchecks_gate.py`

A gate that never fails proves nothing. **Show that it catches problems:**

| Test | How | Expected |
|---|---|---|
| `test_gate_passes_good_model` | Real result dict from `train_win_prob` | `run_gate` returns without raising |
| `test_gate_catches_leakage` | Add feature `leak = label` to train/test and features | Raises (FeatureLabelCorrelation PPS ≈ 1) |
| `test_gate_catches_useless_model` | Replace the model with `DummyClassifier(strategy="prior")` fitted on train | Raises (AUC 0.5 < 0.75) |
| `test_gate_catches_overfit` | `DecisionTreeClassifier(max_depth=None, min_samples_leaf=1)` | Raises (train→test degradation) |
| `test_drift_detected_on_shift` | Copy the test set, add +40 to `target_runs` and `runs_needed` | `drift_warnings` contains `win_prob` |
| `test_gate_writes_html` | After a run | `reports/deepchecks/win_prob_gate.html` exists |

```python
import pytest
from sklearn.dummy import DummyClassifier
from cricket.evaluation.deepchecks_suite import run_gate

@pytest.mark.integration
def test_gate_catches_useless_model(win_prob_result, tmp_path):
    r = dict(win_prob_result)
    r["model"] = DummyClassifier(strategy="prior").fit(r["train_df"][r["features"]], r["train_df"][r["label"]])
    with pytest.raises(RuntimeError, match="gate failed"):
        run_gate([r], out_dir=tmp_path)

@pytest.mark.integration
def test_gate_catches_leakage(win_prob_result, tmp_path):
    r = dict(win_prob_result)
    for k in ("train_df", "test_df"):
        r[k] = r[k].assign(leak=r[k][r["label"]])
    r["features"] = r["features"] + ["leak"]
    # retrain quickly so the model accepts the new column
    from lightgbm import LGBMClassifier
    from cricket.models.common import make_preprocessor
    from sklearn.pipeline import Pipeline
    num = [f for f in r["features"] if f != "venue"]
    r["model"] = Pipeline([("pre", make_preprocessor(num, ["venue"], scale=False)),
                           ("clf", LGBMClassifier(verbose=-1))]).fit(r["train_df"][r["features"]],
                                                                    r["train_df"][r["label"]])
    with pytest.raises(RuntimeError):
        run_gate([r], out_dir=tmp_path)
```
Session fixture in `tests/ml/conftest.py`:
```python
import pytest
from cricket.config import PROCESSED_DIR
from cricket.features.common import load_tables
from cricket.models.train_win_prob import train_win_prob

@pytest.fixture(scope="session")
def win_prob_result():
    m, d, _ = load_tables(PROCESSED_DIR)
    return train_win_prob(d, m)
```

---

## 5. Consolidated test checklist (all modules)

| Module | Must-have tests |
|---|---|
| 1 Data | parser edge cases (normal / tie / no-result / D/L), runs reconcile, wides illegal, super overs removed, schema negative test |
| 2 Supervised | scalar = vector features, no terminal rows, split disjoint, thresholds, beats baseline, MFT/INV/DIR tests |
| 3 Unsupervised | stats formulas on synthetic data, one role per player, deterministic, silhouette floor, rule-support oracle |
| 4 Recommender | hand-computed fantasy points, point-in-time leakage test, selection constraints, beats form baseline |
| 5 Registry | round trip, champion/challenger both directions, rollback |
| 6 Prefect | retry succeeds, no-retry fails, bad data fails the flow, hook posts and swallows errors |
| 7 API | status codes 200/400/403/404/413/422/503, upload paths, alias invariance, headers |
| 8 Gate | passes good, catches leakage/useless/overfit, detects drift |
| 9 Docker | container `/health` smoke test |
| 10 CI/CD | pipeline itself: a deliberately failing PR is blocked (screenshot) |

**Demonstrate the CI gate once for the report:** open a PR that changes `MAX_RRR` to a nonsense value or breaks a feature, show the red ❌ check and the blocked merge, then revert it.

---

## 6. Viva concepts (Module 8)

**Learn these:** testing pyramid · unit vs integration vs end-to-end · fixtures, mocks and dependency overrides · code coverage and its limits · ML-specific testing (MFT, INV, DIR; CheckList) · **types of drift:** covariate/data drift (P(X) changes), label/prior drift (P(y) changes), concept drift (P(y|X) changes), prediction drift · drift measures: Kolmogorov–Smirnov, Wasserstein (Earth Mover's) distance, PSI, Cramér's V · Predictive Power Score (PPS) · quality gates · train/serve skew · "shift-left" testing.

**Likely questions and short answers:**
1. *What's the difference between data drift and concept drift? Which do you have?* Data drift means the inputs change (2026 matches have higher run rates). Concept drift means the input→output relationship changes (the same score at over 10 now leads to a higher final total). We have both, caused by scoring inflation. The time-based split and the `year` feature address them.
2. *How does DeepChecks measure drift?* It compares train and test distributions per feature. For numeric features the default is Wasserstein (Earth Mover's) distance; for categorical, Cramér's V or PSI. Scores above the threshold fail the condition.
3. *Why doesn't drift block deployment?* Retraining on recent data *fixes* drift. Blocking would keep the older, more drifted model live. Drift is reported for a human decision. Integrity, leakage and performance failures block.
4. *How do you know your tests can catch bugs?* Negative tests. I deliberately inject a leaky feature, a dummy model and an overfit tree, and check that the gate fails each one.
5. *What is a directional test, with an example?* Changing one input in a known direction must move the prediction the expected way. If the chasing team needs 40 more runs, the win probability must go down.
6. *Is 90% coverage good?* It means 90% of lines ran during tests, not that they were checked. I combine reasonable coverage with assertions on hand-computed results and behavioural tests.
