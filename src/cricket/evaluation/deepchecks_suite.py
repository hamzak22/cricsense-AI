"""DeepChecks quality gate (Module 8, Day 9).

The Prefect flow calls `run_gate` after training and *before* registration, so a
model that fails here is never versioned or promoted, and the API keeps serving the
last good one.

Two suites per supervised task (train = seasons <= 2025, test = the 2026 season):

  blocking gate (raises -> the flow fails -> Discord ❌, nothing registered)
    MixedNulls               integrity: at most one kind of null per column
    IsSingleValue            integrity: no constant column
    StringMismatch           integrity: no "Lahore" / "lahore " variants of one value
    FeatureLabelCorrelation  leakage: no single feature with PPS >= 0.9 on the label
    SingleDatasetPerformance performance floor on the test season (same floors as tests/ml)
    TrainTestPerformance     overfitting: train -> test degradation < 15%

  drift suite (warning only -> report + Discord ⚠️)
    FeatureDrift, LabelDrift, PredictionDrift   drift score < 0.2

Why drift only warns: retraining on recent data is the *cure* for drift. Blocking
on it would keep the older, more drifted model in production. Integrity, leakage and
performance failures mean the new model itself is broken, so those block.

Run it on its own (trains the four supervised models, writes the HTML reports, the
full DeepChecks suites for the report, and reports/deepchecks_gate.csv):
    python -m cricket.evaluation.deepchecks_suite
"""

from __future__ import annotations

import contextlib
import csv
import io
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cricket.config import REPORTS_DIR
from cricket.logging_utils import get_logger

log = get_logger(__name__)

REQUIRED = ("model", "features", "train_df", "test_df", "label")
DRIFT_THRESHOLD = 0.2          # drift score above this raises a warning
PPS_THRESHOLD = 0.9            # a feature this predictive on its own signals leakage
MAX_DEGRADATION = 0.15         # train -> test relative drop allowed before "overfit"
SUMMARY_CSV = REPORTS_DIR / "deepchecks_gate.csv"

# The column the train/test split is made on. The split is by season, so `year` is
# constant in the test season and "drifts" by 1.0 by construction. Found by the gate's
# first run (IsSingleValue failed on the next-over model's test set): it is the split
# key, not a broken feature, so these two checks skip it.
SPLIT_COLUMNS = ["year"]


@dataclass(frozen=True)
class GateConfig:
    """How one task is judged. `scorer` is a DeepChecks/sklearn scorer name where
    higher is better (hence neg_mae), so `threshold` is always a lower bound."""
    scorer: str
    threshold: float
    description: str


# Floors match tests/ml (about 0.03 AUC / 1.5 runs below what the chosen model
# achieves on 2026), so CI's ML tests and the gate never disagree.
GATE = {
    "win_prob": GateConfig("roc_auc", 0.88, "ROC AUC >= 0.88 (achieved 0.917)"),
    "final_score": GateConfig("neg_mae", -15.5, "MAE <= 15.5 runs (achieved 13.99)"),
    "timeseries": GateConfig("neg_mae", -4.0, "MAE <= 4.0 runs/over (achieved 3.56)"),
    "recommender": GateConfig("neg_mae", -27.0, "MAE <= 27 points (achieved 24.8; form5 29.4)"),
}


class GateFailure(RuntimeError):
    """A blocking DeepChecks condition failed: the new models must not be registered."""


def _numpy_compat() -> None:
    """DeepChecks 0.19.1 still uses three aliases NumPy 2 removed (np.Inf, np.NINF,
    np.NaN) at import time. Restoring them is safer than pinning numpy<2 for the whole
    project (pickles, pandas and LightGBM all use NumPy 2)."""
    for name, value in (("Inf", np.inf), ("NINF", -np.inf), ("NaN", np.nan)):
        if not hasattr(np, name):
            setattr(np, name, value)


def _deepchecks():
    """Import DeepChecks lazily: it takes seconds to import, and the API and the fast
    unit tests never need it."""
    _numpy_compat()
    import warnings
    warnings.filterwarnings("ignore", module="deepchecks")
    from deepchecks.tabular import Dataset, Suite
    from deepchecks.tabular import checks as C
    return Dataset, Suite, C


# ---------------------------------------------------------------- suites
def blocking_suite(task: str, cfg: GateConfig, ignore: list[str] | None = None):
    _, Suite, C = _deepchecks()
    return Suite(
        f"{task} - blocking gate",
        C.MixedNulls().add_condition_different_nulls_less_equal_to(1),
        C.IsSingleValue(ignore_columns=ignore or None).add_condition_not_single_value(),
        C.StringMismatch().add_condition_no_variants(),
        C.FeatureLabelCorrelation().add_condition_feature_pps_less_than(PPS_THRESHOLD),
        C.SingleDatasetPerformance(scorers=[cfg.scorer]).add_condition_greater_than(
            cfg.threshold),
        # Compare on the task's own metric. The default classification scorers include
        # per-class precision, which moves with the 2026 chase-win rate (label drift)
        # rather than with overfitting.
        C.TrainTestPerformance(scorers=[cfg.scorer])
        .add_condition_train_test_relative_degradation_less_than(MAX_DEGRADATION),
    )


def drift_suite(task: str, ignore: list[str] | None = None):
    _, Suite, C = _deepchecks()
    return Suite(
        f"{task} - drift (warning only)",
        C.FeatureDrift(ignore_columns=ignore or None).add_condition_drift_score_less_than(
            max_allowed_categorical_score=DRIFT_THRESHOLD,
            max_allowed_numeric_score=DRIFT_THRESHOLD),
        C.LabelDrift().add_condition_drift_score_less_than(DRIFT_THRESHOLD),
        C.PredictionDrift().add_condition_drift_score_less_than(DRIFT_THRESHOLD),
    )


def make_datasets(r: dict):
    """DeepChecks Datasets for train and test, with categorical columns declared."""
    Dataset, _, _ = _deepchecks()
    feats, label = list(r["features"]), r["label"]
    cat = [f for f in feats if r["train_df"][f].dtype == object
           or str(r["train_df"][f].dtype) in ("category", "string")]
    train = Dataset(r["train_df"][feats + [label]], label=label, cat_features=cat)
    test = Dataset(r["test_df"][feats + [label]], label=label, cat_features=cat)
    return train, test


@contextlib.contextmanager
def _quiet():
    """DeepChecks draws progress bars on stdout/stderr: keep them out of the flow logs."""
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        yield


def _save(result, path: Path) -> None:
    """Write the report as plain HTML (no Jupyter widgets), overwriting the old one.

    DeepChecks' own `save_as_html` never overwrites: a re-run writes
    'win_prob_gate (1).html', so reports would pile up. Files are still 5-35 MB
    because plotly 6 inlines its library into each chart; they are git-ignored and
    compress well inside the CI artifact zip.
    """
    body = result.html_serializer.serialize(full_html=False, include_requirejs=True,
                                            include_plotlyjs=True, connected=True)
    title = getattr(result, "name", path.stem)
    path.write_text(f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{title}</title>"
                    f"</head><body>{body}</body></html>", encoding="utf-8")


# ---------------------------------------------------------------- reading results
def _drift_details(drift_result) -> list[str]:
    """Human-readable drift findings, e.g. 'Feature Drift: current_rr (0.22)'."""
    out = []
    for res in drift_result.get_not_passed_checks():
        header, value = res.get_header(), res.value
        if header == "Feature Drift":
            drifted = sorted(((f, v["Drift score"]) for f, v in value.items()
                              if v["Drift score"] >= DRIFT_THRESHOLD),
                             key=lambda fv: -fv[1])
            out += [f"{header}: {f} ({s:.2f})" for f, s in drifted]
        else:
            out.append(f"{header} ({value['Drift score']:.2f})")
    return out


def _rows(task: str, suite: str, suite_result) -> list[dict]:
    """One CSV row per condition: the evidence table for the report."""
    rows = []
    for res in suite_result.get_not_ran_checks():
        rows.append({"task": task, "suite": suite, "check": res.get_header(),
                     "condition": "check did not run", "status": "ERROR",
                     "details": str(getattr(res, "exception", ""))[:200]})
    for res in suite_result.results:
        if not hasattr(res, "conditions_results"):
            continue
        for c in res.conditions_results:
            rows.append({"task": task, "suite": suite, "check": res.get_header(),
                         "condition": c.name, "status": c.category.name,
                         "details": c.details[:200]})
    return rows


# ---------------------------------------------------------------- the gate
def run_gate(results: list[dict], out_dir: Path = REPORTS_DIR / "deepchecks",
             config: dict[str, GateConfig] | None = None,
             summary_csv: Path | None = None) -> dict:
    """Run both suites on every supervised result; raise GateFailure on a blocking fail.

    Returns {"passed": [tasks], "drift_warnings": {task: [findings]},
             "reports": [html paths], "seconds": float}.
    Results whose task has no GateConfig (clustering, association) are skipped.
    """
    config = GATE if config is None else config
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()

    failures: dict[str, list[str]] = {}
    drift_warnings: dict[str, list[str]] = {}
    passed, reports, rows = [], [], []
    for r in results:
        task = r.get("task")
        if task not in config:
            continue
        missing = [k for k in REQUIRED if k not in r]
        if missing:
            raise ValueError(f"{task}: result is missing {missing} for the gate")

        train, test = make_datasets(r)
        ignore = [c for c in SPLIT_COLUMNS if c in r["features"]]
        with _quiet():
            gate = blocking_suite(task, config[task], ignore).run(
                train_dataset=train, test_dataset=test, model=r["model"])
            drift = drift_suite(task, ignore).run(
                train_dataset=train, test_dataset=test, model=r["model"])
            for name, res in (("gate", gate), ("drift", drift)):
                path = out_dir / f"{task}_{name}.html"
                _save(res, path)
                reports.append(str(path))
        rows += _rows(task, "gate", gate) + _rows(task, "drift", drift)

        # A check that crashed is a failure too: an unrun check proves nothing.
        failed = [res.get_header() for res in gate.get_not_passed_checks()]
        failed += [f"{res.get_header()} (did not run)" for res in gate.get_not_ran_checks()]
        if failed:
            failures[task] = failed
            log.error("DeepChecks gate FAILED for %s: %s", task, failed)
        else:
            passed.append(task)
            log.info("DeepChecks gate passed for %s", task)
        details = _drift_details(drift)
        if details:
            drift_warnings[task] = details
            log.warning("Drift (warning only) for %s: %s", task, details)

    if summary_csv is not None:
        _write_summary(rows, summary_csv)
    seconds = round(time.perf_counter() - start, 1)
    if failures:
        raise GateFailure(f"DeepChecks gate failed: {failures}")
    return {"passed": passed, "drift_warnings": drift_warnings, "reports": reports,
            "seconds": seconds}


def _write_summary(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["task", "suite", "check", "condition", "status",
                                          "details"])
        w.writeheader()
        w.writerows(rows)


def format_drift_warning(drift_warnings: dict[str, list[str]]) -> str:
    """The Discord ⚠️ message: drift is surfaced for a human decision, not blocked."""
    lines = [f"• {task}: " + "; ".join(items) for task, items in drift_warnings.items()]
    return ("⚠️ Drift detected between the training seasons and the latest season "
            "(warning only, models were still registered):\n" + "\n".join(lines))


# ---------------------------------------------------------------- full suites (report)
def run_full_suites(r: dict, out_dir: Path = REPORTS_DIR / "deepchecks") -> dict[str, list[str]]:
    """DeepChecks' complete built-in suites, run once for the report's evidence.

    Expect `ConflictingLabels` to fire on win_prob: identical chase states (say 30
    needed off 24 with 5 down) have different outcomes in different matches. That is
    the randomness of sport, not a data bug, which is why it is not in the gate.
    Returns {html path: [headers of the checks whose conditions did not pass]}.
    """
    _deepchecks()
    from deepchecks.tabular.suites import data_integrity, model_evaluation, train_test_validation
    out_dir.mkdir(parents=True, exist_ok=True)
    train, test = make_datasets(r)
    task = r["task"]
    found = {}
    for name, run in (
        ("full_integrity", lambda: data_integrity().run(train)),
        ("full_train_test", lambda: train_test_validation().run(train, test)),
        ("full_evaluation", lambda: model_evaluation().run(train, test, r["model"])),
    ):
        path = out_dir / f"{task}_{name}.html"
        with _quiet():
            result = run()
            _save(result, path)
        found[str(path)] = [c.get_header() for c in result.get_not_passed_checks()]
    return found


def main() -> None:
    """Train the four supervised models, run the gate and the full suites."""
    # Not an experiment run: keep reports/experiments.csv and MLflow untouched.
    import os
    import tempfile

    from cricket.evaluation import tracking
    from cricket.features.common import load_tables
    from cricket.models.train_clustering import train_clustering
    from cricket.models.train_recommender import train_recommender
    from cricket.models.train_score import train_score
    from cricket.models.train_timeseries import train_next_over
    from cricket.models.train_win_prob import train_win_prob
    os.environ["MLFLOW_DISABLE"] = "1"
    tracking.EXPERIMENTS_CSV = Path(tempfile.mkdtemp()) / "experiments.csv"
    m, d, s = load_tables()
    roles = train_clustering(d)["roles"]
    results = [train_win_prob(d, m), train_score(d, m), train_next_over(d, m),
               train_recommender(d, m, s, roles)]
    out = run_gate(results, summary_csv=SUMMARY_CSV)
    print(f"Gate passed for {out['passed']} in {out['seconds']}s")
    for task, items in out["drift_warnings"].items():
        print(f"  drift warning {task}: {items}")
    for r in results[:2]:
        for path, failed in run_full_suites(r).items():
            print(f"full suite {Path(path).name}: not passed {failed}")


if __name__ == "__main__":
    main()
