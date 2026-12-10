"""Model registry (versioning, champion/challenger, rollback) and experiment tracking.

Every test uses pytest's tmp_path, so the real models/ and reports/ are never touched.
"""

import csv
import json

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from cricket.evaluation import tracking
from cricket.models.registry import (
    is_better,
    list_versions,
    load_production,
    production_info,
    promote_if_better,
    rollback,
    save_bundle,
)


def _prod_version(tmp_path, task="t"):
    return json.loads((tmp_path / task / "production.json").read_text())["version"]


def test_save_creates_files(tmp_path):
    v = save_bundle("t", {"model": 1, "model_name": "m", "features": ["a"]}, {"auc": 0.8},
                    "abc123", models_dir=tmp_path)
    out = tmp_path / "t" / v
    assert (out / "bundle.joblib").exists() and (out / "metadata.json").exists()
    meta = json.loads((out / "metadata.json").read_text())
    assert meta["data_hash"] == "abc123"
    assert meta["git_sha"] and set(meta["libs"]) >= {"sklearn", "lightgbm", "pandas"}
    assert meta["version"] == v and meta["features"] == ["a"]


def test_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(200, 3)), rng.integers(0, 2, 200)
    model = LogisticRegression().fit(X, y)
    v = save_bundle("t", {"model": model}, {"auc": 0.5}, "h", models_dir=tmp_path)
    promote_if_better("t", v, "auc", models_dir=tmp_path)
    bundle, meta = load_production("t", tmp_path)
    np.testing.assert_array_equal(bundle["model"].predict_proba(X), model.predict_proba(X))
    assert meta["version"] == v


def test_first_model_always_promoted(tmp_path):
    v = save_bundle("t", {"model": 1}, {"auc": 0.10}, "h", models_dir=tmp_path)
    assert promote_if_better("t", v, "auc", True, models_dir=tmp_path)
    assert _prod_version(tmp_path) == v


def test_worse_model_not_promoted(tmp_path):
    v1 = save_bundle("t", {"model": 1}, {"auc": 0.85}, "h", models_dir=tmp_path)
    assert promote_if_better("t", v1, "auc", True, models_dir=tmp_path)
    v2 = save_bundle("t", {"model": 2}, {"auc": 0.80}, "h", models_dir=tmp_path)
    assert not promote_if_better("t", v2, "auc", True, models_dir=tmp_path)
    assert _prod_version(tmp_path) == v1


def test_better_model_promoted(tmp_path):
    v1 = save_bundle("t", {"model": 1}, {"auc": 0.85}, "h", models_dir=tmp_path)
    promote_if_better("t", v1, "auc", True, models_dir=tmp_path)
    v2 = save_bundle("t", {"model": 2}, {"auc": 0.87}, "h", models_dir=tmp_path)
    assert promote_if_better("t", v2, "auc", True, models_dir=tmp_path)
    assert _prod_version(tmp_path) == v2
    assert production_info("t", tmp_path)["previous"] == v1


def test_lower_is_better_metric(tmp_path):
    v1 = save_bundle("t", {"m": 1}, {"mae": 18.0}, "h", models_dir=tmp_path)
    promote_if_better("t", v1, "mae", False, models_dir=tmp_path)
    v2 = save_bundle("t", {"m": 2}, {"mae": 16.0}, "h", models_dir=tmp_path)
    assert promote_if_better("t", v2, "mae", False, models_dir=tmp_path)
    v3 = save_bundle("t", {"m": 3}, {"mae": 19.0}, "h", models_dir=tmp_path)
    assert not promote_if_better("t", v3, "mae", False, models_dir=tmp_path)
    assert _prod_version(tmp_path) == v2


def test_champion_rescored_value_is_used(tmp_path):
    """The champion stored 0.90, but on the new test season it only scores 0.80:
    a 0.85 challenger must win (the fair, same-test-set comparison)."""
    v1 = save_bundle("t", {"m": 1}, {"auc": 0.90}, "h", models_dir=tmp_path)
    promote_if_better("t", v1, "auc", models_dir=tmp_path)
    v2 = save_bundle("t", {"m": 2}, {"auc": 0.85}, "h", models_dir=tmp_path)
    assert promote_if_better("t", v2, "auc", models_dir=tmp_path, champion_value=0.80)


def test_no_metric_always_promoted(tmp_path):
    """Descriptive tasks (association rules) have no promotion metric."""
    v1 = save_bundle("t", {"m": 1}, {"n_rules": 50}, "h", models_dir=tmp_path)
    v2 = save_bundle("t", {"m": 2}, {"n_rules": 10}, "h", models_dir=tmp_path)
    assert promote_if_better("t", v1, None, models_dir=tmp_path)
    assert promote_if_better("t", v2, None, models_dir=tmp_path)


def test_tolerance():
    assert is_better(0.849, 0.85, True, tolerance=0.002)
    assert not is_better(0.84, 0.85, True, tolerance=0.002)
    assert is_better(16.1, 16.0, False, tolerance=0.2)


def test_versions_immutable(tmp_path):
    """Two saves in the same second get different folders; nothing is overwritten."""
    v1 = save_bundle("t", {"m": 1}, {"auc": 0.8}, "h", models_dir=tmp_path)
    v2 = save_bundle("t", {"m": 2}, {"auc": 0.8}, "h", models_dir=tmp_path)
    assert v1 != v2
    assert list_versions("t", tmp_path) == sorted([v1, v2])


def test_rollback(tmp_path):
    v1 = save_bundle("t", {"m": 1}, {"auc": 0.85}, "h", models_dir=tmp_path)
    promote_if_better("t", v1, "auc", models_dir=tmp_path)
    v2 = save_bundle("t", {"m": 2}, {"auc": 0.90}, "h", models_dir=tmp_path)
    promote_if_better("t", v2, "auc", models_dir=tmp_path)
    assert rollback("t", models_dir=tmp_path) == v1          # default: previous version
    bundle, meta = load_production("t", tmp_path)
    assert bundle["m"] == 1 and meta["version"] == v1
    info = production_info("t", tmp_path)
    assert info["rollback"] and info["metric_value"] == 0.85  # champion value restored


def test_rollback_unknown_version(tmp_path):
    with pytest.raises(FileNotFoundError):
        rollback("t", "v19990101-000000", models_dir=tmp_path)


def test_load_production_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_production("nothing", tmp_path)


# ---------------------------------------------------------------- tracking
@pytest.fixture
def tmp_csv(tmp_path, monkeypatch):
    path = tmp_path / "experiments.csv"
    monkeypatch.setattr(tracking, "EXPERIMENTS_CSV", path)
    return path


def test_log_experiment_appends(tmp_csv):
    tracking.log_experiment("t", "a", {}, {"mae": 1.0, "rmse": 2.0})
    tracking.log_experiment("t", "b", {}, {"mae": 3.0})
    with tmp_csv.open() as f:
        rows = list(csv.reader(f))
    assert rows[0] == tracking.FIELDS                          # header once, at the top
    assert len(rows) == 1 + 3 and sum(r[0] == "timestamp" for r in rows) == 1


def test_results_table(tmp_csv):
    tracking.log_experiment("t", "a", {}, {"mae": 1.0})
    tracking.log_experiment("t", "a", {}, {"mae": 0.5})        # latest run wins
    table = tracking.results_table("t", tmp_csv)
    assert table.loc["a", "mae"] == 0.5


def test_mlflow_failure_does_not_crash(tmp_csv, monkeypatch):
    monkeypatch.delenv("MLFLOW_DISABLE", raising=False)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "invalid://x")
    monkeypatch.setattr(tracking, "_client_cache", {})
    run_id = tracking.log_experiment("t", "a", {"p": 1}, {"mae": 1.0})
    assert isinstance(run_id, str) and len(run_id) == 8
    assert tmp_csv.exists()                                   # the CSV still got the row


def test_mlflow_logs_run(tmp_csv, tmp_path, monkeypatch):
    pytest.importorskip("mlflow")
    from mlflow.tracking import MlflowClient

    uri = f"sqlite:///{(tmp_path / 'mlruns.db').as_posix()}"
    monkeypatch.delenv("MLFLOW_DISABLE", raising=False)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setattr(tracking, "_client_cache", {})
    tracking.log_experiment("unit", "model_a", {"alpha": 1.0}, {"mae": 1.5, "nan": float("nan")})
    client = MlflowClient(tracking_uri=uri)
    exp = client.get_experiment_by_name("cricket-unit")
    runs = client.search_runs([exp.experiment_id])
    assert len(runs) == 1
    assert runs[0].data.metrics == {"mae": 1.5} and runs[0].data.params == {"alpha": "1.0"}
