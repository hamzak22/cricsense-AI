"""Prefect pipeline: retries, fail-fast validation, notifications, registration.

`task.fn(...)` calls the plain function without Prefect. Tests that need real task
states (retries, a failed flow) run inside `prefect_test_harness`, a throwaway local
Prefect backend, so nothing touches a real server.
"""

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from prefect import flow
from prefect.testing.utilities import prefect_test_harness

import flows.training_flow as tf

FIXTURES = Path(__file__).parents[1] / "fixtures"


@pytest.fixture(scope="module")
def prefect_backend():
    with prefect_test_harness(server_startup_timeout=120):
        yield


@pytest.fixture(scope="module")
def tables():
    m, d, s, h = tf.ingest.fn(str(FIXTURES))
    return m, d, s, h


@pytest.fixture
def bad_raw_dir(tmp_path):
    """A copy of the fixtures where one ball has 9 runs off the bat (impossible)."""
    raw = tmp_path / "raw"
    shutil.copytree(FIXTURES, raw)
    path = raw / "1075987.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["innings"][0]["overs"][0]["deliveries"][0]["runs"]["batter"] = 9
    path.write_text(json.dumps(data), encoding="utf-8")
    return raw


# ---------------------------------------------------------------- ingest and validate
def test_ingest_fn_on_fixtures(tables):
    m, d, s, h = tables
    assert len(m) == 4 and len(d) > 0 and len(s) > 0
    assert isinstance(h, str) and len(h) == 12


def test_validate_accepts_fixtures(tables):
    m, d, s, _ = tables
    tf.validate.fn(m, d, s, whole_dataset=False)    # 4 matches can't meet the team-count rule


def test_validate_rejects_bad_data(bad_raw_dir):
    m, d, s, _ = tf.ingest.fn(str(bad_raw_dir))
    with pytest.raises(tf.DataValidationError, match="deliveries"):
        tf.validate.fn(m, d, s, whole_dataset=False)


def test_validate_has_no_retries():
    """Bad data is deterministic: retrying it only delays the alert."""
    assert tf.validate.retries == 0
    assert tf.ingest.retries == 3


def test_ingest_retries_then_succeeds(prefect_backend, monkeypatch):
    monkeypatch.setenv("SIMULATE_FLAKY_INGEST", "1")

    @flow
    def f():
        return tf.ingest.with_options(retry_delay_seconds=0)(str(FIXTURES))

    assert f(return_state=True).is_completed()


def test_ingest_fails_without_retries(prefect_backend, monkeypatch):
    monkeypatch.setenv("SIMULATE_FLAKY_INGEST", "1")

    @flow
    def f():
        return tf.ingest.with_options(retries=0)(str(FIXTURES))

    assert f(return_state=True).is_failed()


def test_flow_fails_on_bad_data(prefect_backend, bad_raw_dir, tmp_path, monkeypatch):
    """Validation fails -> the flow fails, the ❌ hook fires, nothing is written."""
    sent = []
    monkeypatch.setattr(tf, "send_discord", sent.append)
    models, processed = tmp_path / "models", tmp_path / "processed"
    state = tf.training_pipeline(raw_dir=str(bad_raw_dir), models_dir=str(models),
                                 processed_dir=str(processed), return_state=True)
    assert state.is_failed()
    assert not models.exists()                     # no model registered
    assert not processed.exists()                  # bad data never reaches data/processed
    assert any("❌" in msg for msg in sent)


# ---------------------------------------------------------------- notifications
def test_failure_hook_posts_discord(monkeypatch):
    calls = []
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "https://example.invalid/hook")
    monkeypatch.setattr(tf.requests, "post",
                        lambda url, json, timeout: calls.append(json))
    tf.on_flow_failure(SimpleNamespace(name="f"), SimpleNamespace(name="run-1"),
                       SimpleNamespace(name="Failed", message="boom"))
    assert len(calls) == 1
    assert "❌" in calls[0]["content"] and "boom" in calls[0]["content"]


def test_no_webhook_no_call(monkeypatch):
    calls = []
    monkeypatch.delenv("DISCORD_WEBHOOK_URL", raising=False)
    monkeypatch.setattr(tf.requests, "post", lambda *a, **k: calls.append(1))
    assert tf.send_discord("hello") is False
    assert calls == []


def test_discord_error_swallowed(monkeypatch):
    def boom(*a, **k):
        raise tf.requests.ConnectionError("down")

    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "https://example.invalid/hook")
    monkeypatch.setattr(tf.requests, "post", boom)
    assert tf.send_discord("hello") is False      # no exception


def test_message_truncated(monkeypatch):
    calls = []
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "https://example.invalid/hook")
    monkeypatch.setattr(tf.requests, "post", lambda url, json, timeout: calls.append(json))
    tf.send_discord("x" * 5000)
    assert len(calls[0]["content"]) <= 2000       # Discord's limit


# ---------------------------------------------------------------- API hot-reload
def test_reload_api_disabled_without_url(monkeypatch):
    calls = []
    monkeypatch.delenv("API_RELOAD_URL", raising=False)
    monkeypatch.setattr(tf.requests, "post", lambda *a, **k: calls.append(1))
    assert tf.reload_api() is False
    assert calls == []


def test_reload_api_sends_admin_token(monkeypatch):
    calls = []

    def fake_post(url, headers, timeout):
        calls.append((url, headers))
        return SimpleNamespace(status_code=200)

    monkeypatch.setenv("API_RELOAD_URL", "http://api:8000/admin/reload")
    monkeypatch.setenv("ADMIN_TOKEN", "s3cret")
    monkeypatch.setattr(tf.requests, "post", fake_post)
    assert tf.reload_api() is True
    assert calls == [("http://api:8000/admin/reload", {"X-Admin-Token": "s3cret"})]


def test_reload_api_error_swallowed(monkeypatch):
    def boom(*a, **k):
        raise tf.requests.ConnectionError("api down")

    monkeypatch.setenv("API_RELOAD_URL", "http://api:8000/admin/reload")
    monkeypatch.setattr(tf.requests, "post", boom)
    assert tf.reload_api() is False               # no exception


# ---------------------------------------------------------------- registration
class _Model:
    """Predicts a constant; stands in for a trained regressor."""

    def __init__(self, value):
        self.value = value

    def predict(self, X):
        return np.full(len(X), self.value, dtype=float)


def _result(value, mae):
    test = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [10.0, 10.0, 10.0]})
    return {"task": "timeseries", "model": _Model(value), "model_name": "const",
            "features": ["x"], "metrics": {"mae": mae}, "primary_metric": ("mae", False),
            "train_df": test, "test_df": test, "label": "y",
            "experiments": pd.DataFrame()}


def test_register_promotes_first(tmp_path):
    out = tf.register.fn(_result(10.0, 0.0), "h", str(tmp_path))
    assert out["promoted"] is True and out["champion_value"] is None
    bundle = __import__("joblib").load(tmp_path / "timeseries" / out["version"] / "bundle.joblib")
    assert not set(bundle) & tf.TRANSIENT_KEYS     # no training data shipped


def test_register_rescores_champion(tmp_path):
    """The champion is re-scored on the challenger's test set before comparing."""
    first = tf.register.fn(_result(10.0, 0.0), "h", str(tmp_path))       # perfect champion
    second = tf.register.fn(_result(12.0, 2.0), "h", str(tmp_path))      # worse challenger
    assert second["champion_value"] == pytest.approx(0.0)
    assert second["promoted"] is False
    prod = json.loads((tmp_path / "timeseries" / "production.json").read_text())
    assert prod["version"] == first["version"]


def test_register_descriptive_task(tmp_path):
    result = {"task": "association", "model": None, "model_name": "apriori",
              "rules": pd.DataFrame({"lift": [1.2]}), "metrics": {"n_rules": 1},
              "primary_metric": None, "transactions": pd.DataFrame({"a": [1]})}
    out = tf.register.fn(result, "h", str(tmp_path))
    assert out["promoted"] and out["metric"] is None


def test_format_summary():
    text = tf.format_summary(
        [{"task": "win_prob", "version": "v1", "promoted": True, "metric": "roc_auc",
          "value": 0.92, "champion_value": 0.91},
         {"task": "association", "version": "v2", "promoted": True, "metric": None,
          "value": None, "champion_value": None}], "abc")
    assert "win_prob: v1 PROMOTED (roc_auc=0.9200 vs champion 0.9100)" in text
    assert "association: v2 PROMOTED" in text
