"""Prefect training pipeline (Module 6): ingest -> validate -> train -> gate -> register -> notify.

    ingest (retries=3, back-off)          transient faults (disk, network) are retried
      -> validate (no retries)            bad data fails the same way every time: fail fast
      -> persist                          only validated data reaches data/processed
      -> train_win_prob  ┐
         train_score     ├ concurrent (.submit)
         train_timeseries┘
         train_clustering -> train_association, train_recommender   (need the roles)
      -> deepchecks_gate                  blocking quality gate (integrity, leakage,
                                          performance, overfit); drift only warns ⚠️
      -> register                         new immutable version + champion/challenger
      -> Discord summary                  plus ✅/❌ hooks on the flow

If anything fails before `register`, nothing is promoted and the API keeps serving
the last good models.

Run it:
    python -m flows.training_flow                  one run (temporary local Prefect API)
    python -m flows.training_flow --fast           skip the slow FP-Growth cross-check
    python -m flows.training_flow --serve          deployment 'weekly-retrain', cron Mon 03:00

Reliability demos (see docs/roadmap/06-prefect-orchestration.md §2.5):
    SIMULATE_FLAKY_INGEST=1    the first ingest attempt fails, the retry succeeds
    SIMULATE_FAILURE_RATE=0.3  every ingest attempt fails with this probability
"""

from __future__ import annotations

import os
import random
import sys
from pathlib import Path

import requests
from prefect import flow, get_run_logger, task
from prefect.cache_policies import NO_CACHE
from prefect.runtime import task_run

from cricket.config import MODELS_DIR, PROCESSED_DIR, RAW_DIR
from cricket.evaluation.deepchecks_suite import SUMMARY_CSV, format_drift_warning, run_gate
from cricket.evaluation.metrics import classification_metrics, regression_metrics
from cricket.ingest.parser import build_tables, data_fingerprint, save_tables
from cricket.models.registry import load_production, promote_if_better, save_bundle
from cricket.models.train_association import train_association
from cricket.models.train_clustering import train_clustering
from cricket.models.train_recommender import evaluate as evaluate_recommender
from cricket.models.train_recommender import train_recommender
from cricket.models.train_score import train_score
from cricket.models.train_timeseries import train_next_over
from cricket.models.train_win_prob import train_win_prob
from cricket.validation.run import dataset_errors, validate_tables

# Tasks receive DataFrames: hashing them for Prefect's input cache is wasted work,
# and a training run should always train.
TASK_DEFAULTS = dict(cache_policy=NO_CACHE, log_prints=True)
TRAIN_TIMEOUT = 1800  # seconds; a hung training task fails instead of blocking forever


class DataValidationError(ValueError):
    """The raw data broke a contract. Deterministic: retrying cannot fix it."""


# ---------------------------------------------------------------- notifications
def send_discord(message: str) -> bool:
    """POST to the Discord webhook in DISCORD_WEBHOOK_URL. Never raises."""
    url = os.getenv("DISCORD_WEBHOOK_URL")
    if not url:
        return False
    try:
        requests.post(url, json={"content": message[:1900]}, timeout=10)  # Discord max 2000
        return True
    except requests.RequestException:
        return False  # a notification failure must not fail the pipeline


def reload_api() -> bool:
    """Ask the running API to hot-reload production models. Never raises.

    Set API_RELOAD_URL (e.g. http://api:8000/admin/reload in Docker Compose) and
    ADMIN_TOKEN; a newly promoted model then goes live without restarting the API.
    """
    url = os.getenv("API_RELOAD_URL")
    if not url:
        return False
    try:
        r = requests.post(url, headers={"X-Admin-Token": os.getenv("ADMIN_TOKEN", "")},
                          timeout=30)
        return r.status_code == 200
    except requests.RequestException:
        return False  # the API may be down; the models are registered either way


def on_flow_failure(flow, flow_run, state):
    send_discord(f"❌ **{flow.name}** run `{flow_run.name}` ended **{state.name}**\n"
                 f"> {state.message}")


def on_flow_success(flow, flow_run, state):
    send_discord(f"✅ **{flow.name}** run `{flow_run.name}` completed")


# ---------------------------------------------------------------- data tasks
@task(retries=3, retry_delay_seconds=[2, 10, 30], **TASK_DEFAULTS)
def ingest(raw_dir: str):
    """Parse the raw Cricsheet JSON. Retried with increasing back-off (2s, 10s, 30s)."""
    if os.getenv("SIMULATE_FLAKY_INGEST") == "1" and task_run.run_count == 1:
        raise ConnectionError("Simulated transient failure on the first attempt")
    rate = float(os.getenv("SIMULATE_FAILURE_RATE", "0"))
    if random.random() < rate:
        raise ConnectionError(f"Simulated random failure (rate={rate})")
    m, d, s = build_tables(Path(raw_dir))
    return m, d, s, data_fingerprint(Path(raw_dir))


@task(retries=0, **TASK_DEFAULTS)
def validate(m, d, s, whole_dataset: bool = True) -> None:
    """pandera contracts + cross-table checks. No retries: bad data is not transient."""
    failures = validate_tables(m, d, s) + (dataset_errors(m) if whole_dataset else [])
    if failures:
        raise DataValidationError("; ".join(failures))
    print(f"Validated {len(m)} matches, {len(d)} deliveries, {len(s)} squad rows")


@task(**TASK_DEFAULTS)
def persist(m, d, s, processed_dir: str) -> None:
    """Write the Parquet tables. Idempotent: a re-run overwrites the same files."""
    save_tables(m, d, s, Path(processed_dir))


# ---------------------------------------------------------------- training tasks
@task(retries=1, retry_delay_seconds=5, timeout_seconds=TRAIN_TIMEOUT, **TASK_DEFAULTS)
def train_win_prob_task(d, m):
    return train_win_prob(d, m)


@task(retries=1, retry_delay_seconds=5, timeout_seconds=TRAIN_TIMEOUT, **TASK_DEFAULTS)
def train_score_task(d, m):
    return train_score(d, m)


@task(retries=1, retry_delay_seconds=5, timeout_seconds=TRAIN_TIMEOUT, **TASK_DEFAULTS)
def train_timeseries_task(d, m):
    return train_next_over(d, m)


@task(retries=1, retry_delay_seconds=5, timeout_seconds=TRAIN_TIMEOUT, **TASK_DEFAULTS)
def train_clustering_task(d):
    return train_clustering(d)


@task(retries=1, retry_delay_seconds=5, timeout_seconds=TRAIN_TIMEOUT, **TASK_DEFAULTS)
def train_association_task(d, roles, compare_fpgrowth: bool = True):
    return train_association(d, roles, compare_fpgrowth=compare_fpgrowth)


@task(retries=1, retry_delay_seconds=5, timeout_seconds=TRAIN_TIMEOUT, **TASK_DEFAULTS)
def train_recommender_task(d, m, s, roles):
    return train_recommender(d, m, s, roles)


@task(**TASK_DEFAULTS)
def deepchecks_gate(results: list[dict]) -> dict:
    """Blocking quality gate on the supervised models.

    Integrity, leakage, performance or overfitting failures raise GateFailure: the
    flow fails (Discord ❌) before `register`, so nothing is versioned or promoted.
    Drift only warns (Discord ⚠️): retraining on recent data is what fixes drift.
    """
    out = run_gate([r for r in results if "train_df" in r], summary_csv=SUMMARY_CSV)
    print(f"DeepChecks gate passed for {out['passed']} in {out['seconds']}s")
    if out["drift_warnings"]:
        msg = format_drift_warning(out["drift_warnings"])
        print(msg)
        send_discord(msg)
    return out


# ---------------------------------------------------------------- registration
# Result keys used only during training (data, reports): never shipped in a bundle.
TRANSIENT_KEYS = {"task", "metrics", "primary_metric", "train_df", "test_df", "label",
                  "experiments", "examples", "transactions", "fantasy_points"}


def _champion_scorers():
    """How to re-score a saved model on the *current* test season, per task."""
    def win_prob(b, r):
        t = r["test_df"]
        return classification_metrics(t[r["label"]],
                                      b["model"].predict_proba(t[b["features"]])[:, 1])["log_loss"]

    def final_score(b, r):
        t = r["test_df"]
        return regression_metrics(t[r["label"]], b["model"].predict(t))["mae"]

    def timeseries(b, r):
        t = r["test_df"]
        return regression_metrics(t[r["label"]], b["model"].predict(t[b["features"]]))["mae"]

    def recommender(b, r):
        return evaluate_recommender(b["model"], r["test_df"])["points_captured"]

    return {"win_prob": win_prob, "final_score": final_score, "timeseries": timeseries,
            "recommender": recommender}


def rescore_champion(result: dict, models_dir: Path) -> float | None:
    """The champion's metric on the challenger's test set (a fair comparison).

    Comparing against the value stored at promotion time is unfair when the test
    season has changed. Returns None when there is no champion or it can't be
    re-scored (then the stored value is used).
    """
    scorer = _champion_scorers().get(result["task"])
    if scorer is None or "test_df" not in result:
        return None
    try:
        bundle, _ = load_production(result["task"], models_dir)
        return float(scorer(bundle, result))
    except FileNotFoundError:
        return None
    except Exception as e:  # e.g. the feature set changed between versions
        print(f"Could not re-score the {result['task']} champion ({e}); using its stored value")
        return None


@task(**TASK_DEFAULTS)
def register(result: dict, data_hash: str, models_dir: str = str(MODELS_DIR)) -> dict:
    """Save a new version, then promote it only if it beats the (re-scored) champion."""
    models_dir = Path(models_dir)
    task_name = result["task"]
    metric, higher = result.get("primary_metric") or (None, True)
    champion = rescore_champion(result, models_dir) if metric else None

    bundle = {k: v for k, v in result.items() if k not in TRANSIENT_KEYS}
    version = save_bundle(task_name, bundle, result["metrics"], data_hash, models_dir,
                          extra_meta={"primary_metric": metric, "higher_is_better": higher})
    promoted = promote_if_better(task_name, version, metric, higher, models_dir=models_dir,
                                 champion_value=champion)
    value = result["metrics"].get(metric) if metric else None
    return {"task": task_name, "version": version, "promoted": promoted, "metric": metric,
            "value": None if value is None else float(value), "champion_value": champion}


def format_summary(summary: list[dict], data_hash: str) -> str:
    lines = []
    for x in summary:
        val = "" if x["metric"] is None else f" ({x['metric']}={x['value']:.4f}"
        if x["metric"] is not None and x["champion_value"] is not None:
            val += f" vs champion {x['champion_value']:.4f}"
        val += ")" if x["metric"] is not None else ""
        lines.append(f"• {x['task']}: {x['version']} "
                     f"{'PROMOTED' if x['promoted'] else 'kept champion'}{val}")
    return f"📊 Training summary (data {data_hash})\n" + "\n".join(lines)


# ---------------------------------------------------------------- flow
@flow(name="cricket-training-pipeline", log_prints=True,
      on_completion=[on_flow_success], on_failure=[on_flow_failure],
      on_crashed=[on_flow_failure])
def training_pipeline(raw_dir: str = str(RAW_DIR), models_dir: str = str(MODELS_DIR),
                      processed_dir: str = str(PROCESSED_DIR), run_deepchecks: bool = True,
                      compare_fpgrowth: bool = True) -> list[dict]:
    logger = get_run_logger()
    m, d, s, data_hash = ingest(raw_dir)
    validate(m, d, s)
    persist(m, d, s, processed_dir)

    # Independent models train concurrently; .submit() returns a future.
    wp = train_win_prob_task.submit(d, m)
    fs = train_score_task.submit(d, m)
    ts = train_timeseries_task.submit(d, m)
    cl = train_clustering_task(d)                  # roles feed the next two tasks
    ar = train_association_task.submit(d, cl["roles"], compare_fpgrowth)
    rs = train_recommender_task.submit(d, m, s, cl["roles"])
    results = [wp.result(), fs.result(), ts.result(), cl, ar.result(), rs.result()]

    if run_deepchecks:
        deepchecks_gate(results)

    # Registration happens only after every model trained and passed the gate.
    summary = [register(r, data_hash, models_dir) for r in results]
    text = format_summary(summary, data_hash)
    send_discord(text)
    logger.info(text)
    if os.getenv("API_RELOAD_URL"):
        logger.info("API reload %s", "succeeded" if reload_api() else "failed (API unreachable?)")
    return summary


def _load_dotenv() -> None:
    """Read DISCORD_WEBHOOK_URL etc. from .env when python-dotenv is installed."""
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass


if __name__ == "__main__":
    _load_dotenv()
    if "--serve" in sys.argv:
        # Long-running process: registers the deployment and runs it on schedule.
        training_pipeline.serve(name="weekly-retrain", cron="0 3 * * 1",
                                tags=["cricket", "training"])
    else:
        training_pipeline(compare_fpgrowth="--fast" not in sys.argv)
