"""Experiment logging: every candidate model of every task is logged once per training run.

Two sinks, same call:
  1. `reports/experiments.csv`, *long* format (one row per metric). Durable, has no
     dependencies, is committed with the code and pivots straight into report tables.
  2. MLflow (SQLite backend `mlruns.db`): params + metrics per run, with a UI to compare
     runs side by side:  mlflow ui --backend-store-uri sqlite:///mlruns.db

MLflow is optional: set MLFLOW_DISABLE=1 to skip it (the tests do), and any MLflow
error is logged as a warning and swallowed. Tracking must never break training.

The Prefect flow trains several tasks at once in threads, so writes are serialised
with a lock, and MLflow is driven through `MlflowClient` with explicit run ids
instead of the global "active run" (`mlflow.start_run`), which is not safe to share
between threads.
"""

import csv
import os
import threading
import uuid
from datetime import UTC, datetime

from cricket.config import REPORTS_DIR, ROOT
from cricket.logging_utils import get_logger

log = get_logger(__name__)

EXPERIMENTS_CSV = REPORTS_DIR / "experiments.csv"
FIELDS = ["timestamp", "run_id", "task", "model", "metric", "value"]
DEFAULT_MLFLOW_URI = f"sqlite:///{(ROOT / 'mlruns.db').as_posix()}"

_lock = threading.Lock()
_client_cache: dict[str, object] = {}


def log_experiment(task: str, model_name: str, params: dict, metrics: dict) -> str:
    """Append one experiment's metrics to the CSV (and MLflow) and return a short run id."""
    run_id = uuid.uuid4().hex[:8]
    ts = datetime.now(UTC).isoformat(timespec="seconds")

    with _lock:
        EXPERIMENTS_CSV.parent.mkdir(parents=True, exist_ok=True)
        new_file = not EXPERIMENTS_CSV.exists()
        with EXPERIMENTS_CSV.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new_file:
                w.writeheader()  # header only once, at the top of a fresh file
            for k, v in metrics.items():
                w.writerow({"timestamp": ts, "run_id": run_id, "task": task,
                            "model": model_name, "metric": k, "value": round(float(v), 5)})
        _log_mlflow(task, model_name, run_id, params, metrics)

    log.info("[%s] %s %s", task, model_name, {k: round(v, 4) for k, v in metrics.items()})
    return run_id


def _client(uri: str):
    """One MlflowClient per tracking URI (creating one opens the database)."""
    if uri not in _client_cache:
        from mlflow.tracking import MlflowClient
        _client_cache[uri] = MlflowClient(tracking_uri=uri)
    return _client_cache[uri]


def _log_mlflow(task: str, model_name: str, run_id: str, params: dict, metrics: dict) -> None:
    if os.getenv("MLFLOW_DISABLE") == "1":
        return
    try:
        from mlflow.entities import Metric, Param

        client = _client(os.getenv("MLFLOW_TRACKING_URI", DEFAULT_MLFLOW_URI))
        name = f"cricket-{task}"
        exp = client.get_experiment_by_name(name)
        exp_id = exp.experiment_id if exp else client.create_experiment(name)
        run = client.create_run(exp_id, run_name=model_name,
                                tags={"csv_run_id": run_id, "task": task})
        now = int(datetime.now(UTC).timestamp() * 1000)
        client.log_batch(
            run.info.run_id,
            # MLflow caps param values at 6000 chars; 500 keeps the UI readable.
            params=[Param(str(k), str(v)[:500]) for k, v in params.items()],
            metrics=[Metric(str(k), float(v), now, 0) for k, v in metrics.items()
                     if v == v],  # v == v drops NaN (MLflow rejects it on some backends)
        )
        client.set_terminated(run.info.run_id)
    except Exception as e:  # tracking must never break training
        log.warning("MLflow logging skipped: %s", e)


def results_table(task: str, csv_path=EXPERIMENTS_CSV):
    """Latest value of every metric per model for one task, as a wide table (for the report)."""
    import pandas as pd

    df = pd.read_csv(csv_path)
    latest = (df[df.task == task].sort_values("timestamp")
              .groupby(["model", "metric"]).value.last().reset_index())
    return latest.pivot(index="model", columns="metric", values="value")
