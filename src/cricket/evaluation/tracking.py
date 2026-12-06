"""Experiment logging (Day 3 version: CSV only).

Every candidate model calls `log_experiment` once per training run. Rows go to
`reports/experiments.csv` in *long* format (one row per metric), which is easy to
pivot into a results table for the report.

Day 7 (Module 5) adds MLflow logging on top of this; the function signature stays
the same, so the training code will not need to change.
"""

import csv
import uuid
from datetime import UTC, datetime

from cricket.config import REPORTS_DIR
from cricket.logging_utils import get_logger

log = get_logger(__name__)

EXPERIMENTS_CSV = REPORTS_DIR / "experiments.csv"
FIELDS = ["timestamp", "run_id", "task", "model", "metric", "value"]


def log_experiment(task: str, model_name: str, params: dict, metrics: dict) -> str:
    """Append one experiment's metrics to the CSV and return a short run id.

    `params` is accepted now (and ignored) so callers already pass it; MLflow
    will store it from Day 7.
    """
    run_id = uuid.uuid4().hex[:8]
    ts = datetime.now(UTC).isoformat(timespec="seconds")

    EXPERIMENTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    new_file = not EXPERIMENTS_CSV.exists()
    with EXPERIMENTS_CSV.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()  # header only once, at the top of a fresh file
        for k, v in metrics.items():
            w.writerow({"timestamp": ts, "run_id": run_id, "task": task,
                        "model": model_name, "metric": k, "value": round(float(v), 5)})

    log.info("[%s] %s %s", task, model_name, {k: round(v, 4) for k, v in metrics.items()})
    return run_id
