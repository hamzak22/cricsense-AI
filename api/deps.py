"""Model store, dependency injection and prediction logging for the API.

Every production bundle is loaded ONCE, at startup (see the lifespan in api/main.py),
and kept in memory. Requests only read from it, so a prediction costs milliseconds
instead of the hundreds of milliseconds it takes to unpickle a model from disk.

Endpoints receive the store through `Depends(get_store)` instead of a global. Tests
swap in a fake store with `app.dependency_overrides[get_store]`, so the API logic is
tested without any trained model.
"""

import json
import os
import threading
from datetime import UTC, datetime
from pathlib import Path

from fastapi import HTTPException, Request

from cricket.config import MODELS_DIR, ROOT, VENUE_ALIASES
from cricket.logging_utils import get_logger
from cricket.models.registry import load_production

log = get_logger("api")
TASKS = ["win_prob", "final_score", "timeseries", "clustering", "association", "recommender"]
_log_lock = threading.Lock()


def models_dir() -> Path:
    """Read at startup, not import time, so tests and containers can point elsewhere."""
    return Path(os.getenv("MODELS_DIR", MODELS_DIR))


class ModelStore:
    """Holds the production bundle and metadata of every task, loaded once."""

    def __init__(self, path: Path | None = None):
        self.bundles: dict[str, dict] = {}
        self.meta: dict[str, dict] = {}
        path = path or models_dir()
        for t in TASKS:
            try:
                self.bundles[t], self.meta[t] = load_production(t, path)
            except FileNotFoundError:
                log.warning("No production model for '%s'; its endpoints will return 503", t)

    def get(self, task: str) -> dict:
        """The bundle, or 503 Service Unavailable when that model isn't deployed."""
        if task not in self.bundles:
            raise HTTPException(status_code=503, detail=f"Model '{task}' is not available")
        return self.bundles[task]

    def version(self, task: str) -> str:
        return self.meta.get(task, {}).get("version", "none")


def get_store(request: Request) -> ModelStore:
    return request.app.state.store


def normalise_venue(v: str) -> str:
    """Same alias rule as the parser (Karachi's ground was renamed)."""
    v = v.strip()
    return VENUE_ALIASES.get(v, v)


def prediction_log_path() -> Path:
    return Path(os.getenv("PREDICTION_LOG", ROOT / "logs" / "predictions.jsonl"))


def log_prediction(endpoint: str, inputs: dict, output: dict, version: str) -> None:
    """Append-only JSON-lines log of predictions: the raw material for drift monitoring.

    Comparing these inputs with the training data later shows whether live traffic
    still looks like what the model learned from. Logging must never fail a request.
    """
    if os.getenv("PREDICTION_LOG_DISABLE") == "1":
        return
    record = {"ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
              "endpoint": endpoint, "version": version, "inputs": inputs, "output": output}
    try:
        path = prediction_log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with _log_lock, path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")
    except OSError as e:
        log.warning("prediction log write failed: %s", e)
