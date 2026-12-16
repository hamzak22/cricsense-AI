"""File-based model registry: immutable versioned bundles + a production pointer.

    models/
    └── win_prob/
        ├── v20261210-031500/
        │   ├── bundle.joblib     model + feature list + lookup tables needed at serving time
        │   └── metadata.json     metrics, data hash, git sha, library versions, created_at
        ├── v20261214-030000/ ...
        └── production.json       {"version": ..., "metric": "log_loss", "metric_value": 0.374}

Rules:
  * A version folder is written once and never modified (immutable). Re-training
    creates a new folder, so any old model can be reloaded exactly as it was.
  * `production.json` is the only mutable file. Promotion and rollback are single small
    writes to it (written to a temp file, then renamed, so a reader never sees half a file).
  * Champion/challenger: a new version replaces production only if it is at least as
    good on the promotion metric (see `promote_if_better`).
  * The API loads only the version `production.json` points at.

Security: joblib/pickle files can run arbitrary code when loaded. The API only ever
loads bundles from this folder, which only the training pipeline writes.
"""

import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import joblib
import lightgbm
import numpy as np
import pandas as pd
import sklearn

from cricket.config import MODELS_DIR, ROOT

PRODUCTION = "production.json"


def _git_sha() -> str:
    """Commit of the code that trained the model (GitHub Actions sets GITHUB_SHA)."""
    if os.getenv("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"][:7]
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def _now() -> datetime:
    return datetime.now(UTC)


def _to_jsonable(x):
    """numpy scalars -> plain Python, NaN -> None (JSON has no NaN)."""
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and x != x:
        return None
    return x


def _write_json(path: Path, obj: dict) -> None:
    """Write then rename: the rename is atomic, so readers never see a half-written file."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    os.replace(tmp, path)


def save_bundle(task: str, bundle: dict, metrics: dict, data_hash: str,
                models_dir: Path = MODELS_DIR, extra_meta: dict | None = None) -> str:
    """Save a new immutable version and return its id (e.g. 'v20261210-031500')."""
    base = _now().strftime("v%Y%m%d-%H%M%S")
    (models_dir / task).mkdir(parents=True, exist_ok=True)
    version, n = base, 1
    while True:
        out = models_dir / task / version
        try:
            out.mkdir(exist_ok=False)          # never overwrite an existing version
            break
        except FileExistsError:                # two saves in the same second
            n += 1
            version = f"{base}-{n}"

    joblib.dump(bundle, out / "bundle.joblib", compress=3)
    meta = {
        "task": task,
        "version": version,
        "created_at": _now().isoformat(timespec="seconds"),
        "model_name": bundle.get("model_name"),
        "features": bundle.get("features"),
        "metrics": {k: _to_jsonable(v) for k, v in metrics.items()},
        "data_hash": data_hash,
        "git_sha": _git_sha(),
        "libs": {"sklearn": sklearn.__version__, "lightgbm": lightgbm.__version__,
                 "pandas": pd.__version__, "numpy": np.__version__},
        **(extra_meta or {}),
    }
    _write_json(out / "metadata.json", meta)
    return version


def read_metadata(task: str, version: str, models_dir: Path = MODELS_DIR) -> dict:
    return json.loads((models_dir / task / version / "metadata.json").read_text())


def production_info(task: str, models_dir: Path = MODELS_DIR) -> dict | None:
    """Contents of production.json, or None when nothing has been promoted yet."""
    p = models_dir / task / PRODUCTION
    return json.loads(p.read_text()) if p.exists() else None


def list_versions(task: str, models_dir: Path = MODELS_DIR) -> list[str]:
    """All saved versions of a task, oldest first."""
    d = models_dir / task
    if not d.exists():
        return []
    return sorted(p.name for p in d.iterdir() if p.is_dir() and p.name.startswith("v"))


def is_better(new_value: float, current_value: float, higher_is_better: bool = True,
              tolerance: float = 0.0) -> bool:
    """At least as good as the champion, allowing `tolerance` of noise."""
    if higher_is_better:
        return new_value >= current_value - tolerance
    return new_value <= current_value + tolerance


def promote_if_better(task: str, version: str, metric: str | None,
                      higher_is_better: bool = True, tolerance: float = 0.0,
                      models_dir: Path = MODELS_DIR,
                      champion_value: float | None = None) -> bool:
    """Champion/challenger: make `version` production only if it is at least as good.

    The challenger's value is read from its metadata. The champion's value is
    `champion_value` when given (the champion re-scored on the *current* test set,
    the fair comparison), else the value stored when it was promoted.
    `metric=None` (descriptive tasks such as association rules): always promote.
    Returns True when promoted.
    """
    prod = production_info(task, models_dir)
    new_val = read_metadata(task, version, models_dir)["metrics"].get(metric) if metric else None

    if prod is not None and metric is not None and new_val is not None:
        cur_val = champion_value if champion_value is not None else prod.get("metric_value")
        if cur_val is not None and not is_better(new_val, cur_val, higher_is_better, tolerance):
            return False

    _write_json(models_dir / task / PRODUCTION, {
        "version": version, "metric": metric, "metric_value": _to_jsonable(new_val),
        "higher_is_better": higher_is_better,
        "previous": prod["version"] if prod else None,
        "promoted_at": _now().isoformat(timespec="seconds")})
    return True


def load_version(task: str, version: str, models_dir: Path = MODELS_DIR) -> tuple[dict, dict]:
    path = models_dir / task / version
    return joblib.load(path / "bundle.joblib"), read_metadata(task, version, models_dir)


def load_production(task: str, models_dir: Path = MODELS_DIR) -> tuple[dict, dict]:
    """(bundle, metadata) of the production version. FileNotFoundError if none."""
    prod = production_info(task, models_dir)
    if prod is None:
        raise FileNotFoundError(f"no production model for '{task}' in {models_dir}")
    return load_version(task, prod["version"], models_dir)


def rollback(task: str, to_version: str | None = None, models_dir: Path = MODELS_DIR) -> str:
    """Point production at an earlier version (default: the previous production one).

    Nothing is retrained or deleted; the API picks it up on reload/restart.
    """
    prod = production_info(task, models_dir)
    if to_version is None:
        if not prod or not prod.get("previous"):
            raise ValueError(f"'{task}' has no previous production version to roll back to")
        to_version = prod["previous"]
    meta = read_metadata(task, to_version, models_dir)   # raises if the version doesn't exist
    metric = prod.get("metric") if prod else None
    _write_json(models_dir / task / PRODUCTION, {
        "version": to_version, "metric": metric,
        "metric_value": _to_jsonable(meta["metrics"].get(metric)) if metric else None,
        "higher_is_better": prod.get("higher_is_better") if prod else None,
        "previous": prod["version"] if prod else None, "rollback": True,
        "metrics": meta["metrics"], "promoted_at": _now().isoformat(timespec="seconds")})
    return to_version
