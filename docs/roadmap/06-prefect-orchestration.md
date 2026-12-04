# Module 6 — Workflow Orchestration with Prefect

**Brief objective covered:** Objective 3. A Prefect pipeline covering data ingestion, feature engineering, model training, evaluation, and saving/versioning, with error handling, retry logic and success/failure notifications.
**Time budget:** Day 7
**Depends on:** Modules 1–5 (the flow only *calls* functions that already exist)

---

## 1. Goal and flow design

```mermaid
flowchart TD
    A[ingest<br/>retries=3, backoff] --> B[validate<br/>no retries - deterministic]
    B --> C1[train_win_prob]
    B --> C2[train_final_score]
    B --> C3[train_timeseries]
    B --> C4[train_clustering]
    C4 --> C5[train_association]
    C4 --> C6[train_recommender]
    C1 & C2 --> D[deepchecks_gate<br/>integrity · drift · performance]
    C3 & C5 & C6 --> E
    D --> E[register<br/>save version + champion/challenger]
    E --> F[notify summary → Discord]
    A -. failure .-> X[on_failure hook → Discord ❌]
    B -. failure .-> X
    D -. failure .-> X
```

- Tasks with no dependency between them (C1, C2, C3, C4) run **concurrently** via `.submit()`.
- Association and recommender wait for clustering, because they need the roles.
- If anything fails, the flow ends in `Failed` and the failure hook posts to Discord. Nothing is registered, so the API keeps serving the last good model.

---

## 2. Implementation guide

### 2.1 Prefect basics you need
- `@task`: a unit of work with its own state, retries, timeout and logs.
- `@flow`: a function that calls tasks; it becomes a run in the UI.
- `.submit()` runs a task concurrently and returns a future; `.result()` waits for it.
- **States:** Scheduled → Pending → Running → Completed | Failed | Crashed (infrastructure died) | Cancelled. With retries the path is Running → AwaitingRetry → Retrying → Completed.
- **Hooks:** `on_completion`, `on_failure`, `on_crashed` are functions called with `(flow, flow_run, state)`.

### 2.2 `flows/training_flow.py`
```python
from __future__ import annotations

import os
import random
import sys
from pathlib import Path

import requests
from prefect import flow, get_run_logger, task
from prefect.cache_policies import NO_CACHE
from prefect.runtime import task_run

from cricket.config import PROCESSED_DIR, RAW_DIR
from cricket.evaluation.deepchecks_suite import run_gate
from cricket.ingest.parser import build_tables, data_fingerprint, save_tables
from cricket.models.registry import promote_if_better, save_bundle
from cricket.models.train_association import train_association
from cricket.models.train_clustering import train_clustering
from cricket.models.train_recommender import train_recommender
from cricket.models.train_score import train_score
from cricket.models.train_timeseries import train_timeseries
from cricket.models.train_win_prob import train_win_prob
from cricket.validation.schemas import deliveries_schema, matches_schema

# Tasks receive DataFrames; hashing them for Prefect's input cache is wasted work.
TASK_DEFAULTS = dict(cache_policy=NO_CACHE, log_prints=True)


# ---------------------------------------------------------------- notifications
def send_discord(message: str) -> None:
    url = os.getenv("DISCORD_WEBHOOK_URL")
    if not url:
        return
    try:
        requests.post(url, json={"content": message[:1900]}, timeout=10)
    except requests.RequestException:
        pass                                    # a notification failure must not fail the pipeline

def on_flow_failure(flow, flow_run, state):
    send_discord(f"❌ **{flow.name}** run `{flow_run.name}` ended **{state.name}**\n> {state.message}")

def on_flow_success(flow, flow_run, state):
    send_discord(f"✅ **{flow.name}** run `{flow_run.name}` completed")


# ---------------------------------------------------------------- tasks
@task(retries=3, retry_delay_seconds=[2, 10, 30], **TASK_DEFAULTS)
def ingest(raw_dir: str):
    """Transient failures (disk/network/remote fetch) are retried with increasing back-off."""
    if os.getenv("SIMULATE_FLAKY_INGEST") == "1" and task_run.run_count == 1:
        raise ConnectionError("Simulated transient failure on first attempt")
    rate = float(os.getenv("SIMULATE_FAILURE_RATE", "0"))
    if random.random() < rate:
        raise ConnectionError(f"Simulated random failure (rate={rate})")
    m, d, s = build_tables(Path(raw_dir))
    save_tables(m, d, s, PROCESSED_DIR)
    return m, d, s, data_fingerprint(Path(raw_dir))

@task(retries=0, **TASK_DEFAULTS)
def validate(m, d):
    """Bad data is NOT transient: retrying cannot fix it, so fail fast."""
    matches_schema.validate(m, lazy=True)
    deliveries_schema.validate(d, lazy=True)
    print(f"Validated {len(m)} matches / {len(d)} deliveries")

@task(retries=1, retry_delay_seconds=5, timeout_seconds=900, **TASK_DEFAULTS)
def train_win_prob_task(d, m):
    return train_win_prob(d, m)

@task(retries=1, retry_delay_seconds=5, timeout_seconds=900, **TASK_DEFAULTS)
def train_score_task(d, m):
    return train_score(d, m)

@task(retries=1, retry_delay_seconds=5, timeout_seconds=900, **TASK_DEFAULTS)
def train_timeseries_task(d, m):
    return train_timeseries(d, m)

@task(retries=1, **TASK_DEFAULTS)
def train_clustering_task(d):
    return train_clustering(d)

@task(retries=1, **TASK_DEFAULTS)
def train_association_task(d, roles):
    return train_association(d, roles)

@task(retries=1, **TASK_DEFAULTS)
def train_recommender_task(d, m, s, roles):
    return train_recommender(d, m, s, roles)

@task(**TASK_DEFAULTS)
def deepchecks_gate(results: list[dict]) -> dict:
    """Runs integrity / drift / performance suites on supervised models; raises on blocking failures."""
    return run_gate([r for r in results if "train_df" in r])

TRANSIENT_KEYS = {"train_df", "test_df", "label", "metrics", "primary_metric", "task"}

@task(**TASK_DEFAULTS)
def register(result: dict, data_hash: str) -> dict:
    bundle = {k: v for k, v in result.items() if k not in TRANSIENT_KEYS}
    version = save_bundle(result["task"], bundle, result["metrics"], data_hash)
    metric, higher = result.get("primary_metric") or (None, True)
    promoted = promote_if_better(result["task"], version, metric, higher)
    return {"task": result["task"], "version": version, "promoted": promoted,
            "metric": metric, "value": result["metrics"].get(metric) if metric else None}


# ---------------------------------------------------------------- flow
@flow(name="cricket-training-pipeline", log_prints=True,
      on_completion=[on_flow_success], on_failure=[on_flow_failure], on_crashed=[on_flow_failure])
def training_pipeline(raw_dir: str = str(RAW_DIR), run_deepchecks: bool = True) -> list[dict]:
    logger = get_run_logger()
    m, d, s, data_hash = ingest(raw_dir)
    validate(m, d)

    wp = train_win_prob_task.submit(d, m)
    fs = train_score_task.submit(d, m)
    ts = train_timeseries_task.submit(d, m)
    cl = train_clustering_task(d)                        # roles feed the next two tasks
    ar = train_association_task.submit(d, cl["roles"])
    rs = train_recommender_task.submit(d, m, s, cl["roles"])
    results = [wp.result(), fs.result(), ts.result(), cl, ar.result(), rs.result()]

    if run_deepchecks:
        deepchecks_gate(results)

    summary = [register(r, data_hash) for r in results]
    lines = [f"• {x['task']}: {x['version']} "
             f"{'PROMOTED' if x['promoted'] else 'kept champion'} "
             f"({x['metric']}={x['value'] if x['value'] is None else round(x['value'], 4)})"
             for x in summary]
    send_discord("📊 Training summary (data " + data_hash + ")\n" + "\n".join(lines))
    logger.info("\n".join(lines))
    return summary


if __name__ == "__main__":
    if "--serve" in sys.argv:
        # Long-running process: registers a deployment and executes scheduled runs.
        training_pipeline.serve(name="weekly-retrain", cron="0 3 * * 1", tags=["cricket", "training"])
    else:
        training_pipeline()
```

### 2.3 Running it

**Local, quick (ephemeral API, no server needed):**
```powershell
python -m flows.training_flow
```

**Local, with the UI (for screenshots):**
```powershell
# terminal 1
prefect server start                     # UI at http://127.0.0.1:4200
# terminal 2
prefect config set PREFECT_API_URL=http://127.0.0.1:4200/api
python -m flows.training_flow            # appears in the UI
python -m flows.training_flow --serve    # registers 'weekly-retrain' with a cron schedule
# terminal 3: trigger the deployment manually
prefect deployment run "cricket-training-pipeline/weekly-retrain"
```

**In Docker Compose:** the `trainer` service runs `--serve` against the `prefect-server` service (Module 9).

### 2.4 Discord notifications setup
1. Discord → your server → Server Settings → Integrations → Webhooks → New Webhook → Copy URL.
2. Put it in `.env` (git-ignored): `DISCORD_WEBHOOK_URL=https://discord.com/api/webhooks/...`
3. Add it to GitHub → Settings → Secrets → Actions as `DISCORD_WEBHOOK_URL`.
4. Never commit the URL: anyone who has it can post to your channel.

(Slack incoming webhooks work the same way: POST `{"text": ...}`. Email would need SMTP credentials and is more setup for the same result.)

### 2.5 Reliability experiments (the report needs "Reliability improvements via Prefect")

Do three demonstrations and screenshot each one from the Prefect UI and Discord:

| Demo | How | What you show |
|---|---|---|
| 1. Transient failure recovered | `$env:SIMULATE_FLAKY_INGEST="1"; python -m flows.training_flow` | `ingest` goes Failed → AwaitingRetry → Completed; the flow succeeds and Discord shows ✅ |
| 2. Bad data stopped | Copy the raw folder, edit one delivery's `"runs": {"batter": 9, ...}`, run with `raw_dir=` that folder | `validate` fails immediately (no retries), the flow is Failed, Discord shows ❌, and `production.json` is untouched |
| 3. Quantified reliability | Run 20 times with `SIMULATE_FAILURE_RATE=0.3`, once with `retries=0` and once with `retries=3` | Success rate ≈ 70% without retries vs ≈ 99% with them (theory: 1 − 0.3⁴ = 99.2%) |

Script for demo 3 (`scripts/reliability_experiment.py`):
```python
import os
from flows.training_flow import ingest
from prefect import flow

os.environ["SIMULATE_FAILURE_RATE"] = "0.3"

@flow
def ingest_only(retries: int):
    return ingest.with_options(retries=retries, retry_delay_seconds=0)("data/raw/psl")

for r in (0, 3):
    ok = sum(ingest_only(r, return_state=True).is_completed() for _ in range(20))
    print(f"retries={r}: {ok}/20 succeeded")
```

---

## 3. Testing guide (Module 6)

`tests/unit/test_flow.py`. Prefect provides an isolated, temporary backend for tests:
```python
import pytest
from prefect.testing.utilities import prefect_test_harness

@pytest.fixture(autouse=True, scope="session")
def prefect_backend():
    with prefect_test_harness():
        yield
```

| Test | How | Assertion |
|---|---|---|
| `test_ingest_fn_on_fixtures` | `ingest.fn(str(FIXTURES))`: `.fn` calls the raw function without Prefect | Returns 4 matches and a 12-character hash |
| `test_ingest_retries_then_succeeds` | Set `SIMULATE_FLAKY_INGEST=1`, wrap `ingest.with_options(retry_delay_seconds=0)` in a tiny flow | Final state Completed |
| `test_ingest_fails_without_retries` | Same, with `retries=0` | `state.is_failed()` |
| `test_validate_rejects_bad_data` | Pass a DataFrame with `runs_batter=9` to `validate.fn` | Raises `SchemaErrors` |
| `test_flow_fails_on_bad_data` | `training_pipeline(raw_dir=bad_dir, return_state=True)` | `state.is_failed()` and no new `production.json` written |
| `test_failure_hook_posts_discord` | Monkeypatch `requests.post`, set `DISCORD_WEBHOOK_URL`, call `on_flow_failure(fake_flow, fake_run, fake_state)` | Called once; content contains "❌" |
| `test_no_webhook_no_call` | Unset the env var | `requests.post` not called |
| `test_discord_error_swallowed` | `requests.post` raises `ConnectionError` | `send_discord` does not raise |
| `test_register_promotes_first` | `register.fn(fake_result, "h")` with a `tmp_path` MODELS_DIR | `promoted is True` |
| `test_full_flow` *(slow)* | Run on the full dataset | Returns 6 summaries; each task has `production.json` |

```python
def test_failure_hook_posts_discord(monkeypatch):
    from types import SimpleNamespace
    import flows.training_flow as tf
    calls = []
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "https://example.invalid/hook")
    monkeypatch.setattr(tf.requests, "post", lambda url, json, timeout: calls.append(json))
    tf.on_flow_failure(SimpleNamespace(name="f"), SimpleNamespace(name="run-1"),
                       SimpleNamespace(name="Failed", message="boom"))
    assert len(calls) == 1 and "❌" in calls[0]["content"]

def test_ingest_retries_then_succeeds(monkeypatch):
    from prefect import flow
    from flows.training_flow import ingest
    monkeypatch.setenv("SIMULATE_FLAKY_INGEST", "1")

    @flow
    def f():
        return ingest.with_options(retry_delay_seconds=0)(str(FIXTURES))

    assert f(return_state=True).is_completed()
```

---

## 4. Definition of done
- [ ] `python -m flows.training_flow` completes and creates 6 production models
- [ ] Prefect UI screenshots: flow graph, a run with a retry, a failed run
- [ ] Discord screenshots: ✅ summary and ❌ failure
- [ ] Reliability table (demo 3) in the report
- [ ] `--serve` deployment with a cron schedule visible in the UI

---

## 5. Viva concepts (Module 6)

**Learn these:** workflow orchestration vs cron scheduling · DAGs and task dependencies · flow vs task · task states and state transitions · retries, retry delays and exponential back-off · **transient vs deterministic failures** · idempotency · timeouts · concurrency (task runners, `.submit()`, futures) · caching and cache policies · deployments, `serve` vs workers/work pools · observability (logs, run history, UI) · hooks and alerting · Prefect vs Airflow.

**Likely questions and short answers:**
1. *Why Prefect instead of a Python script and cron?* Cron only starts things. Prefect adds per-step retries, state tracking, logs and history in a UI, concurrency, failure hooks and parameterised deployments, so failures are visible and recoverable instead of silent.
2. *Why does `ingest` retry but `validate` doesn't?* Retries help only with transient faults (network blips, locked files). Invalid data fails the same way every time, so retrying wastes time and delays the alert. Fail fast.
3. *What is idempotency and does your pipeline have it?* Running a step twice gives the same result with no side effects. Ingest overwrites the same Parquet files. Model versions are new immutable folders, and promotion is a single small file write, so a re-run never corrupts production.
4. *What happens to the API if training fails?* Nothing. Promotion happens only at the end, after the DeepChecks gate. A failed run never touches `production.json`, so the API keeps serving the last good model.
5. *Failed vs Crashed?* Failed means your code raised an exception. Crashed means the infrastructure died (process killed, out of memory) before the code could report.
6. *How did you quantify reliability?* With a simulated 30% failure rate per attempt, 3 retries cut the failure probability from 30% to 0.3⁴ ≈ 0.8%, and I measured it over 20 runs.
7. *Why `cache_policy=NO_CACHE`?* Prefect 3's default cache key hashes task inputs. Our inputs are large DataFrames, so hashing them is wasted work, and we always want fresh training anyway.
