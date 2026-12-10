"""API latency benchmark (for the report's "efficient model loading" evidence).

Starts the real server (uvicorn, one worker) unless --url is given, then measures:
  1. end-to-end HTTP latency of three endpoints, models loaded ONCE at startup;
  2. the cost the same win-probability request would have if the model were loaded
     from disk on every request (load bundle + predict), the anti-pattern.

    python scripts/benchmark_api.py              -> reports/api_latency.csv
    python scripts/benchmark_api.py --url http://127.0.0.1:8000 -n 500
"""

import argparse
import statistics
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from cricket.config import REPORTS_DIR  # noqa: E402
from cricket.models.predict import predict_win_prob  # noqa: E402
from cricket.models.registry import load_production  # noqa: E402

WIN = {"target": 181, "score": 120, "wickets": 4, "balls_bowled": 90,
       "venue": "Gaddafi Stadium, Lahore"}
SCORE = {"overs_done": 10, "runs": 85, "wickets": 2, "runs_last3": 27, "wkts_last3": 1,
         "venue": "Gaddafi Stadium, Lahore", "year": 2026}
NEXT = {"runs_per_over": [8, 6, 11, 4, 9], "wickets": 1}
CASES = [("POST /predict/win-probability", "/predict/win-probability", WIN),
         ("POST /predict/final-score", "/predict/final-score", SCORE),
         ("POST /predict/next-overs", "/predict/next-overs", NEXT)]


def summarise(name: str, ms: list[float]) -> dict:
    ms = sorted(ms)
    return {"case": name, "n": len(ms), "p50_ms": statistics.median(ms),
            "p95_ms": ms[int(0.95 * (len(ms) - 1))], "mean_ms": statistics.fmean(ms),
            "throughput_rps": 1000 / statistics.fmean(ms)}


def wait_ready(url: str, timeout: float = 60) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if httpx.get(f"{url}/health", timeout=2).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    raise TimeoutError("API did not start")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url")
    ap.add_argument("-n", type=int, default=300)
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()

    server = None
    url = args.url
    if url is None:
        url = f"http://127.0.0.1:{args.port}"
        server = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "api.main:app", "--port", str(args.port),
             "--log-level", "warning"], cwd=ROOT, env={**__import__("os").environ,
                                                      "PREDICTION_LOG_DISABLE": "1"})
    rows = []
    try:
        wait_ready(url)
        with httpx.Client(base_url=url, timeout=10) as c:
            for name, path, body in CASES:
                for _ in range(10):                          # warm-up
                    c.post(path, json=body).raise_for_status()
                ms = []
                for _ in range(args.n):
                    t0 = time.perf_counter()
                    c.post(path, json=body).raise_for_status()
                    ms.append((time.perf_counter() - t0) * 1000)
                rows.append(summarise(name + " (model in memory)", ms))
    finally:
        if server:
            server.terminate()
            server.wait()

    # Anti-pattern: deserialise the bundle inside every request.
    ms = []
    for _ in range(min(args.n, 30)):
        t0 = time.perf_counter()
        b, _ = load_production("win_prob")
        predict_win_prob(b["model"], b["features"], 181, 120, 4, 90, WIN["venue"])
        ms.append((time.perf_counter() - t0) * 1000)
    rows.append(summarise("win-probability, model loaded per request (no HTTP)", ms))

    # What a naive app that rebuilt its whole model store per request would pay.
    from api.deps import ModelStore
    ms = []
    for _ in range(min(args.n, 10)):
        t0 = time.perf_counter()
        ModelStore()
        ms.append((time.perf_counter() - t0) * 1000)
    rows.append(summarise("load all 6 production bundles (startup cost)", ms))

    df = pd.DataFrame(rows).round(2)
    print(df.to_string(index=False))
    out = REPORTS_DIR / "api_latency.csv"
    df.to_csv(out, index=False)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
