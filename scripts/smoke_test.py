"""Smoke test for a running CricSense API: local container, CI, or the live deployment.

    python scripts/smoke_test.py http://localhost:8000

Waits for /health (container start-up or a free-tier cold start), checks that all five
production models are loaded, and makes one real prediction. Exits non-zero on failure.
"""

import sys
import time

import httpx

EXPECTED_MODELS = 5


def main(base: str) -> None:
    base = base.rstrip("/")
    r = None
    for _ in range(30):  # up to ~2.5 minutes
        try:
            r = httpx.get(f"{base}/health", timeout=10)
            if r.status_code == 200:
                break
        except httpx.HTTPError:
            pass
        time.sleep(5)
    else:
        sys.exit(f"API at {base} never became healthy")

    health = r.json()
    if len(health["models_loaded"]) != EXPECTED_MODELS:
        sys.exit(f"Expected {EXPECTED_MODELS} models, got: {health}")

    resp = httpx.post(f"{base}/predict/win-probability", timeout=10, json={
        "target": 181, "score": 120, "wickets": 4, "balls_bowled": 90,
        "venue": "Gaddafi Stadium, Lahore"})
    if resp.status_code != 200:
        sys.exit(f"Prediction failed: {resp.status_code} {resp.text}")
    p = resp.json()
    if not 0 <= p["win_probability"] <= 1:
        sys.exit(f"win_probability out of range: {p}")
    print("Smoke test passed:", p)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000")
