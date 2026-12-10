"""Reliability demo 3: how much do retries help against transient failures?

Every ingest attempt fails with probability p (SIMULATE_FAILURE_RATE). We run the
ingest task N times with retries=0 and with retries=3, and compare the success rate
with theory: P(success) = 1 - p^(retries + 1)  (0.70 vs 0.992 for p = 0.3).

    python scripts/reliability_experiment.py            -> reports/reliability.csv
    python scripts/reliability_experiment.py -n 50 -p 0.3
"""

import argparse
import os
import sys
from pathlib import Path

import pandas as pd
from prefect import flow

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from cricket.config import REPORTS_DIR  # noqa: E402
from flows.training_flow import ingest  # noqa: E402

FIXTURES = str(ROOT / "tests" / "fixtures")   # small and fast; the failure is simulated


@flow(name="reliability-ingest-only")
def ingest_only(retries: int):
    return ingest.with_options(retries=retries, retry_delay_seconds=0)(FIXTURES)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=20)
    ap.add_argument("-p", type=float, default=0.3)
    args = ap.parse_args()
    os.environ["SIMULATE_FAILURE_RATE"] = str(args.p)

    rows = []
    for retries in (0, 1, 3):
        ok = sum(ingest_only(retries, return_state=True).is_completed() for _ in range(args.n))
        rows.append({"retries": retries, "runs": args.n, "succeeded": ok,
                     "success_rate": ok / args.n,
                     "theory": 1 - args.p ** (retries + 1)})
        print(rows[-1])
    df = pd.DataFrame(rows).round(3)
    print(df.to_string(index=False))
    df.to_csv(REPORTS_DIR / "reliability.csv", index=False)


if __name__ == "__main__":
    main()
