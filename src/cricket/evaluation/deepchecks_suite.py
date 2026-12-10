"""DeepChecks quality gate (Module 8, Day 9).

Day 7 version: the Prefect flow already calls `run_gate` between training and
registration, so the hook point exists. Until Day 9 fills in the integrity / drift /
performance suites, the gate only checks that each supervised result carries what
the real suites will need, and reports itself as not yet enforcing.
"""

from pathlib import Path

from cricket.config import REPORTS_DIR
from cricket.logging_utils import get_logger

log = get_logger(__name__)

REQUIRED = ("model", "features", "train_df", "test_df", "label")


def run_gate(results: list[dict], out_dir: Path = REPORTS_DIR / "deepchecks") -> dict:
    """Raise on a blocking failure (fails the flow before anything is registered)."""
    summary = {}
    for r in results:
        missing = [k for k in REQUIRED if k not in r]
        if missing:
            raise ValueError(f"{r.get('task')}: result is missing {missing} for the gate")
        summary[r["task"]] = "not enforced yet (Day 9)"
    log.info("DeepChecks gate placeholder: %s", summary)
    return summary
