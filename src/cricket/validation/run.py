"""Data-validation gate: parse raw JSON, write the quality report, validate every table.

Exit code 0 = all contracts hold; 1 = at least one failed (CI fails the build).

Run:  python -m cricket.validation.run
"""

import sys

import pandas as pd
import pandera.pandas as pa

from cricket.config import RAW_DIR, REPORTS_DIR
from cricket.ingest.parser import build_tables
from cricket.logging_utils import get_logger
from cricket.validation.quality import quality_report
from cricket.validation.schemas import (
    TEAMS_MAX,
    TEAMS_MIN,
    deliveries_schema,
    matches_schema,
    squads_schema,
)

log = get_logger(__name__)


def dataset_errors(m: pd.DataFrame) -> list[str]:
    """Properties of the whole dataset (not meaningful on a handful of test fixtures)."""
    n_teams = pd.concat([m.team1, m.team2]).nunique()
    if not TEAMS_MIN <= n_teams <= TEAMS_MAX:
        return [f"team count {n_teams} outside [{TEAMS_MIN}, {TEAMS_MAX}]"]
    return []


def referential_errors(m: pd.DataFrame, d: pd.DataFrame, s: pd.DataFrame) -> list[str]:
    """Cross-table checks pandera cannot express on a single frame."""
    errors = []
    ids = set(m.match_id)
    if not set(d.match_id) <= ids:
        errors.append("deliveries reference unknown match_id")
    if not set(s.match_id) <= ids:
        errors.append("squads reference unknown match_id")
    played = set(d.match_id)
    no_balls = m.loc[~m.match_id.isin(played), "match_id"].tolist()
    if no_balls:
        errors.append(f"matches without deliveries: {no_balls[:10]}")
    return errors


def validate_tables(m: pd.DataFrame, d: pd.DataFrame, s: pd.DataFrame) -> list[str]:
    """Return a list of human-readable failures (empty list = valid)."""
    failures: list[str] = []
    for name, schema, df in [
        ("matches", matches_schema, m),
        ("deliveries", deliveries_schema, d),
        ("squads", squads_schema, s),
    ]:
        try:
            schema.validate(df, lazy=True)  # lazy=True: collect ALL errors, not just the first
        except pa.errors.SchemaErrors as e:
            log.error("%s failed validation:\n%s", name, e.failure_cases.head(50).to_string())
            failures.append(f"{name}: {len(e.failure_cases)} failure case(s)")
    failures.extend(referential_errors(m, d, s))
    return failures


def main() -> int:
    m, d, s = build_tables(RAW_DIR)
    REPORTS_DIR.mkdir(exist_ok=True, parents=True)
    quality_report(m, d).to_csv(REPORTS_DIR / "data_quality.csv", index=False)

    failures = validate_tables(m, d, s) + dataset_errors(m)
    if failures:
        for f in failures:
            print(f"FAIL: {f}")
        return 1
    print(f"Data validation passed: {len(m)} matches, {len(d)} deliveries, {len(s)} squad rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
