"""Schema tests on the fixtures. The negative tests prove the validation gate can actually fail."""

import pandas as pd
import pandera.pandas as pa
import pytest

from cricket.validation.run import validate_tables
from cricket.validation.schemas import deliveries_schema, matches_schema, squads_schema


@pytest.fixture
def tables(normal_match, tie_match, no_result_match, dl_match):
    fixtures = [normal_match, tie_match, no_result_match, dl_match]
    m = pd.DataFrame([f[0] for f in fixtures]).astype({"target_overs": "float64"})
    d = pd.DataFrame([r for f in fixtures for r in f[1]]).astype({"target_runs": "Int64"})
    s = pd.DataFrame([r for f in fixtures for r in f[2]])
    return m, d, s


def test_fixtures_pass_all_schemas(tables):
    m, d, s = tables
    matches_schema.validate(m, lazy=True)
    deliveries_schema.validate(d, lazy=True)
    squads_schema.validate(s, lazy=True)
    assert validate_tables(m, d, s) == []


def test_schema_rejects_bad_runs(tables):
    _, d, _ = tables
    d = d.copy()
    d.loc[0, "runs_batter"] = 9
    with pytest.raises(pa.errors.SchemaErrors):
        deliveries_schema.validate(d, lazy=True)


def test_schema_rejects_missing_player_id(tables):
    _, d, _ = tables
    d = d.copy()
    d.loc[0, "batter_id"] = None
    with pytest.raises(pa.errors.SchemaErrors):
        deliveries_schema.validate(d, lazy=True)


def test_schema_rejects_third_innings(tables):
    _, d, _ = tables
    d = d.copy()
    d.loc[0, "innings"] = 3
    with pytest.raises(pa.errors.SchemaErrors):
        deliveries_schema.validate(d, lazy=True)


def test_schema_rejects_duplicate_delivery(tables):
    _, d, _ = tables
    d = pd.concat([d, d.iloc[[0]]], ignore_index=True)
    with pytest.raises(pa.errors.SchemaErrors):
        deliveries_schema.validate(d, lazy=True)


def test_schema_rejects_win_without_winner(tables):
    m, _, _ = tables
    m = m.copy()
    m.loc[m.result == "win", "winner"] = None
    with pytest.raises(pa.errors.SchemaErrors):
        matches_schema.validate(m, lazy=True)


def test_schema_rejects_bad_toss_decision(tables):
    m, _, _ = tables
    m = m.copy()
    m.loc[0, "toss_decision"] = "bowl"
    with pytest.raises(pa.errors.SchemaErrors):
        matches_schema.validate(m, lazy=True)


def test_lazy_collects_every_failure(tables):
    """lazy=True reports all broken rules in one run, not just the first."""
    _, d, _ = tables
    d = d.copy()
    d.loc[0, "runs_batter"] = 9
    d.loc[1, "phase"] = "superover"
    with pytest.raises(pa.errors.SchemaErrors) as exc:
        deliveries_schema.validate(d, lazy=True)
    failed_cols = set(exc.value.failure_cases["column"].dropna())
    assert {"runs_batter", "phase"} <= failed_cols


def test_referential_integrity_detects_orphans(tables):
    m, d, s = tables
    errors = validate_tables(m.iloc[1:], d, s)
    assert any("unknown match_id" in e for e in errors)
