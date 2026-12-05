"""Full-dataset checks on all 357 raw files: counts, quality report, pandera contracts."""

import pytest

from cricket.config import RAW_DIR
from cricket.ingest.parser import build_tables
from cricket.validation.quality import quality_report
from cricket.validation.run import dataset_errors, validate_tables
from cricket.validation.schemas import deliveries_schema, matches_schema


@pytest.fixture(scope="module")
def tables():
    return build_tables(RAW_DIR)


@pytest.mark.slow
def test_full_dataset_counts(tables):
    m, d, s = tables
    assert len(m) == 357
    assert m.match_id.is_unique
    assert 83_000 <= len(d) <= 84_500
    assert 330 <= m.is_clean.sum() <= 357
    assert d.innings.max() == 2  # super overs removed


@pytest.mark.slow
def test_full_dataset_quality(tables):
    m, d, _ = tables
    q = quality_report(m, d).set_index("check")["value"]
    assert q["no_result"] == 3
    assert q["ties_with_super_over"] == 4
    assert q["dl_method"] == 4
    assert q["reduced_overs"] == 11
    assert q["deliveries_missing_player_id"] == 0
    assert q["matches_missing_city_after_derivation"] == 0
    assert "National Stadium, Karachi" not in set(m.venue)


@pytest.mark.slow
def test_legal_balls_bounded(tables):
    _, d, _ = tables
    legal = d[d.is_legal].groupby(["match_id", "innings"]).size()
    assert legal.max() <= 121


@pytest.mark.slow
def test_full_dataset_passes_schemas(tables):
    m, d, s = tables
    matches_schema.validate(m, lazy=True)
    deliveries_schema.validate(d, lazy=True)
    assert validate_tables(m, d, s) == []
    assert dataset_errors(m) == []
    assert 330 <= m.is_clean.sum() <= 357
