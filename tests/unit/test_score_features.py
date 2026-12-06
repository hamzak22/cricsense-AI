"""Unit tests for the final-score features and dataset (fast: fixtures or hand-made data)."""

import pandas as pd
import pytest

from cricket.features.score import (
    NUM_FEATURES,
    TARGET,
    build_score_dataset,
    heuristic_projection,
    score_features,
)

VENUE = "Gaddafi Stadium, Lahore"


def test_score_features_scalar_equals_vector():
    """Guard against training-serving skew: one API-style call == one training row."""
    single = score_features(10, 85, 2, 27, 1, VENUE, 2025)
    many = score_features([6, 10, 15], [50, 85, 130], [1, 2, 5], [20, 27, 30], [0, 1, 2],
                          [VENUE] * 3, [2024, 2025, 2026])
    pd.testing.assert_frame_equal(single, many.iloc[[1]].reset_index(drop=True))


def test_score_features_values():
    row = score_features(10, 85, 2, 27, 1, VENUE, 2025).iloc[0]
    assert row.current_rr == pytest.approx(8.5)
    assert row.overs_per_wicket == pytest.approx(10 / 8)   # 10 overs left, 8 wickets in hand
    assert row.year == 2025


def test_overs_per_wicket_no_division_by_zero():
    assert score_features(12, 96, 10, 20, 3, VENUE, 2025).overs_per_wicket.iloc[0] == 8


def test_score_features_broadcasts_scalars():
    out = score_features(12, 100, [0, 3, 6], 25, 0, VENUE, 2025)
    assert out.wickets.tolist() == [0, 3, 6]
    assert (out.runs == 100).all()


def test_score_features_venue_alias():
    old = score_features(10, 85, 2, 27, 1, "National Stadium, Karachi", 2025)
    new = score_features(10, 85, 2, 27, 1, "National Bank Cricket Arena, Karachi", 2025)
    pd.testing.assert_frame_equal(old, new)


def test_heuristic_projection():
    df = score_features(10, 100, 2, 30, 0, VENUE, 2025)
    assert heuristic_projection(df).iloc[0] == pytest.approx(200)


# ---------- build_score_dataset (fixture matches) ----------

@pytest.fixture(scope="module")
def sc(fixture_tables):
    m, d = fixture_tables
    return build_score_dataset(d, m), m, d


def test_score_dataset_columns(sc):
    df, _, _ = sc
    assert len(df) > 0
    assert set(NUM_FEATURES + ["venue", TARGET, "match_id", "date"]) <= set(df.columns)


def test_score_dataset_checkpoints(sc):
    df, _, _ = sc
    assert df.overs_done.between(5, 19).all()
    assert (df.runs <= df[TARGET]).all()
    assert (df.wickets < 10).all()
    assert (df.groupby("match_id")[TARGET].nunique() == 1).all()


def test_score_dataset_excludes_unclean(sc):
    df, m, _ = sc
    assert not set(m.loc[~m.is_clean, "match_id"]) & set(df.match_id)


def test_score_dataset_matches_raw_balls(sc):
    """Cumulative and 3-over figures agree with a direct count from the balls."""
    df, _, d = sc
    row = df[df.overs_done == 10].iloc[0]
    inn = d[(d.match_id == row.match_id) & (d.innings == 1)]
    assert row.runs == inn[inn.over < 10].runs_total.sum()
    assert row.wickets == inn[inn.over < 10].n_wickets.sum()
    assert row.runs_last3 == inn[inn.over.between(7, 9)].runs_total.sum()
    assert row[TARGET] == inn.runs_total.sum()
