"""Unit tests for the shared helpers and the win-probability features.

Fast: they use the four fixture matches or tiny hand-made frames, never a trained model.
"""

import pandas as pd
import pytest

from cricket.evaluation import tracking
from cricket.features.common import time_split
from cricket.features.win_prob import (
    LABEL,
    MAX_RRR,
    NUM_FEATURES,
    build_win_prob_dataset,
    chase_features,
)

VENUE = "Gaddafi Stadium, Lahore"


# ---------- chase_features ----------

def test_chase_features_scalar_equals_vector():
    """A single API-style call must give exactly the same row as the training-style
    vectorised call. This is the guard against training-serving skew."""
    single = chase_features(180, 100, 3, 72, VENUE)
    many = chase_features([150, 180, 200], [50, 100, 20], [1, 3, 5], [30, 72, 100],
                          [VENUE] * 3)
    pd.testing.assert_frame_equal(single, many.iloc[[1]].reset_index(drop=True))


def test_chase_features_broadcasts_scalars():
    """One score with several wicket counts gives one row per wicket count."""
    out = chase_features(175, 150, [7, 8, 9], 98, VENUE)
    assert len(out) == 3
    assert out.wickets_left.tolist() == [3, 2, 1]
    assert (out.runs_needed == 25).all()


def test_chase_features_values():
    """Hand-checked example: chasing 180, 100/3 after 12 overs (72 balls)."""
    row = chase_features(180, 100, 3, 72, VENUE).iloc[0]
    assert row.runs_needed == 80
    assert row.balls_left == 48
    assert row.wickets_left == 7
    assert row.current_rr == pytest.approx(100 * 6 / 72)   # 8.33 per over
    assert row.required_rr == pytest.approx(80 * 6 / 48)   # 10.0 per over
    assert row.rr_gap == pytest.approx(row.current_rr - row.required_rr)


def test_balls_left_never_negative():
    assert chase_features(180, 100, 3, 121, VENUE).balls_left.iloc[0] == 0


def test_required_rr_capped():
    # Last ball, 30 still needed: the raw rate would be 180 per over.
    assert chase_features(180, 150, 5, 119, VENUE).required_rr.iloc[0] <= MAX_RRR


def test_venue_alias_applied():
    old = chase_features(180, 100, 3, 72, "National Stadium, Karachi")
    new = chase_features(180, 100, 3, 72, "National Bank Cricket Arena, Karachi")
    pd.testing.assert_frame_equal(old, new)


# ---------- build_win_prob_dataset (on the fixture matches) ----------

@pytest.fixture(scope="module")
def wp(fixture_tables):
    m, d = fixture_tables
    return build_win_prob_dataset(d, m)


def test_wp_dataset_has_rows_and_columns(wp):
    assert len(wp) > 50  # one chase = up to ~125 balls
    assert set(NUM_FEATURES + ["venue", LABEL, "match_id", "date"]) <= set(wp.columns)


def test_wp_dataset_no_terminal_rows(wp):
    assert (wp.runs_needed > 0).all()
    assert (wp.wickets_left > 0).all()
    assert (wp.balls_left > 0).all()


def test_wp_dataset_excludes_unclean(wp, fixture_tables):
    m, _ = fixture_tables
    unclean = set(m.loc[~m.is_clean, "match_id"])
    assert unclean, "fixtures should include unclean matches"
    assert not unclean & set(wp.match_id)


def test_wp_label_constant_per_match(wp):
    assert (wp.groupby("match_id")[LABEL].nunique() == 1).all()


def test_wp_score_never_decreases(wp):
    """Runs needed can only go down (or stay) as the chase goes on."""
    assert (wp.groupby("match_id").runs_needed.diff().dropna() <= 0).all()


# ---------- time_split ----------

def test_time_split_disjoint():
    df = pd.DataFrame({
        "match_id": [1, 1, 2, 3, 3, 4],
        "date": pd.to_datetime(["2023-03-01", "2023-03-01", "2024-12-31",
                                "2025-02-01", "2025-02-01", "2026-02-20"]),
    })
    train, valid, test = time_split(df)
    ids = [set(x.match_id) for x in (train, valid, test)]
    assert ids == [{1, 2}, {3}, {4}]
    assert train.date.max() < valid.date.min() <= valid.date.max() < test.date.min()


# ---------- log_experiment ----------

def test_log_experiment_appends(tmp_path, monkeypatch):
    csv_path = tmp_path / "experiments.csv"
    monkeypatch.setattr(tracking, "EXPERIMENTS_CSV", csv_path)
    tracking.log_experiment("win_prob", "a", {}, {"x": 1.0, "y": 2.0})
    tracking.log_experiment("win_prob", "b", {}, {"x": 3.0})
    out = pd.read_csv(csv_path)          # header written once, so this parses cleanly
    assert len(out) == 3
    assert list(out.columns) == tracking.FIELDS
