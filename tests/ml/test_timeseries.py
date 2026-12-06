"""ML tests for the run-rate time series: next-over model and the scoring-trend analysis."""

import pytest

from cricket.config import PROCESSED_DIR
from cricket.evaluation import tracking
from cricket.features.common import load_tables
from cricket.features.timeseries import project_innings
from cricket.models.train_timeseries import analyse_trend, run_rate_series, train_next_over

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def tables():
    if not (PROCESSED_DIR / "deliveries.parquet").exists():
        pytest.skip("processed data not built; run the Day 1 pipeline first")
    m, d, _ = load_tables()
    return m, d


@pytest.fixture(scope="module")
def ts_bundle(tables, tmp_path_factory):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(tracking, "EXPERIMENTS_CSV", tmp_path_factory.mktemp("exp") / "e.csv")
        m, d = tables
        return train_next_over(d, m)


# ---------- Part A: next-over runs ----------

def test_chosen_beats_naive_on_validation(ts_bundle):
    exp = ts_bundle["experiments"]
    assert exp.loc[ts_bundle["model_name"], "valid_mae"] < exp.loc["naive", "valid_mae"]


def test_next_over_mae_threshold(ts_bundle):
    # ~3.56 achieved on 2026; a single over's runs are inherently noisy.
    assert ts_bundle["metrics"]["mae"] <= 4.0


def test_projected_innings_is_plausible(ts_bundle):
    """A typical start (45/1 after 5 overs) projects to a normal T20 total."""
    out = project_innings(ts_bundle["model"], [8, 10, 7, 9, 11], wkts=1, innings=1, year=2025)
    assert len(out) == 20
    assert 140 <= sum(out) <= 230
    assert all(0 <= r <= 36 for r in out)


def test_death_overs_score_faster(ts_bundle):
    """The forecast should follow the T20 shape: last overs faster than the middle."""
    out = project_innings(ts_bundle["model"], [8, 10, 7, 9, 11], wkts=1, innings=1, year=2025)
    assert sum(out[16:20]) / 4 > sum(out[7:11]) / 4


# ---------- Part B: scoring trend ----------

def test_run_rate_series_one_point_per_clean_match(tables):
    m, d = tables
    rr = run_rate_series(d, m)
    assert len(rr) == m.is_clean.sum()
    assert rr.date.is_monotonic_increasing
    assert rr.rr.between(3, 14).all()


@pytest.mark.slow
def test_arima_beats_naive_walk_forward(tables, tmp_path, monkeypatch):
    """Walk-forward on 2025-26 (refits ARIMA ~70 times, ~30 s)."""
    monkeypatch.setattr(tracking, "EXPERIMENTS_CSV", tmp_path / "e.csv")
    m, d = tables
    res = analyse_trend(d, m)
    mae = res["mae"]
    assert mae.loc[res["best_arima"], "test"] < mae.loc["naive", "test"]
