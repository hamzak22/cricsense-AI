"""Unit tests for the over-level series, the recursive forecast and the walk-forward loop."""

import numpy as np
import pandas as pd
import pytest

from cricket.features.timeseries import NUM_FEATURES, build_over_series, project_innings
from cricket.models.train_timeseries import LagModel, OverMeanModel, walk_forward


@pytest.fixture(scope="module")
def series(fixture_tables):
    m, d = fixture_tables
    return build_over_series(d, m), m, d


def test_over_series_lags(series):
    """lag1 of over 5 equals the runs actually scored in over 4 of the same innings."""
    o, _, d = series
    row = o[(o.innings == 1) & (o.over == 5)].iloc[0]
    inn = d[(d.match_id == row.match_id) & (d.innings == 1)]
    assert row.lag1 == inn[inn.over == 4].runs_total.sum()
    assert row.lag3 == inn[inn.over == 2].runs_total.sum()
    assert row.runs_before == inn[inn.over < 5].runs_total.sum()


def test_over_series_starts_after_three_overs(series):
    o, _, _ = series
    assert o.over.min() == 3
    assert o[NUM_FEATURES].notna().all().all()


def test_over_series_only_full_overs(series):
    """The cut-short last over of an innings is not used as a target."""
    o, _, d = series
    legal = d.groupby(["match_id", "innings", "over"]).is_legal.sum()
    idx = pd.MultiIndex.from_frame(o[["match_id", "innings", "over"]])
    assert (legal.reindex(idx) >= 6).all()


def test_over_series_excludes_unclean(series):
    o, m, _ = series
    assert not set(m.loc[~m.is_clean, "match_id"]) & set(o.match_id)


class ConstantModel:
    def __init__(self, value):
        self.value = value

    def predict(self, x):
        assert list(x.columns) == NUM_FEATURES
        return np.full(len(x), self.value)


def test_project_innings_length():
    out = project_innings(ConstantModel(8.0), [6, 9, 7, 12, 8], wkts=1, innings=1, year=2025)
    assert len(out) == 20
    assert out[:5] == [6, 9, 7, 12, 8]
    assert out[5:] == [8.0] * 15


def test_project_innings_never_negative():
    out = project_innings(ConstantModel(-3.0), [6, 9, 7], wkts=1, innings=1, year=2025)
    assert min(out) >= 0


def test_project_innings_needs_three_overs():
    with pytest.raises(ValueError):
        project_innings(ConstantModel(8.0), [6, 9], wkts=0, innings=1, year=2025)


def test_baseline_models():
    X = pd.DataFrame({"innings": [1, 1, 2], "over": [3, 3, 3], "lag1": [5, 9, 7],
                      "ma3": [6, 8, 7]})
    y = [4, 8, 10]
    assert LagModel("lag1").fit(X, y).predict(X).tolist() == [5, 9, 7]
    om = OverMeanModel().fit(X, y)
    assert om.predict(X).tolist() == [6, 6, 10]
    unseen = pd.DataFrame({"innings": [1], "over": [19]})
    assert om.predict(unseen)[0] == pytest.approx(np.mean(y))   # falls back to overall mean


def test_walk_forward_never_peeks():
    """Each forecast uses only earlier points: naive = previous actual value."""
    s = pd.Series(np.linspace(7, 9, 40) + np.sin(np.arange(40)))
    wf = walk_forward(s, start=30, orders=[(0, 1, 1)])
    assert len(wf) == 10
    assert (wf.naive.to_numpy() == s.iloc[29:39].to_numpy()).all()
    assert (wf.actual.to_numpy() == s.iloc[30:].to_numpy()).all()
