"""Unit tests for the prediction guard. A dummy model stands in for the real one,
so these check the rules, not the ML."""

import numpy as np
import pytest

from cricket.models.predict import decided_outcome, predict_win_prob

FEATS = ["runs_needed", "balls_left", "wickets_left"]


class AlwaysHalf:
    """Fake classifier: P(win) = 0.5 for every row. Records that it was called."""

    called = False

    def predict_proba(self, x):
        AlwaysHalf.called = True
        return np.tile([0.5, 0.5], (len(x), 1))


@pytest.mark.parametrize("state, expected", [
    ((175, 175, 4, 100), 1.0),   # target reached
    ((175, 190, 9, 120), 1.0),   # passed the target on the last ball
    ((175, 150, 10, 98), 0.0),   # all out short of the target
    ((175, 160, 6, 120), 0.0),   # overs used up, 15 short
    ((175, 174, 6, 120), 0.5),   # overs used up, scores level: tie
    ((175, 150, 9, 98), None),   # still live
])
def test_decided_outcome(state, expected):
    assert decided_outcome(*state) == expected


def test_all_out_never_reaches_model():
    AlwaysHalf.called = False
    p = predict_win_prob(AlwaysHalf(), FEATS, 175, 150, 10, 98, "X")
    assert p == 0.0
    assert not AlwaysHalf.called


def test_live_state_uses_model():
    AlwaysHalf.called = False
    assert predict_win_prob(AlwaysHalf(), FEATS, 175, 150, 9, 98, "X") == 0.5
    assert AlwaysHalf.called


@pytest.mark.parametrize("state", [
    (0, 0, 0, 0),        # target below 1
    (175, -5, 0, 10),    # negative score
    (175, 100, 11, 60),  # more than 10 wickets
    (175, 100, 3, 121),  # more than 20 overs
])
def test_invalid_state_rejected(state):
    with pytest.raises(ValueError):
        predict_win_prob(AlwaysHalf(), FEATS, *state, "X")


# ---------- projected final score ----------

from cricket.models.predict import predict_final_score  # noqa: E402


class FixedScore:
    """Fake regressor returning a fixed total."""

    def __init__(self, value):
        self.value = value
        self.called = False

    def predict(self, x):
        self.called = True
        return np.full(len(x), float(self.value))


def test_all_out_total_is_runs():
    m = FixedScore(999)
    out = predict_final_score(m, 16, 142, 10, 20, 3, "X", 2025)
    assert out == {"projected": 142.0, "low": 142.0, "high": 142.0, "decided": True}
    assert not m.called


def test_innings_complete_total_is_runs():
    assert predict_final_score(FixedScore(999), 20, 181, 6, 40, 1, "X", 2025)["projected"] == 181


def test_projection_never_below_current_runs():
    assert predict_final_score(FixedScore(50), 12, 110, 3, 25, 1, "X", 2025)["projected"] == 110


def _interval(lo, hi):
    from cricket.models.train_score import ConformalInterval
    ci = ConformalInterval()
    ci.lo_, ci.hi_ = lo, hi
    return ci


def test_interval_ordered_around_point():
    # Even a lopsided calibration (both error percentiles positive) keeps lo <= point <= hi.
    out = predict_final_score(FixedScore(180), 12, 110, 3, 25, 1, "X", 2025, _interval(2, 9))
    assert out["low"] <= out["projected"] <= out["high"]


def test_interval_narrows_as_innings_progresses():
    widths = []
    for overs in (6, 12, 18):
        out = predict_final_score(FixedScore(200), overs, 8 * overs, 2, 24, 0, "X", 2025,
                                  _interval(-5, 5))
        widths.append(out["high"] - out["low"])
    assert widths[0] > widths[1] > widths[2] > 0


def test_interval_never_below_current_runs():
    out = predict_final_score(FixedScore(120), 12, 110, 3, 25, 1, "X", 2025, _interval(-30, 5))
    assert out["low"] >= 110


def test_too_early_to_project():
    with pytest.raises(ValueError, match="at least 5"):
        predict_final_score(FixedScore(180), 3, 30, 0, 30, 0, "X", 2025)


@pytest.mark.parametrize("state", [
    (21, 150, 3, 30, 0),   # more than 20 overs
    (10, -1, 3, 0, 0),     # negative runs
    (10, 80, 11, 20, 1),   # more than 10 wickets
    (10, 80, 3, 90, 1),    # last-3-overs runs above total runs
    (10, 80, 3, 20, 4),    # last-3-overs wickets above total wickets
])
def test_invalid_score_state_rejected(state):
    with pytest.raises(ValueError):
        predict_final_score(FixedScore(180), *state, "X", 2025)


def test_wicket_gate():
    """The gate passes a model that loses runs with each wicket, and fails one that
    plateaus (the Day 4 late-wicket bug)."""
    from cricket.models.train_score import wicket_gate

    class PerWicket:
        def __init__(self, cost_after_6):
            self.cost_after_6 = cost_after_6

        def predict(self, x):
            w = x["wickets"].to_numpy()
            return 200 - 5 * np.minimum(w, 6) - self.cost_after_6 * np.maximum(w - 6, 0)

    assert wicket_gate(PerWicket(cost_after_6=8), year=2025)
    assert not wicket_gate(PerWicket(cost_after_6=0), year=2025)
