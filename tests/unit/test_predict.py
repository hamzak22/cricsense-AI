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
