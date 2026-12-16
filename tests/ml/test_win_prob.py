"""ML tests for the win-probability model: performance, behaviour, sanity.

These train the model on the real processed data (a few seconds), so they are marked
`integration` and are skipped when data/processed/ has not been built.
From Day 7 the fixture can load the saved model from models/ instead.
"""

import numpy as np
import pytest

from cricket.config import PROCESSED_DIR
from cricket.evaluation import tracking
from cricket.features.common import load_tables
from cricket.features.win_prob import chase_features
from cricket.models.train_win_prob import train_win_prob

pytestmark = pytest.mark.integration
VENUE = "Gaddafi Stadium, Lahore"


@pytest.fixture(scope="module")
def tables():
    if not (PROCESSED_DIR / "deliveries.parquet").exists():
        pytest.skip("processed data not built; run the Day 1 pipeline first")
    m, d, _ = load_tables()
    return m, d


@pytest.fixture(scope="module")
def win_prob_bundle(tables, tmp_path_factory):
    # Send experiment rows to a temp file so tests don't pollute reports/experiments.csv.
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(tracking, "EXPERIMENTS_CSV", tmp_path_factory.mktemp("exp") / "e.csv")
        m, d = tables
        return train_win_prob(d, m)


def p_win(bundle, *state) -> float:
    """P(chasing team wins) for one state: (target, score, wickets, balls, venue)."""
    x = chase_features(*state)[bundle["features"]]
    return float(bundle["model"].predict_proba(x)[0, 1])


# ---------- performance ----------

def test_win_prob_auc_threshold(win_prob_bundle):
    # About 0.04 below what we achieve (0.917), so normal noise doesn't fail CI.
    assert win_prob_bundle["metrics"]["roc_auc"] >= 0.88


def test_chosen_model_beats_logreg_core(win_prob_bundle):
    exp = win_prob_bundle["experiments"]
    chosen = win_prob_bundle["model_name"]
    assert exp.loc[chosen, "valid_log_loss"] <= exp.loc["logreg_core", "valid_log_loss"]


def test_no_suspicious_auc(win_prob_bundle):
    # Above 0.95 on the test season would point to leakage.
    assert win_prob_bundle["metrics"]["roc_auc"] < 0.95


# ---------- behaviour (directional) ----------

def test_more_runs_needed_lowers_win_prob(win_prob_bundle):
    easy = p_win(win_prob_bundle, 180, 120, 3, 84, VENUE)   # 60 needed off 36
    hard = p_win(win_prob_bundle, 180, 80, 3, 84, VENUE)    # 100 needed off 36
    assert hard < easy


def test_more_wickets_lowers_win_prob(win_prob_bundle):
    three_down = p_win(win_prob_bundle, 180, 100, 3, 72, VENUE)
    seven_down = p_win(win_prob_bundle, 180, 100, 7, 72, VENUE)
    assert three_down > seven_down


def test_late_wickets_lower_win_prob(win_prob_bundle):
    """Regression test for the late-wickets fix found on Day 3: without
    `runs_per_wicket`, every wicket cost about the same 4-5 points of P(win), so
    losing the 8th wicket chasing 25 off 22 barely mattered (0.86 -> 0.82).
    Each extra late wicket must cost a clear amount of win probability."""
    p = {w: p_win(win_prob_bundle, 175, 150, w, 98, VENUE) for w in (7, 8, 9)}
    assert p[7] - p[8] > 0.05
    assert p[8] - p[9] > 0.05


def test_all_out_is_a_loss(win_prob_bundle):
    from cricket.models.predict import predict_win_prob
    b = win_prob_bundle
    assert predict_win_prob(b["model"], b["features"], 175, 150, 10, 98, VENUE) == 0.0


def test_venue_alias_invariance(win_prob_bundle):
    old = p_win(win_prob_bundle, 180, 100, 3, 72, "National Stadium, Karachi")
    new = p_win(win_prob_bundle, 180, 100, 3, 72, "National Bank Cricket Arena, Karachi")
    assert old == new


# ---------- minimum functionality ----------

def test_easy_chase_near_certain(win_prob_bundle):
    # 1 run needed off 30 balls, 9 wickets in hand.
    assert p_win(win_prob_bundle, 180, 179, 1, 90, VENUE) > 0.95


def test_impossible_chase_near_zero(win_prob_bundle):
    # 60 needed off the last 6 balls.
    assert p_win(win_prob_bundle, 180, 120, 5, 114, VENUE) < 0.05


def test_prob_in_unit_interval(win_prob_bundle):
    rng = np.random.default_rng(0)
    n = 500
    target = rng.integers(100, 250, n)
    x = chase_features(target, target - rng.integers(1, 100, n), rng.integers(0, 10, n),
                       rng.integers(0, 120, n), [VENUE] * n)[win_prob_bundle["features"]]
    p = win_prob_bundle["model"].predict_proba(x)[:, 1]
    assert ((p >= 0) & (p <= 1)).all()


# ---------- reproducibility ----------

def test_training_is_reproducible(win_prob_bundle, tables, tmp_path, monkeypatch):
    monkeypatch.setattr(tracking, "EXPERIMENTS_CSV", tmp_path / "e.csv")
    m, d = tables
    again = train_win_prob(d, m)
    x = chase_features(180, 100, 3, 72, VENUE)[win_prob_bundle["features"]]
    assert again["model_name"] == win_prob_bundle["model_name"]
    assert again["model"].predict_proba(x)[0, 1] == win_prob_bundle["model"].predict_proba(x)[0, 1]
