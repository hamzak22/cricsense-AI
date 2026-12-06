"""ML tests for the projected-final-score model: performance, behaviour, sanity.

Trained on the real processed data (a few seconds), so marked `integration` and
skipped when data/processed/ has not been built.
"""

import numpy as np
import pytest

from cricket.config import PROCESSED_DIR
from cricket.evaluation import tracking
from cricket.features.common import load_tables
from cricket.features.score import TARGET, heuristic_projection, score_features
from cricket.models.predict import predict_final_score
from cricket.models.train_score import train_score

pytestmark = pytest.mark.integration
VENUE = "Gaddafi Stadium, Lahore"


@pytest.fixture(scope="module")
def tables():
    if not (PROCESSED_DIR / "deliveries.parquet").exists():
        pytest.skip("processed data not built; run the Day 1 pipeline first")
    m, d, _ = load_tables()
    return m, d


@pytest.fixture(scope="module")
def score_bundle(tables, tmp_path_factory):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(tracking, "EXPERIMENTS_CSV", tmp_path_factory.mktemp("exp") / "e.csv")
        m, d = tables
        return train_score(d, m)


def project(bundle, overs, runs, wkts, runs3=25, wkts3=0, venue=VENUE, year=2025) -> float:
    return predict_final_score(bundle["model"], overs, runs, wkts, runs3, wkts3, venue, year,
                               bundle["interval"])["projected"]


# ---------- performance ----------

def test_score_model_beats_heuristic(score_bundle):
    assert score_bundle["metrics"]["mae"] < score_bundle["metrics"]["heuristic_mae"]


def test_score_mae_threshold(score_bundle):
    # About 1.5 runs above what we achieve (14.0 on 2026), so normal noise doesn't fail CI.
    assert score_bundle["metrics"]["mae"] <= 15.5


def test_chosen_beats_heuristic_on_validation(score_bundle):
    exp = score_bundle["experiments"]
    assert exp.loc[score_bundle["model_name"], "valid_mae"] < exp.loc["heuristic", "valid_mae"]


def test_error_falls_as_innings_progresses(score_bundle):
    """With fewer overs left there is less to guess: late checkpoints must be more accurate."""
    test = score_bundle["test_df"]
    err = (score_bundle["model"].predict(test) - test[TARGET]).abs()
    early = err[test.overs_done <= 7].mean()
    late = err[test.overs_done >= 17].mean()
    assert late < early / 2


def test_interval_coverage(score_bundle):
    # Nominal 80%; allow for a 42-match test season.
    assert 0.65 <= score_bundle["metrics"]["interval_coverage"] <= 0.92


# ---------- behaviour (directional) ----------

def test_more_wickets_lowers_projected_score(score_bundle):
    one_down = project(score_bundle, 10, 85, 1)
    six_down = project(score_bundle, 10, 85, 6)
    assert six_down < one_down


@pytest.mark.parametrize("overs", [6, 10, 14])
def test_projection_falls_with_each_wicket(score_bundle, overs):
    """No extra wicket may raise the projection (small 1-run wobbles allowed: linear
    leaves are only approximately monotone), and losing 9 is far worse than losing 0."""
    p = [project(score_bundle, overs, overs * 8, w) for w in range(0, 10)]
    assert all(b <= a + 1 for a, b in zip(p, p[1:], strict=False))
    assert p[9] < p[0] - 30


def test_late_wickets_lower_projection(score_bundle):
    """Regression test for the late-wicket plateau found on Day 4: the first version
    projected 96/7, 96/8 and 96/9 after 12 overs as the same 157. Each wicket from
    7 to 9 down must now cost a clear number of runs."""
    p = {w: project(score_bundle, 12, 96, w, 24, 1) for w in (7, 8, 9)}
    assert p[7] - p[8] > 3
    assert p[8] - p[9] > 3


def test_chosen_model_passes_wicket_gate(score_bundle):
    assert score_bundle["experiments"].loc[score_bundle["model_name"], "wicket_gate"] == 1.0


def test_more_runs_raises_projected_score(score_bundle):
    assert project(score_bundle, 12, 110, 3) > project(score_bundle, 12, 80, 3)


def test_venue_alias_invariance(score_bundle):
    old = project(score_bundle, 10, 85, 2, venue="National Stadium, Karachi")
    new = project(score_bundle, 10, 85, 2, venue="National Bank Cricket Arena, Karachi")
    assert old == new


# ---------- minimum functionality ----------

def test_projection_at_least_current_runs(score_bundle):
    rng = np.random.default_rng(0)
    for _ in range(200):
        overs = int(rng.integers(5, 20))
        runs = int(rng.integers(20, 15 * overs))
        wkts = int(rng.integers(0, 10))
        assert project(score_bundle, overs, runs, wkts, min(runs, 20), 0) >= runs


def test_last_over_projection_close_to_heuristic(score_bundle):
    """After 19 overs only one over is left, so model and heuristic should agree closely."""
    x = score_features(19, 170, 5, 35, 1, VENUE, 2025)
    model_p = float(score_bundle["model"].predict(x)[0])
    assert abs(model_p - heuristic_projection(x).iloc[0]) < 10


# ---------- reproducibility ----------

def test_training_is_reproducible(score_bundle, tables, tmp_path, monkeypatch):
    monkeypatch.setattr(tracking, "EXPERIMENTS_CSV", tmp_path / "e.csv")
    m, d = tables
    again = train_score(d, m)
    x = score_features(10, 85, 2, 27, 1, VENUE, 2025)
    assert again["model_name"] == score_bundle["model_name"]
    assert again["model"].predict(x)[0] == score_bundle["model"].predict(x)[0]
