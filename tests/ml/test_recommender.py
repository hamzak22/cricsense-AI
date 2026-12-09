"""ML tests for the Fantasy XI recommender, on the real processed data.

Marked `integration` and skipped when data/processed/ has not been built.
"""

import pandas as pd
import pytest

from cricket.config import PROCESSED_DIR
from cricket.evaluation import tracking
from cricket.features.common import load_tables
from cricket.models.train_recommender import FEATURES, recommend, train_recommender

pytestmark = pytest.mark.integration

POINTS_CAPTURED_FLOOR = 0.65   # Ridge reached 0.706 on the 2026 test season


@pytest.fixture(scope="module")
def tables():
    if not (PROCESSED_DIR / "roles.parquet").exists():
        pytest.skip("processed data / roles not built; run Days 1 and 5 first")
    matches, deliveries, squads = load_tables()
    return matches, deliveries, squads, pd.read_parquet(PROCESSED_DIR / "roles.parquet")


@pytest.fixture(scope="module")
def bundle(tables, tmp_path_factory):
    matches, deliveries, squads, roles = tables
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(tracking, "EXPERIMENTS_CSV", tmp_path_factory.mktemp("exp") / "e.csv")
        return train_recommender(deliveries, matches, squads, roles)


def test_model_beats_form_baseline(bundle):
    exp = bundle["experiments"]
    chosen = bundle["model_name"]
    assert exp.loc[chosen, "valid_ndcg_at_11"] > exp.loc["form5", "valid_ndcg_at_11"]
    assert exp.loc[chosen, "valid_points_captured"] > exp.loc["form5", "valid_points_captured"]


def test_points_captured_floor(bundle):
    assert bundle["metrics"]["points_captured"] >= POINTS_CAPTURED_FLOOR
    assert bundle["metrics"]["points_captured"] > bundle["metrics"]["baseline_points_captured"]


def test_every_match_gets_a_valid_xi(bundle):
    assert bundle["metrics"]["xi_skipped"] == 0


def test_higher_form_ranks_higher(bundle):
    row = bundle["test_df"][FEATURES].iloc[[0]]
    better = row.assign(form5=row.form5 + 30, form10=row.form10 + 30)
    assert bundle["model"].predict(better)[0] > bundle["model"].predict(row)[0]


def test_fantasy_points_are_plausible(bundle):
    fp = bundle["fantasy_points"]
    assert (fp.fp >= 4 - 2).all()                      # worst case: a duck
    assert 20 <= fp.fp.median() <= 40
    assert fp.groupby("match_id").size().between(22, 24).all()


def test_recommend_end_to_end(bundle, tables):
    matches, _, squads, _ = tables
    last = matches[matches.result == "win"].sort_values("date").iloc[-1]
    xi_names = squads[squads.match_id == last.match_id].groupby("team").player.apply(list)
    xi = recommend(bundle, last.venue, last.team1, last.team2,
                   xi_names[last.team1], xi_names[last.team2])
    assert len(xi) == 11
    assert sum(p["captain"] for p in xi) == 1 and sum(p["vice_captain"] for p in xi) == 1
    assert max(sum(p["team"] == t for p in xi) for t in (last.team1, last.team2)) <= 7
    assert not any(p["player_id"].startswith("unknown:") for p in xi)
