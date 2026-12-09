"""Unit tests for the constrained XI selection and the recommend() serving path."""

import pandas as pd
import pytest

from cricket.models.selection import select_xi, xi_points
from cricket.models.train_recommender import ColumnScorer, recommend


def pool(n_per_team: int = 11) -> list[dict]:
    """Two teams; in each, players 0-3 bat, 7-10 bowl, the rest do neither."""
    out = []
    for t in ("A", "B"):
        for i in range(n_per_team):
            out.append({"player_id": f"{t}{i}", "name": f"{t}{i}", "team": t,
                        "pred": 100 - i - (0.5 if t == "B" else 0),
                        "is_batter": i < 4, "is_bowler": i >= 7})
    return out


def test_select_xi_size_and_constraints():
    xi = select_xi(pool())
    assert len(xi) == 11
    assert len({p["player_id"] for p in xi}) == 11
    assert max(sum(p["team"] == t for p in xi) for t in "AB") <= 7
    assert sum(p["is_batter"] for p in xi) >= 3
    assert sum(p["is_bowler"] for p in xi) >= 3


def test_select_xi_captain_is_top():
    xi = select_xi(pool())
    cap = [p for p in xi if p["captain"]]
    vc = [p for p in xi if p["vice_captain"]]
    assert len(cap) == len(vc) == 1
    assert cap[0]["pred"] == max(p["pred"] for p in xi)
    assert vc[0]["pred"] == sorted((p["pred"] for p in xi), reverse=True)[1]


def test_select_xi_respects_team_cap():
    cands = pool()
    for p in cands:                       # team A holds the top 11 predictions
        if p["team"] == "A":
            p["pred"] += 1000
    xi = select_xi(cands)
    assert sum(p["team"] == "A" for p in xi) == 7


def test_select_xi_forces_bowlers_in():
    cands = pool()
    for p in cands:                       # bowlers predicted worst of all
        if p["is_bowler"]:
            p["pred"] -= 1000
    assert sum(p["is_bowler"] for p in select_xi(cands)) == 3


def test_select_xi_insufficient_pool():
    with pytest.raises(ValueError):
        select_xi(pool()[:9])


def test_select_xi_too_few_bowlers_raises():
    cands = [{**p, "is_bowler": False} for p in pool()]
    with pytest.raises(ValueError):
        select_xi(cands)


def test_select_xi_does_not_mutate_input():
    cands = pool()
    select_xi(cands)
    assert "captain" not in cands[0]


def test_xi_points_applies_multipliers():
    xi = [{"fp": 10, "captain": True, "vice_captain": False},
          {"fp": 10, "captain": False, "vice_captain": True},
          {"fp": 10, "captain": False, "vice_captain": False}]
    assert xi_points(xi) == 20 + 15 + 10


@pytest.fixture
def bundle():
    names = [f"{t}{i}" for t in "AB" for i in range(11)]
    snap = pd.DataFrame({"player_id": names, "name": names, "team": [n[0] for n in names],
                         "form5": range(22), "form10": 10.0, "career_mean": 10.0,
                         "matches_played": 20, "bat_role": "None", "bowl_role": "None",
                         "is_batter": [int(n[1:]) < 4 for n in names],
                         "is_bowler": [int(n[1:]) >= 7 for n in names]})
    return {"snapshot": snap, "venue_means": {}, "opp_means": {}, "prior": 30.0,
            "model": ColumnScorer("form5"), "features": ["form5"]}


def test_recommend_returns_valid_xi(bundle):
    squads = [f"A{i}" for i in range(11)], [f"B{i}" for i in range(11)]
    xi = recommend(bundle, "V", "A", "B", *squads)
    assert len(xi) == 11 and sum(p["captain"] for p in xi) == 1
    assert xi[0]["name"] == "B10"          # highest form5


def test_unknown_player_handled(bundle):
    squad1 = [f"A{i}" for i in range(10)] + ["Debutant"]
    xi = recommend(bundle, "V", "A", "B", squad1, [f"B{i}" for i in range(11)])
    assert len(xi) == 11
    # The debutant is scored with the prior (30), above everyone's form5 (<= 21).
    deb = next(p for p in xi if p["name"] == "Debutant")
    assert deb["pred"] == 30.0 and deb["player_id"] == "unknown:Debutant"
