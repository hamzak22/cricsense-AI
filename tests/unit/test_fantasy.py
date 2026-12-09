"""Unit tests for fantasy points and the point-in-time features (hand-computed cases)."""

import pandas as pd
import pytest

from cricket.features.fantasy import (
    batting_points,
    bowling_points,
    build_recommender_dataset,
    fantasy_points,
    fielding_points,
)


def ball(**kw) -> dict:
    """One delivery with sensible defaults: a legal dot ball, A facing X, over 0."""
    row = dict(match_id=1, innings=1, over=0, batter_id="a", bowler_id="x",
               runs_batter=0, runs_extras=0, runs_total=0, wides=0, noballs=0, byes=0,
               legbyes=0, penalty=0, is_legal=True, n_wickets=0, wicket_kind=None,
               player_out_id=None, is_bowler_wicket=False, fielder_id=None)
    row.update(kw)
    if "runs_total" not in kw:
        row["runs_total"] = row["runs_batter"] + row["runs_extras"]
    return row


def frame(*rows: dict) -> pd.DataFrame:
    return pd.DataFrame(list(rows))


def out(kind: str, **kw) -> dict:
    bowler_wkt = kind not in {"run out", "retired hurt"}
    return ball(n_wickets=1, wicket_kind=kind, player_out_id=kw.pop("player_out_id", "a"),
                is_bowler_wicket=bowler_wkt, **kw)


def pts(table: pd.DataFrame, player: str, col: str) -> int:
    return int(table.set_index("player_id").loc[player, col])


# ---------- batting ----------

def test_half_century_points():
    # 4 fours (16) + 2 sixes (12) + 22 singles = 50 runs -> 50 + 4 + 4 + 8 = 66
    d = frame(*[ball(runs_batter=4)] * 4, *[ball(runs_batter=6)] * 2, *[ball(runs_batter=1)] * 22)
    assert pts(batting_points(d), "a", "bat_pts") == 66


def test_duck_penalty():
    assert pts(batting_points(frame(ball(), out("bowled"))), "a", "bat_pts") == -2
    assert pts(batting_points(frame(ball(), ball())), "a", "bat_pts") == 0      # not out on 0


def test_retired_hurt_on_zero_is_not_a_duck():
    d = frame(ball(), out("retired hurt"))
    assert pts(batting_points(d), "a", "bat_pts") == 0


def test_milestone_highest_only():
    # 26 fours = 104 runs -> 104 + 26 (four bonus) + 16 (century only, not 16 + 8 + 4)
    d = frame(*[ball(runs_batter=4)] * 26)
    assert pts(batting_points(d), "a", "bat_pts") == 104 + 26 + 16


def test_wide_is_not_a_ball_faced():
    d = frame(ball(batter_id="b", wides=1, runs_extras=1, is_legal=False))
    assert "b" not in set(batting_points(d).player_id)


# ---------- bowling ----------

def test_three_wicket_haul_with_lbw():
    d = frame(out("caught", player_out_id="a", fielder_id="f"),
              out("lbw", player_out_id="b"),
              out("caught", player_out_id="c", fielder_id="f"))
    assert pts(bowling_points(d), "x", "bowl_pts") == 75 + 8 + 4


def test_run_out_no_bowler_points():
    d = frame(out("run out", fielder_id="f"))
    assert pts(bowling_points(d), "x", "bowl_pts") == 0
    assert pts(fielding_points(d), "f", "field_pts") == 6


def test_maiden_detection():
    assert pts(bowling_points(frame(*[ball()] * 6)), "x", "bowl_pts") == 12
    with_wide = frame(*[ball()] * 6, ball(wides=1, runs_extras=1, is_legal=False))
    assert pts(bowling_points(with_wide), "x", "bowl_pts") == 0


def test_byes_do_not_break_a_maiden():
    d = frame(*[ball()] * 5, ball(byes=4, runs_extras=4))
    assert pts(bowling_points(d), "x", "bowl_pts") == 12


def test_unfinished_over_is_not_a_maiden():
    assert pts(bowling_points(frame(*[ball()] * 5)), "x", "bowl_pts") == 0


# ---------- fielding and totals ----------

def test_caught_and_bowled_double_credit():
    d = frame(out("caught and bowled"))
    assert pts(bowling_points(d), "x", "bowl_pts") == 25
    assert pts(fielding_points(d), "x", "field_pts") == 8


def test_stumping_points():
    assert pts(fielding_points(frame(out("stumped", fielder_id="k"))), "k", "field_pts") == 12


def test_squad_player_without_action_gets_4():
    d = frame(ball(runs_batter=1))
    squads = pd.DataFrame({"match_id": [1, 1], "team": ["T", "T"],
                           "player": ["A", "Idle"], "player_id": ["a", "idle"]})
    fp = fantasy_points(d, squads).set_index("player_id")
    assert fp.loc["idle", "fp"] == 4
    assert fp.loc["a", "fp"] == 4 + 1


def test_substitute_fielder_scores_nothing():
    d = frame(out("caught", fielder_id="sub"))
    squads = pd.DataFrame({"match_id": [1], "team": ["T"], "player": ["A"], "player_id": ["a"]})
    assert set(fantasy_points(d, squads).player_id) == {"a"}


# ---------- point-in-time features ----------

@pytest.fixture
def history():
    """One player, 7 matches with fp 10, 20, ..., 70, plus an opponent's player."""
    n = 7
    fp = pd.DataFrame({"match_id": range(1, n + 1), "player_id": "p", "name": "P",
                       "team": "T", "fp": [10.0 * (i + 1) for i in range(n)]})
    matches = pd.DataFrame({"match_id": range(1, n + 1),
                            "date": pd.date_range("2020-01-01", periods=n),
                            "venue": ["V1", "V2"] * 3 + ["V1"], "team1": "T", "team2": "U",
                            "result": "win"})
    roles = pd.DataFrame({"player_id": ["p"], "bat_role": ["Opener"],
                          "bowl_role": ["None"]})
    return fp, matches, roles


def test_form5_is_mean_of_previous_five(history):
    df = build_recommender_dataset(*history, prior=20).set_index("match_id")
    assert df.loc[7, "form5"] == pytest.approx((20 + 30 + 40 + 50 + 60) / 5)
    assert df.loc[7, "career_mean"] == pytest.approx(35.0)
    assert df.loc[7, "matches_played"] == 6
    assert df.loc[7, "venue_mean"] == pytest.approx((10 + 30 + 50) / 3)   # V1 only


def test_point_in_time_no_leakage(history):
    fp, matches, roles = history
    a = build_recommender_dataset(fp, matches, roles, prior=20)
    fp2 = fp.copy()
    fp2.loc[fp2.match_id == 7, "fp"] += 1000          # tamper with the current match
    b = build_recommender_dataset(fp2, matches, roles, prior=20)
    cols = ["form5", "form10", "career_mean", "venue_mean", "opp_mean"]
    pd.testing.assert_frame_equal(a.loc[a.match_id == 7, cols].reset_index(drop=True),
                                  b.loc[b.match_id == 7, cols].reset_index(drop=True))


def test_cold_start_uses_prior(history):
    df = build_recommender_dataset(*history, prior=20).set_index("match_id")
    debut = df.loc[1]
    assert debut.form5 == debut.form10 == debut.career_mean == 20
    assert debut.venue_mean == debut.opp_mean == 20
    assert debut.matches_played == 0


def test_roles_and_flags(history):
    fp, matches, roles = history
    df = build_recommender_dataset(fp, matches, roles, prior=20)
    assert df.is_batter.all() and not df.is_bowler.any()
    unknown = build_recommender_dataset(fp, matches, roles.iloc[:0], prior=20)
    assert (unknown.bat_role == "None").all() and not unknown.is_batter.any()


def test_no_result_matches_dropped(history):
    fp, matches, roles = history
    matches = matches.assign(result=["no result"] + ["win"] * 6)
    df = build_recommender_dataset(fp, matches, roles, prior=20)
    assert 1 not in set(df.match_id)
