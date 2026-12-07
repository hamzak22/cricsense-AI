"""Unit tests for player career statistics (tiny hand-made delivery frames)."""

import pandas as pd
import pytest

from cricket.features.players import BAT_FEATURES, BOWL_FEATURES, batting_stats, bowling_stats


def ball(**kw) -> dict:
    """One delivery with sensible defaults: a legal dot ball, A facing X, powerplay."""
    row = dict(match_id=1, innings=1, legal_balls_so_far=1, phase="powerplay",
               batter="A", batter_id="a", bowler="X", bowler_id="x",
               runs_batter=0, runs_extras=0, runs_total=0, wides=0, noballs=0, byes=0,
               legbyes=0, penalty=0, is_legal=True, n_wickets=0, wicket_kind=None,
               player_out=None, player_out_id=None, is_bowler_wicket=False)
    row.update(kw)
    if "runs_total" not in kw:
        row["runs_total"] = row["runs_batter"] + row["runs_extras"]
    return row


def frame(*rows: dict) -> pd.DataFrame:
    return pd.DataFrame(list(rows))


def test_wides_not_counted_as_balls_faced():
    d = frame(ball(), ball(), ball(runs_batter=4),
              ball(wides=1, runs_extras=1, is_legal=False))
    assert batting_stats(d, min_balls=0).set_index("player_id").loc["a", "balls"] == 3


def test_noball_is_a_ball_faced():
    d = frame(ball(), ball(noballs=1, runs_extras=1, runs_batter=6, is_legal=False))
    s = batting_stats(d, min_balls=0).set_index("player_id").loc["a"]
    assert s.balls == 2 and s.runs == 6


def test_byes_not_charged_to_bowler():
    d = frame(ball(byes=4, runs_extras=4), ball(runs_batter=1))
    assert bowling_stats(d, min_balls=0).set_index("player_id").loc["x", "conceded"] == 1


def test_wides_and_noballs_charged_to_bowler_but_not_legal():
    d = frame(ball(), ball(wides=1, runs_extras=1, is_legal=False),
              ball(noballs=1, runs_extras=1, is_legal=False))
    s = bowling_stats(d, min_balls=0).set_index("player_id").loc["x"]
    assert s.conceded == 2 and s.balls == 1


def test_run_out_not_bowler_wicket():
    d = frame(ball(), ball(n_wickets=1, wicket_kind="run out", player_out="A",
                           player_out_id="a", is_bowler_wicket=False))
    assert bowling_stats(d, min_balls=0).set_index("player_id").loc["x", "wickets"] == 0


def test_run_out_counts_as_batter_dismissal():
    d = frame(ball(runs_batter=10), ball(n_wickets=1, wicket_kind="run out",
                                         player_out="A", player_out_id="a"))
    assert batting_stats(d, min_balls=0).set_index("player_id").loc["a", "dismissals"] == 1


def test_retired_hurt_is_not_a_dismissal():
    d = frame(ball(runs_batter=10), ball(n_wickets=1, wicket_kind="retired hurt",
                                         player_out="A", player_out_id="a"))
    s = batting_stats(d, min_balls=0).set_index("player_id").loc["a"]
    assert s.dismissals == 0 and s.average == 10


def test_non_striker_dismissal_goes_to_the_right_batter():
    """B is run out at the non-striker's end while A faces: B is out, not A."""
    d = frame(ball(), ball(batter="B", batter_id="b"),
              ball(n_wickets=1, wicket_kind="run out", player_out="B", player_out_id="b"))
    s = batting_stats(d, min_balls=0).set_index("player_id")
    assert s.loc["a", "dismissals"] == 0 and s.loc["b", "dismissals"] == 1


def test_strike_rate_formula():
    d = frame(*[ball(runs_batter=3) for _ in range(10)], *[ball() for _ in range(10)])
    assert batting_stats(d, min_balls=0).strike_rate.iloc[0] == pytest.approx(150)


def test_average_with_no_dismissals():
    d = frame(*[ball(runs_batter=5) for _ in range(10)])
    assert batting_stats(d, min_balls=0).average.iloc[0] == 50


def test_bowling_rates():
    d = frame(*[ball() for _ in range(4)], ball(runs_batter=4), ball(runs_batter=2),
              ball(n_wickets=1, wicket_kind="bowled", player_out="A", player_out_id="a",
                   is_bowler_wicket=True),
              ball(match_id=2), ball(match_id=2, runs_batter=6))
    s = bowling_stats(d, min_balls=0).iloc[0]
    assert s.balls == 9 and s.conceded == 12 and s.wickets == 1
    assert s.economy == pytest.approx(8.0)
    assert s.bowling_sr == 9
    assert s.dot_pct == pytest.approx(6 / 9)
    assert s.boundary_pct == pytest.approx(2 / 9)
    assert s.wickets_per_innings == pytest.approx(0.5)


def test_phase_shares_sum_to_one():
    d = frame(ball(), ball(phase="middle"), ball(phase="death"), ball(phase="death"))
    s = batting_stats(d, min_balls=0).iloc[0]
    assert (s.pp_share, s.middle_share, s.death_share) == (0.25, 0.25, 0.5)


def test_entry_ball_averages_first_ball_faced():
    d = frame(ball(legal_balls_so_far=1), ball(legal_balls_so_far=2),
              ball(match_id=2, legal_balls_so_far=61), ball(match_id=2, legal_balls_so_far=62))
    assert batting_stats(d, min_balls=0).entry_ball.iloc[0] == 31


def test_min_balls_filter():
    d = frame(*[ball() for _ in range(5)],
              *[ball(batter="B", batter_id="b", bowler="Y", bowler_id="y") for _ in range(3)])
    assert batting_stats(d, min_balls=4).player_id.tolist() == ["a"]
    assert bowling_stats(d, min_balls=4).player_id.tolist() == ["x"]


def test_feature_columns_present_and_finite():
    d = frame(*[ball(runs_batter=r) for r in (0, 1, 4, 6, 0, 2)])
    for stats, feats in ((batting_stats(d, 0), BAT_FEATURES), (bowling_stats(d, 0), BOWL_FEATURES)):
        assert set(feats) <= set(stats.columns)
        assert stats[feats].notna().all().all()
