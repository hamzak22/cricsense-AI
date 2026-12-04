import json
from pathlib import Path

import pandas as pd

from cricket.ingest.parser import parse_match, phase_of

FIX = Path(__file__).parents[1] / "fixtures"


def _minimal_match(venue="Gaddafi Stadium, Lahore", wicket_kind="run out"):
    """Smallest valid Cricsheet dict: one delivery, one wicket."""
    return {
        "info": {
            "dates": ["2020-02-20"],
            "season": "2020",
            "venue": venue,
            "teams": ["A", "B"],
            "toss": {"winner": "A", "decision": "bat"},
            "outcome": {"winner": "A", "by": {"runs": 5}},
            "players": {"A": ["x", "y"], "B": ["z"]},
            "registry": {"people": {"x": "id_x", "y": "id_y", "z": "id_z"}},
        },
        "innings": [
            {
                "team": "A",
                "overs": [
                    {
                        "over": 0,
                        "deliveries": [
                            {
                                "batter": "x",
                                "bowler": "z",
                                "non_striker": "y",
                                "runs": {"batter": 0, "extras": 0, "total": 0},
                                "wickets": [{"kind": wicket_kind, "player_out": "x"}],
                            }
                        ],
                    }
                ],
            }
        ],
    }


def test_phase_boundaries():
    assert phase_of(0) == "powerplay"
    assert phase_of(5) == "powerplay"
    assert phase_of(6) == "middle"
    assert phase_of(14) == "middle"
    assert phase_of(15) == "death"
    assert phase_of(19) == "death"


def test_normal_match_is_clean(normal_match):
    match, _, _ = normal_match
    assert match["is_clean"] is True
    assert match["winner"] == "Quetta Gladiators"
    assert match["n_innings"] == 2


def test_runs_reconcile(normal_match):
    _, rows, _ = normal_match
    d = pd.DataFrame(rows)
    g = d.groupby("innings")[["runs_total", "runs_batter", "runs_extras"]].sum()
    assert (g.runs_total == g.runs_batter + g.runs_extras).all()


def test_legal_balls_monotonic(normal_match):
    _, rows, _ = normal_match
    d = pd.DataFrame(rows)
    for _, g in d.groupby("innings"):
        assert g.legal_balls_so_far.is_monotonic_increasing
        assert g.legal_balls_so_far.iloc[-1] <= 121


def test_wides_not_legal(normal_match, tie_match, dl_match):
    for _, rows, _ in (normal_match, tie_match, dl_match):
        d = pd.DataFrame(rows)
        assert not d.loc[d.wides > 0, "is_legal"].any()
        assert not d.loc[d.noballs > 0, "is_legal"].any()


def test_super_over_removed(tie_match):
    match, rows, _ = tie_match
    assert match["had_super_over"] and match["n_innings"] == 2
    assert max(r["innings"] for r in rows) == 2


def test_tie_winner_from_eliminator(tie_match):
    match, _, _ = tie_match
    assert match["result"] == "tie"
    assert match["winner"] == "Islamabad United"
    assert match["is_clean"] is False


def test_no_result(no_result_match):
    match, _, _ = no_result_match
    assert match["result"] == "no result"
    assert match["n_innings"] == 1
    assert match["winner"] is None
    assert match["is_clean"] is False


def test_dl_not_clean(dl_match):
    match, _, _ = dl_match
    assert match["method"] == "D/L"
    assert match["target_overs"] == 9.4
    assert match["is_clean"] is False


def test_target_only_in_second_innings(normal_match):
    _, rows, _ = normal_match
    raw = json.loads((FIX / "1075987.json").read_text(encoding="utf-8"))
    expected = raw["innings"][1]["target"]["runs"]
    d = pd.DataFrame(rows)
    assert d.loc[d.innings == 1, "target_runs"].isna().all()
    assert (d.loc[d.innings == 2, "target_runs"] == expected).all()


def test_run_out_not_bowler_wicket():
    _, rows, _ = parse_match(_minimal_match(wicket_kind="run out"), 1)
    assert rows[0]["is_bowler_wicket"] is False
    assert rows[0]["n_wickets"] == 1


def test_retired_hurt_not_a_dismissal():
    _, rows, _ = parse_match(_minimal_match(wicket_kind="retired hurt"), 1)
    assert rows[0]["n_wickets"] == 0
    assert rows[0]["is_bowler_wicket"] is False


def test_caught_is_bowler_wicket():
    _, rows, _ = parse_match(_minimal_match(wicket_kind="caught"), 1)
    assert rows[0]["is_bowler_wicket"] is True


def test_squads_have_22_players(normal_match):
    _, _, squads = normal_match
    s = pd.DataFrame(squads)
    assert len(s) == 22
    assert (s.groupby("team").size() == 11).all()
    assert s.player_id.notna().all()


def test_venue_alias():
    match, _, _ = parse_match(_minimal_match(venue="National Stadium, Karachi"), 1)
    assert match["venue"] == "National Bank Cricket Arena, Karachi"
    assert match["city"] == "Karachi"


def test_city_derived_for_venue_without_comma():
    match, _, _ = parse_match(_minimal_match(venue="Dubai International Cricket Stadium"), 1)
    assert match["city"] == "Dubai"


def test_player_ids_attached(normal_match):
    _, rows, _ = normal_match
    d = pd.DataFrame(rows)
    assert d.batter_id.notna().all() and d.bowler_id.notna().all()
