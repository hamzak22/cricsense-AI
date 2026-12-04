"""Data-quality report: counts every known issue and the action taken. Feeds the report's
"Data quality issues" section (saved to reports/data_quality.csv)."""

import pandas as pd


def quality_report(m: pd.DataFrame, d: pd.DataFrame) -> pd.DataFrame:
    legal = d[d.is_legal].groupby(["match_id", "innings"]).size()
    reduced = int(m.target_overs.notna().sum() - (m.target_overs == 20).sum())
    rows = [
        ("matches_total", len(m), "-"),
        ("deliveries_total", len(d), "super-over deliveries already removed"),
        (
            "no_result",
            int((m.result == "no result").sum()),
            "excluded from targets; deliveries kept for player stats",
        ),
        (
            "ties_with_super_over",
            int(m.had_super_over.sum()),
            "super-over innings dropped; winner from eliminator; excluded from win-prob labels",
        ),
        ("dl_method", int(m.method.notna().sum()), "excluded from win-prob and score models"),
        ("reduced_overs", reduced, "excluded from win-prob and score models (incl. D/L)"),
        ("clean_matches", int(m.is_clean.sum()), "used for supervised targets"),
        (
            "innings_over_120_legal_balls",
            int((legal > 120).sum()),
            "kept; balls_left clipped at 0, schema upper bound 121",
        ),
        (
            "deliveries_missing_player_id",
            int(d.batter_id.isna().sum() + d.bowler_id.isna().sum()),
            "must be 0",
        ),
        ("matches_missing_city_after_derivation", int(m.city.isna().sum()), "must be 0"),
        ("distinct_venues_after_aliasing", int(m.venue.nunique()), "Karachi rename merged"),
        ("distinct_teams", int(pd.concat([m.team1, m.team2]).nunique()), "-"),
    ]
    return pd.DataFrame(rows, columns=["check", "value", "action"])
