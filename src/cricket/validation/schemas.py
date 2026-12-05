"""Pandera data contracts for the parsed tables.

These run every time the pipeline runs (``python -m cricket.validation.run``) and in CI.
They encode the cricket rules the downstream models rely on: two innings max, 20 overs,
at most 10 wickets and ~120 legal balls per innings, legal run values, and no missing
player IDs. ``lazy=True`` at call sites collects every failure instead of stopping at one.
"""

import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Check, Column, DataFrameSchema

TEAMS_MIN, TEAMS_MAX = 6, 12  # sanity bounds on franchises (checked on the full dataset in run.py)

matches_schema = DataFrameSchema(
    {
        "match_id": Column(int, unique=True),
        # resolution-agnostic datetime check (ns/us/s all accepted)
        "date": Column(checks=Check(lambda s: pd.api.types.is_datetime64_any_dtype(s))),
        "season": Column(str),
        "venue": Column(str),
        "city": Column(str, nullable=False),
        "team1": Column(str),
        "team2": Column(str),
        "toss_winner": Column(str),
        "toss_decision": Column(str, Check.isin(["bat", "field"])),
        "result": Column(str, Check.isin(["win", "tie", "no result"])),
        "winner": Column(str, nullable=True),
        "method": Column(str, Check.isin(["D/L"]), nullable=True),
        "n_innings": Column(int, Check.in_range(1, 2)),
        "had_super_over": Column(bool),
        "target_overs": Column(float, Check.in_range(0, 20), nullable=True),
        "is_clean": Column(bool),
    },
    checks=[
        Check(lambda df: (df.team1 != df.team2).all(), error="team plays itself"),
        Check(
            lambda df: df.loc[df.result == "win", "winner"].notna().all(),
            error="win without winner",
        ),
        Check(
            lambda df: (df.winner.isna() | (df.winner == df.team1) | (df.winner == df.team2)).all(),
            error="winner is not one of the two teams",
        ),
        Check(
            lambda df: ((df.toss_winner == df.team1) | (df.toss_winner == df.team2)).all(),
            error="toss winner is not one of the two teams",
        ),
        Check(
            lambda df: ~(df.is_clean & (df.method.notna() | (df.n_innings != 2))).any(),
            error="clean match with D/L or missing innings",
        ),
    ],
    strict=False,  # extra columns (e.g. win_by_runs) are allowed
)

deliveries_schema = DataFrameSchema(
    {
        "match_id": Column(int),
        "innings": Column(int, Check.isin([1, 2])),
        "over": Column(int, Check.in_range(0, 19)),
        "ball_in_over": Column(int, Check.ge(1)),
        "legal_balls_so_far": Column(int, Check.in_range(0, 121)),
        "phase": Column(str, Check.isin(["powerplay", "middle", "death"])),
        "batter_id": Column(str, nullable=False),
        "bowler_id": Column(str, nullable=False),
        "non_striker_id": Column(str, nullable=False),
        "runs_batter": Column(int, Check.in_range(0, 6)),
        "runs_extras": Column(int, Check.ge(0)),
        "runs_total": Column(int, Check.in_range(0, 10)),  # max observed = 7
        "wides": Column(int, Check.ge(0)),
        "noballs": Column(int, Check.ge(0)),
        "is_legal": Column(bool),
        "n_wickets": Column(int, Check.in_range(0, 2)),
        "is_bowler_wicket": Column(bool),
    },
    checks=[
        Check(
            lambda df: (df.runs_total == df.runs_batter + df.runs_extras).all(),
            error="runs_total != runs_batter + runs_extras",
        ),
        Check(
            lambda df: ~((df.wides > 0) | (df.noballs > 0)) | ~df.is_legal,
            error="wide/no-ball marked as legal",
        ),
        Check(
            lambda df: df[df.is_legal].groupby(["match_id", "innings"]).size().le(121).all(),
            error="innings with > 121 legal balls",
        ),
        Check(
            lambda df: df.groupby(["match_id", "innings"]).n_wickets.sum().le(10).all(),
            error="innings with > 10 wickets",
        ),
    ],
    unique=["match_id", "innings", "over", "ball_in_over"],
    strict=False,
)

squads_schema = DataFrameSchema(
    {
        "match_id": Column(int),
        "team": Column(str),
        "player": Column(str),
        "player_id": Column(str, nullable=False),
    },
    checks=[
        Check(
            lambda df: df.groupby(["match_id", "team"]).size().between(11, 12).all(),
            error="team sheet without 11 (or 12 with impact sub) players",
        ),
    ],
    unique=["match_id", "player_id"],
)

__all__ = ["pa", "matches_schema", "deliveries_schema", "squads_schema"]
