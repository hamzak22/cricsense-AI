"""Career statistics per player, the input to player-role clustering (Module 3).

Batting and bowling are profiled **separately**: they are different behaviours, and
mixing them would put bowlers' (meaningless) batting numbers next to batters'
bowling numbers. An all-rounder is simply a player who qualifies in both tables.

Roles describe who a player *is*, so these use every season. The recommender
(Module 4) must not do this: it builds its own form features from past matches only.

Cricket rules the counts must respect:
  - a wide is not a ball faced (but a no-ball is);
  - byes, leg-byes and penalty runs are not charged to the bowler;
  - run outs (and other non-bowler dismissals) are not the bowler's wickets;
  - "retired hurt" is not a dismissal.
"""

import pandas as pd

from cricket.config import NOT_A_DISMISSAL

MIN_BALLS = 120  # ~20 overs of evidence; below this, rates are mostly noise

BAT_FEATURES = ["strike_rate", "average", "boundary_pct", "dot_pct", "balls_per_innings",
                "pp_share", "middle_share", "death_share", "entry_ball"]
BOWL_FEATURES = ["economy", "bowling_sr", "dot_pct", "boundary_pct", "wickets_per_innings",
                 "pp_share", "middle_share", "death_share"]
PHASES = ("powerplay", "middle", "death")


def _phase_flags(df: pd.DataFrame) -> pd.DataFrame:
    for p in PHASES:
        df[f"in_{p}"] = df.phase.eq(p)
    return df


def batting_stats(d: pd.DataFrame, min_balls: int = MIN_BALLS) -> pd.DataFrame:
    """One row per batter who faced at least `min_balls` balls.

    entry_ball = average number of legal balls already bowled when the batter
    faced their first ball: a stand-in for batting position (openers ~1, a No. 7
    ~90).
    """
    faced = _phase_flags(d[d.wides == 0].copy())          # wides are not balls faced
    faced["is4"] = faced.runs_batter.eq(4)
    faced["is6"] = faced.runs_batter.eq(6)
    faced["dot"] = faced.runs_batter.eq(0)
    s = faced.groupby("batter_id").agg(
        name=("batter", "last"), balls=("runs_batter", "size"), runs=("runs_batter", "sum"),
        fours=("is4", "sum"), sixes=("is6", "sum"), dots=("dot", "sum"),
        pp_share=("in_powerplay", "mean"), middle_share=("in_middle", "mean"),
        death_share=("in_death", "mean"), innings=("match_id", "nunique"))

    # Dismissals come from all balls (a batter can be stumped off a wide or run out
    # as the non-striker), not only from balls faced.
    outs = d[(d.n_wickets > 0) & d.player_out_id.notna()
             & ~d.wicket_kind.isin(NOT_A_DISMISSAL)]
    dismissals = outs.groupby("player_out_id").size()
    entry = (faced.groupby(["match_id", "innings", "batter_id"]).legal_balls_so_far.min()
                  .groupby("batter_id").mean())

    s["dismissals"] = dismissals.reindex(s.index).fillna(0).astype(int)
    s["strike_rate"] = 100 * s.runs / s.balls
    s["average"] = s.runs / s.dismissals.clip(lower=1)    # never out: average = runs
    s["boundary_pct"] = (s.fours + s.sixes) / s.balls
    s["dot_pct"] = s.dots / s.balls
    s["balls_per_innings"] = s.balls / s.innings
    s["entry_ball"] = entry.reindex(s.index)
    return s[s.balls >= min_balls].rename_axis("player_id").reset_index()


def bowling_stats(d: pd.DataFrame, min_balls: int = MIN_BALLS) -> pd.DataFrame:
    """One row per bowler who bowled at least `min_balls` legal balls."""
    b = _phase_flags(d.copy())
    b["conceded"] = b.runs_total - b.byes - b.legbyes - b.penalty   # bowler isn't charged these
    b["dot"] = b.is_legal & b.runs_total.eq(0)
    b["boundary"] = b.runs_batter.isin([4, 6])
    s = b.groupby("bowler_id").agg(
        name=("bowler", "last"), balls=("is_legal", "sum"), conceded=("conceded", "sum"),
        wickets=("is_bowler_wicket", "sum"), dots=("dot", "sum"), boundaries=("boundary", "sum"),
        innings=("match_id", "nunique"), pp_share=("in_powerplay", "mean"),
        middle_share=("in_middle", "mean"), death_share=("in_death", "mean"))
    s["economy"] = s.conceded * 6 / s.balls
    s["bowling_sr"] = s.balls / s.wickets.clip(lower=1)   # no wickets: SR = balls bowled
    s["dot_pct"] = s.dots / s.balls
    s["boundary_pct"] = s.boundaries / s.balls
    s["wickets_per_innings"] = s.wickets / s.innings
    return s[s.balls >= min_balls].rename_axis("player_id").reset_index()
