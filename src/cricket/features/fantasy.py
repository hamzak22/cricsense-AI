"""Fantasy points (the recommender's label) and point-in-time form features (Module 4).

Scoring system: simplified T20 rules, modelled on public fantasy-league rules.

    In the playing XI             +4
    Run                           +1
    Four / six bonus              +1 / +2
    30 / 50 / 100 runs            +4 / +8 / +16   (highest milestone only)
    Duck (dismissed for 0)        -2
    Wicket (bowler's, not run out)+25
    LBW or bowled bonus           +8
    3 / 4 / 5-wicket haul         +4 / +8 / +16   (highest only)
    Maiden over                   +12
    Catch (incl. caught & bowled) +8
    Stumping                      +12
    Run out (first fielder)       +6

Points go only to the players in a team's XI (the `squads` table). Substitute
fielders are not in the XI, so their catches score nothing (79 such dismissals).

The leakage rule for the features: a feature for match n may only use matches
1..n-1. Every rolling or expanding window is preceded by `shift(1)`.
"""

import numpy as np
import pandas as pd

from cricket.config import NOT_A_DISMISSAL

KEY = ["match_id", "player_id"]

PTS = dict(
    xi=4, run=1, four=1, six=2, m30=4, m50=8, m100=16, duck=-2,
    wicket=25, lbw_bowled=8, haul3=4, haul4=8, haul5=16, maiden=12,
    catch=8, stumping=12, run_out=6,
)

FEATURES_NUM = ["form5", "form10", "career_mean", "matches_played", "venue_mean", "opp_mean"]
FEATURES_CAT = ["bat_role", "bowl_role"]
TARGET = "fp"

# Roles that count towards the "at least 3 batters" rule. The "Lower-order
# Finisher" cluster is mostly bowlers who bat a little (Shaheen, Amir, Rashid),
# so it does not count as a batter.
BATTER_ROLES = {"Opener", "Anchor", "Middle Order"}
NO_ROLE = "None"


# ---------- labels ----------

def batting_points(d: pd.DataFrame) -> pd.DataFrame:
    """Runs, boundary bonus, highest milestone and the duck penalty per (match, batter)."""
    f = d[d.wides == 0]                                   # a wide is not a ball faced
    bat = (f.assign(four=f.runs_batter.eq(4), six=f.runs_batter.eq(6))
             .groupby(["match_id", "batter_id"])
             .agg(runs=("runs_batter", "sum"), fours=("four", "sum"), sixes=("six", "sum"))
             .reset_index().rename(columns={"batter_id": "player_id"}))
    outs = d[(d.n_wickets > 0) & d.player_out_id.notna() & ~d.wicket_kind.isin(NOT_A_DISMISSAL)]
    dismissed = set(zip(outs.match_id, outs.player_out_id, strict=True))
    bat["dismissed"] = [(m, p) in dismissed
                        for m, p in zip(bat.match_id, bat.player_id, strict=True)]
    milestone = np.select([bat.runs >= 100, bat.runs >= 50, bat.runs >= 30],
                          [PTS["m100"], PTS["m50"], PTS["m30"]], 0)
    duck = np.where((bat.runs == 0) & bat.dismissed, PTS["duck"], 0)
    bat["bat_pts"] = (bat.runs * PTS["run"] + bat.fours * PTS["four"] + bat.sixes * PTS["six"]
                      + milestone + duck)
    return bat[KEY + ["bat_pts"]]


def bowling_points(d: pd.DataFrame) -> pd.DataFrame:
    """Wickets, LBW/bowled bonus, haul bonus and maidens per (match, bowler)."""
    b = d.assign(lbw_bowled=d.is_bowler_wicket & d.wicket_kind.isin(["lbw", "bowled"]),
                 conceded=d.runs_total - d.byes - d.legbyes - d.penalty)
    wk = (b.groupby(["match_id", "bowler_id"])
           .agg(wickets=("is_bowler_wicket", "sum"), lbw_bowled=("lbw_bowled", "sum")))

    # A maiden: one bowler bowls all 6 legal balls of an over and concedes nothing.
    # Wides and no-balls are charged to the bowler, so they break a maiden.
    overs = b.groupby(["match_id", "innings", "over", "bowler_id"]).agg(
        legal=("is_legal", "sum"), conceded=("conceded", "sum"))
    maidens = (overs[(overs.legal == 6) & (overs.conceded == 0)]
               .groupby(["match_id", "bowler_id"]).size().rename("maidens"))

    s = wk.join(maidens).fillna({"maidens": 0}).reset_index()
    haul = np.select([s.wickets >= 5, s.wickets >= 4, s.wickets >= 3],
                     [PTS["haul5"], PTS["haul4"], PTS["haul3"]], 0)
    s["bowl_pts"] = (s.wickets * PTS["wicket"] + s.lbw_bowled * PTS["lbw_bowled"] + haul
                     + s.maidens * PTS["maiden"])
    return s.rename(columns={"bowler_id": "player_id"})[KEY + ["bowl_pts"]]


def fielding_points(d: pd.DataFrame) -> pd.DataFrame:
    """Catches, stumpings and run outs per (match, fielder).

    A caught-and-bowled has no fielder in the data: the catch goes to the bowler.
    """
    w = d[d.n_wickets > 0]
    rows = [
        w.loc[w.wicket_kind.eq("caught"), ["match_id", "fielder_id"]]
         .rename(columns={"fielder_id": "player_id"}).assign(pts=PTS["catch"]),
        w.loc[w.wicket_kind.eq("caught and bowled"), ["match_id", "bowler_id"]]
         .rename(columns={"bowler_id": "player_id"}).assign(pts=PTS["catch"]),
        w.loc[w.wicket_kind.eq("stumped"), ["match_id", "fielder_id"]]
         .rename(columns={"fielder_id": "player_id"}).assign(pts=PTS["stumping"]),
        w.loc[w.wicket_kind.eq("run out"), ["match_id", "fielder_id"]]
         .rename(columns={"fielder_id": "player_id"}).assign(pts=PTS["run_out"]),
    ]
    f = pd.concat(rows).dropna(subset=["player_id"])     # 43% of run outs name no fielder
    return (f.groupby(KEY).pts.sum().rename("field_pts").reset_index())


def fantasy_points(d: pd.DataFrame, squads: pd.DataFrame) -> pd.DataFrame:
    """One row per player in an XI per match: bat_pts, bowl_pts, field_pts and `fp` (total).

    Starts from the squads, so a player who neither batted, bowled nor fielded
    still appears, with fp = 4 (the appearance points).
    """
    xi = (squads.drop_duplicates(KEY)
                .rename(columns={"player": "name"})[KEY + ["name", "team"]])
    out = xi
    for part, col in ((batting_points(d), "bat_pts"), (bowling_points(d), "bowl_pts"),
                      (fielding_points(d), "field_pts")):
        out = out.merge(part, on=KEY, how="left")
        out[col] = out[col].fillna(0).astype(int)
    out["fp"] = PTS["xi"] + out.bat_pts + out.bowl_pts + out.field_pts
    return out


# ---------- point-in-time features ----------

def _past_mean(s: pd.Series, window: int | None = None) -> pd.Series:
    """Mean of the *previous* values only (shift(1) drops the current match)."""
    s = s.shift(1)
    return s.rolling(window, min_periods=1).mean() if window else s.expanding().mean()


def build_recommender_dataset(fp: pd.DataFrame, matches: pd.DataFrame, roles: pd.DataFrame,
                              prior: float) -> pd.DataFrame:
    """Add form, career, venue and opponent features that use past matches only.

    Cold start: a player with no history falls back from the specific to the general
    (venue mean -> career mean -> `prior`, the median fp of the training seasons).
    """
    m = matches.loc[matches.result != "no result",
                    ["match_id", "date", "venue", "team1", "team2"]]
    df = (fp.merge(m, on="match_id")
            .sort_values(["player_id", "date", "match_id"]).reset_index(drop=True))
    df["opponent"] = np.where(df.team == df.team1, df.team2, df.team1)

    g = df.groupby("player_id").fp
    df["form5"] = g.transform(_past_mean, window=5)
    df["form10"] = g.transform(_past_mean, window=10)
    df["career_mean"] = g.transform(_past_mean)
    df["matches_played"] = df.groupby("player_id").cumcount()
    df["venue_mean"] = df.groupby(["player_id", "venue"]).fp.transform(_past_mean)
    df["opp_mean"] = df.groupby(["player_id", "opponent"]).fp.transform(_past_mean)
    for c in ["form5", "form10", "career_mean"]:
        df[c] = df[c].fillna(prior)
    df["venue_mean"] = df.venue_mean.fillna(df.career_mean)
    df["opp_mean"] = df.opp_mean.fillna(df.career_mean)
    return add_roles(df, roles)


def add_roles(df: pd.DataFrame, roles: pd.DataFrame) -> pd.DataFrame:
    """Attach the Day 5 role clusters and the batter/bowler flags used by the XI rules."""
    r = roles.set_index("player_id")
    df = df.copy()
    df["bat_role"] = df.player_id.map(r.bat_role).fillna(NO_ROLE)
    df["bowl_role"] = df.player_id.map(r.bowl_role).fillna(NO_ROLE)
    df["is_batter"] = df.bat_role.isin(BATTER_ROLES)
    df["is_bowler"] = df.bowl_role.ne(NO_ROLE)
    return df
