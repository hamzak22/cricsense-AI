"""Features for projecting the 1st-innings final total from a mid-innings checkpoint.

Same design rule as win probability: ONE function, `score_features`, computes the
features for training (all checkpoints at once, as arrays) and for the API (one
match state, as plain numbers), so training and serving can never drift apart.

A checkpoint is the end of a completed over. For each clean first innings we take
the state after overs 5, 6, ..., 19 and ask: what did the innings finish on?
"""

import numpy as np
import pandas as pd

from cricket.config import VENUE_ALIASES

TOTAL_OVERS = 20
NUM_FEATURES = ["overs_done", "runs", "wickets", "runs_last3", "wkts_last3", "current_rr",
                "overs_per_wicket", "year"]
CAT_FEATURES = ["venue"]
TARGET = "final_total"
FIRST_CHECKPOINT, LAST_CHECKPOINT = 5, 19  # the overs the model was trained on


def score_features(overs_done, runs, wickets, runs_last3, wkts_last3, venue, year) -> pd.DataFrame:
    """Describe the batting side's position at the end of an over.

    Every argument may be a single value (API) or an array/Series (training); single
    values are repeated to match the arrays (handy for "what if" charts).

    overs_done  completed overs (5-19 for the model)
    runs        runs scored so far
    wickets     wickets lost so far
    runs_last3  runs in the last 3 completed overs (momentum)
    wkts_last3  wickets in the last 3 completed overs
    venue       ground name
    year        calendar year of the match (captures scoring inflation)
    """
    o, r, w, r3, w3, y = np.broadcast_arrays(
        *(np.atleast_1d(np.asarray(x, dtype=float))
          for x in (overs_done, runs, wickets, runs_last3, wkts_last3, year)))

    # Map renamed grounds to one canonical name (same rule as the parser).
    v = np.atleast_1d(np.asarray(venue, dtype=object))
    v = np.array([VENUE_ALIASES.get(x, x) for x in v], dtype=object)

    return pd.DataFrame({
        "overs_done": o,
        "runs": r,
        "wickets": w,
        "runs_last3": r3,
        "wkts_last3": w3,
        "current_rr": r / np.maximum(o, 1),   # runs per over; max avoids /0
        # Overs each remaining wicket must last. Added after a what-if check found
        # 7, 8 and 9 down projected the same total (the score version of the Day 3
        # wickets blind spot): checkpoints with 7+ down before over 12 are very rare
        # (7 training rows), so `wickets` alone can't be split on there. This ties
        # the wickets to how much innings is left. max(..., 1) avoids /0; all-out
        # states never reach the model (see cricket.models.predict).
        "overs_per_wicket": (TOTAL_OVERS - o) / np.maximum(10 - w, 1),
        "year": y,
        "venue": np.broadcast_to(v, o.shape),
    })


def heuristic_projection(df: pd.DataFrame) -> pd.Series:
    """FS0, the TV "projected score": keep scoring at the current rate until over 20."""
    return df.runs + df.current_rr * (TOTAL_OVERS - df.overs_done)


def build_score_dataset(deliveries: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """One row per (clean 1st innings, checkpoint over 5-19), with the target `final_total`.

    Columns: match_id, date, NUM_FEATURES, venue, final_total.
    """
    m = matches.loc[matches.is_clean, ["match_id", "date", "venue"]]
    first = deliveries[deliveries.innings == 1].merge(m[["match_id"]], on="match_id")
    final = first.groupby("match_id").runs_total.sum().rename(TARGET)

    # Runs and wickets per over, then running totals and 3-over rolling sums.
    o = (first.groupby(["match_id", "over"], as_index=False)
              .agg(over_runs=("runs_total", "sum"), over_wkts=("n_wickets", "sum"))
              .sort_values(["match_id", "over"]))
    g = o.groupby("match_id")
    o["runs"] = g.over_runs.cumsum()
    o["wickets"] = g.over_wkts.cumsum()
    o["runs_last3"] = g.over_runs.transform(lambda s: s.rolling(3, min_periods=1).sum())
    o["wkts_last3"] = g.over_wkts.transform(lambda s: s.rolling(3, min_periods=1).sum())
    o["overs_done"] = o.over + 1   # `over` is 0-based: over 4 done = 5 overs done

    # Keep live checkpoints only: an all-out innings is already decided
    # (final = runs), so those rows would teach the model nothing useful.
    o = o[o.overs_done.between(FIRST_CHECKPOINT, LAST_CHECKPOINT) & (o.wickets < 10)]
    o = o.merge(m, on="match_id").merge(final, on="match_id")

    feats = score_features(o.overs_done, o.runs, o.wickets, o.runs_last3, o.wkts_last3,
                           o.venue, o.date.dt.year)
    out = pd.concat([o[["match_id", "date"]].reset_index(drop=True), feats], axis=1)
    out[TARGET] = o[TARGET].to_numpy()
    return out
