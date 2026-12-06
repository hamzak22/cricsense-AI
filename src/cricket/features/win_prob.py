"""Features for live win probability in a chase (2nd innings).

The key design rule: ONE function, `chase_features`, computes the features both for
training (thousands of balls at once, as arrays) and for the API (one match state,
as plain numbers). If training and serving used separate code, a small difference
between them ("training-serving skew") would silently corrupt predictions.
"""

import numpy as np
import pandas as pd

from cricket.config import BALLS_PER_INNINGS, VENUE_ALIASES

NUM_FEATURES = ["target_runs", "runs_needed", "balls_left", "wickets_left",
                "current_rr", "required_rr", "rr_gap", "runs_per_wicket"]
CAT_FEATURES = ["venue"]
LABEL = "chase_won"
MAX_RRR = 36.0  # cap on run rates: 36 per over = a six off every ball


def chase_features(target_runs, score, wickets_fallen, balls_bowled, venue) -> pd.DataFrame:
    """Describe the state of a chase *after* a ball has been bowled.

    Every argument may be a single number/string (API) or an array/Series (training).
    Returns a DataFrame with NUM_FEATURES + CAT_FEATURES columns, one row per state.

    target_runs    runs the chasing team needs to win (1st-innings total + 1)
    score          runs the chasing team has so far
    wickets_fallen wickets lost so far (0-10)
    balls_bowled   legal balls bowled so far (wides/no-balls do not count)
    venue          ground name
    """
    # np.atleast_1d turns a scalar into a 1-element array, so the same maths works
    # for one state or for thousands of states.
    # np.broadcast_arrays then lets single values mix with arrays, e.g. one score
    # with wickets_fallen=[0, 1, ..., 9] gives 10 rows (handy for "what if" charts).
    t, s, w, b = np.broadcast_arrays(
        *(np.atleast_1d(np.asarray(x, dtype=float))
          for x in (target_runs, score, wickets_fallen, balls_bowled)))

    balls_left = np.maximum(BALLS_PER_INNINGS - b, 0)   # never negative
    runs_needed = t - s
    current_rr = s * 6 / np.maximum(b, 1)               # runs per over; avoid /0 on ball 0
    # Required run rate. With no balls left it is undefined, so use the cap instead.
    required_rr = np.where(balls_left > 0, runs_needed * 6 / np.maximum(balls_left, 1), MAX_RRR)
    required_rr = np.clip(required_rr, -MAX_RRR, MAX_RRR)
    wickets_left = 10 - w
    # Runs still needed per wicket in hand. Added after a behavioural check found the
    # model gave 7, 8 and 9 wickets down the same P(win): `wickets_left` on its own
    # is a weak signal because late-wicket states are rare in the data. This feature
    # combines it with the size of the job, so "25 needed with 1 wicket" (25 per
    # wicket) looks very different from "25 needed with 3 wickets" (~8 per wicket).
    # max(..., 1) avoids division by zero; 10-down states never reach the model
    # (see cricket.models.predict).
    runs_per_wicket = runs_needed / np.maximum(wickets_left, 1)

    # Map renamed grounds to one canonical name (same rule the parser uses), so the
    # API gives the same answer for "National Stadium, Karachi" and its new name.
    v = np.atleast_1d(np.asarray(venue, dtype=object))
    v = np.array([VENUE_ALIASES.get(x, x) for x in v], dtype=object)

    return pd.DataFrame({
        "target_runs": t,
        "runs_needed": runs_needed,
        "balls_left": balls_left,
        "wickets_left": wickets_left,
        "current_rr": current_rr,
        "required_rr": required_rr,
        # Positive gap = scoring faster than needed = good for the chasing team.
        "rr_gap": current_rr - required_rr,
        "runs_per_wicket": runs_per_wicket,
        # A single venue string is repeated to match the number of rows.
        "venue": np.broadcast_to(v, t.shape),
    })


def build_win_prob_dataset(deliveries: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """One row per ball of every clean chase, with the label `chase_won`.

    Columns: match_id, date, NUM_FEATURES, venue, chase_won.
    """
    # Only "clean" matches: a full result with no D/L target change, tie or no-result.
    # In those other matches the target or the label is not what the balls suggest.
    m = matches.loc[matches.is_clean, ["match_id", "date", "venue", "winner"]]

    d = (deliveries[deliveries.innings == 2]
         .merge(m, on="match_id", how="inner")
         # stable sort keeps the original order of balls that share a position
         .sort_values(["match_id", "over", "ball_in_over"], kind="stable")
         .reset_index(drop=True))

    # Running totals within each match give the score and wickets after every ball.
    g = d.groupby("match_id")
    feats = chase_features(
        target_runs=d.target_runs,
        score=g.runs_total.cumsum(),
        wickets_fallen=g.n_wickets.cumsum(),
        balls_bowled=d.legal_balls_so_far,
        venue=d.venue,
    )

    out = pd.concat([d[["match_id", "date"]], feats], axis=1)
    # Label: did the team batting second (the chasing team) win the match?
    out[LABEL] = (d.batting_team == d.winner).astype(int).to_numpy()

    # Drop "terminal" states where the result is already decided (target reached,
    # all out, or no balls left). They are trivially easy and would inflate metrics.
    live = (out.runs_needed > 0) & (out.wickets_left > 0) & (out.balls_left > 0)
    return out[live].reset_index(drop=True)
