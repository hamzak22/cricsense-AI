"""Ball-level transactions for association-rule mining, plus raw head-to-head stats.

Each ball a batter faced is one transaction ("basket") with exactly one item from
each of four groups:
    {phase=death, bat_role=Lower-order Finisher, bowl_role=Strike Pacer, outcome=six}

Why roles and not players? The median batter-bowler pair has met for only ~5 balls,
so any rule about one pair has tiny support and a noisy confidence. Pooling players
into roles gives each context thousands of balls.
"""

import numpy as np
import pandas as pd

GROUPS = ["phase", "bat_role", "bowl_role", "outcome"]
OUTCOMES = ["wicket", "six", "four", "runs_1_3", "dot", "extra"]
UNCLASSIFIED = "Unclassified"   # players below the 120-ball threshold have no role
H2H_MIN_BALLS = 20


def ball_outcome(d: pd.DataFrame) -> np.ndarray:
    """One outcome per ball, first match wins: a bowler's wicket beats any runs on
    that ball. "extra" = no dot and no runs off the bat (byes, leg-byes, no-balls);
    a run out falls through to whatever was scored."""
    conds = [d.is_bowler_wicket, d.runs_batter.eq(6), d.runs_batter.eq(4),
             d.runs_batter.between(1, 3), d.runs_total.eq(0) & d.is_legal]
    return np.select(conds, OUTCOMES[:-1], default="extra")


def build_transactions(d: pd.DataFrame, roles: pd.DataFrame) -> pd.DataFrame:
    """One row per ball faced (wides excluded), with role names instead of players."""
    bat = roles.dropna(subset=["bat_role"]).set_index("player_id").bat_role
    bowl = roles.dropna(subset=["bowl_role"]).set_index("player_id").bowl_role
    faced = d[d.wides == 0]
    return pd.DataFrame({
        "phase": faced.phase.to_numpy(),
        "bat_role": faced.batter_id.map(bat).fillna(UNCLASSIFIED).to_numpy(),
        "bowl_role": faced.bowler_id.map(bowl).fillna(UNCLASSIFIED).to_numpy(),
        "outcome": ball_outcome(faced),
    })


def player_transactions(d: pd.DataFrame) -> pd.DataFrame:
    """The same baskets with named players instead of roles (experiment AR4)."""
    faced = d[d.wides == 0]
    return pd.DataFrame({
        "phase": faced.phase.to_numpy(),
        "batter": faced.batter.to_numpy(),
        "bowler": faced.bowler.to_numpy(),
        "outcome": ball_outcome(faced),
    })


def to_onehot(t: pd.DataFrame) -> pd.DataFrame:
    """Boolean item matrix: one column per "group=value" item."""
    return pd.get_dummies(t, prefix=list(t.columns), prefix_sep="=").astype(bool)


def head_to_head(d: pd.DataFrame, min_balls: int = H2H_MIN_BALLS) -> pd.DataFrame:
    """Raw batter-vs-bowler stats, kept only where the sample is big enough."""
    f = d[d.wides == 0].assign(
        out=lambda x: x.is_bowler_wicket & x.player_out_id.eq(x.batter_id),
        dot=lambda x: x.runs_batter.eq(0),
        boundary=lambda x: x.runs_batter.isin([4, 6]))
    h = f.groupby(["batter_id", "bowler_id"]).agg(
        batter=("batter", "last"), bowler=("bowler", "last"), balls=("runs_batter", "size"),
        runs=("runs_batter", "sum"), dismissals=("out", "sum"), dots=("dot", "sum"),
        boundaries=("boundary", "sum")).reset_index()
    h["strike_rate"] = 100 * h.runs / h.balls
    return h[h.balls >= min_balls].sort_values("balls", ascending=False).reset_index(drop=True)


# Query helper used at serving time (/matchups/rules). Lives here, not in
# models/train_association.py, so the API doesn't import mlxtend (training-only).
def filter_rules(rules: pd.DataFrame, phase: str | None = None, bat_role: str | None = None,
                 bowl_role: str | None = None, outcome: str | None = None,
                 limit: int | None = 10, sort_by: str = "lift") -> pd.DataFrame:
    """Rules whose context contains every given item (the API's /matchups/rules query).

    sort_by="lift_vs_phase" ranks by what the roles add beyond the phase."""
    keep = pd.Series(True, index=rules.index)
    for group, value in (("phase", phase), ("bat_role", bat_role), ("bowl_role", bowl_role)):
        if value is not None:
            keep &= rules.antecedents.apply(lambda a, it=f"{group}={value}": it in a)
    if outcome is not None:
        keep &= rules.consequents.apply(lambda c, it=f"outcome={outcome}": it in c)
    out = rules[keep].sort_values([sort_by, "support"], ascending=False)
    return out.head(limit) if limit else out
