"""Prediction entry points shared by the notebook and (from Day 8) the API.

The models only ever saw *live* match states in training. This module checks the
input and answers the states that are already decided with a rule, so they never
reach the model. (A tree model asked about a state it never saw just copies the
nearest one it did see: "10 down" would be treated like "9 down".)
"""

from cricket.config import BALLS_PER_INNINGS
from cricket.features.win_prob import chase_features


def validate_chase_state(target_runs, score, wickets_fallen, balls_bowled) -> None:
    """Reject impossible inputs with a clear message (the API turns this into a 422)."""
    if target_runs < 1:
        raise ValueError("target_runs must be at least 1")
    if score < 0:
        raise ValueError("score cannot be negative")
    if not 0 <= wickets_fallen <= 10:
        raise ValueError("wickets_fallen must be between 0 and 10")
    if not 0 <= balls_bowled <= BALLS_PER_INNINGS:
        raise ValueError(f"balls_bowled must be between 0 and {BALLS_PER_INNINGS}")


def decided_outcome(target_runs, score, wickets_fallen, balls_bowled) -> float | None:
    """P(chasing team wins) when the result is already settled, else None.

    1.0  target reached
    0.0  all out, or the overs are used up, short of the target
    0.5  overs used up with scores level (a tie: a super over decides it)
    """
    if score >= target_runs:
        return 1.0
    if wickets_fallen >= 10:
        return 0.0
    if balls_bowled >= BALLS_PER_INNINGS:
        return 0.5 if score == target_runs - 1 else 0.0
    return None  # still live: ask the model


def predict_win_prob(model, features: list[str], target_runs: int, score: int,
                     wickets_fallen: int, balls_bowled: int, venue: str) -> float:
    """P(chasing team wins) for one match state: rule if decided, model otherwise."""
    validate_chase_state(target_runs, score, wickets_fallen, balls_bowled)
    settled = decided_outcome(target_runs, score, wickets_fallen, balls_bowled)
    if settled is not None:
        return settled
    x = chase_features(target_runs, score, wickets_fallen, balls_bowled, venue)[features]
    return float(model.predict_proba(x)[0, 1])  # column 1 = P(win)
