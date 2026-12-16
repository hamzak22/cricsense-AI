"""Train the live win-probability model (experiments WP1-WP3, all logistic regression).

Why logistic regression:
  * The product is a probability shown on screen, so calibration matters most.
    Logistic regression is fitted by minimising log loss, so its probabilities are
    well calibrated by construction.
  * It is monotone in every feature: each one can push P(win) in one direction only,
    the sign of its weight (e.g. `runs_per_wicket` < 0: a bigger job per wicket
    always lowers P(win)). No extra constraints are needed.
  * It is easy to explain: each standardised coefficient says how strongly a feature
    moves the log-odds of the chasing team winning.

Protocol (the same for every supervised task):
  1. Build the dataset and split it by season: train <= 2024, valid 2025, test 2026.
  2. Fit every candidate on train and score it on train and valid (logged to CSV).
  3. Pick the candidate with the lowest *validation* log loss.
  4. Refit that candidate on train + valid and score it on test exactly once.
The test season is never used to make a decision, so its score is an honest
estimate of how the model will do on a new season.

Run it:  python -m cricket.models.train_win_prob
"""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from cricket.evaluation.metrics import classification_metrics, prefixed
from cricket.evaluation.tracking import log_experiment
from cricket.features.common import load_tables, time_split
from cricket.features.win_prob import (
    CAT_FEATURES,
    LABEL,
    NUM_FEATURES,
    build_win_prob_dataset,
)
from cricket.logging_utils import get_logger
from cricket.models.common import make_preprocessor

log = get_logger(__name__)

CORE = ["runs_needed", "balls_left", "wickets_left"]  # the three facts any fan looks at
ALL = NUM_FEATURES + CAT_FEATURES


def _logreg(num: list[str], cat: list[str]) -> Pipeline:
    """Standardise -> logistic regression.

    Scaling matters here: the L2 penalty (C=1.0) treats every weight alike, so the
    features must be on the same scale for the penalty to be fair. It also makes the
    coefficients comparable, which is how the notebook reads feature importance.
    """
    return Pipeline([("pre", make_preprocessor(num, cat)),
                     ("clf", LogisticRegression(max_iter=3000, C=1.0))])


# name -> (feature columns, function that builds a fresh, unfitted model).
# Each model is a Pipeline: preprocessing ("pre") followed by the classifier ("clf"),
# so the API can pass raw features and the pipeline handles scaling/encoding itself.
CANDIDATES = {
    # WP1: the simplest sensible baseline: runs needed, balls left, wickets left.
    "logreg_core": (CORE, lambda: _logreg(CORE, [])),
    # WP2: + the engineered chase features (run rates, rate gap, runs per wicket).
    # `runs_per_wicket` ties the wickets to the size of the job, so late wickets
    # cost more than early ones (see the notebook, section 6).
    "logreg_chase": (NUM_FEATURES, lambda: _logreg(NUM_FEATURES, [])),
    # WP3: + venue (one-hot). Tests whether the ground adds signal or just noise.
    "logreg_venue": (ALL, lambda: _logreg(NUM_FEATURES, CAT_FEATURES)),
}


def train_win_prob(deliveries: pd.DataFrame, matches: pd.DataFrame) -> dict:
    """Run WP1-WP3, select on validation, refit, test once. Returns the standard bundle dict."""
    df = build_win_prob_dataset(deliveries, matches)
    train, valid, test = time_split(df)
    log.info("win_prob rows: train=%d valid=%d test=%d", len(train), len(valid), len(test))

    scores: dict[str, float] = {}     # validation log loss per candidate (used to choose)
    rows: list[dict] = []             # full metrics per candidate (for the results table)
    for name, (feats, make) in CANDIDATES.items():
        model = make().fit(train[feats], train[LABEL])
        # predict_proba returns [P(lose), P(win)] per row; column 1 is P(win).
        m_tr = classification_metrics(train[LABEL], model.predict_proba(train[feats])[:, 1])
        m_va = classification_metrics(valid[LABEL], model.predict_proba(valid[feats])[:, 1])
        metrics = {**prefixed(m_tr, "train_"), **prefixed(m_va, "valid_")}
        log_experiment("win_prob", name, params=model.named_steps["clf"].get_params(),
                       metrics=metrics)
        # Select by log loss: the product is a probability, so we reward
        # well-calibrated probabilities, not just the right side of 50%.
        scores[name] = m_va["log_loss"]
        rows.append({"model": name, **metrics})

    best = min(scores, key=scores.get)
    log.info("win_prob best on validation: %s (log loss %.4f)", best, scores[best])

    # Refit the winner on train + valid (more data, including the most recent
    # season), then evaluate on the untouched test season once.
    feats, make = CANDIDATES[best]
    train_full = pd.concat([train, valid])
    final = make().fit(train_full[feats], train_full[LABEL])
    test_metrics = classification_metrics(test[LABEL], final.predict_proba(test[feats])[:, 1])
    log.info("win_prob test metrics: %s", {k: round(v, 4) for k, v in test_metrics.items()})

    return {
        "task": "win_prob",
        "model": final,
        "model_name": best,
        "features": feats,
        "venues": sorted(df.venue.dropna().unique().tolist()),   # API: flag unseen grounds
        "metrics": test_metrics,
        # Promote on log loss, the same metric the candidates are selected on:
        # the product is a probability, so calibration is what matters.
        "primary_metric": ("log_loss", False),
        # Extras used by the DeepChecks gate and the notebook (not saved with the model).
        "train_df": train_full,
        "test_df": test,
        "label": LABEL,
        "experiments": pd.DataFrame(rows).set_index("model"),
    }


def main() -> None:
    matches, deliveries, _ = load_tables()
    result = train_win_prob(deliveries, matches)
    print(result["experiments"].round(4).to_string())
    print(f"\nChosen: {result['model_name']}  test: {result['metrics']}")


if __name__ == "__main__":
    main()
