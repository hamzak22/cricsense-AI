"""Train the live win-probability model (experiments WP1-WP5).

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
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from cricket.config import RANDOM_STATE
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

# Feature set for the tuned tree models (WP4, WP5): everything except `target_runs`
# and `venue`.
# Why: `target_runs` is the same on every ball of a match and almost unique to it
# (each target value covers only ~2.4 training matches). A deep tree uses it like a
# match ID and memorises who won that match instead of learning how chases work.
# WP3 keeps it on purpose to show the problem (train AUC ~0.999, valid ~0.83).
# The information still reaches the model through runs_needed and required_rr.
TREE_FEATURES = [f for f in NUM_FEATURES if f != "target_runs"]

# Monotone constraints for WP5, one per TREE_FEATURES column, in the same order:
#   +1 = P(win) may only go UP as the feature grows, -1 = only DOWN, 0 = no rule.
#   runs_needed -1, balls_left +1, wickets_left +1, current_rr 0, required_rr -1, rr_gap +1,
#   runs_per_wicket -1
MONOTONE = [-1, +1, +1, 0, -1, +1, -1]
assert len(MONOTONE) == len(TREE_FEATURES)

# Regularised LightGBM settings shared by WP4 and WP5:
#   num_leaves=7            small trees, so each tree learns only simple rules
#   min_child_samples=2000  each leaf must cover ~2000 balls (~17 matches' worth),
#                           so a leaf cannot describe one single match
#   learning_rate + n_estimators: many small, cautious steps
REGULARISED = dict(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=2000)


def _lgbm(**kw) -> LGBMClassifier:
    """LightGBM with a fixed seed (reproducible) and its console chatter switched off."""
    return LGBMClassifier(random_state=RANDOM_STATE, verbose=-1, **kw)


# name -> (feature columns, function that builds a fresh, unfitted model).
# Each model is a Pipeline: preprocessing ("pre") followed by the classifier ("clf"),
# so the API can pass raw features and the pipeline handles scaling/encoding itself.
CANDIDATES = {
    # WP1: the simplest sensible baseline.
    "logreg_core": (CORE, lambda: Pipeline([
        ("pre", make_preprocessor(CORE, [])),
        ("clf", LogisticRegression(max_iter=1000))])),
    # WP2: does feature engineering (run rates, venue) help a linear model?
    "logreg_full": (ALL, lambda: Pipeline([
        ("pre", make_preprocessor(NUM_FEATURES, CAT_FEATURES)),
        ("clf", LogisticRegression(max_iter=2000, C=1.0))])),
    # WP3: gradient-boosted trees with default settings, can learn interactions
    # (e.g. 30 needed is easy with 8 wickets left, hard with 1).
    "lgbm_default": (ALL, lambda: Pipeline([
        ("pre", make_preprocessor(NUM_FEATURES, CAT_FEATURES, scale=False)),
        ("clf", _lgbm())])),
    # WP4: fight the overfitting seen in WP3: drop the match-identifying features
    # and use small, heavily constrained trees (see REGULARISED above).
    "lgbm_regularised": (TREE_FEATURES, lambda: Pipeline([
        ("pre", make_preprocessor(TREE_FEATURES, [], scale=False)),
        ("clf", _lgbm(**REGULARISED))])),
    # WP5: WP4 + monotone constraints, so the model always behaves
    # "cricket-logically" (e.g. more runs needed never raises P(win)).
    "lgbm_monotone": (TREE_FEATURES, lambda: Pipeline([
        ("pre", make_preprocessor(TREE_FEATURES, [], scale=False)),
        ("clf", _lgbm(**REGULARISED, monotone_constraints=MONOTONE))])),
}


def train_win_prob(deliveries: pd.DataFrame, matches: pd.DataFrame) -> dict:
    """Run WP1-WP5, select on validation, refit, test once. Returns the standard bundle dict."""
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
        "primary_metric": ("roc_auc", True),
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
