"""Train the projected 1st-innings final-score model (experiments FS0-FS7, plus an 80% range).

Same protocol as win probability, plus a behavioural gate:
  1. Build checkpoints (end of overs 5-19) and split by season: train <= 2024,
     valid 2025, test 2026.
  2. Fit every candidate on train, score on train and valid (logged to CSV).
  3. Run the *wicket gate* on every candidate (synthetic states, no real data):
     from 5 to 9 down, every extra wicket must lower the projection.
  4. Among the candidates that pass, pick the lowest *validation* MAE.
  5. Refit the winner on train + valid and score the test season once.
  6. Build the 80% range from the winner's *validation* errors (split conformal),
     and check its coverage on the test season.

Two ways to frame the target (the `target` argument of `ScoreModel`):
  "total"      predict the final total directly (the roadmap's FS1-FS4).
  "remaining"  predict the run rate of the overs still to come, then
               final = runs + rate x overs_left. The model only has to learn how
               the *rest* of the innings will go; the runs already scored are
               exact, never re-estimated. Clipping the rate at 0 guarantees the
               projection never falls below the current score.

Run it:  python -m cricket.models.train_score
"""

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.linear_model import LinearRegression, Ridge

from cricket.config import RANDOM_STATE
from cricket.evaluation.metrics import prefixed, regression_metrics
from cricket.evaluation.tracking import log_experiment
from cricket.features.common import load_tables, time_split
from cricket.features.score import (
    CAT_FEATURES,
    NUM_FEATURES,
    TARGET,
    TOTAL_OVERS,
    build_score_dataset,
    heuristic_projection,
    score_features,
)
from cricket.logging_utils import get_logger
from cricket.models.common import make_preprocessor

log = get_logger(__name__)

# `year` is left out of most candidates: a tree cannot extrapolate, so it treats a
# new season (2026) exactly like the last one it saw. FS2 (linear, can extrapolate a
# trend) and FS4 (the roadmap's "LightGBM + year") test it explicitly.
BASE = [f for f in NUM_FEATURES if f != "year"]

# Regularised LightGBM settings (FS4-FS6): small trees, leaves covering >= 200
# checkpoints (~13 innings), row and column subsampling, L2 penalty.
REGULARISED = dict(n_estimators=400, learning_rate=0.03, num_leaves=7, min_child_samples=200,
                   subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0)

# Monotone constraints for FS6/FS7, by feature name (+1 = projection may only rise
# as the feature grows, -1 = only fall). Unlisted features (and venue) are free.
MONOTONE = {"wickets": -1, "wkts_last3": -1, "current_rr": +1, "overs_per_wicket": -1}

# FS7: linear leaves. Each leaf fits a small linear model instead of a constant,
# so the model can *extrapolate* into the rare late-wicket states instead of
# copying the nearest leaf (which made 7, 8 and 9 down project the same total).
# linear_lambda is an L2 penalty on those leaf coefficients.
LINEAR_TREE = dict(linear_tree=True, linear_lambda=1.0)

# Wicket gate: at these checkpoints (scoring 8 an over), each wicket from GATE_FROM
# down to 9 down must cost at least GATE_MIN_DROP runs of projection.
GATE_OVERS = range(6, 17)
GATE_FROM = 5
GATE_MIN_DROP = 1.0

RIDGE_ALPHAS = [0.1, 1.0, 10.0, 100.0, 1000.0]
INTERVAL = (0.1, 0.9)   # 80% prediction range: 10th to 90th percentile of the error


class ScoreModel(BaseEstimator, RegressorMixin):
    """Preprocessing + regressor + target framing in one sklearn estimator.

    `fit(X, final_total)` and `predict(X) -> final_total` whatever the framing, so
    the API, the tests and the notebook never need to know how it was trained.
    """

    def __init__(self, num, cat, estimator, scale=True, target="total", monotone=None):
        self.num = num
        self.cat = cat
        self.estimator = estimator
        self.scale = scale
        self.target = target
        self.monotone = monotone

    @property
    def features(self) -> list[str]:
        return list(self.num) + list(self.cat)

    def _overs_left(self, X):
        return (TOTAL_OVERS - X["overs_done"]).to_numpy(dtype=float)

    def fit(self, X, y):
        self.pre_ = make_preprocessor(self.num, self.cat, scale=self.scale).fit(X)
        Z = self.pre_.transform(X)
        self.estimator_ = clone(self.estimator)
        if self.monotone:
            # One constraint per *transformed* column ("num__wickets", "cat__venue_X").
            names = [n.split("__", 1)[1] for n in self.pre_.get_feature_names_out()]
            self.estimator_.set_params(
                monotone_constraints=[self.monotone.get(n, 0) for n in names])
        y = np.asarray(y, dtype=float)
        if self.target == "remaining":
            y = (y - X["runs"].to_numpy(dtype=float)) / self._overs_left(X)
        self.estimator_.fit(Z, y)
        return self

    def predict(self, X):
        raw = self.estimator_.predict(self.pre_.transform(X))
        if self.target == "remaining":
            return X["runs"].to_numpy(dtype=float) + np.maximum(raw, 0) * self._overs_left(X)
        return raw


def _lgbm(**kw) -> LGBMRegressor:
    return LGBMRegressor(random_state=RANDOM_STATE, verbose=-1, **kw)


# name -> function that builds a fresh, unfitted ScoreModel.
CANDIDATES = {
    # FS1: interpretable linear baseline on the match state + venue.
    "linear": lambda: ScoreModel(BASE, CAT_FEATURES, LinearRegression()),
    # FS2: L2-regularised linear model, + year (a linear model *can* follow a trend).
    # Alpha is tuned on validation in `_tune_ridge` and patched in.
    "ridge_year": lambda: ScoreModel(NUM_FEATURES, CAT_FEATURES, Ridge(alpha=1.0)),
    # FS3: gradient-boosted trees, default settings (non-linear interactions).
    "lgbm_default": lambda: ScoreModel(BASE, CAT_FEATURES, _lgbm(), scale=False),
    # FS4: roadmap version: regularised trees + year, aimed at scoring inflation.
    "lgbm_regularised_year": lambda: ScoreModel(NUM_FEATURES, CAT_FEATURES,
                                                _lgbm(**REGULARISED), scale=False),
    # FS5: regularised trees, predicting the rate of the remaining overs.
    "lgbm_remaining": lambda: ScoreModel(BASE, CAT_FEATURES, _lgbm(**REGULARISED),
                                         scale=False, target="remaining"),
    # FS6: FS5 + monotone constraints (never *rises* with a wicket).
    "lgbm_remaining_monotone": lambda: ScoreModel(BASE, CAT_FEATURES, _lgbm(**REGULARISED),
                                                  scale=False, target="remaining",
                                                  monotone=MONOTONE),
    # FS7: FS6 with linear leaves (keeps *falling* with each late wicket).
    "lgbm_linear_tree": lambda: ScoreModel(BASE, CAT_FEATURES,
                                           _lgbm(**REGULARISED, **LINEAR_TREE),
                                           scale=False, target="remaining",
                                           monotone=MONOTONE),
}


def wicket_gate(model, year: int, venue: str = "Gaddafi Stadium, Lahore") -> bool:
    """Behavioural check run before selection (made-up states only, no real data).

    At every checkpoint in GATE_OVERS, scoring 8 an over, the projection for
    5, 6, 7, 8 and 9 down must fall by at least GATE_MIN_DROP runs per wicket.
    A candidate that fails gives the same answer for clearly different states,
    which aggregate metrics can't see (late-wicket states are rare).
    """
    for overs in GATE_OVERS:
        wkts = np.arange(GATE_FROM, 10)
        x = score_features(overs, 8 * overs, wkts, 24, 1, venue, year)
        proj = np.maximum(model.predict(x), 8 * overs)   # same floor as serving
        if (np.diff(proj) > -GATE_MIN_DROP).any():
            return False
    return True


def _tune_ridge(train: pd.DataFrame, valid: pd.DataFrame) -> float:
    """Pick Ridge's alpha by validation MAE (the test season is never looked at)."""
    maes = {}
    for a in RIDGE_ALPHAS:
        m = ScoreModel(NUM_FEATURES, CAT_FEATURES, Ridge(alpha=a)).fit(train, train[TARGET])
        maes[a] = regression_metrics(valid[TARGET], m.predict(valid))["mae"]
    return min(maes, key=maes.get)


class ConformalInterval:
    """80% range around the point projection, calibrated on out-of-sample errors.

    Split conformal prediction: the point model is fitted on train only, and its
    errors (actual - predicted) are measured on the validation season, which it
    never saw. The 10th and 90th percentiles of those errors are added to every new
    projection.

    Errors are first divided by sqrt(overs left): the remaining runs behave roughly
    like a sum of independent overs, whose spread grows with the square root of
    their number. So the range is wide after 5 overs and shrinks to zero at 20.

    Why not quantile regression? It was tried first (LightGBM quantile loss), but
    LightGBM can't put monotone constraints on quantile models: the upper bound for
    85/6 came out almost as high as for 85/2. This range moves with the point
    projection, so it inherits the point model's cricket-logical behaviour.
    """

    def __init__(self, quantiles=INTERVAL):
        self.quantiles = quantiles

    @staticmethod
    def _scale(X) -> np.ndarray:
        return np.sqrt((TOTAL_OVERS - X["overs_done"]).to_numpy(dtype=float))

    def fit(self, X, y, predicted):
        z = (np.asarray(y, dtype=float) - np.asarray(predicted, dtype=float)) / self._scale(X)
        self.lo_, self.hi_ = (float(q) for q in np.quantile(z, self.quantiles))
        return self

    def bounds(self, X, predicted) -> tuple[np.ndarray, np.ndarray]:
        """(low, high) for each row, always with low <= predicted <= high."""
        p = np.asarray(predicted, dtype=float)
        s = self._scale(X)
        return np.minimum(p + self.lo_ * s, p), np.maximum(p + self.hi_ * s, p)


def interval_coverage(y, lo, hi) -> dict:
    """Share of actual totals inside [lo, hi] (should be near 0.80) and the mean width."""
    y = np.asarray(y)
    return {"coverage": float(np.mean((y >= lo) & (y <= hi))),
            "width": float(np.mean(np.asarray(hi) - np.asarray(lo)))}


def train_score(deliveries: pd.DataFrame, matches: pd.DataFrame) -> dict:
    """Run FS0-FS7, gate, select on validation MAE, refit, test once. Returns the bundle dict."""
    df = build_score_dataset(deliveries, matches)
    train, valid, test = time_split(df)
    log.info("final_score rows: train=%d valid=%d test=%d", len(train), len(valid), len(test))

    rows: list[dict] = []

    # FS0: the heuristic has nothing to fit, but is scored the same way.
    m_tr = regression_metrics(train[TARGET], heuristic_projection(train))
    m_va = regression_metrics(valid[TARGET], heuristic_projection(valid))
    metrics = {**prefixed(m_tr, "train_"), **prefixed(m_va, "valid_")}
    log_experiment("final_score", "heuristic", params={}, metrics=metrics)
    rows.append({"model": "heuristic", **metrics})

    alpha = _tune_ridge(train, valid)
    log.info("ridge alpha chosen on validation: %s", alpha)
    makers = {**CANDIDATES,
              "ridge_year": lambda: ScoreModel(NUM_FEATURES, CAT_FEATURES, Ridge(alpha=alpha))}

    gate_year = int(train.date.dt.year.max())
    scores: dict[str, float] = {}     # validation MAE of the candidates that pass the gate
    fitted: dict[str, ScoreModel] = {}
    for name, make in makers.items():
        model = fitted[name] = make().fit(train, train[TARGET])
        m_tr = regression_metrics(train[TARGET], model.predict(train))
        m_va = regression_metrics(valid[TARGET], model.predict(valid))
        passed = wicket_gate(model, gate_year)
        metrics = {**prefixed(m_tr, "train_"), **prefixed(m_va, "valid_"),
                   "wicket_gate": float(passed)}
        log_experiment("final_score", name,
                       params={"target": model.target, **model.estimator.get_params()},
                       metrics=metrics)
        if passed:
            scores[name] = m_va["mae"]
        rows.append({"model": name, **metrics})

    if not scores:
        raise RuntimeError("no final-score candidate passed the wicket gate")
    best = min(scores, key=scores.get)
    log.info("final_score best on validation (of %d passing the wicket gate): %s (MAE %.2f)",
             len(scores), best, scores[best])

    train_full = pd.concat([train, valid])
    final = makers[best]().fit(train_full, train_full[TARGET])
    test_metrics = regression_metrics(test[TARGET], final.predict(test))
    heuristic_test = regression_metrics(test[TARGET], heuristic_projection(test))
    log.info("final_score test: %s (heuristic MAE %.2f)",
             {k: round(v, 3) for k, v in test_metrics.items()}, heuristic_test["mae"])

    # Calibrate the range on the winner's validation errors (fitted on train only).
    interval = ConformalInterval().fit(valid, valid[TARGET], fitted[best].predict(valid))
    lo, hi = interval.bounds(test, final.predict(test))
    cov = interval_coverage(test[TARGET], lo, hi)
    log.info("80%% range on test: coverage %.3f, mean width %.1f runs",
             cov["coverage"], cov["width"])

    return {
        "task": "final_score",
        "model": final,
        "model_name": best,
        "features": final.features,
        "venues": sorted(df.venue.dropna().unique().tolist()),   # API: flag unseen grounds
        "metrics": {**test_metrics, "heuristic_mae": heuristic_test["mae"],
                    "interval_coverage": cov["coverage"], "interval_width": cov["width"]},
        "primary_metric": ("mae", False),
        "interval": interval,
        "ridge_alpha": alpha,
        # Extras for the DeepChecks gate and the notebook (not saved with the model).
        "train_df": train_full,
        "test_df": test,
        "label": TARGET,
        "experiments": pd.DataFrame(rows).set_index("model"),
    }


def main() -> None:
    matches, deliveries, _ = load_tables()
    result = train_score(deliveries, matches)
    print(result["experiments"].round(3).to_string())
    print(f"\nChosen: {result['model_name']}  test: "
          f"{ {k: round(v, 3) for k, v in result['metrics'].items()} }")


if __name__ == "__main__":
    main()
