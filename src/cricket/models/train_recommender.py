"""Train the Fantasy XI recommender (experiments RS1-RS4) and build its serving bundle.

Type: a content-based, pointwise learning-to-rank recommender with a knowledge-based
constraint layer. "Pointwise" = predict each player's fantasy points with a
regressor, then sort. It is not collaborative filtering: there are no users and no
user-item ratings, only an objective outcome (points scored).

Candidates (each one is a "scorer" that gives every player a number to rank by):
  RS1 form5        rank by the mean of the last 5 matches (what most fantasy players do)
  RS2 career_mean  rank by the career average
  RS3 ridge        Ridge regression (L2-regularised linear) on all features
  RS4 lgbm         LightGBM regressor (gradient-boosted trees) on all features

Protocol (same as the other tasks):
  1. Fantasy points for every player in every XI; features from past matches only.
  2. Time split: train <= 2024, valid 2025, test 2026. Ridge's alpha is tuned on
     the validation RMSE.
  3. Score every candidate on validation with ranking metrics, per match then averaged:
       precision@11, NDCG@11, points captured (our top 11 / true top 11), and
       xi_captured: the full product, i.e. the constrained XI with captain (2x) and
       vice-captain (1.5x), divided by the same rules applied to the true points.
  4. Keep the highest validation `points_captured`, refit on train + valid, test once.
  5. Build the serving snapshot (features as of the last match) from every season.

Run it:  python -m cricket.models.train_recommender
"""

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import Ridge
from sklearn.metrics import ndcg_score
from sklearn.pipeline import Pipeline

from cricket.config import PROCESSED_DIR, RANDOM_STATE, VALID_START
from cricket.evaluation.metrics import prefixed, regression_metrics
from cricket.evaluation.tracking import log_experiment
from cricket.features.common import load_tables, time_split
from cricket.features.fantasy import (
    FEATURES_CAT,
    FEATURES_NUM,
    NO_ROLE,
    TARGET,
    add_roles,
    build_recommender_dataset,
    fantasy_points,
)
from cricket.logging_utils import get_logger
from cricket.models.common import make_preprocessor
from cricket.models.selection import select_xi, xi_points

log = get_logger(__name__)

K = 11
FEATURES = FEATURES_NUM + FEATURES_CAT
RIDGE_ALPHAS = [0.1, 1.0, 10.0, 100.0, 1000.0]
LGBM_PARAMS = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=50,
                   subsample=0.8, subsample_freq=1, colsample_bytree=0.8)
N_EXAMPLES = 5


class ColumnScorer(BaseEstimator, RegressorMixin):
    """A baseline that "predicts" one existing feature (e.g. form5). Nothing to learn.

    Giving the baselines the same fit/predict interface as the models means the
    evaluation, the selection and the API treat all four candidates the same way.
    """

    def __init__(self, column: str):
        self.column = column

    def fit(self, X, y=None):
        return self

    def predict(self, X):
        return X[self.column].to_numpy(dtype=float)


def ridge(alpha: float = 1.0) -> Pipeline:
    # Ridge needs scaled features: the L2 penalty treats all weights alike, so the
    # features must be on the same scale. Roles are one-hot encoded.
    return Pipeline([("pre", make_preprocessor(FEATURES_NUM, FEATURES_CAT, scale=True)),
                     ("reg", Ridge(alpha=alpha))])


def lgbm() -> Pipeline:
    # Trees split on thresholds, so scaling changes nothing.
    return Pipeline([("pre", make_preprocessor(FEATURES_NUM, FEATURES_CAT, scale=False)),
                     ("reg", LGBMRegressor(random_state=RANDOM_STATE, verbose=-1,
                                           **LGBM_PARAMS))])


# name -> (experiment id, function building a fresh unfitted scorer)
CANDIDATES = {
    "form5": ("RS1", lambda: ColumnScorer("form5")),
    "career_mean": ("RS2", lambda: ColumnScorer("career_mean")),
    "ridge": ("RS3", ridge),                  # alpha patched in after tuning
    "lgbm": ("RS4", lgbm),
}


# ---------- evaluation ----------

def evaluate_ranking(df: pd.DataFrame, score_col: str, k: int = K) -> dict:
    """Ranking metrics per match (all 22 players are candidates), averaged over matches.

    precision_at_11  share of our top 11 who are in the true top 11
    points_captured  points of our top 11 / points of the true top 11
    ndcg_at_11       gain of each pick discounted by its rank (log2), normalised by
                     the ideal ordering; relevance must be >= 0, so fp is clipped at 0
    """
    rows = []
    for _, g in df.groupby("match_id"):
        if len(g) < k:
            continue
        pred_top = g.nlargest(k, score_col)
        true_top = g.nlargest(k, TARGET)
        rows.append({
            "precision_at_11": len(set(pred_top.player_id) & set(true_top.player_id)) / k,
            "points_captured": pred_top[TARGET].sum() / true_top[TARGET].sum(),
            "ndcg_at_11": ndcg_score([g[TARGET].clip(lower=0).to_numpy()],
                                     [g[score_col].to_numpy()], k=k),
        })
    return pd.DataFrame(rows).mean().to_dict()


def evaluate_xi(df: pd.DataFrame, score_col: str) -> dict:
    """The whole product: constrained XI + captain/VC, against the best XI in hindsight.

    The "best XI" applies the same rules (greedy) to the *true* points, so both XIs
    obey the same constraints. A match where the rules cannot be met is skipped.
    """
    ours, best, skipped = [], [], 0
    for _, g in df.groupby("match_id"):
        recs = g.to_dict("records")
        try:
            ours.append(xi_points(select_xi(recs, score=score_col)))
            best.append(xi_points(select_xi(recs, score=TARGET)))
        except ValueError:
            skipped += 1
    return {"xi_captured": float(np.sum(ours) / np.sum(best)),
            "xi_points": float(np.mean(ours)), "best_xi_points": float(np.mean(best)),
            "xi_skipped": float(skipped)}


def evaluate(model, df: pd.DataFrame) -> dict:
    """Regression + ranking + constrained-XI metrics for one fitted scorer."""
    scored = df.assign(pred=model.predict(df))
    return {**regression_metrics(df[TARGET], scored.pred),
            **evaluate_ranking(scored, "pred"), **evaluate_xi(scored, "pred")}


def _tune_ridge(train: pd.DataFrame, valid: pd.DataFrame) -> float:
    """Pick Ridge's alpha by validation RMSE (the test season is never looked at)."""
    rmse = {a: regression_metrics(valid[TARGET],
                                  ridge(a).fit(train[FEATURES], train[TARGET])
                                          .predict(valid[FEATURES]))["rmse"]
            for a in RIDGE_ALPHAS}
    return min(rmse, key=rmse.get)


# ---------- serving ----------

def build_snapshot(fp: pd.DataFrame, matches: pd.DataFrame, roles: pd.DataFrame) -> dict:
    """Features *as of the last match*, which now counts as history (no shift).

    The API cannot rebuild a player's history on every request, so it reads these.
    """
    m = matches.loc[matches.result != "no result", ["match_id", "date", "venue", "team1", "team2"]]
    df = fp.merge(m, on="match_id").sort_values(["player_id", "date", "match_id"])
    df["opponent"] = np.where(df.team == df.team1, df.team2, df.team1)
    g = df.groupby("player_id")
    snap = pd.DataFrame({
        "name": g.name.last(), "team": g.team.last(), "last_date": g.date.last(),
        "form5": g.fp.apply(lambda s: s.tail(5).mean()),
        "form10": g.fp.apply(lambda s: s.tail(10).mean()),
        "career_mean": g.fp.mean(), "matches_played": g.size(),
    }).reset_index()
    snap = add_roles(snap, roles)
    venue_means = df.groupby(["player_id", "venue"]).fp.mean().to_dict()
    opp_means = df.groupby(["player_id", "opponent"]).fp.mean().to_dict()
    return {"snapshot": snap, "venue_means": venue_means, "opp_means": opp_means}


def candidate_frame(bundle: dict, venue: str, team1: str, team2: str,
                    squad1: list[str], squad2: list[str]) -> pd.DataFrame:
    """One feature row per named player, falling back to the prior for unknown names."""
    snap, prior = bundle["snapshot"], bundle["prior"]
    by_name = snap.drop_duplicates("name", keep="last").set_index("name")
    by_id = snap.set_index("player_id")
    rows = []
    for team, opp, squad in ((team1, team2, squad1), (team2, team1, squad2)):
        for name in squad:
            if name in by_name.index:
                base = by_name.loc[name].to_dict() | {"name": name}
            elif name in by_id.index:                          # a Cricsheet id also works
                base = by_id.loc[name].to_dict() | {"player_id": name}
            else:                                              # cold start: debutant
                base = {"player_id": f"unknown:{name}", "name": name, "form5": prior,
                        "form10": prior, "career_mean": prior, "matches_played": 0,
                        "bat_role": NO_ROLE, "bowl_role": NO_ROLE,
                        "is_batter": False, "is_bowler": False}
            pid = base["player_id"]
            base["venue_mean"] = bundle["venue_means"].get((pid, venue), base["career_mean"])
            base["opp_mean"] = bundle["opp_means"].get((pid, opp), base["career_mean"])
            base["team"] = team
            rows.append(base)
    return pd.DataFrame(rows)


def recommend(bundle: dict, venue: str, team1: str, team2: str,
              squad1: list[str], squad2: list[str]) -> list[dict]:
    """The function the API calls: two XIs in, the fantasy XI with captain and VC out."""
    X = candidate_frame(bundle, venue, team1, team2, squad1, squad2)
    X["pred"] = bundle["model"].predict(X[bundle["features"]])
    keep = ["player_id", "name", "team", "pred", "bat_role", "bowl_role",
            "is_batter", "is_bowler"]
    return select_xi(X[keep].to_dict("records"))


# ---------- training ----------

def example_table(model, test: pd.DataFrame, n: int = N_EXAMPLES) -> pd.DataFrame:
    """'Our XI vs the best XI' for the first n test matches (for the report)."""
    m = test.assign(pred=model.predict(test))
    rows = []
    for mid, g in list(m.groupby("match_id"))[:n]:
        recs = g.to_dict("records")
        ours, best = select_xi(recs), select_xi(recs, score=TARGET)
        cap = next(p for p in ours if p["captain"])
        rows.append({"match_id": mid, "date": g.date.iloc[0].date(),
                     "fixture": f"{g.team1.iloc[0]} v {g.team2.iloc[0]}",
                     "our_xi_points": xi_points(ours), "best_xi_points": xi_points(best),
                     "captured": xi_points(ours) / xi_points(best),
                     "overlap": len({p["player_id"] for p in ours}
                                    & {p["player_id"] for p in best}),
                     "captain": cap["name"], "captain_fp": cap[TARGET]})
    return pd.DataFrame(rows)


def train_recommender(deliveries: pd.DataFrame, matches: pd.DataFrame, squads: pd.DataFrame,
                      roles: pd.DataFrame) -> dict:
    """Run RS1-RS4, select on validation points captured, refit, test once. Returns the bundle."""
    fp = fantasy_points(deliveries, squads)
    dates = fp.merge(matches[["match_id", "date"]], on="match_id").date
    prior = float(fp.loc[(dates < VALID_START).to_numpy(), TARGET].median())   # train only
    df = build_recommender_dataset(fp, matches, roles, prior)
    train, valid, test = time_split(df)
    log.info("recommender rows: train=%d valid=%d test=%d (prior %.1f)",
             len(train), len(valid), len(test), prior)

    alpha = _tune_ridge(train, valid)
    log.info("ridge alpha chosen on validation: %s", alpha)
    makers = {**{n: make for n, (_, make) in CANDIDATES.items()}, "ridge": lambda: ridge(alpha)}

    rows, scores = [], {}
    for name, make in makers.items():
        model = make().fit(train[FEATURES], train[TARGET])
        m_tr = regression_metrics(train[TARGET], model.predict(train))
        m_va = evaluate(model, valid)
        metrics = {**prefixed(m_tr, "train_"), **prefixed(m_va, "valid_")}
        log_experiment("recommender", name, params={"id": CANDIDATES[name][0]}, metrics=metrics)
        scores[name] = m_va["points_captured"]
        rows.append({"id": CANDIDATES[name][0], "model": name, **metrics})

    best = max(scores, key=scores.get)
    log.info("recommender best on validation: %s (points captured %.3f)", best, scores[best])

    train_full = pd.concat([train, valid])
    final = makers[best]().fit(train_full[FEATURES], train_full[TARGET])
    test_metrics = evaluate(final, test)
    baseline_test = evaluate(ColumnScorer("form5"), test)
    log.info("recommender test: %s (form5 baseline points captured %.3f)",
             {k: round(v, 3) for k, v in test_metrics.items()}, baseline_test["points_captured"])

    return {
        "task": "recommender",
        "model": final,
        "model_name": best,
        "features": FEATURES,
        **build_snapshot(fp, matches, roles),
        "prior": prior,
        "metrics": {**test_metrics,
                    "baseline_points_captured": baseline_test["points_captured"]},
        "primary_metric": ("points_captured", True),
        "ridge_alpha": alpha,
        # Extras for the tests, the DeepChecks gate and the notebook.
        "fantasy_points": fp,
        "train_df": train_full,
        "test_df": test,
        "label": TARGET,
        "examples": example_table(final, test),
        "experiments": pd.DataFrame(rows).set_index("model"),
    }


def main() -> None:
    matches, deliveries, squads = load_tables()
    roles = pd.read_parquet(PROCESSED_DIR / "roles.parquet")
    result = train_recommender(deliveries, matches, squads, roles)
    cols = ["id", "train_rmse", "valid_rmse", "valid_precision_at_11", "valid_ndcg_at_11",
            "valid_points_captured", "valid_xi_captured"]
    print(result["experiments"][cols].round(3).to_string())
    print(f"\nChosen: {result['model_name']}  test: "
          f"{ {k: round(v, 3) for k, v in result['metrics'].items()} }")
    print(result["examples"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
