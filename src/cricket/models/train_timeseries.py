"""Run-rate time series (Module 2, part C).

Part A, next-over runs (experiments TS0-TS3), operational, used by the API:
  predict the runs of the next over from the previous overs, then forecast the
  rest of an innings recursively (`cricket.features.timeseries.project_innings`).
  Same protocol as the other tasks: select on 2025 MAE, refit, test 2026 once.

Part B, classical analysis of the scoring trend:
  the 1st-innings run rate of every clean match in date order (~339 points).
  Stationarity (ADF + KPSS), ACF/PACF, and walk-forward one-step forecasts with
  ARIMA vs naive and rolling-mean baselines. The ARIMA order is chosen by
  walk-forward MAE on 2025 matches and reported on 2026 matches.

Run it:  python -m cricket.models.train_timeseries
"""

import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller, kpss

from cricket.config import RANDOM_STATE, TEST_START, VALID_START
from cricket.evaluation.metrics import prefixed, regression_metrics
from cricket.evaluation.tracking import log_experiment
from cricket.features.common import load_tables, time_split
from cricket.features.timeseries import NUM_FEATURES, TARGET, build_over_series
from cricket.logging_utils import get_logger

log = get_logger(__name__)

# ---------------------------------------------------------------- Part A: next over


class LagModel:
    """TS0 / TS1: predict a column as-is (lag1 = persistence, ma3 = moving average)."""

    def __init__(self, column: str):
        self.column = column

    def fit(self, X, y=None):
        return self

    def predict(self, X):
        return X[self.column].to_numpy(dtype=float)


class OverMeanModel:
    """TS2: the training average for this (innings, over), like a seasonal profile:
    "over 18 of a first innings averages about 10 runs"."""

    def fit(self, X, y):
        self.means_ = pd.Series(np.asarray(y, dtype=float)).groupby(
            [X["innings"].to_numpy(), X["over"].to_numpy()]).mean()
        self.overall_ = float(np.mean(y))
        return self

    def predict(self, X):
        idx = pd.MultiIndex.from_arrays([X["innings"], X["over"]])
        return self.means_.reindex(idx).fillna(self.overall_).to_numpy()


# Small, constrained trees (leaves cover >= 200 overs) to avoid fitting noise:
# a single over's runs are very noisy (a six or a wicket changes everything).
TS_LGBM = dict(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=200)

CANDIDATES = {
    "naive": lambda: LagModel("lag1"),          # TS0
    "moving_average": lambda: LagModel("ma3"),  # TS1
    "over_mean": OverMeanModel,                 # TS2
    "lgbm": lambda: LGBMRegressor(random_state=RANDOM_STATE, verbose=-1, **TS_LGBM),  # TS3
}


def train_next_over(deliveries: pd.DataFrame, matches: pd.DataFrame) -> dict:
    """TS0-TS3 on the over-level series. Returns the standard bundle dict."""
    df = build_over_series(deliveries, matches)
    train, valid, test = time_split(df)
    log.info("timeseries rows: train=%d valid=%d test=%d", len(train), len(valid), len(test))

    scores, rows = {}, []
    for name, make in CANDIDATES.items():
        model = make().fit(train[NUM_FEATURES], train[TARGET])
        m_tr = regression_metrics(train[TARGET], model.predict(train[NUM_FEATURES]))
        m_va = regression_metrics(valid[TARGET], model.predict(valid[NUM_FEATURES]))
        metrics = {**prefixed(m_tr, "train_"), **prefixed(m_va, "valid_")}
        params = model.get_params() if hasattr(model, "get_params") else {}
        log_experiment("timeseries", name, params=params, metrics=metrics)
        scores[name] = m_va["mae"]
        rows.append({"model": name, **metrics})

    best = min(scores, key=scores.get)
    log.info("timeseries best on validation: %s (MAE %.3f)", best, scores[best])
    train_full = pd.concat([train, valid])
    final = CANDIDATES[best]().fit(train_full[NUM_FEATURES], train_full[TARGET])
    test_metrics = regression_metrics(test[TARGET], final.predict(test[NUM_FEATURES]))
    log.info("timeseries test: %s", {k: round(v, 3) for k, v in test_metrics.items()})

    return {
        "task": "timeseries",
        "model": final,
        "model_name": best,
        "features": NUM_FEATURES,
        "metrics": test_metrics,
        "primary_metric": ("mae", False),
        "train_df": train_full,
        "test_df": test,
        "label": TARGET,
        "experiments": pd.DataFrame(rows).set_index("model"),
    }


# ---------------------------------------------------------- Part B: scoring trend

ARIMA_ORDERS = [(1, 1, 1), (0, 1, 1), (2, 1, 2), (1, 0, 1)]
ROLLING = 20


def run_rate_series(deliveries: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """1st-innings run rate of each clean match, oldest first.

    Columns: match_id, date, runs, balls, rr.
    """
    m = matches.loc[matches.is_clean, ["match_id", "date"]]
    first = deliveries[deliveries.innings == 1].merge(m, on="match_id")
    agg = (first.groupby(["match_id", "date"])
                .agg(runs=("runs_total", "sum"), balls=("is_legal", "sum"))
                .reset_index())
    agg["rr"] = agg.runs * 6 / agg.balls
    return agg.sort_values(["date", "match_id"]).reset_index(drop=True)


def stationarity(series: pd.Series) -> dict:
    """ADF (null: unit root, i.e. NOT stationary) and KPSS (null: stationary).

    They test opposite hypotheses, so reading them together is more informative:
    ADF rejects + KPSS rejects = no unit root, but the mean drifts (a trend).
    """
    with warnings.catch_warnings():
        # KPSS warns when p is outside its lookup table (it reports the bound);
        # statsmodels 0.15 warns that adfuller's return type will change.
        warnings.simplefilter("ignore")
        return {"adf_p": float(adfuller(series)[1]),
                "adf_p_diff": float(adfuller(series.diff().dropna())[1]),
                "kpss_p": float(kpss(series, regression="c", nlags="auto")[1])}


def _arima_forecast(history: np.ndarray, order) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # convergence chatter on short series
        return float(ARIMA(history, order=order).fit().forecast(1)[0])


def walk_forward(series: pd.Series, start: int, orders=ARIMA_ORDERS) -> pd.DataFrame:
    """At each step t >= start: refit on everything before t, predict t.
    The model never sees the match it is predicting (no peeking into the future)."""
    rows = []
    for t in range(start, len(series)):
        hist = series.iloc[:t]
        row = {"t": t, "actual": series.iloc[t], "naive": hist.iloc[-1],
               f"rolling{ROLLING}": hist.iloc[-ROLLING:].mean(),
               "expanding_mean": hist.mean()}
        for order in orders:
            row[f"arima{order}"] = _arima_forecast(hist.to_numpy(), order)
        rows.append(row)
    return pd.DataFrame(rows)


def arima_aic(series: pd.Series, orders=ARIMA_ORDERS) -> pd.Series:
    """AIC of each d=1 order fitted on the training seasons (lower = better trade-off
    between fit and complexity). Orders with a different d are skipped: differencing
    changes the data the likelihood is computed on, so their AICs are not comparable."""
    out = {}
    for order in (o for o in orders if o[1] == 1):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out[f"arima{order}"] = ARIMA(series.to_numpy(), order=order).fit().aic
    return pd.Series(out, name="aic")


def analyse_trend(deliveries: pd.DataFrame, matches: pd.DataFrame) -> dict:
    """Part B. Returns the series, tests, AICs, walk-forward predictions and MAE table."""
    rr = run_rate_series(deliveries, matches)
    s = rr.rr
    valid_start = int((rr.date >= VALID_START).idxmax())
    test_start = int((rr.date >= TEST_START).idxmax())

    wf = walk_forward(s, valid_start)
    wf["date"] = rr.date.iloc[wf.t].to_numpy()
    wf["split"] = np.where(wf.t >= test_start, "test", "valid")
    methods = [c for c in wf.columns if c not in ("t", "actual", "date", "split")]
    mae = (wf.groupby("split")[methods]
             .apply(lambda g: (g.sub(wf.loc[g.index, "actual"], axis=0)).abs().mean())
             .T)
    best_arima = mae.loc[[m for m in methods if m.startswith("arima")], "valid"].idxmin()

    for name in methods:
        log_experiment("run_rate_trend", name, params={},
                       metrics={"valid_mae": mae.loc[name, "valid"],
                                "test_mae": mae.loc[name, "test"]})
    log.info("run-rate trend: best ARIMA on 2025 = %s; test MAE %s", best_arima,
             mae["test"].round(3).to_dict())

    return {"series": rr, "stationarity": stationarity(s),
            "aic": arima_aic(s.iloc[:valid_start]), "walk_forward": wf,
            "mae": mae[["valid", "test"]], "best_arima": best_arima,
            "valid_start": valid_start, "test_start": test_start}


def main() -> None:
    matches, deliveries, _ = load_tables()
    a = train_next_over(deliveries, matches)
    print(a["experiments"].round(3).to_string())
    print(f"\nChosen: {a['model_name']}  test: {a['metrics']}\n")
    b = analyse_trend(deliveries, matches)
    print("stationarity:", {k: round(v, 4) for k, v in b["stationarity"].items()})
    print(b["aic"].round(1).to_string())
    print(b["mae"].round(3).to_string())
    print("best ARIMA on validation:", b["best_arima"])


if __name__ == "__main__":
    main()
