"""Over-by-over run series: lag features for forecasting the runs in the next over.

Each innings is a short time series of 20 values (runs per over). The model sees
the last three overs (lags), their mean, the running score and wickets, and which
over comes next, and predicts that over's runs. `project_innings` then applies the
model again and again to forecast the rest of an innings.
"""

import pandas as pd

from cricket.ingest.parser import phase_of

LAGS = 3
NUM_FEATURES = ["over", "innings", "lag1", "lag2", "lag3", "ma3", "runs_before", "wkts_before",
                "year"]
TARGET = "runs"
TOTAL_OVERS = 20


def build_over_series(deliveries: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """One row per completed over (from the 4th over on) of every clean innings.

    Columns: match_id, innings, over (0-based), runs, wkts, date, lag1-3, ma3,
    runs_before, wkts_before, year, phase.
    """
    m = matches.loc[matches.is_clean, ["match_id", "date"]]
    o = (deliveries.merge(m, on="match_id")
         .groupby(["match_id", "innings", "over"], as_index=False)
         .agg(runs=("runs_total", "sum"), wkts=("n_wickets", "sum"),
              legal=("is_legal", "sum"), date=("date", "first"))
         .sort_values(["match_id", "innings", "over"]))
    g = o.groupby(["match_id", "innings"])
    for k in range(1, LAGS + 1):
        o[f"lag{k}"] = g.runs.shift(k)       # runs k overs ago, same innings only
    o["ma3"] = o[["lag1", "lag2", "lag3"]].mean(axis=1)
    o["runs_before"] = g.runs.cumsum() - o.runs
    o["wkts_before"] = g.wkts.cumsum() - o.wkts
    o["year"] = o.date.dt.year
    o["phase"] = o.over.map(phase_of)

    # The target is "runs in a full over". The last over of a won chase or an
    # all-out innings stops early (e.g. 2 balls), so its runs are not comparable;
    # drop those as targets. (Earlier overs are always complete, so lags are clean.)
    # 7-ball overs (an umpire miscount) are kept: they are real, complete overs.
    o = o[o.legal >= 6]
    o = o.dropna(subset=[f"lag{k}" for k in range(1, LAGS + 1)])
    return o.drop(columns="legal").reset_index(drop=True)


def over_features(over, innings, history, wkts_before, year) -> pd.DataFrame:
    """The model's input for the over numbered `over` (0-based), given the runs of
    every earlier over in `history`. Used by `project_innings` (serving)."""
    return pd.DataFrame([{
        "over": over, "innings": innings,
        "lag1": history[-1], "lag2": history[-2], "lag3": history[-3],
        "ma3": sum(history[-3:]) / 3,
        "runs_before": sum(history), "wkts_before": wkts_before, "year": year,
    }])[NUM_FEATURES]


def project_innings(model, runs_per_over: list[float], wkts: int, innings: int,
                    year: int) -> list[float]:
    """Forecast the rest of an innings over by over (recursive multi-step forecast).

    Each forecast becomes the `lag1` of the next one, so errors compound. Wickets
    are held at their current value: the model forecasts runs, not wickets.

    Returns 20 values: the actual runs given, followed by the forecast.
    """
    if len(runs_per_over) < LAGS:
        raise ValueError(f"need at least {LAGS} completed overs to forecast")
    if len(runs_per_over) > TOTAL_OVERS:
        raise ValueError(f"an innings has at most {TOTAL_OVERS} overs")
    history = [float(r) for r in runs_per_over]
    for over in range(len(history), TOTAL_OVERS):
        x = over_features(over, innings, history, wkts, year)
        history.append(max(float(model.predict(x)[0]), 0.0))   # runs can't be negative
    return history
