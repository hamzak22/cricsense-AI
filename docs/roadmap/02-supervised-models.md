# Module 2 — Supervised Models: Win Probability, Final Score, Run-Rate Time Series

**Brief objectives covered:** Classification, Regression, Time series analysis, ML experimentation (baseline vs improved)
**Time budget:** Days 3–4
**Inputs:** `data/processed/matches.parquet`, `deliveries.parquet` (Module 1)

---

## 0. Shared building blocks (write these first)

### `src/cricket/features/common.py`
```python
import pandas as pd
from cricket.config import TEST_START, VALID_START

def time_split(df: pd.DataFrame, date_col: str = "date"):
    """Chronological split: train ≤ 2024, validate 2025, test 2026.

    Never split ball-level rows randomly: balls from the same match are almost
    identical, so a random split puts the 'answer' in the training set (leakage).
    """
    train = df[df[date_col] < VALID_START]
    valid = df[(df[date_col] >= VALID_START) & (df[date_col] < TEST_START)]
    test = df[df[date_col] >= TEST_START]
    return train, valid, test

def load_tables(processed_dir):
    m = pd.read_parquet(processed_dir / "matches.parquet")
    d = pd.read_parquet(processed_dir / "deliveries.parquet")
    s = pd.read_parquet(processed_dir / "squads.parquet")
    return m, d, s
```

### `src/cricket/evaluation/metrics.py`
```python
import numpy as np
from sklearn.metrics import (accuracy_score, brier_score_loss, f1_score, log_loss,
                             mean_absolute_error, mean_squared_error, r2_score, roc_auc_score)

def classification_metrics(y, p, threshold: float = 0.5) -> dict:
    pred = (p >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "log_loss": float(log_loss(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "accuracy": float(accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred)),
    }

def regression_metrics(y, yhat) -> dict:
    return {
        "mae": float(mean_absolute_error(y, yhat)),
        "rmse": float(np.sqrt(mean_squared_error(y, yhat))),   # `squared=False` was removed in sklearn 1.6
        "r2": float(r2_score(y, yhat)),
    }

def prefixed(d: dict, prefix: str) -> dict:
    return {f"{prefix}{k}": v for k, v in d.items()}
```

### `src/cricket/models/common.py`: preprocessing factory
```python
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def make_preprocessor(num: list[str], cat: list[str], scale: bool = True) -> ColumnTransformer:
    parts = [("num", StandardScaler() if scale else "passthrough", num)]
    if cat:
        parts.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat))
    return ColumnTransformer(parts)
```
`handle_unknown="ignore"` means an unseen venue at prediction time becomes all-zeros instead of crashing the API.

Experiment logging (`log_experiment`) is defined in Module 5. Until you reach it, a stub that appends a row to a CSV is enough.

### The `train_*` return contract (all six tasks)
Every training function returns a dict with the same keys, so the Prefect flow (Module 6) and the registry (Module 5) can treat all tasks the same way:

| Key | Required for | Meaning |
|---|---|---|
| `task` | all | `"win_prob"`, `"final_score"`, `"timeseries"`, `"clustering"`, `"association"`, `"recommender"` |
| `model` | all | Fitted object(s) the API needs |
| `model_name` | all | Winning experiment, e.g. `"lgbm_regularised"` |
| `features` | supervised + recommender | Exact column order the model expects |
| `metrics` | all | Final (test) metrics dict, stored in `metadata.json` |
| `primary_metric` | all | `(metric_name, higher_is_better)` or `None` for always-promote |
| `train_df`, `test_df`, `label` | win_prob, final_score | Used by the DeepChecks gate; **stripped before saving** |
| anything else | as needed | Lookup tables the API needs (`venues`, `roles`, `rules`, `snapshot`, …) |

`train_score` and `train_timeseries` signatures: `(deliveries, matches)`. `train_clustering(deliveries)`. `train_association(deliveries, roles)`. `train_recommender(deliveries, matches, squads, roles)`.

---

## A. Classification — Live Win Probability (2nd innings)

### A.1 Problem framing
- **Question:** given the state of a chase after any ball, what is the probability that the chasing team wins?
- **Row:** one legal or illegal delivery in the 2nd innings of a clean match (about 40,000 rows).
- **Label:** `chase_won = 1` if the batting team won.
- **Excluded:** terminal states (target reached, all out, no balls left), because they are trivially predictable and inflate metrics.

### A.2 Features: `src/cricket/features/win_prob.py`

This **one function** computes features for training (vectorised over arrays) and for the API (a single scalar call). That is how training–serving skew is avoided.

```python
import numpy as np
import pandas as pd
from cricket.config import BALLS_PER_INNINGS

NUM_FEATURES = ["target_runs", "runs_needed", "balls_left", "wickets_left",
                "current_rr", "required_rr", "rr_gap"]
CAT_FEATURES = ["venue"]
LABEL = "chase_won"
MAX_RRR = 36.0  # cap: 6 runs every ball

def chase_features(target_runs, score, wickets_fallen, balls_bowled, venue) -> pd.DataFrame:
    t = np.atleast_1d(np.asarray(target_runs, dtype=float))
    s = np.atleast_1d(np.asarray(score, dtype=float))
    w = np.atleast_1d(np.asarray(wickets_fallen, dtype=float))
    b = np.atleast_1d(np.asarray(balls_bowled, dtype=float))
    balls_left = np.maximum(BALLS_PER_INNINGS - b, 0)
    runs_needed = t - s
    current_rr = s * 6 / np.maximum(b, 1)
    required_rr = np.where(balls_left > 0, runs_needed * 6 / np.maximum(balls_left, 1), MAX_RRR)
    required_rr = np.clip(required_rr, -MAX_RRR, MAX_RRR)
    return pd.DataFrame({
        "target_runs": t, "runs_needed": runs_needed, "balls_left": balls_left,
        "wickets_left": 10 - w, "current_rr": current_rr, "required_rr": required_rr,
        "rr_gap": current_rr - required_rr,
        "venue": np.broadcast_to(np.asarray(venue, dtype=object), t.shape),
    })

def build_win_prob_dataset(deliveries: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    m = matches.loc[matches.is_clean, ["match_id", "date", "venue", "winner"]]
    d = (deliveries[deliveries.innings == 2]
         .merge(m, on="match_id", how="inner")
         .sort_values(["match_id", "over", "ball_in_over"])
         .reset_index(drop=True))
    g = d.groupby("match_id")
    feats = chase_features(d.target_runs, g.runs_total.cumsum(), g.n_wickets.cumsum(),
                           d.legal_balls_so_far, d.venue)
    out = pd.concat([d[["match_id", "date"]], feats], axis=1)
    out[LABEL] = (d.batting_team == d.winner).astype(int).to_numpy()
    live = (out.runs_needed > 0) & (out.wickets_left > 0) & (out.balls_left > 0)
    return out[live].reset_index(drop=True)
```

### A.3 Training: `src/cricket/models/train_win_prob.py`

Run **five experiments**, each a step up from the last. That gives you the "baseline vs improved" story for the report.

| ID | Name | Features | Model | Purpose |
|---|---|---|---|---|
| WP1 | `logreg_core` | runs_needed, balls_left, wickets_left | Logistic Regression | Simplest sensible baseline |
| WP2 | `logreg_full` | all numeric + venue | Logistic Regression | Does feature engineering help a linear model? |
| WP3 | `lgbm_default` | all | LightGBM defaults | Non-linear interactions |
| WP4 | `lgbm_regularised` | all | LightGBM, fewer leaves, more `min_child_samples` | Fight overfitting |
| WP5 | `lgbm_monotone` | numeric only | LightGBM + monotone constraints | Cricket-logical behaviour (passes behavioural tests) |

```python
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from cricket.config import RANDOM_STATE
from cricket.evaluation.metrics import classification_metrics, prefixed
from cricket.evaluation.tracking import log_experiment
from cricket.features.common import time_split
from cricket.features.win_prob import CAT_FEATURES, LABEL, NUM_FEATURES, build_win_prob_dataset
from cricket.models.common import make_preprocessor

CORE = ["runs_needed", "balls_left", "wickets_left"]
ALL = NUM_FEATURES + CAT_FEATURES
# order must match NUM_FEATURES: target, needed, balls_left, wkts_left, crr, rrr, rr_gap
MONOTONE = [0, -1, +1, +1, 0, -1, +1]

def _lgbm(**kw):
    return LGBMClassifier(random_state=RANDOM_STATE, verbose=-1, **kw)

CANDIDATES = {
    "logreg_core": (CORE, lambda: Pipeline([
        ("pre", make_preprocessor(CORE, [])), ("clf", LogisticRegression(max_iter=1000))])),
    "logreg_full": (ALL, lambda: Pipeline([
        ("pre", make_preprocessor(NUM_FEATURES, CAT_FEATURES)),
        ("clf", LogisticRegression(max_iter=2000, C=1.0))])),
    "lgbm_default": (ALL, lambda: Pipeline([
        ("pre", make_preprocessor(NUM_FEATURES, CAT_FEATURES, scale=False)), ("clf", _lgbm())])),
    "lgbm_regularised": (ALL, lambda: Pipeline([
        ("pre", make_preprocessor(NUM_FEATURES, CAT_FEATURES, scale=False)),
        ("clf", _lgbm(n_estimators=400, learning_rate=0.03, num_leaves=15,
                      min_child_samples=300, subsample=0.8, subsample_freq=1,
                      colsample_bytree=0.8, reg_lambda=1.0))])),
    "lgbm_monotone": (NUM_FEATURES, lambda: Pipeline([
        ("pre", make_preprocessor(NUM_FEATURES, [], scale=False)),
        ("clf", _lgbm(n_estimators=400, learning_rate=0.03, num_leaves=15,
                      min_child_samples=300, monotone_constraints=MONOTONE))])),
}

def train_win_prob(deliveries: pd.DataFrame, matches: pd.DataFrame) -> dict:
    df = build_win_prob_dataset(deliveries, matches)
    train, valid, test = time_split(df)
    scores = {}
    for name, (feats, make) in CANDIDATES.items():
        model = make().fit(train[feats], train[LABEL])
        m_tr = classification_metrics(train[LABEL], model.predict_proba(train[feats])[:, 1])
        m_va = classification_metrics(valid[LABEL], model.predict_proba(valid[feats])[:, 1])
        metrics = {**prefixed(m_tr, "train_"), **prefixed(m_va, "valid_")}
        log_experiment("win_prob", name, params=model.get_params()["clf"].get_params(), metrics=metrics)
        scores[name] = m_va["log_loss"]           # select by log loss: we care about calibrated probabilities

    best = min(scores, key=scores.get)
    feats, make = CANDIDATES[best]
    final = make().fit(pd.concat([train, valid])[feats], pd.concat([train, valid])[LABEL])
    test_metrics = classification_metrics(test[LABEL], final.predict_proba(test[feats])[:, 1])
    return {"task": "win_prob", "model": final, "model_name": best, "features": feats,
            "metrics": test_metrics, "primary_metric": ("roc_auc", True),
            "train_df": pd.concat([train, valid]), "test_df": test, "label": LABEL}
```

**Model-selection protocol (say this in the viva):** choose the model on the **validation** season (2025), refit on train+valid, then report the **test** season (2026) once. The test set is never used for decisions.

### A.4 What to analyse and put in the report
1. Results table WP1–WP5: train vs valid ROC-AUC, log loss and Brier score. A large train–valid gap means overfitting (expect it in WP3, reduced in WP4).
2. **Calibration curve** (`sklearn.calibration.CalibrationDisplay.from_predictions`). A win-probability model must be calibrated: when it says 70%, the team should win about 70% of the time.
3. **Win-probability worm** for one 2026 match: plot P(win) after every ball. It is the most visual figure in the report.
4. Feature importance from LightGBM (gain), plus a one-paragraph interpretation.
5. Expected range: ROC-AUC roughly 0.80–0.90. **Treat anything above 0.95 as suspected leakage and investigate it.**

---

## B. Regression — Projected 1st-Innings Final Score

### B.1 Problem framing
- **Question:** at the end of over *k* (k = 5…19) of the first innings, what will the final total be?
- **Row:** one checkpoint per clean first innings: about 343 × 15 ≈ 5,000 rows.
- **Target:** `final_total`.

### B.2 Features: `src/cricket/features/score.py`
```python
import pandas as pd

NUM_FEATURES = ["overs_done", "runs", "wickets", "runs_last3", "wkts_last3", "current_rr", "year"]
CAT_FEATURES = ["venue"]
TARGET = "final_total"

def score_features(overs_done, runs, wickets, runs_last3, wkts_last3, venue, year) -> pd.DataFrame:
    """Single source of truth for training and serving."""
    df = pd.DataFrame({"overs_done": overs_done, "runs": runs, "wickets": wickets,
                       "runs_last3": runs_last3, "wkts_last3": wkts_last3,
                       "venue": venue, "year": year}, index=[0] if pd.api.types.is_scalar(runs) else None)
    df["current_rr"] = df.runs / df.overs_done
    return df

def build_score_dataset(deliveries: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    m = matches.loc[matches.is_clean, ["match_id", "date", "venue"]]
    first = deliveries[deliveries.innings == 1].merge(m, on="match_id")
    final = first.groupby("match_id").runs_total.sum().rename(TARGET)
    o = (first.groupby(["match_id", "over"], as_index=False)
              .agg(over_runs=("runs_total", "sum"), over_wkts=("n_wickets", "sum"))
              .sort_values(["match_id", "over"]))
    g = o.groupby("match_id")
    o["runs"] = g.over_runs.cumsum()
    o["wickets"] = g.over_wkts.cumsum()
    o["runs_last3"] = g.over_runs.transform(lambda s: s.rolling(3, min_periods=1).sum())
    o["wkts_last3"] = g.over_wkts.transform(lambda s: s.rolling(3, min_periods=1).sum())
    o["overs_done"] = o.over + 1
    o = o[o.overs_done.between(5, 19) & (o.wickets < 10)]
    o = o.merge(m, on="match_id").merge(final, on="match_id")
    o["year"] = o.date.dt.year
    o["current_rr"] = o.runs / o.overs_done
    return o[["match_id", "date"] + NUM_FEATURES + CAT_FEATURES + [TARGET]]
```

### B.3 Experiments: `src/cricket/models/train_score.py`

| ID | Model | Notes |
|---|---|---|
| FS0 | **Heuristic:** `runs + current_rr × (20 − overs_done)` | The TV "projected score". Every ML model must beat it. |
| FS1 | Linear Regression | Interpretable coefficients |
| FS2 | Ridge (α tuned on validation) | L2 regularisation |
| FS3 | LightGBM default | Non-linear |
| FS4 | LightGBM regularised + `year` | Captures scoring inflation |
| FS5 *(optional)* | LightGBM quantile (α = 0.1 and 0.9) | Prediction **interval**: "165–190" |

The training loop has the same structure as `train_win_prob` (fit, log train and valid metrics, select by **valid MAE**, refit, test once). Score FS0 without fitting:
```python
def heuristic_projection(df):
    return df.runs + df.current_rr * (20 - df.overs_done)
```

### B.4 Analysis for the report
1. MAE / RMSE / R² for FS0–FS4 (train vs valid vs test).
2. **MAE by checkpoint over**: error should fall from about 20 runs at over 5 to about 5 runs at over 19. Plot it. It is an intuitive figure and shows the model behaves sensibly.
3. Residuals vs. predicted (look for heteroscedasticity) and residuals by year (does the model under-predict 2026?).
4. MAE vs RMSE: if RMSE ≫ MAE, a few big misses (collapses or late onslaughts) dominate the error.

---

## C. Time Series — Over-by-Over Run Rate

Two parts. **Part A** is the operational feature exposed through the API. **Part B** is the classical time-series analysis the brief expects (stationarity, ACF, ARIMA).

### C.1 Part A: next-over runs forecasting (`src/cricket/features/timeseries.py`)
```python
import pandas as pd
from cricket.ingest.parser import phase_of

LAGS = 3
NUM_FEATURES = ["over", "innings", "lag1", "lag2", "lag3", "ma3", "runs_before", "wkts_before", "year"]
TARGET = "runs"

def build_over_series(deliveries: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    m = matches.loc[matches.is_clean, ["match_id", "date"]]
    o = (deliveries.merge(m, on="match_id")
         .groupby(["match_id", "innings", "over"], as_index=False)
         .agg(runs=("runs_total", "sum"), wkts=("n_wickets", "sum"), date=("date", "first"))
         .sort_values(["match_id", "innings", "over"]))
    g = o.groupby(["match_id", "innings"])
    for k in range(1, LAGS + 1):
        o[f"lag{k}"] = g.runs.shift(k)
    o["ma3"] = o[["lag1", "lag2", "lag3"]].mean(axis=1)
    o["runs_before"] = g.runs.cumsum() - o.runs
    o["wkts_before"] = g.wkts.cumsum() - o.wkts
    o["year"] = o.date.dt.year
    o["phase"] = o.over.map(phase_of)
    return o.dropna(subset=[f"lag{k}" for k in range(1, LAGS + 1)]).reset_index(drop=True)
```

Experiments:

| ID | Model | Idea |
|---|---|---|
| TS0 | Naive: `ŷ = lag1` | Persistence baseline |
| TS1 | Moving average: `ŷ = ma3` | Smoothing baseline |
| TS2 | Historical mean per over index (fitted on train) | Seasonality-like baseline: "over 18 averages X" |
| TS3 | LightGBM on lag features | ML forecaster |

**Recursive multi-step forecast** for the API ("project the rest of the innings"):
```python
def project_innings(model, runs_per_over: list[int], wkts: int, innings: int, year: int) -> list[float]:
    history = list(map(float, runs_per_over))
    for over in range(len(history), 20):
        row = pd.DataFrame([{
            "over": over, "innings": innings, "lag1": history[-1], "lag2": history[-2],
            "lag3": history[-3], "ma3": sum(history[-3:]) / 3, "runs_before": sum(history),
            "wkts_before": wkts, "year": year}])
        history.append(float(model.predict(row)[0]))
    return history  # 20 values: actual + forecast
```
Viva point: in recursive forecasting, errors compound because each prediction becomes the next input. A direct strategy (one model per horizon) avoids that at the cost of training many models.

### C.2 Part B: classical analysis of the scoring trend (`src/cricket/models/train_timeseries.py`)

Series: **1st-innings run rate of each clean match in date order** (about 343 points).

```python
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller

def run_rate_series(deliveries, matches) -> pd.Series:
    m = matches.loc[matches.is_clean, ["match_id", "date"]]
    first = deliveries[deliveries.innings == 1].merge(m, on="match_id")
    agg = first.groupby(["match_id", "date"]).agg(runs=("runs_total", "sum"),
                                                  balls=("is_legal", "sum")).reset_index()
    agg["rr"] = agg.runs * 6 / agg.balls
    return agg.sort_values("date").reset_index(drop=True)["rr"]

def walk_forward(series: pd.Series, start: int, order=(1, 1, 1)) -> pd.DataFrame:
    """Refit at each step on all history, predict 1 step ahead (no peeking into the future)."""
    rows = []
    for t in range(start, len(series)):
        hist = series.iloc[:t]
        arima = ARIMA(hist.to_numpy(), order=order).fit().forecast(1)[0]
        rows.append({"t": t, "actual": series.iloc[t], "naive": hist.iloc[-1],
                     "rolling20": hist.iloc[-20:].mean(), "arima": arima})
    return pd.DataFrame(rows)

# analysis steps
# 1. adfuller(series)[1]  -> p-value; > 0.05 means non-stationary (trend), so difference (d=1)
# 2. plot_acf / plot_pacf on the differenced series to choose p, q
# 3. compare ARIMA(1,1,1), (0,1,1), (2,1,2) by AIC on train
# 4. walk_forward from the first 2025 match; report MAE for naive / rolling20 / arima
```

**The honest conclusion to expect and defend:** single-match run rate is very noisy (pitch, weather, teams), so ARIMA will barely beat a 20-match rolling mean. The value of this analysis is in identifying the **trend** (the 2019–2023 scoring inflation) and quantifying how little of match-to-match variation is predictable from history alone. That finding justifies why the score model uses `year` and in-match state.

---

## Testing guide (Module 2)

Put these in `tests/unit/test_features.py` and `tests/ml/test_supervised.py`.

### Unit tests (fast, no trained model needed)
| Test | Assertion |
|---|---|
| `test_chase_features_scalar_equals_vector` | `chase_features(180, 100, 3, 72, "X")` equals row *i* of a vectorised call. This proves training and serving use the same features. |
| `test_balls_left_never_negative` | `balls_bowled=121` gives `balls_left == 0` |
| `test_required_rr_capped` | Last ball with 30 needed gives `required_rr <= 36` |
| `test_wp_dataset_no_terminal_rows` | All rows have `runs_needed > 0`, `wickets_left > 0`, `balls_left > 0` |
| `test_wp_dataset_excludes_unclean` | No `match_id` from the D/L, tie or no-result fixtures in the output |
| `test_wp_label_constant_per_match` | `groupby(match_id).chase_won.nunique() == 1` |
| `test_time_split_disjoint` | Train/valid/test share no `match_id`; max train date < min valid date |
| `test_score_dataset_checkpoints` | `overs_done` ∈ [5, 19]; `runs <= final_total` for every row |
| `test_heuristic_projection` | 100 runs after 10 overs projects to 200 |
| `test_over_series_lags` | For a known innings, `lag1` of over 5 equals the runs actually scored in over 4 |
| `test_project_innings_length` | Returns exactly 20 values; the first *n* equal the input |

### ML tests (`@pytest.mark.integration`, run after training)
| Test type | Test | Assertion |
|---|---|---|
| Minimum performance | `test_win_prob_auc_threshold` | Test ROC-AUC ≥ 0.78 (set about 0.03 below what you achieve) |
| Beats baseline | `test_lgbm_beats_logreg_core` | Chosen model's valid log loss < WP1's |
| Beats heuristic | `test_score_model_beats_heuristic` | Test MAE < heuristic MAE |
| Directional | `test_more_runs_needed_lowers_win_prob` | Same state, 40 more runs needed → lower P(win) |
| Directional | `test_more_wickets_lowers_win_prob` | 3 down vs 7 down → P(3 down) > P(7 down) |
| Directional | `test_more_wickets_lowers_projected_score` | Same runs/overs, 6 wickets vs 1 wicket → lower projection |
| Invariance | `test_venue_alias_invariance` | Both Karachi names give the same prediction (the alias is applied first) |
| Minimum functionality | `test_easy_chase_near_certain` | Need 1 run off 30 balls with 9 wickets in hand → P(win) > 0.95 |
| Minimum functionality | `test_impossible_chase_near_zero` | Need 60 off 6 balls → P(win) < 0.05 |
| Output range | `test_prob_in_unit_interval` | Random valid states give 0 ≤ p ≤ 1 |
| Determinism | `test_training_is_reproducible` | Training twice with `random_state=42` gives identical predictions |

Example directional test:
```python
import pytest
from cricket.features.win_prob import chase_features

@pytest.mark.integration
def test_more_runs_needed_lowers_win_prob(win_prob_bundle):
    model, feats = win_prob_bundle["model"], win_prob_bundle["features"]
    easy = chase_features(180, 120, 3, 84, "Gaddafi Stadium, Lahore")[feats]
    hard = chase_features(180, 80, 3, 84, "Gaddafi Stadium, Lahore")[feats]
    assert model.predict_proba(hard)[0, 1] < model.predict_proba(easy)[0, 1]
```
> Tree models are not automatically monotonic. If a directional test fails on a small change, either use larger gaps in the test or switch to WP5 (monotone constraints). Explaining that trade-off is a strong viva answer.

---

## Definition of done
- [ ] WP1–WP5, FS0–FS4 and TS0–TS3 logged with train and valid metrics
- [ ] Best model per task selected on validation and evaluated once on test
- [ ] Figures: calibration curve, win-prob worm, MAE-by-over, ADF/ACF plots, walk-forward comparison
- [ ] All unit and ML tests pass

---

## Viva concepts (Module 2)

**Learn these:**
- **Logistic regression:** sigmoid, log-odds, maximum likelihood, why scaling matters, regularisation `C`
- **Gradient boosting:** sequential trees fitted to the gradient of the loss; learning rate × number of trees; LightGBM specifics (histogram binning, leaf-wise growth, `num_leaves`, `min_child_samples`)
- **Classification metrics:** ROC-AUC (ranking quality, threshold-free), log loss (punishes confident mistakes), Brier score (mean squared error of probabilities), accuracy/F1 (threshold-dependent), **calibration**
- **Regression metrics:** MAE vs RMSE (RMSE punishes large errors more), R²
- **Overfitting/underfitting:** train–valid gap, bias–variance trade-off, regularisation, early stopping, learning curves
- **Data leakage:** group leakage (balls of one match in train and test), temporal leakage, target leakage
- **Validation:** hold-out vs k-fold vs GroupKFold vs time-series split; why the test set is touched once
- **Encoding:** one-hot vs ordinal; `handle_unknown`; why trees don't need scaling
- **Monotonic constraints** and domain knowledge in ML
- **Time series:** stationarity, ADF test, differencing, ACF/PACF, ARIMA(p, d, q), AIC, walk-forward validation, lag features, recursive vs direct multi-step forecasting

**Likely questions and short answers:**
1. *Why did you select by log loss rather than accuracy?* The product is a probability. Accuracy only checks which side of 0.5 the prediction lands on, while log loss rewards well-calibrated probabilities.
2. *Your AUC is 0.87. Is the model good?* It ranks winning states above losing ones 87% of the time. I also checked calibration and that it beats the logistic baseline, and it passes behavioural tests, so it's both accurate and sensible.
3. *Why not split randomly?* Consecutive balls of one match are almost identical rows with the same label. A random split leaks the match outcome into training and inflates scores. A season split also mimics deployment: train on the past, predict the future.
4. *How did you detect overfitting?* Train vs valid metrics. LightGBM defaults had a large gap, so I reduced `num_leaves`, raised `min_child_samples` and added subsampling until the gap closed without valid loss getting worse.
5. *Why use a heuristic as a baseline?* A model is only useful if it beats what a commentator can do in their head. `CRR × 20` is that bar.
6. *What is stationarity and why does ARIMA need it?* A stationary series has constant mean and variance over time. ARIMA models deviations around a stable process, so trending series are differenced first (the "I" in ARIMA, `d=1`).
7. *Why walk-forward validation?* At every step the model sees only the past, which is exactly how forecasts are used in reality.
