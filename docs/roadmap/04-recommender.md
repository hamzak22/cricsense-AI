# Module 4 — Recommender System: Fantasy XI Picker

**Brief objective covered:** Recommendation systems
**Time budget:** Day 6
**Depends on:** Module 1 tables (incl. `squads`), Module 3 roles

## 1. Problem framing

> Given two playing XIs (22 players), a venue and the two teams, recommend the **best 11 fantasy players** plus a **captain** (2× points) and **vice-captain** (1.5×), subject to team-composition rules.

This is an **item recommendation** problem: the items are players, the context is the match, and the "relevance" is fantasy points scored. It is built in three layers:

1. **Label engineering:** compute historical fantasy points for every player in every match.
2. **Scoring model:** predict each candidate's points from point-in-time features (pointwise learning-to-rank).
3. **Constrained selection:** pick 11 under the rules (knowledge-based layer).

**Type, for the viva:** a *content-based / learning-to-rank* recommender with a *knowledge-based constraint layer*. It is **not** collaborative filtering, because there are no users and no user–item interaction matrix. Fantasy points are an objective outcome, not a preference.

---

## 2. Fantasy points (label): `src/cricket/features/fantasy.py`

A simplified, documented T20 scoring system (state in the report that it is modelled on public fantasy rules):

| Event | Points |
|---|---|
| In playing XI | +4 |
| Run | +1 |
| Boundary bonus: four / six | +1 / +2 |
| 30 / 50 / 100 runs (highest only) | +4 / +8 / +16 |
| Duck (dismissed for 0) | −2 |
| Wicket (bowler's, excludes run out) | +25 |
| LBW or bowled bonus | +8 |
| 3 / 4 / 5-wicket haul (highest only) | +4 / +8 / +16 |
| Maiden over | +12 |
| Catch (incl. caught & bowled for the bowler) | +8 |
| Stumping | +12 |
| Run out (first fielder listed) | +6 |

```python
import numpy as np
import pandas as pd
from cricket.config import NOT_A_DISMISSAL

KEY = ["match_id", "player_id"]

def batting_points(d):
    f = d[d.wides == 0]
    bat = f.groupby(["match_id", "batter_id"]).agg(
        runs=("runs_batter", "sum"),
        fours=("runs_batter", lambda s: (s == 4).sum()),
        sixes=("runs_batter", lambda s: (s == 6).sum())).reset_index()
    bat = bat.rename(columns={"batter_id": "player_id"})
    outs = d[(d.n_wickets > 0) & ~d.wicket_kind.isin(NOT_A_DISMISSAL)]
    dismissed = set(zip(outs.match_id, outs.player_out_id))
    bat["dismissed"] = [(m, p) in dismissed for m, p in zip(bat.match_id, bat.player_id)]
    milestone = np.select([bat.runs >= 100, bat.runs >= 50, bat.runs >= 30], [16, 8, 4], 0)
    duck = np.where((bat.runs == 0) & bat.dismissed, -2, 0)
    bat["bat_pts"] = bat.runs + bat.fours * 1 + bat.sixes * 2 + milestone + duck
    return bat[KEY + ["bat_pts"]]

def bowling_points(d):
    b = d.assign(conceded=d.runs_total - d.byes - d.legbyes - d.penalty,
                 lbw_bowled=d.is_bowler_wicket & d.wicket_kind.isin(["lbw", "bowled"]))
    w = b.groupby(["match_id", "bowler_id"]).agg(
        wkts=("is_bowler_wicket", "sum"), lbw_b=("lbw_bowled", "sum")).reset_index()
    overs = b.groupby(["match_id", "innings", "over", "bowler_id"]).agg(
        conc=("conceded", "sum"), legal=("is_legal", "sum")).reset_index()
    maidens = (overs[(overs.conc == 0) & (overs.legal == 6)]
               .groupby(["match_id", "bowler_id"]).size().rename("maidens").reset_index())
    w = w.merge(maidens, on=["match_id", "bowler_id"], how="left").fillna({"maidens": 0})
    haul = np.select([w.wkts >= 5, w.wkts >= 4, w.wkts >= 3], [16, 8, 4], 0)
    w["bowl_pts"] = 25 * w.wkts + 8 * w.lbw_b + haul + 12 * w.maidens
    return w.rename(columns={"bowler_id": "player_id"})[KEY + ["bowl_pts"]]

def fielding_points(d):
    w = d[d.n_wickets > 0]
    credit = pd.concat([
        w.loc[w.wicket_kind == "caught", ["match_id", "fielder_id"]].assign(pts=8),
        w.loc[w.wicket_kind == "caught and bowled", ["match_id", "bowler_id"]]
            .rename(columns={"bowler_id": "fielder_id"}).assign(pts=8),
        w.loc[w.wicket_kind == "stumped", ["match_id", "fielder_id"]].assign(pts=12),
        w.loc[w.wicket_kind == "run out", ["match_id", "fielder_id"]].assign(pts=6),
    ]).dropna(subset=["fielder_id"])
    return (credit.groupby(["match_id", "fielder_id"]).pts.sum()
            .rename("field_pts").reset_index().rename(columns={"fielder_id": "player_id"}))

def fantasy_points(d: pd.DataFrame, squads: pd.DataFrame) -> pd.DataFrame:
    fp = squads[["match_id", "player_id", "player", "team"]].copy()
    for part in (batting_points(d), bowling_points(d), fielding_points(d)):
        fp = fp.merge(part, on=KEY, how="left")
    fp = fp.fillna({"bat_pts": 0, "bowl_pts": 0, "field_pts": 0})
    fp["fp"] = 4 + fp.bat_pts + fp.bowl_pts + fp.field_pts
    return fp
```
Starting from `squads` matters: a player who neither batted nor bowled still has a row with 4 points. Without it, the model would never see low-scoring outcomes.

---

## 3. Point-in-time features (avoid leakage)

The most important idea in this module: **a feature for match *n* may only use matches 1…n−1.** `shift(1)` before every rolling or expanding window guarantees this.

```python
FEATURES_NUM = ["form5", "form10", "career_mean", "matches_played", "venue_mean", "opp_mean"]
FEATURES_CAT = ["bat_role", "bowl_role"]
TARGET = "fp"

def _past_mean(s, window=None):
    s = s.shift(1)                                    # exclude the current match
    return s.rolling(window, min_periods=1).mean() if window else s.expanding().mean()

def build_recommender_dataset(fp, matches, roles, prior: float):
    m = matches.loc[matches.result != "no result", ["match_id", "date", "venue", "team1", "team2"]]
    df = fp.merge(m, on="match_id").sort_values(["player_id", "date"]).reset_index(drop=True)
    df["opponent"] = np.where(df.team == df.team1, df.team2, df.team1)
    g = df.groupby("player_id").fp
    df["form5"] = g.transform(_past_mean, window=5)
    df["form10"] = g.transform(_past_mean, window=10)
    df["career_mean"] = g.transform(_past_mean)
    df["matches_played"] = df.groupby("player_id").cumcount()
    df["venue_mean"] = df.groupby(["player_id", "venue"]).fp.transform(_past_mean)
    df["opp_mean"] = df.groupby(["player_id", "opponent"]).fp.transform(_past_mean)
    # cold start: no history -> fall back from specific to general to global prior
    for c in ["form5", "form10", "career_mean"]:
        df[c] = df[c].fillna(prior)
    df["venue_mean"] = df.venue_mean.fillna(df.career_mean)
    df["opp_mean"] = df.opp_mean.fillna(df.career_mean)
    r = roles.set_index("player_id")
    df["bat_role"] = df.player_id.map(r.bat_role).fillna("None")
    df["bowl_role"] = df.player_id.map(r.bowl_role).fillna("None")
    return df
```
`prior` = median fantasy points in the **training** seasons only.

> **Known simplification to mention:** roles come from clustering on all seasons, so they carry a little future information. A stricter version fits the clustering on pre-2025 deliveries only. List this under "limitations" (or implement it if you have time).

---

## 4. Constrained XI selection: `src/cricket/models/selection.py`

Rules: 11 players, at most 7 from one team, at least 3 batters and at least 3 bowlers (from roles). The captain and vice-captain are the top 2 by predicted points.

```python
def select_xi(cands: list[dict], size=11, max_per_team=7, min_bat=3, min_bowl=3) -> list[dict]:
    """cands: dicts with player_id, name, team, pred, is_batter, is_bowler."""
    pool = sorted(cands, key=lambda p: p["pred"], reverse=True)
    xi, ids = [], set()

    def ok(p):
        return p["player_id"] not in ids and sum(x["team"] == p["team"] for x in xi) < max_per_team

    def add(p):
        xi.append(dict(p)); ids.add(p["player_id"])

    for flag, need in (("is_batter", min_bat), ("is_bowler", min_bowl)):
        for p in pool:                                   # satisfy minimums with the best available
            if sum(x[flag] for x in xi) >= need:
                break
            if p[flag] and ok(p):
                add(p)
    for p in pool:                                       # fill the rest by predicted points
        if len(xi) >= size:
            break
        if ok(p):
            add(p)
    if len(xi) < size:
        raise ValueError("Not enough eligible players to build a valid XI")
    xi.sort(key=lambda p: p["pred"], reverse=True)
    for i, p in enumerate(xi):
        p["captain"], p["vice_captain"] = i == 0, i == 1
    return xi
```
`is_batter = bat_role not in {"None", "Lower Order"}`, `is_bowler = bowl_role != "None"`.

**Greedy vs optimal (viva):** greedy is fast and usually near-optimal here. The exact solution is an **integer linear program** (maximise Σ predᵢxᵢ subject to Σxᵢ = 11, team and role constraints, xᵢ ∈ {0, 1}) solvable with PuLP. That's listed as future work.

---

## 5. Experiments: `src/cricket/models/train_recommender.py`

| ID | Scorer | Notes |
|---|---|---|
| RS1 | Rank by `form5` | Popularity/recency baseline: what most fantasy players do |
| RS2 | Rank by `career_mean` | Long-term baseline |
| RS3 | LightGBM regressor on all features | Pointwise learning-to-rank |
| RS4 *(optional)* | `LGBMRanker` (LambdaRank), grouped by match, relevance = points quintile within match (0–4) | Listwise ranking; compare with RS3 |

### Ranking evaluation (per match on the validation/test seasons, then averaged)
```python
from sklearn.metrics import ndcg_score

def evaluate_ranking(df, score_col, k=11):
    rows = []
    for _, g in df.groupby("match_id"):
        if len(g) < k:
            continue
        pred_top = g.nlargest(k, score_col)
        true_top = g.nlargest(k, "fp")
        rows.append({
            "precision_at_11": len(set(pred_top.player_id) & set(true_top.player_id)) / k,
            "points_captured": pred_top.fp.sum() / true_top.fp.sum(),
            "ndcg_at_11": ndcg_score([g.fp.clip(lower=0).to_numpy()],   # NDCG needs relevance >= 0
                                     [g[score_col].to_numpy()], k=k),
        })
    return pd.DataFrame(rows).mean().to_dict()
```
Report RMSE/MAE of the points model **and** the ranking metrics. Ranking metrics are what matter to the user. **Points captured** ("our XI scored 78% of the best possible XI") is the most intuitive number for the viva.

Also run the full pipeline (model → `select_xi` with captain multipliers) on each test match and report average points captured under the constraints.

### Training entry point (skeleton)
```python
def train_recommender(deliveries, matches, squads, roles):
    fp = fantasy_points(deliveries, squads)
    fp = fp.merge(matches[["match_id", "date"]], on="match_id")
    train_mask = fp.date < VALID_START
    prior = float(fp.loc[train_mask, "fp"].median())          # cold-start prior from TRAIN only
    df = build_recommender_dataset(fp.drop(columns="date"), matches, roles, prior)
    train, valid, test = time_split(df)
    feats = FEATURES_NUM + FEATURES_CAT
    model = Pipeline([("pre", make_preprocessor(FEATURES_NUM, FEATURES_CAT, scale=False)),
                      ("reg", LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=15,
                                            min_child_samples=50, random_state=RANDOM_STATE, verbose=-1))])
    # 1) log RS1/RS2 baselines and RS3 on valid with evaluate_ranking(...)
    # 2) refit RS3 on train+valid, compute test ranking metrics -> `metrics`
    # 3) build snapshot / venue_means / opp_means from ALL rows (no shift) for serving
    return {"task": "recommender", "model": model, "model_name": "lgbm_points", "features": feats,
            "snapshot": snapshot, "venue_means": venue_means, "opp_means": opp_means,
            "prior": prior, "metrics": metrics, "primary_metric": ("points_captured", True)}
```

### Artifacts for serving
The API cannot recompute history per request, so save a **player snapshot** (features as of the latest match, *including* it, since it is now history):
- `snapshot.parquet`: player_id, name, team, form5, form10, career_mean, matches_played, bat_role, bowl_role
- `venue_means.parquet`: (player_id, venue) → mean points
- `opp_means.parquet`: (player_id, opponent) → mean points
- `prior`: global cold-start value

Inference function:
```python
def recommend(bundle, venue, team1, team2, squad1: list[str], squad2: list[str]) -> list[dict]:
    snap, vm, om, prior = (bundle["snapshot"], bundle["venue_means"],
                           bundle["opp_means"], bundle["prior"])
    rows = []
    for team, opp, squad in ((team1, team2, squad1), (team2, team1, squad2)):
        for name in squad:
            s = snap[snap.name == name]
            base = s.iloc[0].to_dict() if len(s) else {
                "player_id": f"unknown:{name}", "name": name, "form5": prior, "form10": prior,
                "career_mean": prior, "matches_played": 0, "bat_role": "None", "bowl_role": "None"}
            pid = base["player_id"]
            base["venue_mean"] = vm.get((pid, venue), base["career_mean"])
            base["opp_mean"] = om.get((pid, opp), base["career_mean"])
            base["team"] = team
            rows.append(base)
    X = pd.DataFrame(rows)
    X["pred"] = bundle["model"].predict(X[bundle["features"]])
    X["is_batter"] = ~X.bat_role.isin(["None", "Lower Order"])
    X["is_bowler"] = X.bowl_role.ne("None")
    return select_xi(X.to_dict("records"))
```
(Store `venue_means` / `opp_means` as dicts keyed by tuple inside the joblib bundle for O(1) lookups.)

---

## Testing guide (Module 4)

### Unit tests: `tests/unit/test_fantasy.py`, `test_selection.py`
Use small synthetic delivery frames with hand-computed expected points.

| Test | Scenario → expected |
|---|---|
| `test_half_century_points` | 50 runs incl. 4 fours, 2 sixes → 50 + 4 + 4 + 8 = **66** batting points |
| `test_duck_penalty` | Dismissed for 0 → −2; not out on 0 → 0 |
| `test_milestone_highest_only` | 104 runs → +16 only (not 16 + 8 + 4) |
| `test_three_wicket_haul_with_lbw` | 3 wickets, 1 LBW → 75 + 8 + 4 = **87** |
| `test_run_out_no_bowler_points` | Run out gives the bowler 0 and the fielder +6 |
| `test_maiden_detection` | 6 legal dots → +12; 6 legal dots + 1 wide → not a maiden |
| `test_caught_and_bowled_double_credit` | Bowler gets +25 wicket and +8 catch |
| `test_squad_player_without_action_gets_4` | Player in XI who didn't bat, bowl or field → `fp == 4` |
| `test_point_in_time_no_leakage` | A player's `form5` at match *n* equals the mean of matches n−5…n−1 and **does not change if you alter match n's points** |
| `test_cold_start_uses_prior` | Debut row → `form5 == career_mean == prior` |
| `test_select_xi_size_and_constraints` | Exactly 11; ≤ 7 per team; ≥ 3 batters; ≥ 3 bowlers |
| `test_select_xi_captain_is_top` | Captain has the max `pred` among the selected |
| `test_select_xi_respects_team_cap` | One team holds the top 15 predictions → still ≤ 7 from it |
| `test_select_xi_insufficient_pool` | 9 candidates → raises `ValueError` |
| `test_unknown_player_handled` | Name not in snapshot → appears with prior, no crash |

Leakage test example:
```python
def test_point_in_time_no_leakage(fp_small, matches_small, roles_small):
    a = build_recommender_dataset(fp_small, matches_small, roles_small, prior=20)
    fp2 = fp_small.copy()
    last = fp2.match_id.max()
    fp2.loc[fp2.match_id == last, "fp"] += 1000          # tamper with the current match
    b = build_recommender_dataset(fp2, matches_small, roles_small, prior=20)
    cols = ["form5", "form10", "career_mean"]
    pd.testing.assert_frame_equal(a.loc[a.match_id == last, cols].reset_index(drop=True),
                                  b.loc[b.match_id == last, cols].reset_index(drop=True))
```

### ML tests: `tests/ml/test_recommender.py`
| Test | Assertion |
|---|---|
| `test_model_beats_form_baseline` | Valid NDCG@11 of RS3 > RS1 |
| `test_points_captured_floor` | Test points captured ≥ 0.6 (set from your results) |
| `test_higher_form_ranks_higher` | Two identical synthetic players, one with form5 + 30 → higher `pred` |
| `test_recommend_end_to_end` | Real XIs from a 2026 match → valid XI with captain and VC |

---

## Definition of done
- [ ] Fantasy points table, with unit tests passing on hand-computed cases
- [ ] RS1–RS3 (± RS4) logged with NDCG@11, precision@11, points captured, RMSE
- [ ] Snapshot artifacts saved; `recommend()` works for a real 2026 fixture
- [ ] Report table: "our XI vs best possible XI" for 5 example 2026 matches

---

## Viva concepts (Module 4)

**Learn these:**
- Recommender families: **collaborative filtering** (user–item matrix, matrix factorisation), **content-based** (item features), **knowledge/constraint-based**, **hybrid**
- **Cold-start problem** and fallback hierarchies (specific → general → global prior)
- **Learning to rank:** pointwise (regress the score), pairwise (RankNet), listwise (LambdaRank/LambdaMART)
- **Ranking metrics:** precision@k, recall@k, **NDCG@k** (gain discounted by log position, normalised by the ideal ordering), MAP
- **Point-in-time correctness** / temporal leakage in feature stores
- **Constrained optimisation:** greedy heuristics vs integer linear programming; knapsack analogy
- Popularity bias and exploration (why a pure-form recommender keeps picking the same stars)

**Likely questions and short answers:**
1. *Why isn't this collaborative filtering?* CF learns from many users' preferences over items. We have no users, and the signal is an objective performance outcome, so we score items from their features (content-based) and add rules (knowledge-based).
2. *How did you avoid leakage in the features?* Every rolling and expanding statistic is shifted by one match, so a prediction for match *n* only sees matches before it. A unit test tampers with match *n*'s points and proves the features don't change.
3. *What happens with a debutant?* Cold start. Their form defaults to the global training median, and venue/opposition stats fall back to career average. A role-based prior is a possible improvement.
4. *Why NDCG?* It rewards putting the highest scorers at the top of the list, with errors near the top penalised more. That matches captain selection, where the top pick matters most.
5. *Is greedy selection optimal?* Not guaranteed. It is a constrained knapsack-type problem. ILP gives the optimum, and greedy is a fast approximation that we measured against the unconstrained best XI.
