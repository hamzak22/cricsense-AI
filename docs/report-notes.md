# Report notes: findings log

A running record of findings to use when writing the report (Days 12–13). Each entry follows the
report's format, **claim → evidence → explanation**, and says which report section it belongs in.
Numbers come from `reports/win_prob_results.csv`, `reports/experiments.csv` and
`notebooks/02_win_prob.ipynb`. Re-check them if the data or models change.

---

## ★ Highlight: the late-wickets fix (win probability)

**Report sections:** §4 ML experiments (as a case study), §7 Testing & ML validation, §11 Observation 3.
**Figure:** `reports/figures/09_win_prob_wickets_fix.png`.

### What happened

| Step | What we saw |
|---|---|
| 1. Manual check | Trying the model by hand on real chase situations, after all automated tests had passed. |
| 2. Fault A: decided states | Training drops decided states (all out, target reached, overs used up), so the model has **never seen `wickets_left = 0`**. Any answer it gives there is extrapolation. |
| 3. Fault B: late wickets | Without `runs_per_wicket`, 25 needed off 22 balls gave 0.86 at 7 down, 0.82 at 8 down and 0.76 at 9 down: each late wicket cost only 4–5 points of P(win). A logistic regression adds the same amount to the log-odds per wicket in hand, so the last wicket counted no more than the first. Only ~400 training balls had 1 wicket left. |
| 4. Fix A: rule layer | `predict_win_prob` (`src/cricket/models/predict.py`) rejects impossible inputs and answers decided states with a rule: target reached → 1.0, all out or overs used up → 0.0, tie → 0.5. Only live states reach the model. |
| 5. Fix B: feature | New feature **`runs_per_wicket` = runs needed ÷ wickets in hand**. Because it divides by wickets left, it grows faster and faster as wickets fall, so the linear model can make each late wicket cost more than the one before. |
| 6. Lock it in | New ML test `test_late_wickets_lower_win_prob` (each wicket from 7 to 9 down must cost > 5 points of P(win)) plus unit tests for the rule layer. v1 fails the new test (7 → 8 down costs 4.4 points); v2 passes. |

### Evidence

Behaviour (25 needed off 22 balls):

| Wickets down | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|
| v1 P(win) | 0.921 | 0.894 | 0.860 | 0.816 | 0.762 | (rule) 0.000 |
| v2 P(win) | 0.948 | 0.937 | 0.913 | 0.835 | **0.355** | **0.000** (rule) |

Metrics, same 2026 test season (both trained on 2016–2025):

| Model | ROC-AUC | Log loss | Brier |
|---|---|---|---|
| v1 (no `runs_per_wicket`) | 0.9161 | 0.3787 | 0.1254 |
| v2 (final) | **0.9165** | **0.3736** | **0.1238** |

### Why it matters (the point to make in the report and viva)

- **Good aggregate metrics hid a serious flaw.** Late-wicket states are a small share of all balls, so getting them
  wrong barely moved AUC or log loss. The fix improved the metrics only slightly, but it changed the model's
  answer in exactly the situations a broadcaster would show on screen.
- **Behavioural tests catch what metrics can't.** This is the argument for CheckList-style directional tests
  (Ribeiro et al., 2020). The existing directional test compared 3 down with 7 down, a big, common gap, and missed the late-innings case.
- **Separate decided facts from uncertain predictions.** ML models should only answer questions inside their
  training distribution. A thin rule layer in front of the model is the standard fix.
- **Feature engineering is how a linear model learns non-linear effects.** The model stays a simple weighted sum;
  the curve comes from the feature (division by wickets left), not from a more complex model.

---

## Win probability: other findings

### Venue overfits (WP3)
**Sections:** §4, §11 Observation 3.
- **Claim:** adding the ground as one-hot columns makes the model worse on new seasons.
- **Evidence:** WP3 `logreg_venue` has the best *train* log loss (0.389) but the worst *validation* log loss (0.378 vs 0.320 for WP2),
  and validation AUC drops from 0.944 to 0.915.
- **Explanation:** each venue has only a handful of chases per season, so the venue weights fit the results of those
  particular matches (noise) rather than a lasting effect of the ground. Leaving venue out is the better bias–variance trade-off.
- **Viva point:** the train–validation gap is the evidence; more features is not automatically better.

### 2026 calibration drift
**Sections:** §7 (drift findings), §12 Limitations.
- **Claim:** the model under-estimates chasing teams in the 2026 test season.
- **Evidence:** calibration curve (`06_win_prob_calibration.png`) sits above the diagonal. Chasing teams won **67%** of
  clean 2026 matches vs 45% in 2025 and about 55% over 2016–2025.
- **Explanation:** a season-level shift (pitches, dew, team strength) that no in-match feature can see. Ranking is still
  good (test AUC 0.92). Fixes: recalibrate on recent matches (isotonic/Platt), add a recent chase-success feature,
  and let the Day 9 DeepChecks drift checks flag it (they do: `current_rr` and `target_runs` drift, KS 0.22).

### Final model selection
**Sections:** §4, §11 Observation 1.
- WP2 `logreg_chase` (logistic regression on all 8 numeric chase features), chosen on validation (2025) log loss 0.320, then refit on 2016–2025.
- Test (2026): ROC-AUC 0.917, log loss 0.374, Brier 0.124, accuracy 81.4%.
- The baseline WP1 (3-feature logistic regression) has validation log loss 0.352. The final model beats it and passes every behavioural test.
- Promotion (champion/challenger) uses the same metric as selection, **test log loss**, because the product is a probability.

### Why logistic regression (viva answer)
- **Calibrated by construction:** it is fitted by minimising log loss, so "70%" means about 70%.
- **Monotone and explainable:** one weight per standardised feature; the sign gives the direction and the size the strength.
- **Stable with modest data:** ~30,000 training balls from ~260 matches, but only a few hundred matches' worth of independent outcomes.
- **How it works:** z = w·x + b (a weighted sum of the scaled features), then P(win) = 1 / (1 + e^−z). The weights are found by
  minimising log loss with an L2 penalty (C = 1.0), which keeps weights small and stops correlated features from blowing up.

---

## ★ Highlight 2: the late-wicket plateau (final score), and a behavioural gate in selection

**Report sections:** §4 ML experiments, §7 Testing & ML validation, §11 Observations.
**Figures:** `reports/figures/15_final_score_wickets_fix.png`, `14_final_score_what_if.png`.
**Notebook:** `notebooks/03_final_score.ipynb`, sections 8–9.

### What happened

| Step | What we saw |
|---|---|
| 1. First winner | FS6 `lgbm_remaining_monotone` had the best validation MAE (16.29) and test MAE 13.39 vs the heuristic's 16.85. All tests passed. |
| 2. What-if chart | 96 runs after 12 overs: the projection fell with each wicket up to 6 down, then went **flat: 7, 8 and 9 down all projected 157**. |
| 3. Diagnosis | Checkpoints with 7+ down before over 12 are very rare: **7 training rows** of ~4,000. Leaves must cover 200 rows, and trees can't extrapolate. The monotone constraint stops the projection *rising* with a wicket but can't make it keep *falling*. |
| 4. Fix A, feature | `overs_per_wicket` = overs left ÷ wickets in hand. It helped a little but **wasn't enough on its own** (FS6 with it: still flat at 143). |
| 5. Fix B, linear leaves | FS7 `lgbm_linear_tree` (`linear_tree=True`): each leaf fits a linear model, so it extrapolates into the rare states. 96/9 after 12 → 115 (FS6: 143). |
| 6. Fix C, selection gate | A **wicket gate** runs before selection: from 5 to 9 down, every wicket must cost ≥ 1 run of projection at overs 6–16. It uses synthetic states only, so there's no leakage. Only linear, ridge and FS7 pass; every constant-leaf LightGBM fails. |
| 7. Lock it in | ML tests `test_late_wickets_lower_projection` and `test_chosen_model_passes_wicket_gate`, plus a unit test of the gate itself. |

### Evidence (2026 test season, both refit on 2016–2025)

| Model | MAE | RMSE | R² | Wicket gate | 96/7 → 96/8 → 96/9 after 12 overs |
|---|---|---|---|---|---|
| FS6 (constant leaves) | 13.58 | 18.14 | 0.751 | fail | 143 → 143 → 143 |
| **FS7 (chosen)** | **13.99** | 18.93 | 0.729 | **pass** | 143 → 134 → 115 |
| Heuristic (FS0) | 16.85 | 21.90 | 0.637 | — | 160 (ignores wickets) |

### Why it matters

- **The price of correctness is explicit: +0.4 runs of test MAE** (measured after the choice, for the report only).
  We accept it because the plateau lies in exactly the situations a broadcaster would show (a collapse), and a 28-run error there
  is far worse for users than a 0.4-run average cost. That's a deliberate trade-off, and worth defending in the viva.
- **Selection = constraints first, then metric.** This generalises the Day 3 lesson: behavioural checks aren't only tests after the fact,
  they can be *eligibility criteria* in model selection.
- **The second time, it was caught by design.** The what-if chart was built to probe behaviour, because Day 3 had taught us to look.

---

## Final score: other findings

### Validation season (2025) was hard for every model; the heuristic nearly won it
**Sections:** §4, §11.
- **Claim:** on validation the TV heuristic (MAE 16.69) beat every *total-framed* model except LightGBM default (16.45).
- **Evidence:** all models trained on 2016–2024 under-predict 2025 (bias −4 to −9 runs). 2025 averaged 188 in the first innings, the highest season.
  The heuristic scales with however fast the team is scoring now, so it adapts automatically.
- **Explanation:** a level shift (scoring inflation). It motivated the **remaining-run-rate framing** (FS5–FS7): predict how fast the *rest*
  of the innings goes, then add it to the runs already scored. That beat the total framing on validation for linear and regularised LightGBM.
- On 2026 every ML model clearly beats the heuristic (13.99 vs 16.85). The heuristic is also biased low (−7.5 runs) because it ignores death-overs acceleration.

### `year` helps linear models, hurts trees
- FS4 (LightGBM + year) has the **worst** validation MAE (18.56). A tree can't extrapolate, so 2025 is treated like 2024 (a lower-scoring season).
  Ridge + year (FS2) is slightly better than linear without it (17.30 vs 17.41), because a line *can* extend a trend.

### Overfitting by memorising innings
- FS3 `lgbm_default`: train MAE 9.8 vs validation 16.4. Checkpoints of one innings share one final total (group leakage: the trees memorise each innings' total).

### Error by checkpoint (figure 10)
- Model MAE falls from ~21 runs at over 5 to ~4 at over 19. The model beats the heuristic at every checkpoint, by most in overs 5–16.

### Prediction range: from quantile regression to split conformal
**Sections:** §4, §12 Limitations.
- LightGBM quantile models were tried first, but they **can't take monotone constraints**: the upper bound for 85/6 came out at 210, almost the 213 of 85/2.
- Final: **split conformal**. Fit on 2016–2024, take the 10th/90th percentile of 2025 errors scaled by √(overs left), and add them to every projection.
  On 2026 it covers **84.2%** (nominal 80%) with a mean width of **49 runs**. It narrows to zero at over 20 and inherits the point model's behaviour.
  It is skewed upwards because the 2025 errors were.

### Momentum barely matters
- At 96/3 after 12 overs, 10 vs 52 runs in the last 3 overs moves the projection by only ~10 runs. Streaks regress to the mean; `runs_last3` has low importance.

---

## Time series

### Next-over runs (Part A)
**Sections:** §4.
- TS3 LightGBM wins: valid MAE 3.75, test 3.56 (R² ≈ 0.09). TS2 per-over mean 3.86, TS1 moving average 4.24, TS0 naive 5.09 (R² −0.66).
- **Claim:** a single over is mostly noise, and the predictable part is the innings *shape* (figure 16).
- **Recursive vs direct** (2026 first innings, MAE after 6 / 10 / 14 overs): heuristic 20.5 / 18.8 / 15.6, recursive 22.6 / 17.1 / 12.3,
  direct FS7 18.0 / 15.8 / 12.3. The recursive forecast over-projects by **+12 runs**: it holds wickets fixed, so it assumes nobody else gets out.
  That's the viva point about compounding errors and the direct-vs-recursive trade-off.

### Scoring trend (Part B)
**Sections:** §4, §11.
- Season-average first-innings run rate: 7.4 (2016) → 9.56 (2023) → 9.42 (2025) → 8.98 (2026). Figure 17.
- **ADF p = 0.006 and KPSS p ≤ 0.01: both reject.** No unit root, but not stationary around a constant mean, so a slowly shifting level (the trend).
- Differenced ACF: a single spike of about −0.49 at lag 1, with the PACF tailing off → MA(1) → ARIMA(0,1,1) (= simple exponential smoothing). Lowest AIC (926.6).
- Walk-forward (refit before every match): ARIMA(1,1,1) is chosen on 2025 (MAE 1.758). On 2026: ARIMA 1.439, expanding mean 1.459,
  rolling-20 1.498, naive 2.042. All ARIMA orders are within 0.01 of each other.
- **Honest conclusion:** ARIMA explains about **−4%** of 2026 match-to-match variance. History predicts the *level*, not individual matches.
  That justifies in-match state features and the remaining-rate framing in the score model.

### Deviations from the roadmap (state them in the report)
- FS ladder extended: FS5 remaining-rate target, FS6 + monotone, FS7 linear leaves. Selection adds the wicket gate. `year` only in FS2 and FS4.
- FS-interval uses split conformal instead of quantile LightGBM (reason above).
- The ARIMA order is chosen by walk-forward MAE on 2025, not by AIC alone. The AIC table is still reported, for d = 1 models only.
- Over-level series: overs cut short (chase won, all out) are dropped as targets.

---

## ★ Highlight 3: player roles that didn't depend on luck (clustering)

**Report sections:** §4 ML experiments (unsupervised), §7 Testing & ML validation, §11 Observations.
**Notebook:** `notebooks/05_player_roles_and_matchups.ipynb` §4. **Figures:** 20, 22.

Two flaws were found by checking the clusters against cricket knowledge and by a test, not by the metrics.

### What happened

| Step | What we saw |
|---|---|
| 1. Roadmap naming | Clusters were named greedily: archetypes in dictionary order each took their best remaining cluster, scored on centroid **ranks**. |
| 2. Manual check | Wrong names. On the first partition the middle order (Malik, Rossouw; death share 0.25) was called **"Finisher"** while the real finishers (Khushdil, Faheem; death share 0.63) were "Lower Order". On the final partition the spinners (death share **0.11**) are called **"Death Specialist"** and the part-timers with the worst strike rate (≈ 30) "Middle-overs Controller". |
| 3. Fix A: naming | Centroids in **z-scores** (the size of a difference counts, not just its order) and one optimal assignment of names to clusters (**Hungarian algorithm**, `scipy.optimize.linear_sum_assignment`). Archetypes rewritten after reading the centroid table and the players in each cluster. |
| 4. Test fails | `test_names_survive_label_switching` (shuffle the players, refit, everyone should keep their role name) failed: **17% of bowlers changed role**. |
| 5. Diagnosis | Not the names: **K-Means itself** found different partitions. The data has several local optima with almost the same inertia (batting 545.4 / 544.1 / 543.9) but very different members (**ARI down to 0.34**). With `n_init = 20` (roadmap) the result depended on the row order. Our first partition wasn't even the best one. |
| 6. Fix B: restarts | `n_init = 500` (≈ 150 players, so still under a second per fit). The lowest-inertia partition is now found every time. |
| 7. Lock it in | Stability (mean ARI over 10 shuffled refits) is logged as `stability_ari` and tested (> 0.9). Centroid tests check each name: the finisher cluster has the highest death share, Openers the highest powerplay share and strike rate, Controllers the lowest economy, etc. Known-player tests: Babar and Fakhar → Opener, Hafeez → Anchor, Malik → Middle Order, Khushdil → Lower-order Finisher, Shaheen → Strike Pacer, Shadab → Middle-overs Controller. |

### Evidence

Row-shuffle check, batting, 8 shuffles:

| K-Means restarts | inertia range | min ARI vs unshuffled | mean ARI |
|---|---|---|---|
| 20 (roadmap) | 543.97–545.38 | **0.34** | 0.48 |
| 500 (final) | 543.93–543.97 | 0.98 | **1.00** |

Final stability: batting **0.998**, bowling **0.972**.

### Why it matters

- **A silhouette score says nothing about whether the names are right or the partition is reproducible.** Both flaws left
  silhouette almost unchanged (≈ 0.25–0.27).
- **Roles feed two other models** (association rules, fantasy recommender) and the API. An unstable partition would have
  made every downstream result depend on the order the data was loaded in.
- **Unsupervised models need their own tests**: stability under perturbation, centroid sanity and known examples
  replace the held-out score that supervised models have.

---

## Clustering: other findings

**Sections:** §4, §11.

### Choice of k and method (figure 20, `reports/clustering_results.csv`)
- 149 batters and 146 bowlers qualify (≥ 120 balls). 249 players have at least one role; 46 have both (all-rounders).
- Silhouette is best at k = 2–3, but those only say "top order vs lower order". Best inside the interpretable range 4–6: **k = 4** for both (bat 0.274, bowl 0.257 in PCA space).
- Scored in one common space (standardised features), at k = 4:

| | CL1 K-Means, no PCA | CL2 PCA + K-Means | CL3 Ward | CL4 GMM |
|---|---|---|---|---|
| bat silhouette / ARI vs CL2 | 0.254 / 0.98 | 0.255 / 1 | 0.262 / 0.39 | 0.133 / 0.31 |
| bowl silhouette / ARI vs CL2 | 0.240 / 0.93 | 0.236 / 1 | 0.257 / 0.71 | 0.201 / 0.56 |

- **PCA barely changes K-Means** with only 8–9 features (ARI 0.93–0.98). Its value here: it removes duplicated information (`entry_ball` vs `death_share` r = 0.94), and it gives the 2-D map.
- **Ward scores slightly higher but is not kept**: very different batting partition, a 9-player bowling cluster, and it can't assign a new player (`predict`).
- **GMM** gives role probabilities: 5% of batters and 3% of bowlers have no role above 60% (e.g. Malan, Delport, Sohaib Maqsood).

### PCA (figures 21, 22)
- 4 components keep 95.6% (bat) / 94.4% (bowl) of the variance.
- **Batting PC1 = where you bat** (entry ball +0.50, death share +0.47, powerplay share −0.44); **PC2 = aggression** (strike rate +0.57, dot % −0.55).
- **Bowling PC1 = when you bowl** (middle share +0.50 vs death −0.42 / powerplay −0.39); **PC2 = expense** (economy +0.60, dot % −0.55).

### The roles (`reports/role_centroids.csv`)
- **Batting:** Opener (42; SR 147, avg 32: Babar, Fakhar, Rizwan), Anchor (30; SR 116, 43% dots: Hafeez, Shehzad, Malan), Middle Order (53: Malik, Rossouw, Sarfraz), Lower-order Finisher (24; entry ball ≈ 90, 63% of balls at the death: Khushdil, Faheem, Sammy and bowlers who bat at 8–10).
- **Bowling:** Strike Pacer (58; most wickets, bowls both powerplay and death: Shaheen, Amir, Hasan Ali), Middle-overs Controller (34; economy 7.5: Shadab, Imad, Rashid), Change Bowler (21; SR 30: Malik, Nabi, Wiese), Support Seamer (33; economy 9.6: Haris Rauf, Wasim Jr, Bravo).
- **Finding:** no separate "Death Specialist" cluster exists. In the PSL, the death overs go to the same new-ball quicks. The top order splits by **tempo** (Openers vs Anchors), not by phase.
- **Limitation:** at k = 4 a finisher and a tail-ender who bats at 9 land in the same cluster. Roles use all seasons (descriptive), so the recommender must not treat them as pre-match information without saying so (§12).

---

## Association rules

**Sections:** §4, §11. **Figures:** 24, 25. **Tables:** `reports/top_matchup_rules.csv`.

### Setup
- 81,123 balls faced (wides excluded), one basket each: `{phase, bat_role, bowl_role, outcome}`. Players below 120 balls are `Unclassified`: their balls stay in (supports are shares of all balls), but rules about them are dropped (a sample-size bucket, not a role).
- min support 0.003 (≈ 240 balls), min lift 1.05, only context → outcome rules: **120 rules**.

### Apriori beat FP-Growth by ~500× (AR1 vs AR2)
- Identical 462 itemsets. Apriori **0.13 s**, mlxtend FP-Growth **≈ 70 s**.
- **Why (opposite of the textbook):** FP-Growth wins with many items and long baskets, where Apriori generates huge candidate sets and rescans the data. Here there are 19 items and every basket has exactly 4, so Apriori has few candidates and counts each with one vectorised NumPy operation, while mlxtend's FP-Growth builds its tree in pure Python over 81k balls. **Apriori is kept**; FP-Growth runs once per training as a cross-check.
- Apriori's default mode ran out of memory (it materialises balls × candidates × items); `low_memory=True` fixes it.

### Support sweep (AR3, figure 24)
| min support | 0.001 | 0.003 | 0.01 | 0.03 |
|---|---|---|---|---|
| itemsets | 665 | 462 | 247 | 114 |
| rules | 170 | 120 | 61 | 27 |

### Player level gives nothing (AR4): the evidence for roles
- Same thresholds on named batters/bowlers: **0 rules about a batter–bowler pair**. Median pair = 5 balls, most-played pair (Babar vs Hasan Ali) = 123 balls, but 0.003 support needs ≈ 240.

### Plain lift is dominated by the phase → `lift_vs_phase`
- `{phase=death} → six` alone has lift 1.57, so death-overs matchup rules with lift ≈ 1.7 add only ≈ 1.1× beyond the phase.
- Added **`lift_vs_phase`** = confidence ÷ P(outcome | same phase). It ranks matchups by what the roles add, and it is the API's default ranking.
- Top matchups by `lift_vs_phase`:
  - Lower-order Finisher vs Middle-overs Controller, middle overs → **dot: 41.5% (1.55× the middle-overs rate)**. "If their finisher comes in early, bring on the spinner."
  - Lower-order Finisher vs Strike Pacer → six 1.47×, **and** wicket 1.46×: high risk, high reward.
  - Opener vs Strike Pacer → four 1.37×; Anchor vs Strike Pacer → dot 1.27×.
- Death-overs wickets (figure 25): Openers and Anchors facing Strike Pacers at the death lose wickets *less* often (0.76×, 586–1,123 balls per cell). A plausible reading (not tested): set top-order batters still in at the death are the ones in form.
- **Association ≠ causation:** finishers batting in the middle overs usually arrive because wickets fell, which may be why they block.

### Deviations from the roadmap (state them in the report)
- Naming: z-scores + Hungarian assignment instead of greedy ranks; archetype names changed to fit the PSL clusters (no Death Specialist; Opener vs Anchor).
- K-Means `n_init = 500` (roadmap 20) + logged stability; test thresholds are checked against the final partition.
- Rules mined with Apriori (FP-Growth as a check); `Unclassified` rules dropped; `lift_vs_phase` added; `filter_rules(..., sort_by=)` for the API.
- k searched over 2–8 (roadmap 3–8) for the plots; the choice is still inside 4–6.

---

## ★ Highlight 4: the simpler model wins (fantasy recommender)

**Report sections:** §4 ML experiments, §11 Observations. **Figures:** 26–29. **Tables:**
`reports/recommender_results.csv`, `reports/recommender_examples.csv`. **Notebook:** `06_fantasy_recommender.ipynb`.

### Setup
- Label: fantasy points (simplified public T20 rules) for **7,858 player-matches**; median 30, mean 39, max 276; 9% score
  exactly 4 (in the XI, did nothing). Mean split: batting 17.2, bowling 14.8, fielding 3.1, appearance 4.
- Features from past matches only (`shift(1)`): form5, form10, career_mean, matches_played, venue_mean, opp_mean + Day 5 roles.
  Cold start → prior = **30** (median of the training seasons only).
- Rows: train 6,119 / valid 727 / test 946. XI rules: 11, ≤ 7 per team, ≥ 3 batters (Opener/Anchor/Middle Order), ≥ 3 bowlers.

### Results (validation 2025)
| ID | Scorer | train RMSE | valid RMSE | precision@11 | NDCG@11 | points captured | XI captured (C/VC) |
|---|---|---|---|---|---|---|---|
| RS1 | form5 | 35.4 | 37.4 | 0.554 | 0.574 | 0.673 | 0.619 |
| RS2 | career mean | 34.2 | 35.6 | 0.551 | 0.573 | 0.677 | 0.613 |
| **RS3** | **Ridge (α = 100)** | 31.9 | **33.8** | **0.579** | **0.591** | **0.715** | **0.639** |
| RS4 | LightGBM | 29.5 | 34.3 | 0.576 | 0.582 | 0.692 | 0.628 |

**Test 2026 (Ridge refit on 2016–2025):** points captured **0.706** vs form baseline 0.677; NDCG@11 0.627; precision@11 0.556;
constrained XI with captain/VC = **66%** of the best XI in hindsight (form XI 63%); our XI beats the form XI in 63% of matches.
No test match failed the XI rules.

### Why it matters
- **Ridge beats LightGBM.** LightGBM's train–valid RMSE gap is 4.8 against Ridge's 1.8: with a noisy target, the trees fit
  noise. The signal is close to linear (better form → slightly more points). Viva line: *model complexity must match the
  signal-to-noise ratio, not the size of the dataset.*
- **R² ≈ 0.03 is not a failure.** The best single feature correlates only ≈ 0.12 with next-match points. One match is mostly
  luck; the task is ranking 22 players a little better than form does, and the ranking metrics show it does.
- **Multicollinearity, visible in the weights:** `career_mean` gets a *negative* weight (−1.9) next to positive form5/form10
  (+1.7/+1.6). Same information over different windows; Ridge's L2 penalty keeps these correlated weights small and stable.
- **Leakage demo:** rebuilding form5 *without* `shift(1)` lifts validation points captured from 0.673 to **0.836** and NDCG
  from 0.574 to 0.775: fake numbers from reading the answer. `test_point_in_time_no_leakage` guards it.

## Recommender: other findings

- **Role is the biggest weight:** Opener ≈ +9 points, no batting role ≈ −6.6, no bowling role ≈ −7.1, Strike Pacer /
  Middle-overs Controller ≈ +4.3. Openers average 49 points in 2026, Anchors 30.
- **Captain is the weak spot:** our captain's true rank averages 9.2 of 22 (random 11.5); in the true top 3 only **23%** of
  2026 matches. One player's single-match points are mostly luck, and the captain doubles them.
- **Popularity bias:** the XI for the last 2026 fixture held 7 openers; the same top-order players are picked in 11–13 of 43
  test matches. Only the ≥ 3 batters minimum forces balance; a per-role *maximum* would fix it (future work).
- **Cold start works but is pessimistic:** an unknown debutant gets the prior but no role, so ranks ≈ 21/22. Future work: let
  the caller pass a role for unknown players.
- **Alpha barely matters for ranking:** valid points captured 0.711–0.715 across α = 0.1 … 1000.
- **Greedy vs ILP:** greedy selection; the exact optimum is an integer linear program (PuLP), future work.

### Deviations from the roadmap (state them in the report)
- Scope: RS3 = **Ridge** (linear-model scope), RS4 = LightGBM as challenger (roadmap: RS3 LightGBM, RS4 LambdaRank).
- Baselines wrapped as `ColumnScorer`, so all four candidates go through the same evaluation and selection; the winner is
  chosen on validation points captured.
- Added `xi_captured` (full product with constraints and C/VC, against the same rules applied to true points).
- `is_batter` excludes the "Lower-order Finisher" cluster (mostly bowlers who bat 8–10); `select_xi` raises if a minimum
  cannot be met instead of silently returning an XI that breaks the rules.
- Limitation kept: roles come from all seasons (a little future information).

## Day 7: experiment tracking, model registry and the Prefect pipeline

### What exists now
- **Tracking:** every candidate run goes to `reports/experiments.csv` (176 runs so far, 7 tasks) **and** MLflow
  (`mlruns.db`, one experiment per task, 71 runs from two pipeline runs). `mlflow ui --backend-store-uri sqlite:///mlruns.db`.
  MLflow is driven through `MlflowClient` with explicit run ids because the flow trains tasks in parallel threads and
  `mlflow.start_run()` keeps a global "active run". An MLflow failure is a warning, never a training failure (tested).
- **Registry:** `models/<task>/v<UTC timestamp>/{bundle.joblib, metadata.json}` + `production.json`. Metadata = metrics,
  data hash, git SHA, library versions, features. Bundles are 26–201 KB because training DataFrames are stripped
  (`TRANSIENT_KEYS`).
- **Pipeline:** `python -m flows.training_flow` = ingest → validate → persist → 6 trainings (4 concurrent) → DeepChecks gate
  (placeholder until Day 9) → register → Discord. Full run **3 min 10 s**; `--fast` skips the FP-Growth cross-check.

### Champion/challenger done fairly (the roadmap's "honest caveat", implemented)
Before promoting, `register` **re-scores the current champion on the challenger's test set** and compares the two on the
same data; the stored value is only a fallback (clustering, or a champion whose features changed). On the second run the
re-scored champions matched the challengers exactly (AUC 0.9198, MAE 13.99, 3.56, points captured 0.706): same data hash +
fixed seeds = bit-for-bit reproducible training, itself a reproducibility result. Ties promote ("at least as good").

### Reliability results (`reports/reliability.csv`, 50 runs each, 30% simulated failure per attempt)
| retries | succeeded | measured | theory 1 − 0.3^(r+1) |
|---|---|---|---|
| 0 | 33/50 | 0.66 | 0.700 |
| 1 | 47/50 | 0.94 | 0.910 |
| 3 | 50/50 | 1.00 | 0.992 |

Demo 1 (`SIMULATE_FLAKY_INGEST=1`): ingest failed, "Retry 1/3 will start 2 second(s) from now", completed, flow ✅.
Demo 2 (one ball edited to 9 runs off the bat): `validate` fails with no retries, flow Failed, ❌ hook fires, **nothing
registered and nothing written to `data/processed`** (tested in `test_flow_fails_on_bad_data`).

### Deviations from the roadmap (state them in the report)
- **Validate before persist:** the roadmap's `ingest` wrote Parquet before validation; ours writes only validated data.
- `validate` reuses Day 2's `validate_tables` + `dataset_errors` (one source of truth) and raises `DataValidationError`.
- The time-series task registers TS0–TS3 (`train_next_over`); the ARIMA trend analysis stays a notebook analysis.
- DeepChecks gate is a placeholder hook until Day 9.
- **Environment fix:** OpenTelemetry pinned `<1.46`. 1.46 made `get_logger(version=...)` keyword-only and FastAPI 0.165's
  built-in telemetry passes it positionally, so Prefect's local server answered every request with 500 and the flow could
  not start. Found on the first flow run; recorded in `requirements/base.txt`.
- Prefect warns that task timeouts cannot interrupt a thread mid-computation (thread task runner); the timeout still marks
  the task failed once the blocking call returns. Process-based runners would be needed for a hard kill.

## Day 8: FastAPI service

- 15 endpoints; three input types: JSON bodies, numeric query params (`/predict/win-probability/quick`) and multipart file
  uploads (Cricsheet JSON → ball-by-ball win-probability curve; CSV → batch final-score predictions with per-row errors).
- Models load once at startup (lifespan) into `app.state.store`; endpoints get it through `Depends(get_store)`, which the
  tests replace with a fake store (46 endpoint tests run with no trained model).
- **Decided states are answered, not rejected:** the roadmap returned 422 for score ≥ target; we route through the Day 3
  rule layer (`predict_win_prob`), so target reached → 1.0, all out → 0.0, with `decided: true` in the response.
  Impossible states (11 wickets, ball 121) are still 422.
- Logging: one line per request (`rid`, method, path, status, ms) + `X-Request-ID` / `X-Process-Time-ms` headers; every
  prediction appended to `logs/predictions.jsonl` (raw material for drift monitoring).
- `/admin/reload` is disabled unless `ADMIN_TOKEN` is set (the roadmap version accepted an empty token when the variable was
  unset) and compares with `secrets.compare_digest`.

### Latency (`reports/api_latency.csv`, uvicorn 1 worker, 300 requests, laptop)
| case | p50 ms | p95 ms |
|---|---|---|
| POST /predict/win-probability (model in memory) | 4.2 | 5.3 |
| POST /predict/final-score | 5.0 | 6.0 |
| POST /predict/next-overs (16 recursive predictions) | 22.3 | 27.6 |
| win prob with the model loaded per request (no HTTP) | 6.8 | 8.2 |
| loading all 6 production bundles | 49.7 | 101.8 |

Honest reading: our bundles are small (≤ 201 KB), so per-request loading of one model costs only ~7 ms extra, not the
"hundreds of ms" the roadmap expected; loading the whole store costs ~50–100 ms, which is what a naive app would pay on
every request. Startup loading still makes latency independent of model size and removes disk I/O from the request path.

## Day 9: testing strategy and the DeepChecks quality gate

- **318 tests:** 176 unit, 46 API with fake models, 4 full-dataset, 84 ML, 8 API integration. Coverage 73% from the fast
  tier alone (`pytest -m "not integration and not slow"`, 222 tests, 85 s), 91.2% for the full suite (318 tests, 4 min 12 s).
  CI fails below 70% (`fail_under` in `pyproject.toml`).
- **Gate** (`src/cricket/evaluation/deepchecks_suite.py`), run by the Prefect flow between training and registration, on the
  four supervised models (train ≤ 2025, test 2026). Blocking: MixedNulls, IsSingleValue, StringMismatch,
  FeatureLabelCorrelation (PPS < 0.9), SingleDatasetPerformance (floor), TrainTestPerformance (degradation < 15%).
  Warning only: FeatureDrift, LabelDrift, PredictionDrift (score < 0.2) → HTML report + Discord ⚠️.
- Floors match `tests/ml`: win prob AUC ≥ 0.88 (0.917), final score MAE ≤ 15.5 (13.99), next over MAE ≤ 4.0 (3.56),
  recommender MAE ≤ 27 (24.8; form5 baseline 29.4 on validation). All four pass; gate takes ~33 s.
- Evidence: `reports/deepchecks_gate.csv` (one row per condition) and `reports/deepchecks/*.html` (git-ignored; 5–35 MB each
  because plotly 6 inlines its library into every chart).

### Drift found between ≤ 2025 and 2026 (warnings, not blockers)
| model | finding (score) | explanation from the data |
|---|---|---|
| win prob | current_rr, target_runs (0.22, KS) | mean run rate 7.85 → 8.69; chase win rate 53.5% → 64.7% |
| final score | venue (0.61, Cramér's V); label (0.20) | 2026 played only in Karachi (52%) and Lahore (48%), 7 grounds before; mean total 170 → 179 |
| next over | prediction drift (0.23) | predictions 8.6 → 9.3 runs/over, actual 9.1: the model follows the faster lags |
| recommender | bat_role (0.20) | Anchors 8.4% → 1.8% of rows; players without a batting role 33% → 43% |

Full suites (`python -m cricket.evaluation.deepchecks_suite`, win prob): **ConflictingLabels 1.6%** of rows (same chase state,
different result: randomness of sport, kept out of the gate); **multivariate drift** domain-classifier AUC 0.65 (win prob,
75% of it current_rr) and 0.80 (final score, venue only); **weak segment** required rate 10.2–12.6 with 9+ wickets in hand:
accuracy 0.34 vs 0.82 overall on 7.8% of 2026, i.e. big early chases succeeded much more often in 2026. This is the Day 3
calibration drift, now found independently by a tool.

### The gate catches what it should (negative tests, `tests/ml/test_deepchecks_gate.py`)
| injected fault | caught by | result |
|---|---|---|
| DummyClassifier (prior) | SingleDatasetPerformance (AUC 0.5) | blocked |
| unpruned DecisionTree | TrainTestPerformance + performance floor | blocked |
| leak = label | FeatureLabelCorrelation (PPS 1.0) | blocked |
| runs_needed + 40 in test | FeatureDrift: runs_needed (0.29) | warned only, models pass |

### Deviations from the roadmap (state them in the report)
- **The gate's first run failed, correctly read as a false positive:** IsSingleValue on the next-over test set flagged `year`,
  which is constant in a one-season test set by design (and "drifts" by 1.0). `year` is declared the split column and skipped
  by IsSingleValue and FeatureDrift only; a real constant column still blocks (unit-tested).
- **TrainTestPerformance compares each model on its own metric** (AUC / MAE). With DeepChecks' default scorers win prob would
  be blocked: class-0 precision falls 15% (0.81 → 0.69) because of label drift (more chases won), not overfitting. On AUC
  the "degradation" is −1.75% (test is better).
- Recommender added to the gate (the roadmap gated only win prob and final score); timeseries too.
- **DeepChecks 0.19.1 + NumPy 2:** its checks fail to import (`np.Inf`, `np.NINF`, `np.NaN` were removed in NumPy 2). The
  three aliases are restored before importing DeepChecks, instead of pinning numpy<2 project-wide.
- DeepChecks' `save_as_html` never overwrites (writes `win_prob_gate (1).html`); reports are serialised by our code.
- DeepChecks 0.19 measures numeric drift with Kolmogorov–Smirnov (the roadmap says Wasserstein) and categorical with Cramér's V.

## Day 11: CI/CD with GitHub Actions (Docker moved to the end)

- `.github/workflows/ci-cd.yml`: quality (ruff lint) → tests (fast tier + coverage ≥ 70%) ∥ data-validation (pandera,
  Parquet build, `pytest -m slow`) → train (Prefect flow incl. DeepChecks gate; uploads `models/` + reports) → ml-tests
  (`pytest -m integration` on the downloaded models) → notify (Discord, always).
- Triggers: push and PR to main, weekly cron (Mon 03:00 UTC, continuous training), `workflow_dispatch` (manual retrain).
- `PIP_CONSTRAINT=requirements/lock.txt`: CI installs exactly the laptop's versions (lock = pip freeze; Windows-only pins are
  ignored on Linux because nothing requests them).
- `concurrency` cancels superseded runs; `permissions: contents: read`; Discord webhook only from GitHub Secrets.

### Deviations from the roadmap (state them in the report)
- **Docker and deploy jobs postponed:** Docker Desktop is not installed on the development machine, so the Docker module was
  moved to the end of the schedule. The workflow has a placeholder; GitHub's runners have Docker, so the jobs can be added
  without local Docker.
- **`ruff format --check` not enforced:** 47 files were never formatted by ruff and reformatting rewrites hand-aligned
  comments. Lint (`ruff check`) is enforced.
- To record after the first run on GitHub: cold vs warm pipeline duration, blocked-PR screenshot, manual-dispatch run.
