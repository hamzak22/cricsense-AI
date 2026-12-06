# Report notes: findings log

A running record of findings to use when writing the report (Days 12–13). Each entry follows the
report's format, **claim → evidence → explanation**, and says which report section it belongs in.
Numbers come from `reports/win_prob_results.csv`, `reports/experiments.csv` and
`notebooks/02_win_prob.ipynb`. Re-check them if the data or models change.

---

## ★ Highlight: recovering from the wickets blind spot (win probability)

**Report sections:** §4 ML experiments (as a case study), §7 Testing & ML validation, §11 Observation 3.
**Figure:** `reports/figures/09_win_prob_wickets_fix.png`.

### What happened

| Step | What we saw |
|---|---|
| 1. Shipped v1 | Test season (2026) ROC-AUC **0.917**, log loss 0.382. All automated tests passed. |
| 2. Manual check | Chasing 175, all out for 150 after 16.2 overs → the model said **P(win) = 0.85**. |
| 3. Diagnosis A | Training drops decided states (all out, target reached, overs used up), so the model had **never seen `wickets_left = 0`**. A tree can't extrapolate, so it answered "10 down" exactly like "9 down". |
| 4. Diagnosis B | Even for live states, 25 needed off 22 balls gave **0.85 for 6, 7, 8 and 9 down alike**. Only 554 training balls had 1 wicket left, so `wickets_left` alone was too weak a signal to split on. |
| 5. Wrong first guess | We assumed the leaf-size limit (`min_child_samples = 2000`) was the cause. Testing showed it wasn't: even at 100, the states stayed identical. |
| 6. Fix A: rule layer | `predict_win_prob` (`src/cricket/models/predict.py`) rejects impossible inputs and answers decided states with a rule: target reached → 1.0, all out or overs used up → 0.0, tie → 0.5. Only live states reach the model. |
| 7. Fix B: feature | New feature **`runs_per_wicket` = runs needed ÷ wickets in hand**, with a monotone (−1) constraint. It ties the wickets to the size of the job. |
| 8. Lock it in | New ML test `test_late_wickets_lower_win_prob` (each wicket from 7 to 9 down must cost > 5 points of P(win)) plus unit tests for the rule layer. v1 fails the new test; v2 passes. |

### Evidence

Behaviour (25 needed off 22 balls):

| Wickets down | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|
| v1 P(win) | 0.921 | 0.851 | 0.851 | 0.851 | 0.851 | 0.851 |
| v2 P(win) | 0.933 | 0.862 | 0.847 | 0.775 | **0.406** | **0.000** (rule) |

Metrics, same 2026 test season (both trained on 2016–2025):

| Model | ROC-AUC | Log loss | Brier |
|---|---|---|---|
| v1 (no `runs_per_wicket`) | 0.9165 | 0.3818 | 0.1270 |
| v2 (final) | **0.9198** | **0.3747** | **0.1239** |

### Why it matters (the point to make in the report and viva)

- **Good aggregate metrics hid a serious flaw.** Late-wicket states are a small share of all balls, so getting them
  wrong barely moved AUC or log loss. The fix improved the metrics only slightly, but it changed the model's
  answer in exactly the situations a broadcaster would show on screen.
- **Behavioural tests catch what metrics can't.** This is the argument for CheckList-style directional tests
  (Ribeiro et al., 2020). The existing directional test compared 3 down with 7 down, a big, common gap, and missed the late-innings case.
- **Separate decided facts from uncertain predictions.** ML models should only answer questions inside their
  training distribution. A thin rule layer in front of the model is the standard fix.
- **Diagnose before tuning.** The obvious hypothesis (leaf size) was tested and rejected. The working fix
  came from giving the model a better signal, not from turning a hyper-parameter.

---

## Win probability: other findings

### `target_runs` lets trees memorise matches (overfitting)
**Sections:** §4, §11 Observation 3.
- **Claim:** default LightGBM (WP3) memorises match outcomes rather than learning chase dynamics.
- **Evidence:** WP3 train ROC-AUC 0.999 vs validation 0.840, and the worst validation log loss (0.871).
- **Explanation:** `target_runs` is the same on every ball of a match and nearly unique to it (each value covers about
  2.4 training matches), so a tree can use it as a match ID and look up who won. WP4/WP5 drop `target_runs` and
  `venue` and use small trees (7 leaves, ≥ 2,000 balls per leaf). The train–valid gap closes, and WP5 (monotone) has the best
  validation log loss (0.336).
- **Viva point:** this is *group leakage inside the training set*, the same reason we never split balls randomly.

### 2026 calibration drift
**Sections:** §7 (drift findings), §12 Limitations.
- **Claim:** the model under-estimates chasing teams in the 2026 test season.
- **Evidence:** calibration curve (`06_win_prob_calibration.png`) sits above the diagonal. Chasing teams won **67%** of
  clean 2026 matches vs 45% in 2025 and about 55% over 2016–2025.
- **Explanation:** a season-level shift (pitches, dew, team strength) that no in-match feature can see. Ranking is still
  good (test AUC 0.92). Fixes: recalibrate on recent matches (isotonic/Platt), add a recent chase-success feature,
  and let the Day 9 DeepChecks drift checks flag it.

### Final model selection
**Sections:** §4, §11 Observation 1.
- WP5 `lgbm_monotone`, chosen on validation (2025) log loss 0.336, then refit on 2016–2025.
- Test (2026): ROC-AUC 0.920, log loss 0.375, Brier 0.124, accuracy 81.7%.
- The baseline WP1 (3-feature logistic regression) has validation log loss 0.352. The final model beats it while also being
  monotone, so it passes every behavioural test.
