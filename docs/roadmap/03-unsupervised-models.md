# Module 3 — Unsupervised Models: PCA, Player-Role Clustering, Matchup Association Rules

**Brief objectives covered:** Dimensionality reduction, Clustering, Association
**Time budget:** Day 5
**Dependency order:** player statistics → PCA + clustering → association rules (the rules use cluster roles) → recommender (Module 4 uses roles too)

---

## A. Player statistics: `src/cricket/features/players.py`

Cluster batting and bowling **separately**. A player's batting and bowling profiles are different behaviours, and mixing them puts bowlers' (meaningless) batting numbers beside batters' bowling numbers. An all-rounder is then simply a player with a meaningful role in both tables.

```python
import pandas as pd
from cricket.config import NOT_A_DISMISSAL

MIN_BALLS = 120  # ~20 overs of evidence; below this, rates are noise

BAT_FEATURES = ["strike_rate", "average", "boundary_pct", "dot_pct", "balls_per_innings",
                "pp_share", "middle_share", "death_share", "entry_ball"]
BOWL_FEATURES = ["economy", "bowling_sr", "dot_pct", "boundary_pct", "wickets_per_innings",
                 "pp_share", "middle_share", "death_share"]

def _phase_flags(df):
    for p in ("powerplay", "middle", "death"):
        df[f"in_{p}"] = df.phase.eq(p)
    return df

def batting_stats(d: pd.DataFrame, min_balls: int = MIN_BALLS) -> pd.DataFrame:
    faced = _phase_flags(d[d.wides == 0].copy())          # wides are not balls faced
    faced["is4"] = faced.runs_batter.eq(4)
    faced["is6"] = faced.runs_batter.eq(6)
    faced["dot"] = faced.runs_batter.eq(0)
    s = faced.groupby("batter_id").agg(
        name=("batter", "last"), balls=("runs_batter", "size"), runs=("runs_batter", "sum"),
        fours=("is4", "sum"), sixes=("is6", "sum"), dots=("dot", "sum"),
        pp_share=("in_powerplay", "mean"), middle_share=("in_middle", "mean"),
        death_share=("in_death", "mean"), innings=("match_id", "nunique"))
    outs = d[(d.n_wickets > 0) & ~d.wicket_kind.isin(NOT_A_DISMISSAL)]
    dismissals = outs.groupby("player_out_id").size()
    entry = (faced.groupby(["match_id", "innings", "batter_id"]).legal_balls_so_far.min()
                  .groupby("batter_id").mean())            # proxy for batting position
    s["dismissals"] = dismissals.reindex(s.index).fillna(0)
    s["strike_rate"] = 100 * s.runs / s.balls
    s["average"] = s.runs / s.dismissals.clip(lower=1)
    s["boundary_pct"] = (s.fours + s.sixes) / s.balls
    s["dot_pct"] = s.dots / s.balls
    s["balls_per_innings"] = s.balls / s.innings
    s["entry_ball"] = entry.reindex(s.index)
    return s[s.balls >= min_balls].rename_axis("player_id").reset_index()

def bowling_stats(d: pd.DataFrame, min_balls: int = MIN_BALLS) -> pd.DataFrame:
    b = _phase_flags(d.copy())
    b["conceded"] = b.runs_total - b.byes - b.legbyes - b.penalty   # bowler isn't charged these
    b["dot"] = b.is_legal & b.runs_total.eq(0)
    b["boundary"] = b.runs_batter.isin([4, 6])
    s = b.groupby("bowler_id").agg(
        name=("bowler", "last"), balls=("is_legal", "sum"), conceded=("conceded", "sum"),
        wickets=("is_bowler_wicket", "sum"), dots=("dot", "sum"), boundaries=("boundary", "sum"),
        innings=("match_id", "nunique"), pp_share=("in_powerplay", "mean"),
        middle_share=("in_middle", "mean"), death_share=("in_death", "mean"))
    s["economy"] = s.conceded * 6 / s.balls
    s["bowling_sr"] = s.balls / s.wickets.clip(lower=1)
    s["dot_pct"] = s.dots / s.balls
    s["boundary_pct"] = s.boundaries / s.balls
    s["wickets_per_innings"] = s.wickets / s.innings
    return s[s.balls >= min_balls].rename_axis("player_id").reset_index()
```

> **Leakage note:** roles are descriptive (who a player *is*), so computing them on all seasons is fine for clustering and association. The **recommender** (Module 4) must not use future information. It computes its own rolling form features using only past matches.

---

## B. Dimensionality Reduction (PCA) + Clustering (`src/cricket/models/train_clustering.py`)

### B.1 Why PCA here
- The 8–9 features are **correlated** (strike rate ↔ boundary %, average ↔ balls per innings). PCA turns them into uncorrelated components and drops redundant variance.
- Keeping 90% of the variance usually leaves 4–5 components, so K-Means distances are less dominated by duplicated information.
- The first two components give a **2D map of all players** for the report and the viva.

### B.2 Pipeline and choice of k
```python
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cricket.config import RANDOM_STATE
from cricket.evaluation.tracking import log_experiment

def make_pipeline(k: int, use_pca: bool = True) -> Pipeline:
    steps = [("scale", StandardScaler())]
    if use_pca:
        steps.append(("pca", PCA(n_components=0.90, random_state=RANDOM_STATE)))
    steps.append(("km", KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE)))
    return Pipeline(steps)

def choose_k(X: pd.DataFrame, k_range=range(3, 9)) -> pd.DataFrame:
    rows = []
    for k in k_range:
        pipe = make_pipeline(k)
        labels = pipe.fit_predict(X)
        Z = pipe[:-1].transform(X)                 # the space K-Means actually clustered in
        rows.append({"k": k, "inertia": pipe["km"].inertia_,
                     "silhouette": silhouette_score(Z, labels),
                     "davies_bouldin": davies_bouldin_score(Z, labels)})
    return pd.DataFrame(rows)
```
**Choosing k:** plot inertia (elbow) and silhouette against k. Pick the k with the best silhouette in the **interpretable range 4–6**. Say explicitly in the report that interpretability was a criterion: roles are for humans.

### B.3 Experiments (log each one with silhouette and Davies–Bouldin computed in the **same scaled space** so they are comparable)

| ID | Method | Notes |
|---|---|---|
| CL1 | K-Means on scaled features, no PCA | Baseline |
| CL2 | Scaler → PCA(90%) → K-Means | Main model |
| CL3 | Scaler → PCA → Agglomerative (Ward) | Hierarchical alternative; also draw a dendrogram |
| CL4 | Scaler → PCA → Gaussian Mixture | Soft clustering: gives role *probabilities* (all-rounders straddle clusters) |

### B.4 Naming clusters automatically

K-Means cluster IDs are **arbitrary** and change between retrains (the label-switching problem). The API must return stable, meaningful names, so name clusters from their **centroids in the original feature space** with a greedy archetype match:

```python
BAT_ARCHETYPES = {
    "Powerplay Aggressor": lambda c: c.pp_share.rank() + c.strike_rate.rank(),
    "Finisher":            lambda c: c.death_share.rank() + c.strike_rate.rank(),
    "Anchor":              lambda c: c.average.rank() + c.balls_per_innings.rank(),
    "Lower Order":         lambda c: c.entry_ball.rank() - c.average.rank(),
}
BOWL_ARCHETYPES = {
    "Powerplay Specialist":    lambda c: c.pp_share.rank() + c.dot_pct.rank(),
    "Death Specialist":        lambda c: c.death_share.rank() + c.wickets_per_innings.rank(),
    "Middle-overs Controller": lambda c: c.middle_share.rank() - c.economy.rank(),
    "Strike Bowler":           lambda c: -c.bowling_sr.rank(),
}

def name_clusters(stats: pd.DataFrame, labels: np.ndarray, features, archetypes) -> dict[int, str]:
    centroids = stats[features].groupby(labels).mean()
    names, free = {}, set(centroids.index)
    for name, score in archetypes.items():
        if not free:
            break
        s = score(centroids).loc[list(free)]
        best = s.idxmax()
        names[best] = name
        free.remove(best)
    for i, c in enumerate(sorted(free)):           # leftover clusters when k > archetypes
        names[c] = f"Utility {i + 1}"
    return names
```
After the first run, **inspect the centroid table by hand** and check the names make cricket sense (e.g. the "Finisher" cluster should have the highest `death_share`). Put that table in the report.

### B.5 Fit and package

```python
def fit_roles(stats: pd.DataFrame, features, archetypes, k: int):
    pipe = make_pipeline(k)
    labels = pipe.fit_predict(stats[features])
    names = name_clusters(stats, labels, features, archetypes)
    Z = pipe[:-1].transform(stats[features])
    out = stats[["player_id", "name"]].copy()
    out["role"] = [names[l] for l in labels]
    out["pc1"], out["pc2"] = Z[:, 0], Z[:, 1]
    return pipe, names, out

def train_clustering(deliveries):
    from cricket.features.players import BAT_FEATURES, BOWL_FEATURES, batting_stats, bowling_stats
    bat, bowl = batting_stats(deliveries), bowling_stats(deliveries)
    results = {}
    for kind, stats, feats, arch in [("bat", bat, BAT_FEATURES, BAT_ARCHETYPES),
                                     ("bowl", bowl, BOWL_FEATURES, BOWL_ARCHETYPES)]:
        ks = choose_k(stats[feats])
        cand = ks[ks.k.between(4, 6)]
        k = int(cand.loc[cand.silhouette.idxmax(), "k"])
        pipe, names, table = fit_roles(stats, feats, arch, k)
        sil = float(ks.loc[ks.k == k, "silhouette"].iloc[0])
        log_experiment("clustering", f"{kind}_kmeans_pca_k{k}", params={"k": k},
                       metrics={"silhouette": sil,
                                "explained_var": float(pipe["pca"].explained_variance_ratio_.sum()),
                                "n_components": int(pipe["pca"].n_components_)})
        results[kind] = {"pipeline": pipe, "names": names, "table": table, "k_search": ks,
                         "features": feats}
    bat_t = results["bat"]["table"][["player_id", "name", "role"]].rename(columns={"role": "bat_role"})
    bowl_t = results["bowl"]["table"][["player_id", "name", "role"]].rename(columns={"role": "bowl_role"})
    roles = bat_t.merge(bowl_t, on="player_id", how="outer", suffixes=("", "_bowl"))
    roles["name"] = roles["name"].fillna(roles.pop("name_bowl"))   # merge on ID only; names can differ
    return {"task": "clustering", "model": results, "roles": roles,
            "metrics": {f"{k}_silhouette": float(r["k_search"].silhouette.max())
                        for k, r in results.items()},
            "primary_metric": ("bat_silhouette", True)}
```

### B.6 Report figures
1. Elbow and silhouette vs k (batting and bowling)
2. Cumulative explained-variance curve for PCA
3. **PCA biplot**: PC1 vs PC2 scatter coloured by role, with loading arrows for each feature. This explains what each axis means, e.g. "PC1 ≈ aggression, PC2 ≈ phase".
4. Centroid table (original units) per role
5. Players per role, with 3 example famous names each (good for the viva)

---

## C. Association Rules: Matchup Patterns (`src/cricket/models/train_association.py`)

### C.1 Why role-level, not player-level
Profiling showed 10,885 batter–bowler pairs, a **median of 5 balls per pair**, and only 288 pairs with 30 or more balls. Any rule about a specific pair has tiny support and an unreliable confidence. Lifting players to **roles** pools the evidence: "Finishers vs Death Specialists in the death overs" has thousands of balls.

### C.2 Transactions: `src/cricket/features/matchups.py`
Each ball the batter faced is one transaction (basket) of items:
`{phase=death, bat_role=Finisher, bowl_role=Death Specialist, outcome=six}`

```python
import numpy as np
import pandas as pd

def ball_outcome(d: pd.DataFrame) -> np.ndarray:
    conds = [d.is_bowler_wicket, d.runs_batter.eq(6), d.runs_batter.eq(4),
             d.runs_batter.between(1, 3), d.runs_total.eq(0) & d.is_legal]
    return np.select(conds, ["wicket", "six", "four", "runs_1_3", "dot"], default="extra")

def build_transactions(d: pd.DataFrame, roles: pd.DataFrame) -> pd.DataFrame:
    bat = roles.dropna(subset=["bat_role"]).set_index("player_id").bat_role
    bowl = roles.dropna(subset=["bowl_role"]).set_index("player_id").bowl_role
    faced = d[d.wides == 0]
    return pd.DataFrame({
        "phase": faced.phase.to_numpy(),
        "bat_role": faced.batter_id.map(bat).fillna("Unclassified").to_numpy(),
        "bowl_role": faced.bowler_id.map(bowl).fillna("Unclassified").to_numpy(),
        "outcome": ball_outcome(faced),
    })

def to_onehot(t: pd.DataFrame) -> pd.DataFrame:
    return pd.get_dummies(t, prefix=list(t.columns), prefix_sep="=").astype(bool)

def head_to_head(d: pd.DataFrame, min_balls: int = 20) -> pd.DataFrame:
    """Raw pair stats, used only where the sample is big enough."""
    f = d[d.wides == 0].assign(
        out=lambda x: x.is_bowler_wicket & x.player_out_id.eq(x.batter_id))
    h = f.groupby(["batter_id", "bowler_id"]).agg(
        batter=("batter", "last"), bowler=("bowler", "last"), balls=("runs_batter", "size"),
        runs=("runs_batter", "sum"), dismissals=("out", "sum")).reset_index()
    h["strike_rate"] = 100 * h.runs / h.balls
    return h[h.balls >= min_balls]
```

### C.3 Mining
```python
import time
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth

def mine_rules(onehot: pd.DataFrame, min_support=0.003, min_lift=1.05, algo=fpgrowth):
    t0 = time.perf_counter()
    freq = algo(onehot, min_support=min_support, use_colnames=True, max_len=4)
    elapsed = time.perf_counter() - t0
    rules = association_rules(freq, num_itemsets=len(onehot), metric="lift", min_threshold=min_lift)
    only_outcome = rules.consequents.apply(lambda s: all(i.startswith("outcome=") for i in s))
    no_outcome_lhs = ~rules.antecedents.apply(lambda s: any(i.startswith("outcome=") for i in s))
    rules = rules[only_outcome & no_outcome_lhs].sort_values("lift", ascending=False)
    rules["antecedents"] = rules.antecedents.apply(sorted)   # frozenset → list (serialisable)
    rules["consequents"] = rules.consequents.apply(sorted)
    return rules[["antecedents", "consequents", "support", "confidence", "lift",
                  "leverage", "conviction"]].reset_index(drop=True), elapsed
```
Task entry point used by the Prefect flow:
```python
from cricket.evaluation.tracking import log_experiment
from cricket.features.matchups import build_transactions, head_to_head, to_onehot

def train_association(deliveries, roles):
    onehot = to_onehot(build_transactions(deliveries, roles))
    rules_ap, t_ap = mine_rules(onehot, algo=apriori)       # AR1
    rules, t_fp = mine_rules(onehot, algo=fpgrowth)         # AR2 (kept)
    metrics = {"n_rules": len(rules), "apriori_sec": t_ap, "fpgrowth_sec": t_fp,
               "top_lift": float(rules.lift.max()) if len(rules) else 0.0}
    log_experiment("association", "fpgrowth_role_level", {"min_support": 0.003}, metrics)
    return {"task": "association", "model": None, "model_name": "fpgrowth",
            "rules": rules, "head_to_head": head_to_head(deliveries),
            "metrics": metrics, "primary_metric": None}
```

Only keep rules of the form **context → outcome**. Rules like `{outcome=dot} → {phase=powerplay}` are true but useless to a captain.

### C.4 Experiments

| ID | Experiment | What to report |
|---|---|---|
| AR1 | Apriori, min_support 0.003 | Number of itemsets and rules, runtime |
| AR2 | FP-Growth, same settings | Same rules (sanity check), faster runtime: explain why |
| AR3 | Support sweep 0.001 / 0.003 / 0.01 / 0.03 | Rules vs support curve: low support gives many unreliable rules, high support gives only obvious ones |
| AR4 | Player-level pairs (`batter=X, bowler=Y`) at the same thresholds | Almost no rules survive. This is evidence for the role-level design. |

### C.5 How to interpret one rule (practise saying this)
`{phase=death, bowl_role=Death Specialist} → {outcome=dot}`, support 0.012, confidence 0.36, lift 1.12:
- **Support 0.012:** 1.2% of all balls are death-over balls from death specialists that end in a dot.
- **Confidence 0.36:** 36% of balls in that context are dots.
- **Lift 1.12:** dots are 12% more likely in that context than overall. Lift > 1 is a positive association, lift = 1 means independent.
- Association ≠ causation. Rules describe co-occurrence in historical data.

---

## Testing guide (Module 3)

### Unit tests: `tests/unit/test_players.py`, `test_matchups.py`
Build tiny synthetic delivery frames (5–10 rows) where you know the right answer.

| Test | Assertion |
|---|---|
| `test_wides_not_counted_as_balls_faced` | 3 legal + 1 wide → `balls == 3` |
| `test_byes_not_charged_to_bowler` | A 4-bye ball adds 0 to `conceded` |
| `test_run_out_not_bowler_wicket` | `wickets == 0` for a bowler whose only "wicket" was a run out |
| `test_strike_rate_formula` | 30 runs off 20 balls → `strike_rate == 150` |
| `test_average_with_no_dismissals` | 50 runs, 0 outs → `average == 50` (no division by zero) |
| `test_min_balls_filter` | A player under `min_balls` is excluded |
| `test_ball_outcome_priority` | Wicket on a ball with runs → `"wicket"`; a wide → `"extra"`; a six → `"six"` |
| `test_onehot_one_item_per_column_group` | Every onehot row has exactly 4 `True` values (one per group) |

### ML tests: `tests/ml/test_unsupervised.py`
| Test | Assertion |
|---|---|
| `test_every_player_one_role` | Each qualifying player has exactly 1 bat role (and 1 bowl role where applicable) |
| `test_role_names_unique` | Number of unique names == k |
| `test_pca_variance_kept` | `explained_variance_ratio_.sum() >= 0.90` |
| `test_silhouette_floor` | Silhouette > 0.15 (real-world cricket data is not perfectly separable; set the floor below what you achieve) |
| `test_clustering_deterministic` | Two fits with `random_state=42` give identical labels |
| `test_finisher_has_highest_death_share` | The cluster named "Finisher" has the max `death_share` centroid (proves naming logic) |
| `test_known_players` | Pick 3 players you know (e.g. a well-known opener, a death bowler) and assert sensible roles. This is a "domain sanity" test. |
| `test_rule_metrics_valid` | 0 < support ≤ 1, 0 < confidence ≤ 1, lift ≥ `min_lift` |
| `test_rules_consequent_is_outcome` | Every consequent item starts with `outcome=` |
| `test_rule_support_oracle` | Recompute one rule's support by counting rows in the transaction table and compare (within 1e-9). This tests the library usage, not just shapes. |
| `test_apriori_equals_fpgrowth` | Same set of frequent itemsets at the same support |

Oracle test example:
```python
def test_rule_support_oracle(transactions, rules):
    r = rules.iloc[0]
    mask = pd.Series(True, index=transactions.index)
    for item in r.antecedents + r.consequents:
        col, val = item.split("=", 1)
        mask &= transactions[col].eq(val)
    assert abs(mask.mean() - r.support) < 1e-9
```

---

## Definition of done
- [ ] `roles.parquet` with bat_role / bowl_role for every qualifying player
- [ ] CL1–CL4 and AR1–AR4 logged
- [ ] Figures: elbow/silhouette, explained variance, biplot, centroid table, rules table (top 10 by lift)
- [ ] `matchup_rules.parquet` and `head_to_head.parquet` saved for the API

---

## Viva concepts (Module 3)

**Learn these:**
- **PCA:** standardise first (why), covariance matrix, eigenvectors/eigenvalues, explained variance ratio, loadings, reconstruction, PCA is linear and unsupervised; t-SNE/UMAP are non-linear alternatives used only for visualisation
- **Curse of dimensionality** and why distance-based methods suffer
- **K-Means:** objective (within-cluster sum of squares), Lloyd's algorithm, k-means++ initialisation, `n_init`, assumes spherical, similar-size clusters, sensitive to scale and outliers
- **Choosing k:** elbow, silhouette (−1…1, cohesion vs separation), Davies–Bouldin (lower is better)
- **Hierarchical clustering:** Ward linkage, dendrograms; **GMM:** soft assignment, EM algorithm; **DBSCAN:** density, no k, finds noise
- **Label switching** and why you name clusters from centroids
- **Association rules:** itemset, support, confidence, lift, leverage, conviction; Apriori principle (any subset of a frequent itemset is frequent, which allows pruning); FP-Growth (FP-tree, no candidate generation, faster); the rare-itemset problem; association vs causation

**Likely questions and short answers:**
1. *Why standardise before PCA?* PCA maximises variance. Unscaled, `balls_per_innings` (tens) would dominate `dot_pct` (0–1) purely because of units.
2. *How many components did you keep and why?* Enough to explain 90% of the variance (about 4–5). Below that we lose real structure; above it we keep noise.
3. *What does PC1 mean?* (Read it from your loadings, e.g.) "High loadings on strike rate and boundary %, so PC1 is an aggression axis."
4. *How do you know your clusters are meaningful?* Three checks: a silhouette well above 0, centroids that match cricket intuition (the finisher cluster has the highest death share), and known players landing where experts would put them.
5. *Why not run association rules directly on batter–bowler pairs?* The median pair has faced only 5 balls, so support is tiny and confidence is noise. Rolling up to roles gives statistically meaningful rules.
6. *Why is FP-Growth faster than Apriori?* Apriori generates candidates and rescans the data at every level. FP-Growth compresses the data into a tree once and mines it recursively without generating candidates.
7. *What does lift < 1 mean?* A negative association: the outcome is *less* likely in that context than on average. It's useful for spotting matchups to avoid.
