"""Player-role clustering: standardise -> PCA (90% variance) -> K-Means (CL1-CL4).

Batting and bowling are clustered separately (see cricket.features.players).

Protocol:
  1. Choose k: silhouette over k = 2..8, picked inside the interpretable range 4-6
     (roles are for humans, so interpretability is a stated criterion).
  2. Compare four methods at that k (CL1 no PCA, CL2 PCA + K-Means, CL3 Ward,
     CL4 Gaussian mixture). Their silhouette and Davies-Bouldin scores are all
     computed in the *same* standardised feature space, so they are comparable.
  3. Keep CL2 and name its clusters from their centroids (archetype matching).

There is no train/test split here: clustering is descriptive and has no label.
Quality is judged by silhouette, by centroids that make cricket sense and by
well-known players landing in sensible roles (tests/ml/test_unsupervised.py).

Run it:  python -m cricket.models.train_clustering
"""

from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cricket.config import RANDOM_STATE
from cricket.evaluation.tracking import log_experiment
from cricket.features.players import BAT_FEATURES, BOWL_FEATURES, batting_stats, bowling_stats
from cricket.logging_utils import get_logger

log = get_logger(__name__)

PCA_VARIANCE = 0.90
K_RANGE = range(2, 9)          # searched (for the elbow / silhouette plots)
K_INTERPRETABLE = (4, 6)       # allowed (enough roles to be useful, few enough to name)
N_INIT = 500                   # K-Means restarts: see make_pipeline
STABILITY_RUNS = 10            # row shuffles used to measure how stable the partition is
UNCERTAIN = 0.6                # GMM: a player whose top role probability is below this straddles

# ---------- naming clusters ----------
# K-Means cluster numbers are arbitrary and change between retrains (label switching),
# so the API must name clusters from what they contain. Each archetype scores a
# centroid written in z-scores (how many standard deviations above the average
# player it is on each feature). Ordered by priority: with k clusters, the first k
# archetypes are used; beyond the list, clusters are called "Utility n".
#
# Why not the roadmap's greedy rank matching? Tried first: it named the middle order
# "Finisher" (a rank tie broken by dictionary order) and the economical spinners
# "Strike Bowler". Here every name is assigned at once by the Hungarian algorithm,
# which maximises the total score, and the scores use z-scores, not ranks, so the
# size of a difference counts, not just its order. The names were then checked
# against the centroid table and the players in each cluster: e.g. the PSL's new-ball
# quicks (Shaheen, Amir, Hasan Ali) also bowl most death overs, so a separate "Death
# Specialist" cluster does not exist at k = 4, and the top order splits by tempo
# (Openers: Babar, Fakhar, Rizwan; SR ~147) rather than by phase (Anchors: SR ~116).
# Details: docs/report-notes.md.
Archetypes = dict[str, Callable[[pd.DataFrame], pd.Series]]

BAT_ARCHETYPES: Archetypes = {
    "Opener":                lambda z: z.pp_share + z.strike_rate,
    "Anchor":                lambda z: z.balls_per_innings - z.strike_rate,
    "Lower-order Finisher":  lambda z: z.death_share + z.entry_ball,
    "Middle Order":          lambda z: z.middle_share,
    "Top-order Accumulator": lambda z: z.average + z.middle_share,   # only used when k >= 5
    "Tail-ender":            lambda z: z.entry_ball - z.strike_rate,
}
BOWL_ARCHETYPES: Archetypes = {
    "Strike Pacer":            lambda z: z.pp_share + z.wickets_per_innings,
    "Middle-overs Controller": lambda z: z.middle_share - z.economy,
    "Change Bowler":           lambda z: z.bowling_sr - z.wickets_per_innings,
    "Support Seamer":          lambda z: z.economy - z.pp_share,
    "Death Specialist":        lambda z: z.death_share,               # only used when k >= 5
    "Strike Bowler":           lambda z: -z.bowling_sr,
}


def centroid_zscores(stats: pd.DataFrame, labels: np.ndarray, features: list[str]) -> pd.DataFrame:
    """Cluster centroids in standard deviations from the average qualifying player."""
    x = stats[features]
    return (x.groupby(labels).mean() - x.mean()) / x.std()


def name_clusters(stats: pd.DataFrame, labels: np.ndarray, features: list[str],
                  archetypes: Archetypes) -> dict[int, str]:
    """Map each cluster id to a unique role name (optimal one-to-one assignment)."""
    z = centroid_zscores(stats, labels, features)
    used = list(archetypes)[:len(z)]
    score = np.array([archetypes[a](z).to_numpy() for a in used])   # archetype x cluster
    rows, cols = linear_sum_assignment(score, maximize=True)
    names = {int(z.index[c]): used[r] for r, c in zip(rows, cols, strict=True)}
    for i, c in enumerate(c for c in z.index if c not in names):     # k > len(archetypes)
        names[int(c)] = f"Utility {i + 1}"
    return names


# ---------- pipelines and k ----------

def make_pipeline(k: int, use_pca: bool = True, method: str = "kmeans") -> Pipeline:
    """Standardise -> (PCA) -> clusterer.

    Why n_init=500 (sklearn's default is 1, the roadmap said 20)? With 20 restarts the
    batting partition depended on the order of the rows: shuffling them gave
    partitions with almost the same inertia (545.4 / 544.1 / 543.9) but very different
    members (ARI as low as 0.34). The data has several near-equal local optima, so
    K-Means needs many restarts to find the best one reliably. ~150 players make 500
    restarts cheap (well under a second per fit).
    """
    steps = [("scale", StandardScaler())]
    if use_pca:
        steps.append(("pca", PCA(n_components=PCA_VARIANCE, random_state=RANDOM_STATE)))
    if method == "kmeans":
        steps.append(("km", KMeans(n_clusters=k, n_init=N_INIT, random_state=RANDOM_STATE)))
    elif method == "ward":
        steps.append(("ward", AgglomerativeClustering(n_clusters=k, linkage="ward")))
    elif method == "gmm":
        steps.append(("gmm", GaussianMixture(n_components=k, covariance_type="full",
                                             n_init=10, random_state=RANDOM_STATE)))
    else:
        raise ValueError(f"unknown method {method!r}")
    return Pipeline(steps)


def choose_k(X: pd.DataFrame, k_range=K_RANGE) -> pd.DataFrame:
    """Inertia, silhouette and Davies-Bouldin of PCA + K-Means for each k.

    Scored in the PCA space, which is the space K-Means actually clustered in.
    """
    rows = []
    for k in k_range:
        pipe = make_pipeline(k)
        labels = pipe.fit_predict(X)
        Z = pipe[:-1].transform(X)
        rows.append({"k": k, "inertia": pipe["km"].inertia_,
                     "silhouette": silhouette_score(Z, labels),
                     "davies_bouldin": davies_bouldin_score(Z, labels)})
    return pd.DataFrame(rows)


def pick_k(k_search: pd.DataFrame, allowed: tuple[int, int] = K_INTERPRETABLE) -> int:
    cand = k_search[k_search.k.between(*allowed)]
    return int(cand.loc[cand.silhouette.idxmax(), "k"])


def stability(X: pd.DataFrame, k: int, runs: int = STABILITY_RUNS) -> float:
    """Mean ARI between the CL2 partition and refits on shuffled rows.

    1.0 = the same players always end up together, whatever the row order.
    """
    base = make_pipeline(k).fit_predict(X)
    scores = []
    for seed in range(1, runs + 1):
        order = X.sample(frac=1, random_state=seed).index
        labels = pd.Series(make_pipeline(k).fit_predict(X.loc[order]), index=order)
        scores.append(adjusted_rand_score(base, labels.loc[X.index]))
    return float(np.mean(scores))


# ---------- CL1-CL4 ----------

METHODS = {  # id: (use_pca, method)
    "CL1_kmeans_no_pca": (False, "kmeans"),
    "CL2_kmeans_pca": (True, "kmeans"),
    "CL3_ward_pca": (True, "ward"),
    "CL4_gmm_pca": (True, "gmm"),
}
MAIN = "CL2_kmeans_pca"


def compare_methods(X: pd.DataFrame, k: int) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Fit CL1-CL4 at the same k and score them in one common space.

    The common space is the standardised features (before PCA): scoring CL1 in its
    own space and CL2 in PCA space would compare different rulers.
    ARI (adjusted Rand index) says how far each method agrees with CL2: 1 = same
    partition, 0 = no more agreement than chance.
    """
    Xs = StandardScaler().fit_transform(X)
    labels, rows = {}, []
    for name, (use_pca, method) in METHODS.items():
        pipe = make_pipeline(k, use_pca, method)
        labels[name] = pipe.fit_predict(X)
        row = {"model": name, "silhouette": silhouette_score(Xs, labels[name]),
               "davies_bouldin": davies_bouldin_score(Xs, labels[name]),
               "smallest_cluster": int(np.bincount(labels[name]).min())}
        if method == "gmm":
            top = pipe.predict_proba(X).max(axis=1)
            row["mean_top_prob"] = float(top.mean())
            row["share_uncertain"] = float((top < UNCERTAIN).mean())
        rows.append(row)
    out = pd.DataFrame(rows).set_index("model")
    out["ari_vs_cl2"] = [adjusted_rand_score(labels[MAIN], labels[m]) for m in out.index]
    return out, labels


# ---------- fit and package ----------

def fit_roles(stats: pd.DataFrame, features: list[str], archetypes: Archetypes, k: int):
    """Fit CL2 and return (pipeline, names, per-player table)."""
    pipe = make_pipeline(k)
    labels = pipe.fit_predict(stats[features])
    names = name_clusters(stats, labels, features, archetypes)
    Z = pipe[:-1].transform(stats[features])
    table = stats[["player_id", "name", "balls", *features]].copy()
    table.insert(2, "role", [names[int(c)] for c in labels])
    table.insert(3, "cluster", labels)
    table["pc1"], table["pc2"] = Z[:, 0], Z[:, 1]
    return pipe, names, table


def assign_roles(pipe: Pipeline, names: dict[int, str], stats: pd.DataFrame,
                 features: list[str]) -> list[str]:
    """Role names for (new) players' stat rows, using a fitted CL2 pipeline."""
    return [names[int(c)] for c in pipe.predict(stats[features])]


def _profile(kind: str, stats: pd.DataFrame, features: list[str], archetypes: Archetypes):
    ks = choose_k(stats[features])
    k = pick_k(ks)
    methods, _ = compare_methods(stats[features], k)
    pipe, names, table = fit_roles(stats, features, archetypes, k)
    pca = pipe["pca"]
    sil_pca = float(ks.loc[ks.k == k, "silhouette"].iloc[0])
    stable = stability(stats[features], k)

    for model, r in methods.iterrows():
        metrics = {c: v for c, v in r.items() if pd.notna(v)}
        if model == MAIN:
            metrics |= {"silhouette_pca_space": sil_pca, "stability_ari": stable,
                        "explained_var": float(pca.explained_variance_ratio_.sum()),
                        "n_components": int(pca.n_components_)}
        log_experiment("clustering", f"{kind}_{model}", {"k": k}, metrics)

    centroids = table.groupby("role")[features].mean()
    centroids.insert(0, "players", table.role.value_counts())
    loadings = pd.DataFrame(pca.components_.T, index=features,
                            columns=[f"PC{i + 1}" for i in range(pca.n_components_)])
    log.info("%s: k=%d, %d PCs keep %.1f%% variance, stability ARI %.3f, roles %s", kind, k,
             pca.n_components_, 100 * pca.explained_variance_ratio_.sum(), stable,
             table.role.value_counts().to_dict())
    return {"pipeline": pipe, "names": names, "k": k, "features": features, "table": table,
            "k_search": ks, "methods": methods, "centroids": centroids, "loadings": loadings,
            "silhouette": sil_pca, "stability": stable}


def train_clustering(deliveries: pd.DataFrame) -> dict:
    bat, bowl = batting_stats(deliveries), bowling_stats(deliveries)
    results = {"bat": _profile("bat", bat, BAT_FEATURES, BAT_ARCHETYPES),
               "bowl": _profile("bowl", bowl, BOWL_FEATURES, BOWL_ARCHETYPES)}

    bat_t = results["bat"]["table"][["player_id", "name", "role"]].rename(
        columns={"role": "bat_role"})
    bowl_t = results["bowl"]["table"][["player_id", "name", "role"]].rename(
        columns={"role": "bowl_role"})
    roles = bat_t.merge(bowl_t, on="player_id", how="outer", suffixes=("", "_bowl"))
    roles["name"] = roles["name"].fillna(roles.pop("name_bowl"))   # merged on ID; names can differ
    roles = roles.sort_values("name").reset_index(drop=True)

    return {
        "task": "clustering",
        "model": results,
        "model_name": "kmeans_pca",
        "roles": roles,
        "metrics": {f"{kind}_{m}": r[m] for kind, r in results.items()
                    for m in ("silhouette", "stability")},
        "primary_metric": ("bat_silhouette", True),
    }


def main() -> None:
    from cricket.config import PROCESSED_DIR
    from cricket.features.common import load_tables

    _, deliveries, _ = load_tables()
    result = train_clustering(deliveries)
    for kind, r in result["model"].items():
        print(f"\n===== {kind}: k={r['k']}  stability ARI {r['stability']:.3f}")
        print(r["methods"].round(3).to_string())
        print(r["centroids"].round(2).to_string())
    path = PROCESSED_DIR / "roles.parquet"
    result["roles"].to_parquet(path, index=False)
    print(f"\n{len(result['roles'])} players with a role -> {path}")


if __name__ == "__main__":
    main()
