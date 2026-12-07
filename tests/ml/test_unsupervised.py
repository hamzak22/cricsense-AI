"""ML tests for player-role clustering and matchup association rules.

Run on the real processed data (a few seconds), so marked `integration` and skipped
when data/processed/ has not been built.
"""

import pandas as pd
import pytest
from mlxtend.frequent_patterns import apriori, fpgrowth

from cricket.config import PROCESSED_DIR
from cricket.evaluation import tracking
from cricket.features.common import load_tables
from cricket.features.matchups import H2H_MIN_BALLS, UNCLASSIFIED, to_onehot
from cricket.models.train_association import (
    MIN_LIFT,
    filter_rules,
    frequent_itemsets,
    same_itemsets,
    train_association,
)
from cricket.models.train_clustering import (
    BAT_ARCHETYPES,
    BOWL_ARCHETYPES,
    PCA_VARIANCE,
    assign_roles,
    fit_roles,
    train_clustering,
)

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def deliveries():
    if not (PROCESSED_DIR / "deliveries.parquet").exists():
        pytest.skip("processed data not built; run the Day 1 pipeline first")
    return load_tables()[1]


@pytest.fixture(scope="module")
def bundles(deliveries, tmp_path_factory):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(tracking, "EXPERIMENTS_CSV", tmp_path_factory.mktemp("exp") / "e.csv")
        cl = train_clustering(deliveries)
        ar = train_association(deliveries, cl["roles"], compare_fpgrowth=False)
    return cl, ar


@pytest.fixture(scope="module")
def cl(bundles):
    return bundles[0]


@pytest.fixture(scope="module")
def ar(bundles):
    return bundles[1]


def role_of(cl, kind: str, name: str) -> str:
    t = cl["model"][kind]["table"]
    return t.loc[t.name == name, "role"].item()


# ---------- clustering ----------

@pytest.mark.parametrize("kind", ["bat", "bowl"])
def test_every_player_one_role(cl, kind):
    t = cl["model"][kind]["table"]
    assert t.player_id.is_unique
    assert t.role.notna().all()


def test_roles_table_one_row_per_player(cl):
    roles = cl["roles"]
    assert roles.player_id.is_unique
    assert roles[["bat_role", "bowl_role"]].notna().any(axis=1).all()
    assert roles.name.notna().all()


@pytest.mark.parametrize("kind", ["bat", "bowl"])
def test_role_names_unique(cl, kind):
    r = cl["model"][kind]
    assert len(set(r["names"].values())) == r["k"] == r["table"].role.nunique()


@pytest.mark.parametrize("kind", ["bat", "bowl"])
def test_k_in_interpretable_range(cl, kind):
    assert 4 <= cl["model"][kind]["k"] <= 6


@pytest.mark.parametrize("kind", ["bat", "bowl"])
def test_pca_variance_kept(cl, kind):
    pca = cl["model"][kind]["pipeline"]["pca"]
    assert pca.explained_variance_ratio_.sum() >= PCA_VARIANCE
    assert pca.n_components_ < len(cl["model"][kind]["features"])   # it did reduce


@pytest.mark.parametrize("kind", ["bat", "bowl"])
def test_silhouette_floor(cl, kind):
    # We get ~0.25. Cricket careers are a continuum, not separate blobs, so the floor
    # is well above 0 (real structure) but well below what we achieve.
    assert cl["model"][kind]["silhouette"] > 0.15


def test_clustering_deterministic(cl):
    r = cl["model"]["bat"]
    t = r["table"]
    _, _, again = fit_roles(t, r["features"], BAT_ARCHETYPES, r["k"])
    assert (again.role.to_numpy() == t.role.to_numpy()).all()


@pytest.mark.parametrize("kind", ["bat", "bowl"])
def test_partition_stable_under_row_order(cl, kind):
    """Regression test: with 20 K-Means restarts the batting roles changed when the
    rows were shuffled (ARI down to 0.34). n_init=500 must keep them stable."""
    assert cl["model"][kind]["stability"] > 0.9


def test_names_survive_label_switching(cl):
    """Shuffle the players: K-Means may number the clusters differently, but every
    player must keep the same role *name* (names come from centroids, not ids)."""
    r = cl["model"]["bowl"]
    t = r["table"]
    shuffled = t.sample(frac=1, random_state=7).reset_index(drop=True)
    _, _, again = fit_roles(shuffled, r["features"], BOWL_ARCHETYPES, r["k"])
    before = t.set_index("player_id").role
    after = again.set_index("player_id").role
    assert (before.loc[after.index] == after).mean() > 0.95


def test_assign_roles_matches_training(cl):
    r = cl["model"]["bat"]
    assert assign_roles(r["pipeline"], r["names"], r["table"], r["features"]) == \
        r["table"].role.tolist()


def test_finisher_has_highest_death_share(cl):
    c = cl["model"]["bat"]["centroids"]
    assert c.death_share.idxmax() == "Lower-order Finisher"


def test_opener_and_anchor_centroids(cl):
    c = cl["model"]["bat"]["centroids"]
    assert c.pp_share.idxmax() == "Opener"
    assert c.strike_rate.idxmax() == "Opener"
    assert c.strike_rate.idxmin() == "Anchor"
    assert c.dot_pct.idxmax() == "Anchor"


def test_bowling_role_centroids(cl):
    c = cl["model"]["bowl"]["centroids"]
    assert c.economy.idxmin() == "Middle-overs Controller"
    assert c.wickets_per_innings.idxmax() == "Strike Pacer"
    assert c.bowling_sr.idxmax() == "Change Bowler"


@pytest.mark.parametrize("kind, name, role", [
    ("bat", "Fakhar Zaman", "Opener"),
    ("bat", "Babar Azam", "Opener"),
    ("bat", "Mohammad Hafeez", "Anchor"),
    ("bat", "Shoaib Malik", "Middle Order"),
    ("bat", "Khushdil Shah", "Lower-order Finisher"),
    ("bowl", "Shaheen Shah Afridi", "Strike Pacer"),
    ("bowl", "Shadab Khan", "Middle-overs Controller"),
])
def test_known_players(cl, kind, name, role):
    """Domain sanity: players any PSL follower knows land in the expected role."""
    assert role_of(cl, kind, name) == role


# ---------- association rules ----------

def test_rule_metrics_valid(ar):
    r = ar["rules"]
    assert len(r) > 20
    assert r.support.between(0, 1, inclusive="right").all()
    assert r.confidence.between(0, 1, inclusive="right").all()
    assert (r.lift >= MIN_LIFT).all()
    assert (r.lift_vs_phase > 0).all()


def test_rules_consequent_is_outcome(ar):
    assert ar["rules"].consequents.apply(
        lambda c: all(i.startswith("outcome=") for i in c)).all()
    assert not ar["rules"].antecedents.apply(
        lambda a: any(i.startswith("outcome=") for i in a)).any()


def test_rules_never_about_unclassified(ar):
    assert not ar["rules"].antecedents.apply(
        lambda a: any(i.endswith(f"={UNCLASSIFIED}") for i in a)).any()


def _mask(transactions: pd.DataFrame, items) -> pd.Series:
    mask = pd.Series(True, index=transactions.index)
    for item in items:
        col, val = item.split("=", 1)
        mask &= transactions[col].eq(val)
    return mask


@pytest.mark.parametrize("i", [0, 5, 20])
def test_rule_support_oracle(ar, i):
    """Recount a rule's support and confidence directly from the transaction table:
    this tests how the library is used, not just output shapes."""
    t, r = ar["transactions"], ar["rules"].iloc[i]
    both = _mask(t, r.antecedents + r.consequents)
    context = _mask(t, r.antecedents)
    assert abs(both.mean() - r.support) < 1e-9
    assert abs(both.sum() / context.sum() - r.confidence) < 1e-9


def test_lift_vs_phase_oracle(ar):
    t, rules = ar["transactions"], ar["rules"]
    r = rules[rules.antecedents.apply(lambda a: len(a) > 1 and any(
        i.startswith("phase=") for i in a))].iloc[0]
    phase = next(i for i in r.antecedents if i.startswith("phase="))
    in_phase = _mask(t, [phase])
    base = _mask(t, [phase] + r.consequents).sum() / in_phase.sum()
    assert r.lift_vs_phase == pytest.approx(r.confidence / base)


def test_apriori_equals_fpgrowth(ar):
    """Same frequent itemsets from both algorithms (on a 15k-ball sample: mlxtend's
    FP-Growth takes ~1 minute on the full data; the full check runs in training)."""
    sample = to_onehot(ar["transactions"].sample(15_000, random_state=0))
    a, _ = frequent_itemsets(sample, 0.003, apriori)
    b, _ = frequent_itemsets(sample, 0.003, fpgrowth)
    assert len(a) > 50
    assert same_itemsets(a, b, tol=1e-9)


def test_support_sweep_monotone(ar):
    s = ar["support_sweep"].sort_values("min_support")
    assert s.itemsets.is_monotonic_decreasing
    assert s.rules.is_monotonic_decreasing


def test_player_level_has_no_pair_rules(ar):
    """AR4: the evidence for mining roles. No batter-bowler pair has enough balls."""
    assert ar["player_level"]["pair_rules"] == 0
    assert ar["player_level"]["median_pair_balls"] <= 10


def test_filter_rules_query(ar):
    out = filter_rules(ar["rules"], phase="death", outcome="wicket", limit=None)
    assert len(out) > 0
    assert out.antecedents.apply(lambda a: "phase=death" in a).all()
    assert out.lift.is_monotonic_decreasing


def test_head_to_head_sample_floor(ar):
    h = ar["head_to_head"]
    assert (h.balls >= H2H_MIN_BALLS).all()
    assert (h.dismissals <= h.balls).all() and h.strike_rate.between(0, 600).all()
