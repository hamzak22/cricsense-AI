"""ML tests for player-role clustering.

Run on the real processed data (a few seconds), so marked `integration` and skipped
when data/processed/ has not been built.
"""

import pytest

from cricket.config import PROCESSED_DIR
from cricket.evaluation import tracking
from cricket.features.common import load_tables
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
def cl(deliveries, tmp_path_factory):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(tracking, "EXPERIMENTS_CSV", tmp_path_factory.mktemp("exp") / "e.csv")
        return train_clustering(deliveries)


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
