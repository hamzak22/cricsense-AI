"""Unit tests for matchup transactions, rule mining and cluster naming (synthetic data)."""

import numpy as np
import pandas as pd
import pytest

from cricket.features.matchups import (
    UNCLASSIFIED,
    ball_outcome,
    build_transactions,
    head_to_head,
    to_onehot,
)
from cricket.models.train_association import filter_rules, mine_rules
from cricket.models.train_clustering import name_clusters
from tests.unit.test_players import ball, frame


def test_ball_outcome_priority():
    d = frame(ball(runs_batter=1, n_wickets=1, wicket_kind="caught", is_bowler_wicket=True),
              ball(wides=1, runs_extras=1, is_legal=False),
              ball(runs_batter=6), ball(runs_batter=4), ball(runs_batter=2), ball(),
              ball(legbyes=1, runs_extras=1),
              ball(n_wickets=1, wicket_kind="run out", runs_batter=1))
    assert ball_outcome(d).tolist() == ["wicket", "extra", "six", "four", "runs_1_3", "dot",
                                        "extra", "runs_1_3"]


def test_transactions_use_roles_and_skip_wides():
    roles = pd.DataFrame({"player_id": ["a", "x"], "name": ["A", "X"],
                          "bat_role": ["Anchor", None], "bowl_role": [None, "Strike Pacer"]})
    d = frame(ball(), ball(batter="B", batter_id="b", runs_batter=4),
              ball(wides=1, runs_extras=1, is_legal=False))
    t = build_transactions(d, roles)
    assert len(t) == 2
    assert t.bat_role.tolist() == ["Anchor", UNCLASSIFIED]
    assert (t.bowl_role == "Strike Pacer").all()
    assert t.outcome.tolist() == ["dot", "four"]


def test_onehot_one_item_per_column_group():
    t = pd.DataFrame({"phase": ["death", "powerplay"], "bat_role": ["Anchor", "Anchor"],
                      "bowl_role": ["S", "T"], "outcome": ["six", "dot"]})
    oh = to_onehot(t)
    assert (oh.sum(axis=1) == 4).all()
    assert "outcome=six" in oh.columns and oh.dtypes.eq(bool).all()


@pytest.fixture()
def toy_baskets():
    """Death + pacer -> wicket is planted: wickets are 4x likelier there than overall."""
    rows = ([("death", "Finisher", "Pacer", "wicket")] * 20
            + [("death", "Finisher", "Pacer", "dot")] * 20
            + [("powerplay", "Anchor", "Spinner", "dot")] * 150
            + [("powerplay", "Anchor", "Spinner", "wicket")] * 10)
    return pd.DataFrame(rows, columns=["phase", "bat_role", "bowl_role", "outcome"])


def test_mining_finds_planted_rule(toy_baskets):
    rules, _, _ = mine_rules(to_onehot(toy_baskets), min_support=0.01, min_lift=1.05)
    top = rules.iloc[0]
    assert top.consequents == ["outcome=wicket"]
    assert "phase=death" in top.antecedents
    assert top.confidence == pytest.approx(0.5)
    assert top.lift == pytest.approx(0.5 / (30 / 200))


def test_rules_only_context_to_outcome(toy_baskets):
    rules, _, _ = mine_rules(to_onehot(toy_baskets), min_support=0.01, min_lift=1.0)
    assert rules.consequents.apply(lambda c: all(i.startswith("outcome=") for i in c)).all()
    assert not rules.antecedents.apply(lambda a: any(i.startswith("outcome=") for i in a)).any()


def test_filter_rules(toy_baskets):
    rules, _, _ = mine_rules(to_onehot(toy_baskets), min_support=0.01, min_lift=1.0)
    out = filter_rules(rules, phase="powerplay", outcome="dot", limit=None)
    assert len(out) > 0
    assert out.antecedents.apply(lambda a: "phase=powerplay" in a).all()
    assert out.consequents.apply(lambda c: c == ["outcome=dot"]).all()
    assert filter_rules(rules, phase="middle").empty


def test_head_to_head_min_balls_and_dismissal_owner():
    d = frame(*[ball(runs_batter=1) for _ in range(19)],
              ball(n_wickets=1, wicket_kind="bowled", player_out="A", player_out_id="a",
                   is_bowler_wicket=True),
              *[ball(batter="B", batter_id="b") for _ in range(5)])
    h = head_to_head(d, min_balls=20)
    assert h.batter.tolist() == ["A"]
    assert h.iloc[0].dismissals == 1 and h.iloc[0].strike_rate == pytest.approx(95)


def test_name_clusters_one_to_one_and_follows_centroids():
    """Cluster 1 is late and fast (death hitters), cluster 0 opens: names must follow
    the centroids, not the arbitrary cluster numbers."""
    stats = pd.DataFrame({"pp": [0.8, 0.7, 0.0, 0.1], "death": [0.0, 0.1, 0.9, 0.8]})
    labels = np.array([0, 0, 1, 1])
    arch = {"Opener": lambda z: z.pp, "Finisher": lambda z: z.death, "Spare": lambda z: -z.pp}
    assert name_clusters(stats, labels, ["pp", "death"], arch) == {0: "Opener", 1: "Finisher"}
    assert name_clusters(stats, 1 - labels, ["pp", "death"], arch) == {1: "Opener", 0: "Finisher"}


def test_name_clusters_more_clusters_than_archetypes():
    stats = pd.DataFrame({"x": [0.0, 1.0, 2.0]})
    names = name_clusters(stats, np.array([0, 1, 2]), ["x"], {"Big": lambda z: z.x})
    assert names[2] == "Big"
    assert sorted(v for k, v in names.items() if k != 2) == ["Utility 1", "Utility 2"]
