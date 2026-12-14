"""Testing the tests: the DeepChecks gate must pass a good model and catch broken ones.

A gate that never fails proves nothing, so each test injects one known fault into the
real win-probability result and checks that the *right* check catches it.
"""

import pytest
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from cricket.config import PROCESSED_DIR
from cricket.evaluation import tracking
from cricket.evaluation.deepchecks_suite import GateFailure, run_gate
from cricket.features.common import load_tables
from cricket.models.common import make_preprocessor
from cricket.models.train_win_prob import train_win_prob

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def win_prob_result(tmp_path_factory):
    if not (PROCESSED_DIR / "deliveries.parquet").exists():
        pytest.skip("processed data not built; run the Day 1 pipeline first")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(tracking, "EXPERIMENTS_CSV", tmp_path_factory.mktemp("exp") / "e.csv")
        m, d, _ = load_tables()
        return train_win_prob(d, m)


def _xy(r):
    return r["train_df"][r["features"]], r["train_df"][r["label"]]


def test_gate_passes_good_model(win_prob_result, tmp_path):
    out = run_gate([win_prob_result], out_dir=tmp_path)
    assert out["passed"] == ["win_prob"]


def test_gate_writes_html_reports(win_prob_result, tmp_path):
    run_gate([win_prob_result], out_dir=tmp_path)
    assert (tmp_path / "win_prob_gate.html").stat().st_size > 0
    assert (tmp_path / "win_prob_drift.html").stat().st_size > 0


def test_gate_catches_useless_model(win_prob_result, tmp_path):
    """A model that always predicts the base rate has AUC 0.5 < 0.88."""
    r = dict(win_prob_result, model=DummyClassifier(strategy="prior").fit(*_xy(win_prob_result)))
    with pytest.raises(GateFailure, match="Single Dataset Performance"):
        run_gate([r], out_dir=tmp_path)


def test_gate_catches_overfit_model(win_prob_result, tmp_path):
    """An unpruned tree memorises training balls: train AUC ~1.0, far lower on 2026."""
    tree = DecisionTreeClassifier(random_state=0).fit(*_xy(win_prob_result))
    with pytest.raises(GateFailure, match="Train Test Performance"):
        run_gate([dict(win_prob_result, model=tree)], out_dir=tmp_path)


def test_gate_catches_leakage(win_prob_result, tmp_path):
    """A feature that is a copy of the label has PPS 1.0 > 0.9."""
    r = dict(win_prob_result)
    for k in ("train_df", "test_df"):
        r[k] = r[k].assign(leak=r[k][r["label"]])
    r["features"] = r["features"] + ["leak"]
    r["model"] = Pipeline([("pre", make_preprocessor(r["features"], [], scale=False)),
                           ("clf", LGBMClassifier(n_estimators=50, verbose=-1))]).fit(*_xy(r))
    with pytest.raises(GateFailure, match="Feature Label Correlation"):
        run_gate([r], out_dir=tmp_path)


def test_drift_is_detected_but_does_not_block(win_prob_result, tmp_path):
    """Shift the test season (+40 runs needed): reported as drift, models still pass."""
    r = dict(win_prob_result)
    r["test_df"] = r["test_df"].assign(runs_needed=r["test_df"]["runs_needed"] + 40)
    out = run_gate([r], out_dir=tmp_path)
    assert out["passed"] == ["win_prob"]
    assert any("runs_needed" in w for w in out["drift_warnings"]["win_prob"])
