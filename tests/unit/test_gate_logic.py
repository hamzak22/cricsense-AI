"""Fast gate tests on small synthetic data (no trained models, no full dataset).

The integration versions in tests/ml run the same gate on the real win-probability
model; these keep the gate's own logic covered in CI's quick test job.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from cricket.evaluation.deepchecks_suite import (
    GateConfig,
    GateFailure,
    format_drift_warning,
    run_gate,
)

CONFIG = {"toy": GateConfig("neg_mae", -2.0, "MAE <= 2")}


def _frame(n, seed, shift=0.0):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(shift, 1, n)
    x2 = rng.normal(0, 1, n)
    return pd.DataFrame({"x1": x1, "x2": x2, "year": 2020 + seed,
                         "y": 3 * x1 - 2 * x2 + rng.normal(0, 0.5, n)})


def _result(train=None, test=None, features=("x1", "x2")):
    train = _frame(600, 1) if train is None else train
    test = _frame(200, 2) if test is None else test
    features = list(features)
    model = LinearRegression().fit(train[features], train["y"])
    return {"task": "toy", "model": model, "features": features, "label": "y",
            "train_df": train, "test_df": test}


def test_good_model_passes_and_writes_summary(tmp_path):
    csv = tmp_path / "gate.csv"
    out = run_gate([_result()], out_dir=tmp_path, config=CONFIG, summary_csv=csv)
    assert out["passed"] == ["toy"]
    summary = pd.read_csv(csv)
    assert {"gate", "drift"} <= set(summary.suite)
    assert (summary.query("suite == 'gate'").status == "PASS").all()


def test_constant_feature_blocks(tmp_path):
    train, test = _frame(600, 1).assign(x2=1.0), _frame(200, 2).assign(x2=1.0)
    with pytest.raises(GateFailure, match="Single Value"):
        run_gate([_result(train, test)], out_dir=tmp_path, config=CONFIG)


def test_poor_model_blocks(tmp_path):
    """Dropping the strongest feature pushes MAE well above the floor of 2."""
    with pytest.raises(GateFailure, match="Single Dataset Performance"):
        run_gate([_result(features=["x2"])], out_dir=tmp_path, config=CONFIG)


def test_split_column_is_not_a_failure(tmp_path):
    """`year` is constant in a one-season test set by design (time split): no failure."""
    r = _result(features=["x1", "x2", "year"])
    out = run_gate([r], out_dir=tmp_path, config=CONFIG)
    assert out["passed"] == ["toy"]
    assert not any("year" in w for w in out["drift_warnings"].get("toy", []))


def test_shifted_feature_warns_only(tmp_path):
    out = run_gate([_result(test=_frame(200, 2, shift=1.5))], out_dir=tmp_path, config=CONFIG)
    assert out["passed"] == ["toy"]
    assert any("x1" in w for w in out["drift_warnings"]["toy"])


def test_tasks_without_config_are_skipped(tmp_path):
    out = run_gate([{"task": "clustering"}], out_dir=tmp_path, config=CONFIG)
    assert out["passed"] == [] and out["reports"] == []


def test_missing_keys_raise(tmp_path):
    r = _result()
    del r["test_df"]
    with pytest.raises(ValueError, match="test_df"):
        run_gate([r], out_dir=tmp_path, config=CONFIG)


def test_format_drift_warning():
    msg = format_drift_warning({"win_prob": ["Feature Drift: current_rr (0.22)"]})
    assert msg.startswith("⚠️") and "win_prob: Feature Drift: current_rr (0.22)" in msg
