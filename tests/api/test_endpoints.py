"""API tests with fake models (no training needed): the store is swapped through
FastAPI's dependency overrides, so these test the API's own logic (validation,
status codes, file handling, response shapes) in isolation.
"""

import io

import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from api.deps import get_store
from api.main import app
from cricket.features.score import NUM_FEATURES as SCORE_NUM
from cricket.features.win_prob import NUM_FEATURES as WIN_PROB_FEATURES

FIX = "tests/fixtures"
LAHORE = "Gaddafi Stadium, Lahore"


class FakeClassifier:
    def predict_proba(self, X):
        return np.tile([0.3, 0.7], (len(X), 1))


class FakeRegressor:
    def __init__(self, value=170.0, column=None):
        self.value, self.column = value, column

    def predict(self, X):
        if self.column:
            return X[self.column].to_numpy(dtype=float)
        return np.full(len(X), self.value)


def _recommender_bundle():
    """22 known players; the 'model' ranks by form5 so the XI is predictable."""
    rows = []
    for t, team in enumerate(("Lahore Qalandars", "Karachi Kings")):
        for i in range(11):
            rows.append({"player_id": f"p{t}{i}", "name": f"{team[:3]} Player {i}", "team": team,
                         "form5": float(100 - 10 * t - i), "form10": 30.0, "career_mean": 30.0,
                         "matches_played": 10, "bat_role": "Anchor" if i < 6 else "None",
                         "bowl_role": "Strike" if i >= 5 else "None",
                         "is_batter": i < 6, "is_bowler": i >= 5,
                         "last_date": pd.Timestamp(2026, 4, 20 - i)})
    return {"model": FakeRegressor(column="form5"), "features": ["form5"],
            "snapshot": pd.DataFrame(rows), "venue_means": {}, "opp_means": {}, "prior": 20.0}


class FakeStore:
    def __init__(self):
        self.bundles = {
            "win_prob": {"model": FakeClassifier(), "features": WIN_PROB_FEATURES,
                         "venues": [LAHORE, "National Bank Cricket Arena, Karachi"]},
            "final_score": {"model": FakeRegressor(170.0), "features": SCORE_NUM,
                            "venues": [LAHORE]},
            "clustering": {
                "roles": pd.DataFrame({"player_id": ["a", "b"],
                                       "name": ["Babar Azam", "Shaheen Afridi"],
                                       "bat_role": ["Anchor", None],
                                       "bowl_role": [None, "Strike"]}),
                "model": {
                    "bat": {"table": pd.DataFrame({"player_id": ["a"], "name": ["Babar Azam"],
                                                   "role": ["Anchor"], "pc1": [1.5],
                                                   "pc2": [np.nan]})},
                    "bowl": {"table": pd.DataFrame({"player_id": ["b"],
                                                    "name": ["Shaheen Afridi"],
                                                    "role": ["Strike"], "pc1": [0.2],
                                                    "pc2": [0.1]})},
                }},
            "association": {
                "rules": pd.DataFrame({
                    "antecedents": [["phase=death", "bat_role=Finisher"], ["phase=powerplay"]],
                    "consequents": [["outcome=six"], ["outcome=four"]],
                    "support": [0.01, 0.02], "confidence": [0.1, 0.2], "lift": [1.5, 1.2],
                    "lift_vs_phase": [1.1, 1.0]}),
                "head_to_head": pd.DataFrame({"batter": ["Babar Azam"],
                                              "bowler": ["Shaheen Afridi"], "balls": [30],
                                              "runs": [40], "dismissals": [1],
                                              "strike_rate": [133.3]})},
            "recommender": _recommender_bundle(),
        }
        self.meta = {k: {"version": "test"} for k in self.bundles}

    def get(self, t):
        if t not in self.bundles:
            raise HTTPException(503, f"Model '{t}' is not available")
        return self.bundles[t]

    def version(self, t):
        return "test"


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    import os
    os.environ["MODELS_DIR"] = str(tmp_path_factory.mktemp("empty_models"))  # fast startup
    app.dependency_overrides[get_store] = FakeStore
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()
    os.environ.pop("MODELS_DIR")


VALID = {"target": 181, "score": 120, "wickets": 4, "balls_bowled": 90, "venue": LAHORE}


# ---------------------------------------------------------------- ops
def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"
    assert "win_prob" in r.json()["models_loaded"]


def test_models_lists_versions(client):
    assert client.get("/models").json()["win_prob"]["version"] == "test"


def test_meta_feeds_the_dropdowns(client):
    m = client.get("/meta").json()
    assert LAHORE in m["venues"]
    assert [t["name"] for t in m["teams"]] == ["Karachi Kings", "Lahore Qalandars"]
    assert m["teams"][1]["squad"][0] == "Lah Player 0"        # most recently seen first
    assert m["teams"][1]["season"] == 2026
    assert m["matchup_pairs"] == {"Babar Azam": ["Shaheen Afridi"]}


def test_meta_survives_missing_models(client):
    empty = FakeStore()
    empty.bundles = {}
    app.dependency_overrides[get_store] = lambda: empty
    try:
        r = client.get("/meta")
    finally:
        app.dependency_overrides[get_store] = FakeStore
    assert r.status_code == 200
    assert r.json() == {"venues": [], "teams": [], "matchup_pairs": {}}


def test_web_page_is_served(client):
    r = client.get("/app/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    for f in ("app.js", "styles.css", "samples/match.json"):
        assert client.get(f"/app/{f}").status_code == 200, f


def test_openapi_available(client):
    paths = client.get("/openapi.json").json()["paths"]
    for p in ("/predict/win-probability", "/predict/win-probability/quick",
              "/predict/final-score", "/predict/next-overs", "/upload/match",
              "/upload/score-batch", "/players/search", "/players/{name}/role",
              "/players/roles", "/matchups/rules", "/matchups/head-to-head",
              "/recommend/fantasy-xi", "/health", "/models", "/meta", "/admin/reload"):
        assert p in paths, p


def test_timing_and_request_id_headers(client):
    r = client.get("/health", headers={"X-Request-ID": "abc123"})
    assert "X-Process-Time-ms" in r.headers and r.headers["X-Request-ID"] == "abc123"


def test_reload_requires_token(client, monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "secret")
    assert client.post("/admin/reload", headers={"X-Admin-Token": "wrong"}).status_code == 403


def test_reload_disabled_without_token(client, monkeypatch):
    monkeypatch.delenv("ADMIN_TOKEN", raising=False)
    assert client.post("/admin/reload", headers={"X-Admin-Token": ""}).status_code == 403


# ---------------------------------------------------------------- win probability
def test_win_prob_ok(client):
    r = client.post("/predict/win-probability", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert body["win_probability"] == 0.7
    assert body["runs_needed"] == 61 and body["balls_left"] == 30
    assert body["required_run_rate"] == 12.2 and body["decided"] is False


def test_win_prob_quick_query_params(client):
    r = client.get("/predict/win-probability/quick", params=VALID)
    assert r.status_code == 200
    assert r.json() == client.post("/predict/win-probability", json=VALID).json()


@pytest.mark.parametrize("change", [{"wickets": 11}, {"balls_bowled": 121}, {"score": -1},
                                    {"target": 0}])
def test_out_of_range_422(client, change):
    assert client.post("/predict/win-probability", json={**VALID, **change}).status_code == 422


def test_quick_out_of_range_422(client):
    assert client.get("/predict/win-probability/quick",
                      params={**VALID, "wickets": 11}).status_code == 422


@pytest.mark.parametrize("change, p", [({"score": 181}, 1.0), ({"wickets": 10}, 0.0),
                                       ({"balls_bowled": 120}, 0.0)])
def test_decided_states_use_rule(client, change, p):
    """Settled chases are answered by the rule layer, never the model (Highlight 1)."""
    body = client.post("/predict/win-probability", json={**VALID, **change}).json()
    assert body["win_probability"] == p and body["decided"] is True


def test_missing_field(client):
    body = {k: v for k, v in VALID.items() if k != "target"}
    assert client.post("/predict/win-probability", json=body).status_code == 422


def test_wrong_type(client):
    r = client.post("/predict/win-probability", json={**VALID, "wickets": "four"})
    assert r.status_code == 422


def test_unknown_venue_flagged(client):
    r = client.post("/predict/win-probability", json={**VALID, "venue": "Lord's"})
    assert r.status_code == 200 and r.json()["venue_known"] is False


def test_karachi_alias(client):
    r = client.post("/predict/win-probability",
                    json={**VALID, "venue": "National Stadium, Karachi"})
    assert r.json()["venue_known"] is True


# ---------------------------------------------------------------- final score / next overs
SCORE = {"overs_done": 10, "runs": 85, "wickets": 2, "runs_last3": 27, "wkts_last3": 1,
         "venue": LAHORE, "year": 2026}


def test_final_score_ok(client):
    body = client.post("/predict/final-score", json=SCORE).json()
    assert body["projected_total"] == 170.0 and body["heuristic_total"] == 170.0
    assert body["decided"] is False and body["low"] is None   # fake bundle has no interval


def test_final_score_all_out_is_decided(client):
    body = client.post("/predict/final-score", json={**SCORE, "wickets": 10}).json()
    assert body["decided"] is True and body["projected_total"] == 85


def test_final_score_too_early_422(client):
    r = client.post("/predict/final-score", json={**SCORE, "overs_done": 3})
    assert r.status_code == 422 and "5 completed overs" in r.json()["detail"]


def test_final_score_inconsistent_422(client):
    assert client.post("/predict/final-score", json={**SCORE, "runs_last3": 90}).status_code == 422


def test_model_missing_503(client):
    r = client.post("/predict/next-overs", json={"runs_per_over": [8, 6, 11], "wickets": 1})
    assert r.status_code == 503


def test_next_overs_validation(client):
    r = client.post("/predict/next-overs", json={"runs_per_over": [8, 6], "wickets": 1})
    assert r.status_code == 422


# ---------------------------------------------------------------- uploads
def test_upload_valid_match(client):
    with open(f"{FIX}/1075987.json", "rb") as f:
        r = client.post("/upload/match", files={"file": ("m.json", f, "application/json")})
    assert r.status_code == 200
    probs = [x["p"] for x in r.json()["win_prob_by_over"]]
    assert probs and all(0 <= p <= 1 for p in probs)
    assert r.json()["chasing_team"] in r.json()["teams"]


def test_upload_no_result(client):
    with open(f"{FIX}/1075994.json", "rb") as f:
        r = client.post("/upload/match", files={"file": ("m.json", f, "application/json")})
    assert r.status_code == 422


def test_upload_not_json(client):
    r = client.post("/upload/match", files={"file": ("m.json", b"hello", "application/json")})
    assert r.status_code == 400


def test_upload_wrong_json(client):
    r = client.post("/upload/match", files={"file": ("m.json", b'{"foo": 1}', "application/json")})
    assert r.status_code == 422


def test_upload_too_large(client):
    big = b" " * 2_100_000
    r = client.post("/upload/match", files={"file": ("m.json", big, "application/json")})
    assert r.status_code == 413


def _csv(df):
    return {"file": ("s.csv", io.BytesIO(df.to_csv(index=False).encode()), "text/csv")}


def test_score_batch_csv(client):
    df = pd.DataFrame([SCORE, {**SCORE, "overs_done": 15, "runs": 130},
                       {**SCORE, "wickets": 10}])
    r = client.post("/upload/score-batch", files=_csv(df))
    assert r.status_code == 200
    body = r.json()
    assert body["n_rows"] == 3 and body["n_errors"] == 0
    assert [row["decided"] for row in body["rows"]] == [False, False, True]


def test_score_batch_bad_row_reported(client):
    df = pd.DataFrame([SCORE, {**SCORE, "wickets": 12}])
    body = client.post("/upload/score-batch", files=_csv(df)).json()
    assert body["n_errors"] == 1 and body["rows"][1]["error"]


def test_score_batch_missing_column(client):
    df = pd.DataFrame([SCORE]).drop(columns="venue")
    r = client.post("/upload/score-batch", files=_csv(df))
    assert r.status_code == 422 and "venue" in r.json()["detail"]


# ---------------------------------------------------------------- players / matchups
def test_player_search(client):
    assert client.get("/players/search", params={"q": "babar"}).json() == ["Babar Azam"]


def test_player_search_forgives_a_misspelt_word(client):
    assert client.get("/players/search", params={"q": "shahen"}).json() == ["Shaheen Afridi"]


def test_player_role(client):
    body = client.get("/players/Babar Azam/role").json()
    assert body["batting"]["role"] == "Anchor" and body["bowling"] is None
    assert body["batting"]["pc2"] is None                    # NaN -> null


def test_player_role_404(client):
    assert client.get("/players/Nobody/role").status_code == 404


def test_players_in_role(client):
    body = client.get("/players/roles", params={"kind": "bowl", "role": "strike"}).json()
    assert body["players"] == [{"name": "Shaheen Afridi", "role": "Strike"}]


def test_rules_filter(client):
    body = client.get("/matchups/rules", params={"phase": "death"}).json()
    assert body["n"] == 1 and "phase=death" in body["rules"][0]["antecedents"]


def test_rules_bad_phase_422(client):
    assert client.get("/matchups/rules", params={"phase": "lunch"}).status_code == 422


def test_head_to_head(client):
    r = client.get("/matchups/head-to-head", params={"batter": "babar azam",
                                                      "bowler": "Shaheen Afridi"})
    assert r.status_code == 200 and r.json()["balls"] == 30


def test_head_to_head_404(client):
    r = client.get("/matchups/head-to-head", params={"batter": "A B", "bowler": "C D"})
    assert r.status_code == 404


# ---------------------------------------------------------------- recommender
def _fantasy_request():
    snap = FakeStore().bundles["recommender"]["snapshot"]
    return {"venue": LAHORE, "team1": "Lahore Qalandars", "team2": "Karachi Kings",
            "squad1": snap.name[:11].tolist(), "squad2": snap.name[11:].tolist()}


def test_fantasy_xi(client):
    r = client.post("/recommend/fantasy-xi", json=_fantasy_request())
    assert r.status_code == 200
    xi = r.json()["xi"]
    assert len(xi) == 11
    assert sum(p["captain"] for p in xi) == 1 and sum(p["vice_captain"] for p in xi) == 1
    assert max(sum(p["team"] == t for p in xi) for t in ("Lahore Qalandars", "Karachi Kings")) <= 7
    assert all(p["known_player"] for p in xi)


def test_fantasy_unknown_player_uses_prior(client):
    req = _fantasy_request()
    req["squad1"][10] = "Brand New Debutant"
    xi = client.post("/recommend/fantasy-xi", json=req).json()["xi"]
    assert all(p["name"] != "Brand New Debutant" or not p["known_player"] for p in xi)


def test_fantasy_duplicate_names_422(client):
    req = _fantasy_request()
    req["squad2"][0] = req["squad1"][0]
    assert client.post("/recommend/fantasy-xi", json=req).status_code == 422


def test_fantasy_short_squad_422(client):
    req = _fantasy_request()
    req["squad1"] = req["squad1"][:10]
    assert client.post("/recommend/fantasy-xi", json=req).status_code == 422
