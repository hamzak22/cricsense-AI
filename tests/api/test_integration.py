"""API tests against the REAL production models in models/ (run the training flow first).

    pytest -m integration
Skipped automatically when models/ has no production models (e.g. a fresh clone).
"""

import pytest
from fastapi.testclient import TestClient

from api.deps import TASKS
from api.main import app
from cricket.config import MODELS_DIR

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not all((MODELS_DIR / t / "production.json").exists() for t in TASKS),
                       reason="needs all production models (python -m flows.training_flow)"),
]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_all_models_loaded(client):
    assert sorted(client.get("/health").json()["models_loaded"]) == sorted(TASKS)
    assert set(client.get("/models").json()) == set(TASKS)


def test_win_prob_monotone_in_wickets(client):
    """Same chase, more wickets down -> lower win probability (real-model sanity)."""
    base = {"target": 181, "score": 120, "balls_bowled": 90, "venue": "Gaddafi Stadium, Lahore"}
    p = [client.post("/predict/win-probability", json={**base, "wickets": w}).json()
         ["win_probability"] for w in (2, 5, 8)]
    assert p[0] > p[1] > p[2]


def test_final_score_range(client):
    body = client.post("/predict/final-score", json={
        "overs_done": 10, "runs": 85, "wickets": 2, "runs_last3": 27, "wkts_last3": 1,
        "venue": "Gaddafi Stadium, Lahore", "year": 2026}).json()
    assert body["low"] <= body["projected_total"] <= body["high"]
    assert 120 < body["projected_total"] < 260


def test_next_overs(client):
    body = client.post("/predict/next-overs",
                       json={"runs_per_over": [8, 6, 11, 4, 9], "wickets": 1}).json()
    assert len(body["actual"]) + len(body["forecast"]) == 20
    assert all(x >= 0 for x in body["forecast"])


def test_player_search_and_role(client):
    hits = client.get("/players/search", params={"q": "Babar"}).json()
    assert hits
    body = client.get(f"/players/{hits[0]}/role").json()
    assert body["batting"] or body["bowling"]


def test_rules_phase_filter(client):
    rules = client.get("/matchups/rules", params={"phase": "death", "limit": 20}).json()["rules"]
    assert rules and all("phase=death" in r["antecedents"] for r in rules)


def test_fantasy_xi_real_match(client):
    """The real XIs of the last match in the data -> a valid fantasy XI."""
    import pandas as pd

    from cricket.config import PROCESSED_DIR

    squads = pd.read_parquet(PROCESSED_DIR / "squads.parquet")
    matches = pd.read_parquet(PROCESSED_DIR / "matches.parquet")
    last = matches[matches.result != "no result"].iloc[-1]
    sq = squads[squads.match_id == last.match_id]
    req = {"venue": last.venue, "team1": last.team1, "team2": last.team2,
           "squad1": sq[sq.team == last.team1].player.tolist(),
           "squad2": sq[sq.team == last.team2].player.tolist()}
    r = client.post("/recommend/fantasy-xi", json=req)
    assert r.status_code == 200, r.text
    xi = r.json()["xi"]
    assert len(xi) == 11
    assert sum(p["captain"] for p in xi) == 1 and sum(p["vice_captain"] for p in xi) == 1
    assert max(sum(p["team"] == t for p in xi) for t in (last.team1, last.team2)) <= 7


def test_upload_match_real_model(client):
    with open("tests/fixtures/1075987.json", "rb") as f:
        r = client.post("/upload/match", files={"file": ("m.json", f, "application/json")})
    curve = r.json()["win_prob_by_over"]
    assert r.status_code == 200 and len(curve) >= 10
