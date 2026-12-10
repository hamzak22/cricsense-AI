"""Supervised predictions: win probability (classification), final score (regression),
next overs (time series).

Endpoints are plain `def`, not `async def`: prediction is CPU-bound, and FastAPI runs
`def` endpoints in a thread pool so one slow request doesn't block the event loop.

Training-serving skew: these endpoints build features with the SAME functions used
to build the training data (`chase_features`, `score_features`, `over_features`,
via `cricket.models.predict` and `project_innings`).
"""

from fastapi import APIRouter, Depends, HTTPException, Query

from api.deps import ModelStore, get_store, log_prediction, normalise_venue
from api.schemas import (
    DEFAULT_VENUE,
    ChaseState,
    NextOversRequest,
    NextOversResponse,
    ScoreResponse,
    ScoreState,
    WinProbResponse,
)
from cricket.config import BALLS_PER_INNINGS
from cricket.features.timeseries import project_innings
from cricket.models.predict import decided_outcome, predict_final_score, predict_win_prob

router = APIRouter(prefix="/predict", tags=["predictions"])


def win_prob(req: ChaseState, store: ModelStore) -> WinProbResponse:
    b = store.get("win_prob")
    venue = normalise_venue(req.venue)
    try:
        p = predict_win_prob(b["model"], b["features"], req.target, req.score, req.wickets,
                             req.balls_bowled, venue)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    runs_needed = max(req.target - req.score, 0)
    balls_left = BALLS_PER_INNINGS - req.balls_bowled
    out = WinProbResponse(
        win_probability=round(p, 4),
        runs_needed=runs_needed,
        balls_left=balls_left,
        required_run_rate=round(runs_needed * 6 / balls_left, 2) if balls_left else None,
        decided=decided_outcome(req.target, req.score, req.wickets, req.balls_bowled) is not None,
        venue_known=venue in b.get("venues", []),
        model_version=store.version("win_prob"),
    )
    log_prediction("win_prob", req.model_dump(), out.model_dump(), out.model_version)
    return out


@router.post("/win-probability", response_model=WinProbResponse,
             summary="Win probability of the chasing team (JSON body)")
def win_probability(req: ChaseState, store: ModelStore = Depends(get_store)):
    return win_prob(req, store)


@router.get("/win-probability/quick", response_model=WinProbResponse,
            summary="Win probability from numeric query parameters")
def win_probability_quick(target: int = Query(..., ge=1, le=400),
                          score: int = Query(..., ge=0, le=450),
                          wickets: int = Query(..., ge=0, le=10),
                          balls_bowled: int = Query(..., ge=0, le=120),
                          venue: str = Query(DEFAULT_VENUE, min_length=3),
                          store: ModelStore = Depends(get_store)):
    return win_prob(ChaseState(target=target, score=score, wickets=wickets,
                               balls_bowled=balls_bowled, venue=venue), store)


def final_score_prediction(req: ScoreState, store: ModelStore) -> ScoreResponse:
    b = store.get("final_score")
    venue = normalise_venue(req.venue)
    try:
        r = predict_final_score(b["model"], req.overs_done, req.runs, req.wickets,
                                req.runs_last3, req.wkts_last3, venue, req.year,
                                interval=b.get("interval"))
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    return ScoreResponse(
        projected_total=round(r["projected"], 1),
        low=None if r["low"] is None else round(r["low"], 1),
        high=None if r["high"] is None else round(r["high"], 1),
        heuristic_total=round(req.runs / max(req.overs_done, 1) * 20, 1),
        decided=r["decided"],
        venue_known=venue in b.get("venues", []),
        model_version=store.version("final_score"),
    )


@router.post("/final-score", response_model=ScoreResponse,
             summary="Projected first-innings total with an 80% range")
def final_score(req: ScoreState, store: ModelStore = Depends(get_store)):
    out = final_score_prediction(req, store)
    log_prediction("final_score", req.model_dump(), out.model_dump(), out.model_version)
    return out


@router.post("/next-overs", response_model=NextOversResponse,
             summary="Forecast the runs of every remaining over (recursive time series)")
def next_overs(req: NextOversRequest, store: ModelStore = Depends(get_store)):
    b = store.get("timeseries")
    try:
        curve = project_innings(b["model"], req.runs_per_over, req.wickets, req.innings,
                                req.year)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    n = len(req.runs_per_over)
    out = NextOversResponse(actual=curve[:n], forecast=[round(x, 2) for x in curve[n:]],
                            projected_total=round(sum(curve), 1),
                            model_version=store.version("timeseries"))
    log_prediction("next_overs", req.model_dump(), out.model_dump(), out.model_version)
    return out
