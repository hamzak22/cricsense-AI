"""Fantasy XI recommender: two squads in, the XI with captain and vice-captain out."""

from fastapi import APIRouter, Depends, HTTPException

from api.deps import ModelStore, get_store, log_prediction, normalise_venue
from api.schemas import FantasyPick, FantasyRequest, FantasyResponse
from cricket.models.selection import CAPTAIN_MULT, VICE_MULT
from cricket.models.train_recommender import recommend

router = APIRouter(prefix="/recommend", tags=["recommender"])


@router.post("/fantasy-xi", response_model=FantasyResponse,
             summary="Pick a fantasy XI (max 7 per team, >= 3 batters, >= 3 bowlers)")
def fantasy_xi(req: FantasyRequest, store: ModelStore = Depends(get_store)):
    b = store.get("recommender")
    try:
        xi = recommend(b, normalise_venue(req.venue), req.team1.strip(), req.team2.strip(),
                       [n.strip() for n in req.squad1], [n.strip() for n in req.squad2])
    except ValueError as e:                 # no valid XI can be built from these squads
        raise HTTPException(status_code=422, detail=str(e)) from e

    picks = [FantasyPick(name=p["name"], team=p["team"], predicted_points=round(p["pred"], 1),
                         captain=p["captain"], vice_captain=p["vice_captain"],
                         bat_role=p.get("bat_role"), bowl_role=p.get("bowl_role"),
                         known_player=not str(p["player_id"]).startswith("unknown:"))
             for p in xi]
    total = sum(p.predicted_points * (CAPTAIN_MULT if p.captain else
                                      VICE_MULT if p.vice_captain else 1.0) for p in picks)
    out = FantasyResponse(xi=picks, predicted_total=round(total, 1),
                          model_version=store.version("recommender"))
    log_prediction("fantasy_xi", req.model_dump(), {"xi": [p.name for p in picks]},
                   out.model_version)
    return out
