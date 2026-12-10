"""Matchup insights from association rules (Apriori) and raw head-to-head counts."""

from fastapi import APIRouter, Depends, HTTPException, Query

from api.deps import ModelStore, get_store
from api.routers.players import _jsonable
from cricket.features.matchups import OUTCOMES
from cricket.models.train_association import filter_rules

router = APIRouter(prefix="/matchups", tags=["matchups (association rules)"])

PHASE = "^(powerplay|middle|death)$"
OUTCOME = f"^({'|'.join(OUTCOMES)})$"


@router.get("/rules", summary="Context -> outcome rules, strongest lift first")
def rules(phase: str | None = Query(None, pattern=PHASE),
          bat_role: str | None = None, bowl_role: str | None = None,
          outcome: str | None = Query(None, pattern=OUTCOME),
          sort_by: str = Query("lift", pattern="^(lift|lift_vs_phase|confidence|support)$"),
          limit: int = Query(10, ge=1, le=100), store: ModelStore = Depends(get_store)):
    b = store.get("association")
    out = filter_rules(b["rules"], phase=phase, bat_role=bat_role, bowl_role=bowl_role,
                       outcome=outcome, limit=limit, sort_by=sort_by)
    return {"n": len(out), "rules": [_jsonable(r) for r in out.to_dict("records")]}


@router.get("/head-to-head", summary="Batter vs bowler record (pairs with >= 20 balls)")
def head_to_head(batter: str = Query(..., min_length=2), bowler: str = Query(..., min_length=2),
                 store: ModelStore = Depends(get_store)):
    h = store.get("association")["head_to_head"]
    hit = h[(h.batter.str.lower() == batter.strip().lower())
            & (h.bowler.str.lower() == bowler.strip().lower())]
    if hit.empty:
        raise HTTPException(404, f"No record for {batter} vs {bowler}: insufficient sample "
                                 "(< 20 balls) or unknown names")
    return _jsonable(hit.iloc[0].to_dict())
