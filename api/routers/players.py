"""Player roles from the clustering model (PCA + K-Means), read from the bundle."""

import difflib

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query

from api.deps import ModelStore, get_store

router = APIRouter(prefix="/players", tags=["players (clustering)"])


def _jsonable(d: dict) -> dict:
    """numpy scalars -> Python, NaN -> None (NaN is not valid JSON)."""
    out = {}
    for k, v in d.items():
        if isinstance(v, np.generic):
            v = v.item()
        out[k] = None if isinstance(v, float) and v != v else v
    return out


def _roles(store: ModelStore) -> pd.DataFrame:
    return store.get("clustering")["roles"]


@router.get("/search", summary="Fuzzy player-name search")
def search(q: str = Query(..., min_length=2, max_length=60),
           limit: int = Query(10, ge=1, le=50), store: ModelStore = Depends(get_store)):
    names = _roles(store).name.dropna().unique().tolist()
    substring = [n for n in names if q.lower() in n.lower()]
    # Compare with each word too, so "shahen" finds "Shaheen Shah Afridi".
    def similarity(name: str) -> float:
        n = name.lower()
        return max(difflib.SequenceMatcher(None, q.lower(), part).ratio()
                   for part in (n, *n.split()))
    scored = sorted(((similarity(n), n) for n in names), key=lambda s: -s[0])
    fuzzy = [n for score, n in scored if score >= 0.6]
    return list(dict.fromkeys(substring + fuzzy))[:limit]    # de-duplicate, keep order


@router.get("/roles", summary="Players in a role (cluster)")
def players_in_role(kind: str = Query("bat", pattern="^(bat|bowl)$"),
                    role: str | None = Query(None, examples=["Finisher"]),
                    store: ModelStore = Depends(get_store)):
    roles = _roles(store)
    col = f"{kind}_role"
    df = roles[roles[col].notna()]
    if role:
        df = df[df[col].str.lower() == role.lower()]
        if df.empty:
            known = sorted(roles[col].dropna().unique())
            raise HTTPException(404, f"No {kind} role '{role}'. Roles: {known}")
    return {"kind": kind, "counts": roles[col].value_counts().to_dict(),
            "players": df[["name", col]].rename(columns={col: "role"}).to_dict("records")}


@router.get("/{name}/role", summary="A player's batting/bowling role and PCA coordinates")
def role(name: str, store: ModelStore = Depends(get_store)):
    b = store.get("clustering")
    roles = b["roles"]
    hit = roles[roles.name.str.lower() == name.strip().lower()]
    if hit.empty:
        raise HTTPException(404, f"No role for '{name}' (fewer than 120 balls, or unknown "
                                 "name). Try /players/search")
    pid = hit.iloc[0].player_id
    out = {"player_id": pid, "name": hit.iloc[0]["name"]}
    for kind in ("bat", "bowl"):
        table = b["model"][kind]["table"]
        row = table[table.player_id == pid]
        out[f"{kind}ting" if kind == "bat" else "bowling"] = (
            None if row.empty else
            _jsonable(row.drop(columns=["player_id", "name"]).iloc[0].to_dict()))
    return out
