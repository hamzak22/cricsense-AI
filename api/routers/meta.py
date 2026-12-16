"""Choices for the web page's dropdowns: venues, teams with recent squads, matchup pairs.

Everything is read from the loaded bundles, so the options always match what the models
were trained on. A missing model gives empty lists here instead of failing the page.
"""

from fastapi import APIRouter, Depends

from api.deps import ModelStore, get_store

router = APIRouter(tags=["ops"])

MIN_SQUAD = 16      # top up small squads with the next most recently seen players


def _teams(store: ModelStore) -> list[dict]:
    if "recommender" not in store.bundles:
        return []
    snap = store.bundles["recommender"]["snapshot"]
    teams = []
    for team, g in snap.groupby("team"):
        g = (g.sort_values(["last_date", "matches_played"], ascending=False)
              .drop_duplicates("name"))
        season = g.last_date.iloc[0].year
        n = max(MIN_SQUAD, int((g.last_date.dt.year == season).sum()))
        teams.append({"name": team, "season": season, "squad": g.name.head(n).tolist()})
    return teams


@router.get("/meta", summary="Known venues, teams with recent squads, batter-bowler pairs")
def meta(store: ModelStore = Depends(get_store)):
    venues = {v for t in ("win_prob", "final_score")
              for v in store.bundles.get(t, {}).get("venues", [])}
    pairs = {}
    if "association" in store.bundles:
        h = store.bundles["association"]["head_to_head"]
        pairs = {b: sorted(g.bowler.unique()) for b, g in h.groupby("batter")}
    return {"venues": sorted(venues), "teams": _teams(store), "matchup_pairs": pairs}
