"""Constrained XI selection: the knowledge-based layer of the recommender (Module 4).

The model only scores players. The XI must also follow the team rules:
  - exactly 11 players;
  - at most 7 from one team;
  - at least 3 batters and at least 3 bowlers (from the Day 5 role clusters).
The captain (2x points) and vice-captain (1.5x) are the top two by predicted points.

Greedy algorithm: first fill each minimum with the best available players, then
fill the rest by predicted points. The exact optimum is an integer linear program
(maximise sum(pred_i * x_i) subject to the same rules, x_i in {0, 1}); greedy is
fast and usually near-optimal here because the rules are loose. ILP is future work.
"""

CAPTAIN_MULT = 2.0
VICE_MULT = 1.5


def select_xi(cands: list[dict], size: int = 11, max_per_team: int = 7, min_bat: int = 3,
              min_bowl: int = 3, score: str = "pred") -> list[dict]:
    """Pick the XI from candidate dicts (player_id, team, is_batter, is_bowler, `score`).

    Returns copies of the chosen dicts, best first, with `captain` and `vice_captain` set.
    Raises ValueError when no valid XI can be built from the pool.
    """
    pool = sorted(cands, key=lambda p: p[score], reverse=True)
    xi: list[dict] = []
    ids: set = set()

    def ok(p: dict) -> bool:
        return (p["player_id"] not in ids
                and sum(x["team"] == p["team"] for x in xi) < max_per_team)

    def add(p: dict) -> None:
        xi.append(dict(p))
        ids.add(p["player_id"])

    for flag, need in (("is_batter", min_bat), ("is_bowler", min_bowl)):
        for p in pool:                       # satisfy each minimum with the best available
            if sum(bool(x[flag]) for x in xi) >= need:
                break
            if p[flag] and ok(p):
                add(p)
        if sum(bool(x[flag]) for x in xi) < need:
            raise ValueError(f"Not enough players with {flag} to build a valid XI")
    for p in pool:                           # fill the rest by score
        if len(xi) >= size:
            break
        if ok(p):
            add(p)
    if len(xi) < size:
        raise ValueError("Not enough eligible players to build a valid XI")

    xi.sort(key=lambda p: p[score], reverse=True)
    for i, p in enumerate(xi):
        p["captain"], p["vice_captain"] = i == 0, i == 1
    return xi


def xi_points(xi: list[dict], points: str = "fp") -> float:
    """Total fantasy points of an XI, with the captain and vice-captain multipliers."""
    mult = [CAPTAIN_MULT if p["captain"] else VICE_MULT if p["vice_captain"] else 1.0
            for p in xi]
    return float(sum(m * p[points] for m, p in zip(mult, xi, strict=True)))
