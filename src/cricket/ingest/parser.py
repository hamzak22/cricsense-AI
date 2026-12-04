"""Cricsheet JSON -> tidy tables (matches / deliveries / squads) -> Parquet.

Cleaning rules applied here (see docs/roadmap/01-data-pipeline.md, section 3):
  * super-over innings are dropped (winner taken from ``outcome.eliminator``)
  * venue renames are mapped to one canonical name (VENUE_ALIASES)
  * missing ``city`` is derived from the venue
  * registry IDs are attached to every player reference (names are ambiguous)
  * ``is_clean`` flags matches usable as win-prob / score / recommender targets
    (decided win, no D/L, two innings, full 20-over chase)

Run:  python -m cricket.ingest.parser
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from cricket.config import (
    CITY_FROM_VENUE,
    NON_BOWLER_WICKETS,
    NOT_A_DISMISSAL,
    VENUE_ALIASES,
)
from cricket.logging_utils import get_logger

log = get_logger(__name__)


def phase_of(over: int) -> str:
    """T20 phase for a 0-based over number."""
    if over < 6:
        return "powerplay"
    if over < 15:
        return "middle"
    return "death"


def city_of(venue: str, city: str | None) -> str | None:
    """Use the recorded city, else derive it from the venue name."""
    if city:
        return city
    if venue in CITY_FROM_VENUE:
        return CITY_FROM_VENUE[venue]
    if "," in venue:
        return venue.rsplit(",", 1)[1].strip()
    return None


def parse_match(data: dict, match_id: int) -> tuple[dict, list[dict], list[dict]]:
    """Parse ONE Cricsheet match dict into (match_row, delivery_rows, squad_rows).

    Takes a dict (not a path) so the API upload endpoint can reuse it.
    """
    info = data["info"]
    people = info.get("registry", {}).get("people", {})
    outcome = info["outcome"]
    teams = info["teams"]

    regular = [inn for inn in data["innings"] if not inn.get("super_over")]
    target_overs = next((inn["target"].get("overs") for inn in regular if "target" in inn), None)
    venue = VENUE_ALIASES.get(info["venue"], info["venue"])

    match = {
        "match_id": match_id,
        "date": pd.Timestamp(info["dates"][0]),
        "season": str(info["season"]),
        "venue": venue,
        "city": city_of(venue, info.get("city")),
        "team1": teams[0],
        "team2": teams[1],
        "toss_winner": info["toss"]["winner"],
        "toss_decision": info["toss"]["decision"],
        "winner": outcome.get("winner") or outcome.get("eliminator"),
        "result": outcome.get("result", "win"),  # win | tie | no result
        "method": outcome.get("method"),  # "D/L" or None
        "win_by_runs": outcome.get("by", {}).get("runs"),
        "win_by_wickets": outcome.get("by", {}).get("wickets"),
        "n_innings": len(regular),
        "had_super_over": len(regular) != len(data["innings"]),
        "target_overs": target_overs,
        "player_of_match": (info.get("player_of_match") or [None])[0],
    }
    match["is_clean"] = bool(
        match["result"] == "win"
        and match["method"] is None
        and match["n_innings"] == 2
        and target_overs == 20
    )

    squads = [
        {"match_id": match_id, "team": team, "player": name, "player_id": people.get(name)}
        for team, names in info.get("players", {}).items()
        for name in names
    ]

    rows: list[dict] = []
    for inn_no, inn in enumerate(regular, start=1):
        batting = inn["team"]
        bowling = teams[1] if batting == teams[0] else teams[0]
        target = inn.get("target", {})
        legal = 0
        for ov in inn["overs"]:
            for seq, d in enumerate(ov["deliveries"], start=1):
                extras = d.get("extras", {})
                is_legal = "wides" not in extras and "noballs" not in extras
                legal += int(is_legal)
                wkts = d.get("wickets", [])
                w = wkts[0] if wkts else {}
                kind = w.get("kind")
                fielders = w.get("fielders") or [{}]
                rows.append(
                    {
                        "match_id": match_id,
                        "innings": inn_no,
                        "batting_team": batting,
                        "bowling_team": bowling,
                        "over": ov["over"],
                        "ball_in_over": seq,
                        "legal_balls_so_far": legal,
                        "phase": phase_of(ov["over"]),
                        "batter": d["batter"],
                        "batter_id": people.get(d["batter"]),
                        "bowler": d["bowler"],
                        "bowler_id": people.get(d["bowler"]),
                        "non_striker": d["non_striker"],
                        "non_striker_id": people.get(d["non_striker"]),
                        "runs_batter": d["runs"]["batter"],
                        "runs_extras": d["runs"]["extras"],
                        "runs_total": d["runs"]["total"],
                        "wides": extras.get("wides", 0),
                        "noballs": extras.get("noballs", 0),
                        "byes": extras.get("byes", 0),
                        "legbyes": extras.get("legbyes", 0),
                        "penalty": extras.get("penalty", 0),
                        "is_legal": is_legal,
                        "n_wickets": sum(1 for x in wkts if x["kind"] not in NOT_A_DISMISSAL),
                        "wicket_kind": kind,
                        "player_out": w.get("player_out"),
                        "player_out_id": people.get(w.get("player_out")),
                        "is_bowler_wicket": bool(kind) and kind not in NON_BOWLER_WICKETS,
                        "fielder": fielders[0].get("name"),
                        "fielder_id": people.get(fielders[0].get("name")),
                        "target_runs": target.get("runs"),
                    }
                )
    return match, rows, squads


def load_match_file(path: Path) -> tuple[dict, list[dict], list[dict]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return parse_match(data, int(Path(path).stem))


# Explicit dtypes so Parquet columns are stable across runs (nullable ints for sparse fields).
_MATCH_DTYPES = {
    "win_by_runs": "Int64",
    "win_by_wickets": "Int64",
    "target_overs": "float64",
}
_DELIVERY_DTYPES = {"target_runs": "Int64"}


def build_tables(raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    matches, deliveries, squads = [], [], []
    files = sorted(Path(raw_dir).glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No JSON files in {raw_dir}")
    for path in files:
        m, rows, sq = load_match_file(path)
        matches.append(m)
        deliveries.extend(rows)
        squads.extend(sq)
    log.info("Parsed %d matches, %d deliveries", len(matches), len(deliveries))
    m_df = (
        pd.DataFrame(matches)
        .astype(_MATCH_DTYPES)
        .sort_values(["date", "match_id"])
        .reset_index(drop=True)
    )
    d_df = pd.DataFrame(deliveries).astype(_DELIVERY_DTYPES)
    s_df = pd.DataFrame(squads)
    return m_df, d_df, s_df


def data_fingerprint(raw_dir: Path) -> str:
    """SHA-256 over file names and contents: identifies the exact data a model was trained on."""
    h = hashlib.sha256()
    for path in sorted(Path(raw_dir).glob("*.json")):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()[:12]


def save_tables(m: pd.DataFrame, d: pd.DataFrame, s: pd.DataFrame, out_dir: Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    m.to_parquet(out_dir / "matches.parquet", index=False)
    d.to_parquet(out_dir / "deliveries.parquet", index=False)
    s.to_parquet(out_dir / "squads.parquet", index=False)
    log.info("Wrote matches/deliveries/squads parquet to %s", out_dir)


def main() -> None:
    from cricket.config import PROCESSED_DIR, RAW_DIR, REPORTS_DIR
    from cricket.validation.quality import quality_report

    m, d, s = build_tables(RAW_DIR)
    save_tables(m, d, s, PROCESSED_DIR)

    manifest = {
        "fingerprint": data_fingerprint(RAW_DIR),
        "n_matches": len(m),
        "n_deliveries": len(d),
        "n_squad_rows": len(s),
        "n_clean_matches": int(m.is_clean.sum()),
    }
    (PROCESSED_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report = quality_report(m, d)
    report.to_csv(REPORTS_DIR / "data_quality.csv", index=False)
    log.info("Manifest: %s", manifest)
    log.info("Data quality report:\n%s", report.to_string(index=False))


if __name__ == "__main__":
    main()
