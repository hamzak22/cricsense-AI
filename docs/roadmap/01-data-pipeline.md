# Module 1 — Data Ingestion, Cleaning & Validation

**Brief objectives covered:** Prefect "data ingestion" step, CI "data validation", report "data quality issues"
**Time budget:** Days 1–2

## 1. Goal

Turn 357 nested JSON files into three tidy, typed Parquet tables that every model reads from:

| Table | Grain (one row per) | Approx. rows |
|---|---|---|
| `matches.parquet` | match | 357 |
| `deliveries.parquet` | delivery (ball, including wides and no-balls) | ~83,700 (super overs removed) |
| `squads.parquet` | player in a match's playing XI | ~7,850 |

You will also produce a **data-quality report** (counts of every issue found and the action taken). It goes straight into the report.

---

## 2. Understand the source format first

Each file is one match (Cricsheet JSON v1.3.0):

```
{
  "meta":    {...version info...},
  "info": {
    "dates": ["2017-02-09"], "season": "2016/17", "venue": "...", "city": "...",
    "teams": ["Islamabad United", "Peshawar Zalmi"],
    "toss": {"winner": "...", "decision": "field" | "bat"},
    "outcome": {"winner": "...", "by": {"runs"|"wickets": n}, "method": "D/L"}
             | {"result": "tie", "eliminator": "..."} | {"result": "no result"},
    "players":  {"Team A": [11 names], "Team B": [11 names]},
    "registry": {"people": {"Name": "unique_hex_id", ...}},
    "player_of_match": ["..."]
  },
  "innings": [
    { "team": "Peshawar Zalmi",
      "target": {"runs": 173, "overs": 18},          # 2nd innings only
      "super_over": true,                              # only on super-over innings
      "overs": [ { "over": 0,                          # 0-based!
                   "deliveries": [
                     { "batter": "...", "bowler": "...", "non_striker": "...",
                       "runs": {"batter": 0, "extras": 1, "total": 1},
                       "extras": {"wides": 1},          # optional: wides|noballs|byes|legbyes|penalty
                       "wickets": [{"kind": "caught", "player_out": "...",
                                    "fielders": [{"name": "..."}]}]   # optional
                     } ] } ] }
  ]
}
```

### Cricket rules your code must encode

| Rule | Consequence in code |
|---|---|
| Wides and no-balls are **not legal deliveries** and are re-bowled | Count balls with `is_legal`, never by list position. An over can hold 7+ deliveries. |
| A batter "faces" no-balls but not wides | Balls faced = deliveries where `wides == 0` |
| Byes, leg-byes and penalty runs are not charged to the bowler | `bowler_runs = runs_total − byes − legbyes − penalty` |
| Run out, retired hurt, retired out and obstructing the field are not bowler wickets | `is_bowler_wicket = kind not in NON_BOWLER_WICKETS` |
| "Retired hurt" is not a dismissal; the batter may return | Exclude it when counting wickets fallen |
| Phases of a T20 | Powerplay = overs 0–5, middle = 6–14, death = 15–19 (0-based) |

---

## 3. Data-quality findings (from profiling your files)

| # | Issue | Count | Action |
|---|---|---|---|
| 1 | **No result** (abandoned, one innings only): `1075994`, `1211660`, `1475258` | 3 | Exclude from classification, regression and recommender targets. Keep their deliveries for player stats. |
| 2 | **Tie + super over** (four innings, winner in `outcome.eliminator`) | 4 | Drop `super_over` innings everywhere. Exclude from win-prob labels (a tie is not a chase win/loss). |
| 3 | **D/L method** (rain, revised target): `1075986`, `1075995`, `1211661`, `1475261` | 4 | Exclude from win-prob and score models |
| 4 | **Reduced-over matches**: chase target set over fewer than 20 overs (9, 9.4, 12, 13, 15, 16, 18) | 11 (includes the 4 D/L) | Exclude from win-prob and score models; balls-left arithmetic assumes 120 |
| 5 | **Venue renamed**: "National Stadium, Karachi" (until 2021/22) and "National Bank Cricket Arena, Karachi" (2022/23 on) are the same ground | 97 matches | Map to one name |
| 6 | **Miscounted overs** (umpire allowed 7 balls): `1168820`, `1416502` | 2 innings | One innings has **121** legal balls. Clip `balls_left` at 0; validation upper bound is 121. |
| 7 | `city` missing | 43 | Derive from venue (not used as a feature) |
| 8 | `missing` key (reviews or player_of_match not recorded) | 22 | Ignore; those fields are unused |
| 9 | Player names are ambiguous across eras | — | Use `registry.people` IDs as the primary key |
| 10 | New franchises in 2026 (Hyderabad Kingsmen, Rawalpindiz) | 23 appearances | Encoders must use `handle_unknown="ignore"`. This is real drift for DeepChecks. |
| 11 | No bowling style, batting hand or player role in the data | — | A limitation; clustering derives roles from behaviour instead |
| 12 | Scoring inflation: average 1st-innings score rose from 147 (2016) to 191 (2023) | — | Use a time-based split and add a `year` feature; DeepChecks drift evidence |

**Clean-match rule** (used by the win-prob, score and recommender targets):
`result == "win"` and `method is None` and `n_innings == 2` and `target_overs == 20` → about **343 matches**.

---

## 4. Implementation guide

### Step 1: `src/cricket/config.py`

```python
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = Path(os.getenv("RAW_DIR", ROOT / "data" / "raw" / "psl"))
PROCESSED_DIR = Path(os.getenv("PROCESSED_DIR", ROOT / "data" / "processed"))
MODELS_DIR = Path(os.getenv("MODELS_DIR", ROOT / "models"))
REPORTS_DIR = Path(os.getenv("REPORTS_DIR", ROOT / "reports"))

VENUE_ALIASES = {
    "National Stadium, Karachi": "National Bank Cricket Arena, Karachi",
}
NON_BOWLER_WICKETS = {"run out", "retired hurt", "retired out", "obstructing the field"}
NOT_A_DISMISSAL = {"retired hurt"}

BALLS_PER_INNINGS = 120
# Time-based split: train ≤ 2024, validate 2025, test 2026
VALID_START = "2025-01-01"
TEST_START = "2026-01-01"
RANDOM_STATE = 42
```

### Step 2: `src/cricket/logging_utils.py`

```python
import logging, sys

def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s"))
        logger.addHandler(h)
        logger.setLevel(logging.INFO)
    return logger
```

### Step 3: the parser, `src/cricket/ingest/parser.py`

```python
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from cricket.config import NON_BOWLER_WICKETS, NOT_A_DISMISSAL, VENUE_ALIASES
from cricket.logging_utils import get_logger

log = get_logger(__name__)


def phase_of(over: int) -> str:
    if over < 6:
        return "powerplay"
    if over < 15:
        return "middle"
    return "death"


def parse_match(data: dict, match_id: int) -> tuple[dict, list[dict], list[dict]]:
    """Parse ONE Cricsheet match dict into (match_row, delivery_rows, squad_rows).

    Takes a dict (not a path) so the API upload endpoint can reuse it.
    """
    info = data["info"]
    people = info.get("registry", {}).get("people", {})
    outcome = info["outcome"]
    teams = info["teams"]

    regular = [inn for inn in data["innings"] if not inn.get("super_over")]
    target_overs = next(
        (inn["target"].get("overs") for inn in regular if "target" in inn), None
    )

    match = {
        "match_id": match_id,
        "date": pd.Timestamp(info["dates"][0]),
        "season": str(info["season"]),
        "venue": VENUE_ALIASES.get(info["venue"], info["venue"]),
        "team1": teams[0],
        "team2": teams[1],
        "toss_winner": info["toss"]["winner"],
        "toss_decision": info["toss"]["decision"],
        "winner": outcome.get("winner") or outcome.get("eliminator"),
        "result": outcome.get("result", "win"),          # win | tie | no result
        "method": outcome.get("method"),                 # "D/L" or None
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
                rows.append({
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
                })
    return match, rows, squads


def load_match_file(path: Path) -> tuple[dict, list[dict], list[dict]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return parse_match(data, int(Path(path).stem))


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
    m_df = pd.DataFrame(matches).sort_values("date").reset_index(drop=True)
    d_df = pd.DataFrame(deliveries)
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
    out_dir.mkdir(parents=True, exist_ok=True)
    m.to_parquet(out_dir / "matches.parquet", index=False)
    d.to_parquet(out_dir / "deliveries.parquet", index=False)
    s.to_parquet(out_dir / "squads.parquet", index=False)


if __name__ == "__main__":
    from cricket.config import PROCESSED_DIR, RAW_DIR
    save_tables(*build_tables(RAW_DIR), PROCESSED_DIR)
```

Run it with `python -m cricket.ingest.parser`. It should finish in a few seconds and write three Parquet files.

> **Why `parse_match` takes a dict:** the API's upload endpoint receives JSON bytes, not a path. One parser is used for both batch ingestion and online uploads, so the same rules always apply.

### Step 4: the data-quality report, `src/cricket/validation/quality.py`

```python
import pandas as pd

def quality_report(m: pd.DataFrame, d: pd.DataFrame) -> pd.DataFrame:
    legal = d[d.is_legal].groupby(["match_id", "innings"]).size()
    rows = [
        ("matches_total", len(m)),
        ("no_result", int((m.result == "no result").sum())),
        ("ties_with_super_over", int(m.had_super_over.sum())),
        ("dl_method", int(m.method.notna().sum())),
        ("reduced_overs", int(m.target_overs.notna().sum() - (m.target_overs == 20).sum())),
        ("clean_matches", int(m.is_clean.sum())),
        ("innings_over_120_legal_balls", int((legal > 120).sum())),
        ("deliveries_missing_player_id", int(d.batter_id.isna().sum() + d.bowler_id.isna().sum())),
    ]
    return pd.DataFrame(rows, columns=["check", "value"])
```
Save it to `reports/data_quality.csv`. That table is your "Data quality issues" section in the report.

### Step 5: schemas, `src/cricket/validation/schemas.py` (pandera)

```python
import pandas as pd
import pandera as pa
from pandera import Check, Column, DataFrameSchema

TEAMS_MIN, TEAMS_MAX = 6, 12  # sanity bounds on number of franchises

matches_schema = DataFrameSchema(
    {
        "match_id": Column(int, unique=True),
        # resolution-agnostic datetime check (ns/us/s all accepted)
        "date": Column(checks=Check(lambda s: pd.api.types.is_datetime64_any_dtype(s))),
        "venue": Column(str),
        "team1": Column(str),
        "team2": Column(str),
        "toss_decision": Column(str, Check.isin(["bat", "field"])),
        "result": Column(str, Check.isin(["win", "tie", "no result"])),
        "winner": Column(str, nullable=True),
        "n_innings": Column(int, Check.in_range(1, 2)),
    },
    checks=[
        Check(lambda df: (df.team1 != df.team2).all(), error="team plays itself"),
        Check(lambda df: (df.loc[df.result == "win", "winner"].notna()).all(),
              error="win without winner"),
        Check(lambda df: TEAMS_MIN <= df.team1.nunique() <= TEAMS_MAX, error="team count"),
    ],
)

deliveries_schema = DataFrameSchema(
    {
        "match_id": Column(int),
        "innings": Column(int, Check.isin([1, 2])),
        "over": Column(int, Check.in_range(0, 19)),
        "runs_batter": Column(int, Check.in_range(0, 6)),
        "runs_total": Column(int, Check.in_range(0, 10)),   # max observed = 7
        "n_wickets": Column(int, Check.in_range(0, 2)),
        "phase": Column(str, Check.isin(["powerplay", "middle", "death"])),
        "batter_id": Column(str, nullable=False),
        "bowler_id": Column(str, nullable=False),
        "is_legal": Column(bool),
    },
    checks=[
        Check(lambda df: (df.runs_total >= df.runs_batter).all(), error="total < batter runs"),
        Check(lambda df: df[df.is_legal].groupby(["match_id", "innings"]).size().le(121).all(),
              error="innings with > 121 legal balls"),
        Check(lambda df: df.groupby(["match_id", "innings"]).n_wickets.sum().le(10).all(),
              error="innings with > 10 wickets"),
    ],
    unique=["match_id", "innings", "over", "ball_in_over"],
)
```

`src/cricket/validation/run.py` is what CI calls:
```python
import sys
import pandera as pa
from cricket.config import RAW_DIR, REPORTS_DIR
from cricket.ingest.parser import build_tables
from cricket.validation.quality import quality_report
from cricket.validation.schemas import deliveries_schema, matches_schema

def main() -> int:
    m, d, _ = build_tables(RAW_DIR)
    REPORTS_DIR.mkdir(exist_ok=True, parents=True)
    quality_report(m, d).to_csv(REPORTS_DIR / "data_quality.csv", index=False)
    try:
        matches_schema.validate(m, lazy=True)      # lazy=True: collect ALL errors, not just the first
        deliveries_schema.validate(d, lazy=True)
    except pa.errors.SchemaErrors as e:
        print(e.failure_cases.head(50))
        return 1
    print("Data validation passed")
    return 0

if __name__ == "__main__":
    sys.exit(main())
```

### Step 6: EDA notebook, `notebooks/01_eda.ipynb` (for the report only)

Make these figures and save them to `reports/figures/`:
1. Average 1st-innings score by season (shows the 147 → 191 inflation, which motivates the time split)
2. Runs-per-over curve averaged by phase (powerplay / middle / death)
3. Wicket-kind distribution
4. Toss decision vs. win rate (shows whether winning the toss matters)
5. Matches per venue

Notebooks must **never** be imported by pipeline code. They are for exploration and report figures only.

---

## 5. Testing guide

Copy these four files into `tests/fixtures/`. Each one exercises an edge case:

| Fixture | Why |
|---|---|
| `1075987.json` | Normal match: Quetta Gladiators beat Lahore Qalandars by 8 runs |
| `1128829.json` | Tie + super over, winner via `eliminator` |
| `1075994.json` | No result, 1 innings |
| `1075995.json` | D/L match, target 68 off 9.4 overs |

`tests/conftest.py`
```python
from pathlib import Path
import pytest
from cricket.ingest.parser import load_match_file

FIX = Path(__file__).parent / "fixtures"

@pytest.fixture(scope="session")
def normal_match():
    return load_match_file(FIX / "1075987.json")

@pytest.fixture(scope="session")
def tie_match():
    return load_match_file(FIX / "1128829.json")

@pytest.fixture(scope="session")
def no_result_match():
    return load_match_file(FIX / "1075994.json")

@pytest.fixture(scope="session")
def dl_match():
    return load_match_file(FIX / "1075995.json")
```

`tests/unit/test_parser.py`. These are the test cases to implement:

| Test | Assertion |
|---|---|
| `test_phase_boundaries` | `phase_of(0)=="powerplay"`, `phase_of(5)=="powerplay"`, `phase_of(6)=="middle"`, `phase_of(14)=="middle"`, `phase_of(15)=="death"` |
| `test_normal_match_is_clean` | `match["is_clean"] is True`, `winner == "Quetta Gladiators"`, `n_innings == 2` |
| `test_runs_reconcile` | For each innings, `sum(runs_total) == sum(runs_batter) + sum(runs_extras)` |
| `test_legal_balls_monotonic` | `legal_balls_so_far` never decreases within an innings and ends ≤ 121 |
| `test_wides_not_legal` | Every row with `wides > 0` has `is_legal == False` |
| `test_super_over_removed` | Tie match has `n_innings == 2`, `had_super_over == True`, and no delivery row has `innings > 2` |
| `test_tie_winner_from_eliminator` | Tie match `winner == "Islamabad United"`, `is_clean is False` |
| `test_no_result` | `n_innings == 1`, `winner is None`, `is_clean is False` |
| `test_dl_not_clean` | D/L match `method == "D/L"`, `target_overs == 9.4`, `is_clean is False` |
| `test_target_only_in_second_innings` | All innings-1 rows have `target_runs` NaN/None; innings-2 rows equal the file's target |
| `test_run_out_not_bowler_wicket` | Build a minimal dict with one `run out` delivery and assert `is_bowler_wicket is False` |
| `test_squads_have_22_players` | Normal match: 22 squad rows, 11 per team, no null `player_id` |
| `test_venue_alias` | Synthetic dict with "National Stadium, Karachi" maps to "National Bank Cricket Arena, Karachi" |

Example:
```python
def test_runs_reconcile(normal_match):
    _, rows, _ = normal_match
    import pandas as pd
    d = pd.DataFrame(rows)
    g = d.groupby("innings")[["runs_total", "runs_batter", "runs_extras"]].sum()
    assert (g.runs_total == g.runs_batter + g.runs_extras).all()

def test_super_over_removed(tie_match):
    match, rows, _ = tie_match
    assert match["had_super_over"] and match["n_innings"] == 2
    assert max(r["innings"] for r in rows) == 2
```

`tests/data/test_full_dataset.py` (marked `@pytest.mark.slow`; runs on all 357 files in CI):
```python
import pytest
from cricket.config import RAW_DIR
from cricket.ingest.parser import build_tables
from cricket.validation.schemas import deliveries_schema, matches_schema

@pytest.mark.slow
def test_full_dataset_passes_schemas():
    m, d, _ = build_tables(RAW_DIR)
    matches_schema.validate(m, lazy=True)
    deliveries_schema.validate(d, lazy=True)
    assert 330 <= m.is_clean.sum() <= 357
```

Run with: `pytest tests/unit -q` (fast) and `pytest -m slow` (full data).

**Negative test (important for the viva):** prove the validator actually catches bad data.
```python
def test_schema_rejects_bad_runs(normal_match):
    import pandas as pd, pandera as pa, pytest
    _, rows, _ = normal_match
    d = pd.DataFrame(rows); d.loc[0, "runs_batter"] = 9
    with pytest.raises(pa.errors.SchemaErrors):
        deliveries_schema.validate(d, lazy=True)
```
A test suite with no negative tests proves nothing. This one shows the validation gate can actually fail.

---

## 6. Definition of done
- [ ] `python -m cricket.ingest.parser` writes 3 Parquet files
- [ ] `python -m cricket.validation.run` exits 0 and writes `reports/data_quality.csv`
- [ ] All unit tests above pass
- [ ] 5 EDA figures saved

---

## 7. Viva concepts

**Concepts to learn:** ETL vs ELT · JSON vs Parquet (row vs columnar storage) · tidy data / data grain · primary keys and surrogate IDs · schema validation · data contracts · data lineage and fingerprinting · data leakage · concept drift vs data drift · Cricket basics: legal delivery, extras, phases, D/L method.

**Likely questions:**

1. **Why convert JSON to Parquet?**
   JSON is nested, untyped and slow to parse repeatedly. Parquet is columnar, compressed and typed. Reading one column (e.g. `runs_total`) doesn't load the rest, and every downstream step reads in milliseconds.
2. **What is the grain of your deliveries table, and why does it matter?**
   One row per delivery, including wides and no-balls. Everything else (overs, innings, player stats) is an aggregation of it. If the grain is wrong, every aggregate is wrong.
3. **Why use registry IDs instead of names?**
   Names collide and change spelling over time. The ID is a stable primary key.
4. **Why did you exclude D/L and reduced-over matches?**
   Win-prob and score features assume a 120-ball innings and a fixed target. In a 9.4-over chase, "balls left = 120 − balls bowled" is wrong, so these rows would teach the model false relationships. It's a small loss (11/357 matches) compared with corrupting the label semantics.
5. **What is the difference between data validation and data testing?**
   Validation checks that incoming data meets a contract (types, ranges, uniqueness) every time the pipeline runs. Unit tests check that your *code* handles known cases correctly. You need both.
6. **What does `lazy=True` do in pandera?**
   It collects all failures before raising, so one run reports every broken rule instead of stopping at the first.
7. **What is a data fingerprint and why store it?**
   A hash of the raw data. It's saved with every model so you can say exactly which data produced which model (lineage/reproducibility).
8. **What drift exists in your data?**
   Scoring rose by about 40 runs per innings over a decade, two new teams joined in 2026, and one venue was renamed. The relationship "score X at over 10 → final total" changes over time. That is concept drift.
