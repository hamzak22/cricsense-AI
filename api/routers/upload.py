"""File uploads (multipart/form-data): a Cricsheet match JSON, or a CSV for batch scoring.

Uploads are read with a size cap (413 if larger), and the two error classes are kept
apart: 400 = the file can't be parsed at all; 422 = it parsed but isn't usable.
"""

import io
import json

import pandas as pd
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from api.deps import ModelStore, get_store, normalise_venue
from api.routers.predict import final_score_prediction
from api.schemas import ScoreState
from cricket.config import BALLS_PER_INNINGS
from cricket.features.win_prob import build_win_prob_dataset
from cricket.ingest.parser import parse_match

router = APIRouter(prefix="/upload", tags=["file upload"])
MAX_BYTES = 2_000_000
MAX_ROWS = 5_000
SCORE_COLUMNS = ["overs_done", "runs", "wickets", "runs_last3", "wkts_last3", "venue"]


async def read_limited(file: UploadFile, max_bytes: int = MAX_BYTES) -> bytes:
    """Read at most max_bytes + 1, so an oversized upload is never fully loaded."""
    data = await file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(status_code=413, detail=f"File too large (max {max_bytes:,} bytes)")
    return data


@router.post("/match", summary="Upload a Cricsheet match JSON: ball-by-ball win probability")
async def upload_match(file: UploadFile = File(..., description="Cricsheet JSON of one match"),
                       store: ModelStore = Depends(get_store)):
    raw = await read_limited(file)
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise HTTPException(status_code=400, detail="Not valid JSON") from e
    try:
        match, rows, _ = parse_match(data, match_id=0)
    except (KeyError, TypeError, IndexError, AttributeError, ValueError) as e:
        raise HTTPException(status_code=422,
                            detail=f"Not a Cricsheet match file (missing {e})") from e
    if match["n_innings"] < 2:
        raise HTTPException(status_code=422, detail="Match has no second innings to analyse")

    b = store.get("win_prob")
    # Analyse the chase even if the match is not "clean" by training standards.
    m = pd.DataFrame([{**match, "is_clean": True}])
    ds = build_win_prob_dataset(pd.DataFrame(rows), m)
    if ds.empty:
        raise HTTPException(status_code=422, detail="No live chase states in this match")
    ds["p"] = b["model"].predict_proba(ds[b["features"]])[:, 1]
    ds["over"] = (BALLS_PER_INNINGS - ds.balls_left - 1) // 6 + 1    # 1-based over in progress
    per_over = (ds.groupby("over")
                  .agg(p=("p", "last"), runs_needed=("runs_needed", "last"),
                       wickets_left=("wickets_left", "last"))
                  .reset_index())
    per_over["p"] = per_over.p.round(3)
    chasing = next(r["batting_team"] for r in rows if r["innings"] == 2)
    return {"teams": [match["team1"], match["team2"]], "venue": match["venue"],
            "date": str(match["date"].date()), "target": int(ds.target_runs.iloc[0]),
            "chasing_team": chasing, "actual_winner": match["winner"],
            "win_prob_by_over": per_over.to_dict("records"),
            "model_version": store.version("win_prob")}


@router.post("/score-batch",
             summary="Upload a CSV of first-innings checkpoints: batch final-score predictions")
async def score_batch(file: UploadFile = File(..., description=(
                          "CSV columns: overs_done,runs,wickets,runs_last3,wkts_last3,venue"
                          "[,year]")),
                      store: ModelStore = Depends(get_store)):
    raw = await read_limited(file)
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as e:
        raise HTTPException(status_code=400, detail="Could not parse CSV") from e
    missing = [c for c in SCORE_COLUMNS if c not in df.columns]
    if missing:
        raise HTTPException(status_code=422, detail=f"Missing columns: {missing}")
    if len(df) > MAX_ROWS:
        raise HTTPException(status_code=413, detail=f"Too many rows (max {MAX_ROWS})")
    store.get("final_score")                     # 503 up front if the model is missing

    # Each row is validated like a JSON request; a bad row gets an error, not a 500.
    out = []
    for i, row in enumerate(df.to_dict("records")):
        row = {k: (None if pd.isna(v) else v) for k, v in row.items()}   # NaN isn't valid JSON
        try:
            fields = {c: row[c] for c in SCORE_COLUMNS + ["year"] if row.get(c) is not None}
            fields["venue"] = normalise_venue(str(fields.get("venue", "")))
            req = ScoreState(**fields)
            pred = final_score_prediction(req, store)
            out.append({"row": i, **req.model_dump(), **pred.model_dump(), "error": None})
        except HTTPException as e:
            out.append({"row": i, **row, "error": e.detail})
        except ValueError as e:                  # pydantic.ValidationError is a ValueError
            out.append({"row": i, **row, "error": str(e).splitlines()[-1].strip()})
    n_err = sum(r["error"] is not None for r in out)
    return {"n_rows": len(out), "n_errors": n_err, "rows": out,
            "model_version": store.version("final_score")}
