# Cricket Match Intelligence (CS351)

ML system over Cricsheet PSL ball-by-ball data (357 matches, 2016–2026). Six ML tasks
(win probability, score regression, time series, PCA + clustering, association rules,
fantasy recommender) served through FastAPI and orchestrated by Prefect.

See [docs/roadmap/README.md](docs/roadmap/README.md) for the full plan.

## Setup (Windows / PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements/dev.txt
pip install -e .
```

## Data pipeline

```powershell
python -m cricket.ingest.parser     # raw JSON -> data/processed/*.parquet + reports/data_quality.csv
pytest tests/unit -q                # fast parser tests on 4 fixture matches
pytest -m slow                      # full-dataset checks on all 357 files
```

Outputs:

| File | Grain |
|---|---|
| `data/processed/matches.parquet` | one row per match |
| `data/processed/deliveries.parquet` | one row per delivery (super overs removed) |
| `data/processed/squads.parquet` | one row per player in a playing XI |
| `data/processed/manifest.json` | raw-data fingerprint + row counts |
| `reports/data_quality.csv` | data-quality issues and the action taken |
