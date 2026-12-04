"""Project-wide paths and constants. Every module imports from here, never hard-codes paths."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = Path(os.getenv("RAW_DIR", ROOT / "data" / "raw" / "psl"))
PROCESSED_DIR = Path(os.getenv("PROCESSED_DIR", ROOT / "data" / "processed"))
MODELS_DIR = Path(os.getenv("MODELS_DIR", ROOT / "models"))
REPORTS_DIR = Path(os.getenv("REPORTS_DIR", ROOT / "reports"))

# Same ground, renamed in 2022/23 -> map to one canonical name.
VENUE_ALIASES = {
    "National Stadium, Karachi": "National Bank Cricket Arena, Karachi",
}
# Venues whose name carries no city (43 matches lack info.city).
CITY_FROM_VENUE = {
    "Dubai International Cricket Stadium": "Dubai",
    "Sharjah Cricket Stadium": "Sharjah",
    "Multan Cricket Stadium": "Multan",
    "Rawalpindi Cricket Stadium": "Rawalpindi",
}
NON_BOWLER_WICKETS = {"run out", "retired hurt", "retired out", "obstructing the field"}
NOT_A_DISMISSAL = {"retired hurt"}

BALLS_PER_INNINGS = 120
# Time-based split: train <= 2024, validate 2025, test 2026
VALID_START = "2025-01-01"
TEST_START = "2026-01-01"
RANDOM_STATE = 42
