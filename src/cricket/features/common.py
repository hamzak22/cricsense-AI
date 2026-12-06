"""Building blocks shared by every model: loading the processed tables and the time split."""

from pathlib import Path

import pandas as pd

from cricket.config import PROCESSED_DIR, TEST_START, VALID_START

Tables = tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]


def load_tables(processed_dir: Path = PROCESSED_DIR) -> Tables:
    """Read the three Parquet tables written by the Day 1 pipeline.

    Returns (matches, deliveries, squads).
    """
    m = pd.read_parquet(processed_dir / "matches.parquet")
    d = pd.read_parquet(processed_dir / "deliveries.parquet")
    s = pd.read_parquet(processed_dir / "squads.parquet")
    return m, d, s


def time_split(
    df: pd.DataFrame, date_col: str = "date"
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chronological split: train = up to 2024, validate = 2025, test = 2026.

    Why not a random split? Balls from the same match are near-identical rows that
    share one label (who won). A random split would put balls of the same match on
    both sides, so the model would "remember" the result instead of learning to
    predict it (leakage). Splitting by season also mirrors real use: we train on the
    past and predict the future.
    """
    train = df[df[date_col] < VALID_START]
    valid = df[(df[date_col] >= VALID_START) & (df[date_col] < TEST_START)]
    test = df[df[date_col] >= TEST_START]
    return train, valid, test
