from pathlib import Path

import pandas as pd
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


@pytest.fixture(scope="session")
def fixture_tables(normal_match, tie_match, no_result_match, dl_match):
    """(matches, deliveries) DataFrames built from the four fixture matches.

    One normal match plus a tie, a no-result and a D/L match: the last three are
    not "clean", so feature builders must leave them out.
    """
    fixtures = [normal_match, tie_match, no_result_match, dl_match]
    m = pd.DataFrame([f[0] for f in fixtures]).astype({"target_overs": "float64"})
    m["date"] = pd.to_datetime(m["date"])
    d = pd.DataFrame([r for f in fixtures for r in f[1]]).astype({"target_runs": "Int64"})
    return m, d
