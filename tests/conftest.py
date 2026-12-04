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
