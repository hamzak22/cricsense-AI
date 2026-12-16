"""The API image installs only requirements/api.txt, so importing the API must not pull
in any training-only library. The dev environment has everything installed, so a stray
import would pass every other test and only crash the container at start-up."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRAINING_ONLY = ["mlxtend", "prefect", "mlflow", "deepchecks", "statsmodels", "pandera",
                 "matplotlib"]


def test_api_imports_no_training_only_libraries():
    # A fresh interpreter: the test session itself may already have these imported.
    code = ("import sys; import api.main; "
            f"print(','.join(m for m in {TRAINING_ONLY!r} if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True,
                         text=True, check=True,
                         env={"PYTHONPATH": f"{ROOT / 'src'}:{ROOT}", "PATH": ""})
    assert out.stdout.strip() == "", f"api.main imports training-only: {out.stdout}"
