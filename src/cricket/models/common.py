"""Preprocessing shared by the supervised models."""

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def make_preprocessor(num: list[str], cat: list[str], scale: bool = True) -> ColumnTransformer:
    """Turn a DataFrame into the numeric matrix a model needs.

    - Numeric columns are standardised (mean 0, std 1) when `scale=True`. Logistic
      regression needs this; tree models (LightGBM) do not, so they pass `scale=False`.
    - Categorical columns (e.g. venue) are one-hot encoded. `handle_unknown="ignore"`
      means a venue never seen in training becomes all zeros instead of crashing
      the API at prediction time.
    """
    parts = [("num", StandardScaler() if scale else "passthrough", num)]
    if cat:
        parts.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat))
    return ColumnTransformer(parts)
