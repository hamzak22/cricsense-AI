"""Metric helpers, so every experiment reports exactly the same numbers."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)


def classification_metrics(y, p, threshold: float = 0.5) -> dict:
    """Metrics for a binary classifier.

    y: true labels (0/1). p: predicted probability of class 1.
    - roc_auc:  how well the model ranks winning states above losing ones (no threshold).
    - log_loss: punishes confident wrong probabilities; our model-selection metric.
    - brier:    mean squared error of the probabilities (lower = better calibrated).
    - accuracy / f1: need a hard yes/no, so we cut the probability at `threshold`.
    """
    pred = (np.asarray(p) >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "log_loss": float(log_loss(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "accuracy": float(accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred)),
    }


def regression_metrics(y, yhat) -> dict:
    """MAE (average miss in runs), RMSE (punishes big misses more) and R²."""
    return {
        "mae": float(mean_absolute_error(y, yhat)),
        # sklearn 1.6 removed `squared=False`, so take the square root ourselves.
        "rmse": float(np.sqrt(mean_squared_error(y, yhat))),
        "r2": float(r2_score(y, yhat)),
    }


def prefixed(d: dict, prefix: str) -> dict:
    """{"roc_auc": 0.8} + "valid_" -> {"valid_roc_auc": 0.8}."""
    return {f"{prefix}{k}": v for k, v in d.items()}
