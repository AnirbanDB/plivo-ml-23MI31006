"""Error-analysis utilities used after each scoring run.

These help answer the questions that drive the next experiment: which pauses
are false-holds (EOT scored low) vs false-EOTs (HOLD scored high), how confident
we are, and which features carry the signal.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score


def error_table(keys: List[Tuple[str, int]], y: np.ndarray, probs: np.ndarray,
                durations: Optional[np.ndarray] = None,
                threshold: float = 0.5) -> pd.DataFrame:
    """Per-pause frame of predictions and error type, sorted by badness."""
    df = pd.DataFrame({
        "turn_id": [k[0] for k in keys],
        "pause_index": [k[1] for k in keys],
        "label": np.where(y == 1, "eot", "hold"),
        "p_eot": probs,
    })
    if durations is not None:
        df["pause_dur"] = durations
    pred_eot = probs >= threshold
    df["error"] = "ok"
    df.loc[(y == 1) & ~pred_eot, "error"] = "false_hold"   # missed a real EOT
    df.loc[(y == 0) & pred_eot, "error"] = "false_eot"     # fired on a hold
    # badness = distance of the probability from the correct side
    df["badness"] = np.where(y == 1, 1.0 - probs, probs)
    return df.sort_values("badness", ascending=False).reset_index(drop=True)


def confidence_summary(y: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    """Mean/spread of p_eot within each class — is the model decisive?"""
    return {
        "eot_mean_p": float(np.mean(probs[y == 1])),
        "hold_mean_p": float(np.mean(probs[y == 0])),
        "eot_p_std": float(np.std(probs[y == 1])),
        "hold_p_std": float(np.std(probs[y == 0])),
    }


def feature_importance(estimator: BaseEstimator, X: np.ndarray, y: np.ndarray,
                       feature_names: List[str], seed: int = 42) -> pd.DataFrame:
    """Permutation importance (model-agnostic, honest for any estimator).

    Uses an explicit AUC scorer over ``predict_proba[:, 1]`` so it works for
    custom estimators (e.g. the soft-vote ensemble) whose response method the
    built-in string scorer mis-routes.
    """
    def auc_scorer(est, X_, y_):
        return roc_auc_score(y_, est.predict_proba(X_)[:, 1])

    r = permutation_importance(estimator, X, y, n_repeats=10,
                               random_state=seed, scoring=auc_scorer)
    return (pd.DataFrame({"feature": feature_names,
                          "importance": r.importances_mean,
                          "std": r.importances_std})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True))
