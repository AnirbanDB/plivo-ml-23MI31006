"""The official evaluation metric, re-implemented, plus a CV harness.

We optimise *the metric the grader uses*, so :func:`score_metric` mirrors
``starter/score.py`` exactly: sweep (threshold x delay), and among operating
points that interrupt <= 5% of turns, report the minimum mean EOT response
delay. Lower is better.

:func:`cross_val_scores` produces honest, leakage-free estimates via
out-of-fold predictions grouped by ``turn_id``.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, List, Sequence, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

logger = logging.getLogger(__name__)

TIMEOUT_S = 1.6
THRESHOLDS = np.round(np.arange(0.05, 1.0, 0.05), 3)
DELAYS = np.round(np.arange(0.10, 1.65, 0.05), 3)


@dataclass
class MetricResult:
    latency_ms: float
    cutoff_rate: float
    threshold: float
    delay_ms: float
    auc: float
    n_turns: int
    n_pauses: int


def _evaluate(labels: np.ndarray, groups: np.ndarray, durs: np.ndarray,
              probs: np.ndarray, threshold: float, delay: float) -> Tuple[float, float]:
    """Return (cutoff_rate, mean_eot_latency) for one operating point."""
    fires = probs >= threshold
    is_eot = labels == 1
    # false cutoff: a HOLD fires and the agent's delay elapses before resume
    hold_cut = (~is_eot) & fires & (delay < durs)
    turns_cut = set(groups[hold_cut])
    n_turns = len(set(groups))
    cutoff_rate = len(turns_cut) / max(1, n_turns)
    # EOT latency: delay if we fired, else the timeout penalty
    eot_fired = fires[is_eot]
    if eot_fired.size == 0:
        return cutoff_rate, TIMEOUT_S
    latencies = np.where(eot_fired, delay, TIMEOUT_S)
    return cutoff_rate, float(np.mean(latencies))


def score_metric(labels: Sequence[int], groups: Sequence[str],
                 durations: Sequence[float], probs: Sequence[float],
                 budget: float = 0.05) -> MetricResult:
    """Compute the official metric for a set of predictions."""
    labels = np.asarray(labels)
    groups = np.asarray(groups)
    durs = np.asarray(durations, dtype=float)
    probs = np.asarray(probs, dtype=float)

    best = None
    for t in THRESHOLDS:
        for d in DELAYS:
            cut, lat = _evaluate(labels, groups, durs, probs, t, d)
            if cut <= budget and (best is None or lat < best[0]):
                best = (lat, cut, t, d)
    if best is None:
        best = (TIMEOUT_S, 0.0, 1.0, TIMEOUT_S)

    try:
        auc = float(roc_auc_score(labels, probs)) if len(set(labels)) > 1 else float("nan")
    except ValueError:
        auc = float("nan")

    return MetricResult(
        latency_ms=best[0] * 1000.0,
        cutoff_rate=best[1],
        threshold=best[2],
        delay_ms=best[3] * 1000.0,
        auc=auc,
        n_turns=len(set(groups)),
        n_pauses=len(labels),
    )


def cross_val_oof(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    fit_predict: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    n_folds: int = 5,
) -> np.ndarray:
    """Out-of-fold probabilities using GroupKFold (no turn leakage).

    ``fit_predict(X_tr, y_tr, X_val) -> probs_val`` trains on the fold's train
    split and returns P(eot) for its validation split. Returned array aligns
    row-for-row with ``X``.
    """
    oof = np.full(len(y), np.nan, dtype=float)
    gkf = GroupKFold(n_splits=n_folds)
    for fold, (tr, va) in enumerate(gkf.split(X, y, groups)):
        oof[va] = fit_predict(X[tr], y[tr], X[va])
        logger.debug("fold %d: %d train / %d val turns", fold, len(tr), len(va))
    if np.isnan(oof).any():
        raise RuntimeError("some rows never received an OOF prediction")
    return oof
