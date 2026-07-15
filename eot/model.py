"""Model factory, metric-driven selection, and artifact persistence.

We keep the ladder short and evidence-driven (LR, RandomForest, GradientBoost),
appropriate for ~496 samples. The winner is chosen by the *official metric* on
grouped out-of-fold predictions, not by accuracy or AUC alone.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import SEED, FeatureConfig, TrainConfig
from .metric import MetricResult, cross_val_oof, score_metric

logger = logging.getLogger(__name__)


class SoftVoteEnsemble(BaseEstimator, ClassifierMixin):
    """Probability average of a scaled LogReg and a GradientBoosting model.

    Chosen by ablation: it has the best out-of-fold AUC on English+Hindi, on
    Hindi alone, and on held-out cross-lingual transfer (LR contributes robust
    linear structure; GBM contributes the stronger Hindi ranking). Averaging
    their probabilities is the simplest calibrated combiner and adds no tuning.
    """

    def __init__(self, seed: int = SEED):
        self.seed = seed

    def fit(self, X, y, sample_weight=None):
        self.lr_ = build_model("logreg", self.seed)
        self.gbm_ = build_model("grad_boost", self.seed)
        fit_with_weights(self.lr_, X, y, sample_weight)
        fit_with_weights(self.gbm_, X, y, sample_weight)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        p = 0.5 * (self.lr_.predict_proba(X)[:, 1] +
                   self.gbm_.predict_proba(X)[:, 1])
        return np.column_stack([1.0 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def build_model(name: str, seed: int = SEED) -> BaseEstimator:
    """Construct an untrained estimator by name.

    Logistic Regression is wrapped with StandardScaler (linear models need
    scaled inputs); tree ensembles are scale-invariant so they are used raw.
    ``class_weight='balanced'`` counters the 100:148 eot:hold imbalance.
    """
    if name == "logreg":
        return Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(
                max_iter=2000, C=1.0, class_weight="balanced",
                random_state=seed)),
        ])
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=400, max_depth=6, min_samples_leaf=8,
            class_weight="balanced", random_state=seed, n_jobs=-1)
    if name == "grad_boost":
        return GradientBoostingClassifier(
            n_estimators=200, max_depth=2, learning_rate=0.05,
            subsample=0.8, random_state=seed)
    if name == "ensemble":
        return SoftVoteEnsemble(seed)
    raise ValueError(f"unknown model name: {name!r}")


def fit_with_weights(estimator: BaseEstimator, X: np.ndarray, y: np.ndarray,
                     weights: Optional[np.ndarray]) -> BaseEstimator:
    """Fit, routing ``sample_weight`` to the classifier step of a Pipeline."""
    if weights is None:
        estimator.fit(X, y)
    elif isinstance(estimator, Pipeline):
        estimator.fit(X, y, clf__sample_weight=weights)
    else:
        estimator.fit(X, y, sample_weight=weights)
    return estimator


def sample_weights(y: np.ndarray, hold_durations: Optional[np.ndarray],
                   tcfg: TrainConfig) -> Optional[np.ndarray]:
    """Optional metric-aligned weights.

    Long HOLD pauses are the expensive false cutoffs, so we may up-weight them
    so the model works harder to keep their p_eot low. Uses pause duration only
    as a training weight — never as a feature.
    """
    if not tcfg.use_duration_weighting or hold_durations is None:
        return None
    w = np.ones(len(y), dtype=float)
    is_hold = y == 0
    w[is_hold] = tcfg.hold_weight_floor + tcfg.hold_weight_per_s * hold_durations[is_hold]
    return w


def _fold_weights(y_tr: np.ndarray, dur_tr: np.ndarray,
                  tcfg: TrainConfig) -> Optional[np.ndarray]:
    """Per-fold training weights (long HOLDs up-weighted), or None."""
    if not tcfg.use_duration_weighting:
        return None
    w = np.ones(len(y_tr), dtype=float)
    hold = y_tr == 0
    w[hold] = tcfg.hold_weight_floor + tcfg.hold_weight_per_s * dur_tr[hold]
    return w


@dataclass
class BakeoffResult:
    name: str
    metric: MetricResult
    oof: np.ndarray                                   # winner's OOF P(eot)
    all_metrics: Dict[str, MetricResult] = field(default_factory=dict)


def select_model(
    X: np.ndarray, y: np.ndarray, groups: np.ndarray,
    durations: Optional[np.ndarray], tcfg: TrainConfig,
) -> BakeoffResult:
    """Evaluate each candidate by OOF official metric; return the best.

    "Best" = lowest mean response delay at <=5% cutoffs, AUC as tiebreaker.
    """
    folds = list(GroupKFold(tcfg.n_folds).split(X, y, groups))
    durs = durations if durations is not None else np.zeros(len(y))

    results: Dict[str, MetricResult] = {}
    oofs: Dict[str, np.ndarray] = {}
    for name in tcfg.candidate_models:
        oof = np.full(len(y), np.nan)
        for tr, va in folds:
            w = _fold_weights(y[tr], durs[tr], tcfg)
            est = fit_with_weights(build_model(name, tcfg.seed), X[tr], y[tr], w)
            oof[va] = est.predict_proba(X[va])[:, 1]
        oofs[name] = oof
        m = score_metric(y, groups, durs, oof)
        results[name] = m
        logger.info("[bakeoff] %-14s OOF delay=%.0fms cutoff=%.1f%% AUC=%.3f",
                    name, m.latency_ms, m.cutoff_rate * 100, m.auc)

    # Grid-aware selection: the scorer's delay grid is 50 ms, so sub-50 ms
    # differences in mean delay are noise. Bucket delay to that granularity,
    # then break ties by AUC (ranking quality, which transfers to the unseen
    # set under the scorer's per-dataset threshold re-sweep).
    best_name = min(results, key=lambda n: (round(results[n].latency_ms / 50.0),
                                            -results[n].auc))
    return BakeoffResult(name=best_name, metric=results[best_name],
                         oof=oofs[best_name], all_metrics=results)


@dataclass
class Artifact:
    """Everything predict.py needs to reproduce training-time behaviour."""

    estimator: BaseEstimator
    feature_names: List[str]
    feature_cfg: FeatureConfig
    model_name: str
    metadata: Dict


def save_artifact(artifact: Artifact, path: str) -> None:
    joblib.dump(artifact, path)
    logger.info("saved model artifact -> %s", path)


def load_artifact(path: str) -> Artifact:
    art = joblib.load(path)
    if not isinstance(art, Artifact):
        raise TypeError(f"{path} does not contain an EOT Artifact")
    return art
