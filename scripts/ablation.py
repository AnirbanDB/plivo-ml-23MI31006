"""Independent, metric-driven ablation of every proposed improvement.

Each feature block and model is a hypothesis. We measure it on the official
metric via GroupKFold (no turn leakage) across three honest views:
  * COMB  — English+Hindi out-of-fold (headline dev metric)
  * HI    — Hindi-only out-of-fold (closest proxy to the mostly-Hindi test)
  * EN→HI — train English, test Hindi (fully held-out language)
Keep a block only if it helps; otherwise it is removed from the final config.

Run:  PYTHONPATH=. python scripts/ablation.py
"""
from __future__ import annotations

from typing import Callable, List, Optional

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from eot.config import FeatureConfig, TrainConfig
from eot.dataset import (SEQUENTIAL_NAMES, add_sequential_features,
                         build_dataset, concat)
from eot.features import VOICE_QUALITY_NAMES
from eot.metric import score_metric
from eot.model import fit_with_weights, sample_weights

FCFG, TCFG = FeatureConfig(), TrainConfig()


def make_lr(C: float = 1.0, penalty: str = "l2") -> Pipeline:
    solver = "liblinear" if penalty == "l1" else "lbfgs"
    return Pipeline([("scale", StandardScaler()),
                     ("clf", LogisticRegression(max_iter=2000, C=C,
                      penalty=penalty, solver=solver,
                      class_weight="balanced", random_state=42))])


def make_gbm() -> GradientBoostingClassifier:
    return GradientBoostingClassifier(n_estimators=200, max_depth=2,
                                      learning_rate=0.05, subsample=0.8,
                                      random_state=42)


class Ensemble:
    """Soft-vote average of a scaled LR and a GBM (probability mean)."""

    def __init__(self):
        self.lr, self.gbm = make_lr(), make_gbm()

    def fit(self, X, y, sample_weight=None):
        fit_with_weights(self.lr, X, y, sample_weight)
        self.gbm.fit(X, y, sample_weight=sample_weight)
        return self

    def predict_proba(self, X):
        p = 0.5 * (self.lr.predict_proba(X)[:, 1] + self.gbm.predict_proba(X)[:, 1])
        return np.column_stack([1 - p, p])


def oof(ds, cols, model_fn) -> tuple:
    X = ds.X[:, cols]
    probs = np.full(len(ds.y), np.nan)
    for tr, va in GroupKFold(TCFG.n_folds).split(X, ds.y, ds.groups):
        w = sample_weights(ds.y[tr], ds.hold_durations[tr], TCFG)
        est = model_fn()
        fit_with_weights(est, X[tr], ds.y[tr], w)
        probs[va] = est.predict_proba(X[va])[:, 1]
    r = score_metric(ds.y, ds.groups, ds.hold_durations, probs)
    return r.latency_ms, r.auc


def heldout(dsA, dsB, cols, model_fn) -> tuple:
    """Train on dsA, evaluate on dsB (fully held-out)."""
    w = sample_weights(dsA.y, dsA.hold_durations, TCFG)
    est = fit_with_weights(model_fn(), dsA.X[:, cols], dsA.y, w)
    p = est.predict_proba(dsB.X[:, cols])[:, 1]
    r = score_metric(dsB.y, dsB.groups, dsB.hold_durations, p)
    return r.latency_ms, r.auc


def main() -> None:
    en = add_sequential_features(build_dataset("eot_handout/eot_data/english", FCFG))
    hi = add_sequential_features(build_dataset("eot_handout/eot_data/hindi", FCFG))
    comb = concat([en, hi])
    names = comb.feature_names

    def cols(exclude: List[str]) -> List[int]:
        ex = set(exclude)
        return [i for i, n in enumerate(names) if n not in ex]

    VQ, SEQ = VOICE_QUALITY_NAMES, SEQUENTIAL_NAMES
    variants = {
        "base (no VQ, no SEQ)": cols(VQ + SEQ),
        "base + VQ":            cols(SEQ),
        "base + SEQ":           cols(VQ),
        "base + VQ + SEQ":      cols([]),
    }

    print("\n=== FEATURE-BLOCK ABLATION (model = LogReg, dur-weighted) ===")
    print(f"{'variant':22s} | {'COMB ms/AUC':16s} | {'HI ms/AUC':15s} | EN->HI ms/AUC")
    best_cols, best = None, None
    for tag, c in variants.items():
        cl, ca = oof(comb, c, make_lr)
        hl, ha = oof(hi, c, make_lr)
        el, ea = heldout(en, hi, c, make_lr)
        print(f"{tag:22s} | {cl:6.0f} / {ca:.3f}   | {hl:5.0f} / {ha:.3f}  | {el:.0f} / {ea:.3f}")
        # rank feature sets by COMB then HI AUC
        key = (round(cl / 50.0), -ca)
        if best is None or key < best:
            best, best_cols, best_tag = key, c, tag
    print(f"  -> best feature set: {best_tag}")

    print("\n=== MODEL ABLATION (on best feature set, dur-weighted) ===")
    print(f"{'model':22s} | {'COMB ms/AUC':16s} | {'HI ms/AUC':15s} | EN->HI ms/AUC")
    models = {
        "LR (L2, C=1)": lambda: make_lr(1.0, "l2"),
        "LR (L2, C=0.3)": lambda: make_lr(0.3, "l2"),
        "LR (L1, C=0.5)": lambda: make_lr(0.5, "l1"),
        "LR (L1, C=1.0)": lambda: make_lr(1.0, "l1"),
        "GBM": make_gbm,
        "Ensemble LR+GBM": Ensemble,
    }
    for tag, fn in models.items():
        cl, ca = oof(comb, best_cols, fn)
        hl, ha = oof(hi, best_cols, fn)
        el, ea = heldout(en, hi, best_cols, fn)
        print(f"{tag:22s} | {cl:6.0f} / {ca:.3f}   | {hl:5.0f} / {ha:.3f}  | {el:.0f} / {ea:.3f}")


if __name__ == "__main__":
    main()
