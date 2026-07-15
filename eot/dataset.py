"""Assemble a feature matrix from a data directory.

A ``data_dir`` is a folder containing ``labels.csv`` and an ``audio/`` subdir,
matching the assignment schema. This module is the single place that maps rows
of ``labels.csv`` to feature vectors, so training and inference share identical
feature logic (no duplicated extraction, no train/serve skew).
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .audio import Contours, compute_contours, load_wav
from .config import FeatureConfig
from .features import FEATURE_NAMES, extract_features

logger = logging.getLogger(__name__)


@dataclass
class Dataset:
    """Feature matrix and aligned metadata for one or more data dirs."""

    X: np.ndarray                     # (N, n_features) float32
    y: Optional[np.ndarray]           # (N,) int {0,1} or None if unlabelled
    groups: np.ndarray                # (N,) turn_id, for GroupKFold
    keys: List[Tuple[str, int]]       # (turn_id, pause_index) row identity
    hold_durations: Optional[np.ndarray]  # (N,) pause dur (train weighting only)
    feature_names: List[str]

    def __len__(self) -> int:
        return self.X.shape[0]


def _read_labels(data_dir: str) -> pd.DataFrame:
    path = os.path.join(data_dir, "labels.csv")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"labels.csv not found in {data_dir!r}")
    df = pd.read_csv(path)
    required = {"turn_id", "audio_file", "pause_index", "pause_start", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"labels.csv missing columns: {sorted(missing)}")
    return df


def build_dataset(
    data_dir: str,
    cfg: FeatureConfig,
    require_labels: bool = True,
) -> Dataset:
    """Extract features for every pause under ``data_dir``.

    Contours are computed once per wav and reused across that turn's pauses.
    ``pause_end`` is deliberately never read here, enforcing causality at the
    data-assembly boundary as well as inside the feature functions.
    """
    df = _read_labels(data_dir)
    has_labels = "label" in df.columns and df["label"].notna().all()
    if require_labels and not has_labels:
        raise ValueError("labels required but missing/NaN in labels.csv")

    contour_cache: Dict[str, Contours] = {}
    X: List[np.ndarray] = []
    y: List[int] = []
    groups: List[str] = []
    keys: List[Tuple[str, int]] = []
    hold_dur: List[float] = []

    for row in df.itertuples(index=False):
        rel = getattr(row, "audio_file")
        wav_path = os.path.join(data_dir, rel)
        if wav_path not in contour_cache:
            signal = load_wav(wav_path, cfg.sample_rate)
            contour_cache[wav_path] = compute_contours(signal, cfg)
        contours = contour_cache[wav_path]

        pause_start = float(getattr(row, "pause_start"))
        pause_index = int(getattr(row, "pause_index"))
        X.append(extract_features(contours, pause_start, pause_index, cfg))
        groups.append(str(getattr(row, "turn_id")))
        keys.append((str(getattr(row, "turn_id")), pause_index))

        if has_labels:
            label = str(getattr(row, "label")).strip().lower()
            y.append(1 if label == "eot" else 0)
            # pause duration is used ONLY as an optional training weight,
            # never as a feature. Guarded so unlabelled inference never reads it.
            pe = getattr(row, "pause_end", None)
            hold_dur.append(float(pe) - pause_start if pe is not None else 0.0)

    logger.info("built %d rows from %d wavs in %s",
                len(X), len(contour_cache), data_dir)

    return Dataset(
        X=np.asarray(X, dtype=np.float32),
        y=np.asarray(y, dtype=np.int64) if has_labels else None,
        groups=np.asarray(groups),
        keys=keys,
        hold_durations=np.asarray(hold_dur, dtype=np.float32) if has_labels else None,
        feature_names=list(FEATURE_NAMES),
    )


# Base signals whose within-turn trajectory is informative: a pause that shows
# a stronger completion cue than every earlier pause in the same turn is more
# likely the real end. All strictly causal (uses only pauses at index <= k).
_SEQ_BASE = ["e_decay", "f0_final_fall", "e_final_minus_turnmean", "tilt_final"]
SEQUENTIAL_NAMES: List[str] = (
    [f"seq_{n}_vs_prior" for n in _SEQ_BASE] +
    ["seq_is_strongest", "seq_time_since_prev"]
)


def add_sequential_features(ds: Dataset) -> Dataset:
    """Append within-turn sequential features (causal expanding per turn).

    For each pause k in a turn, compares its completion signals to the mean of
    pauses 0..k-1 in that same turn, flags whether it is the strongest so far,
    and measures the speech-run length since the previous pause. Uses only past
    pauses, so it stays causal for a live agent.
    """
    names = ds.feature_names
    base_idx = [names.index(n) for n in _SEQ_BASE]
    elapsed_i = names.index("elapsed_s")

    # order rows within each turn by pause_index
    order: Dict[str, List[int]] = {}
    for i, (tid, pi) in enumerate(ds.keys):
        order.setdefault(tid, []).append(i)
    for tid in order:
        order[tid].sort(key=lambda i: ds.keys[i][1])

    extra = np.zeros((len(ds), len(SEQUENTIAL_NAMES)), dtype=np.float32)
    for rows in order.values():
        prior_vals = {bi: [] for bi in base_idx}
        prior_strength_max = -np.inf
        prev_elapsed = None
        for i in rows:
            col = 0
            for bi in base_idx:
                hist = prior_vals[bi]
                mean_prior = float(np.mean(hist)) if hist else 0.0
                extra[i, col] = ds.X[i, bi] - mean_prior
                col += 1
            # "completion strength" = falling pitch + decaying energy (both
            # negative at a real end), so negate to make larger = more final
            strength = -(ds.X[i, names.index("e_decay")] +
                         ds.X[i, names.index("f0_final_fall")])
            extra[i, col] = 1.0 if strength >= prior_strength_max else 0.0
            col += 1
            cur_elapsed = float(ds.X[i, elapsed_i])
            extra[i, col] = (cur_elapsed - prev_elapsed
                             if prev_elapsed is not None else 0.0)
            # update history AFTER computing (keeps it causal)
            for bi in base_idx:
                prior_vals[bi].append(float(ds.X[i, bi]))
            prior_strength_max = max(prior_strength_max, strength)
            prev_elapsed = cur_elapsed

    return Dataset(
        X=np.hstack([ds.X, extra]).astype(np.float32),
        y=ds.y, groups=ds.groups, keys=ds.keys,
        hold_durations=ds.hold_durations,
        feature_names=names + SEQUENTIAL_NAMES,
    )


def concat(datasets: List[Dataset]) -> Dataset:
    """Concatenate datasets (e.g. English + Hindi) into one training set.

    Group ids are namespaced by index so turns from different languages can
    never collide in GroupKFold.
    """
    if not datasets:
        raise ValueError("no datasets to concatenate")
    X = np.vstack([d.X for d in datasets])
    y = (np.concatenate([d.y for d in datasets])
         if all(d.y is not None for d in datasets) else None)
    groups, keys, durs = [], [], []
    for i, d in enumerate(datasets):
        for g in d.groups:
            groups.append(f"{i}:{g}")
        keys.extend(d.keys)
        if d.hold_durations is not None:
            durs.append(d.hold_durations)
    hold = np.concatenate(durs) if len(durs) == len(datasets) else None
    return Dataset(
        X=X, y=y, groups=np.asarray(groups), keys=keys,
        hold_durations=hold, feature_names=datasets[0].feature_names,
    )
