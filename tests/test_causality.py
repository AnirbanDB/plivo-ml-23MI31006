"""Causality + robustness tests for the EOT feature pipeline.

The headline test (`test_features_ignore_future_audio`) is the empirical proof
of the assignment's hard constraint: a pause's features must be a pure function
of ``audio[0:pause_start]``. We compute features on the real signal, then on a
signal whose audio AFTER the pause is replaced with arbitrary noise, and assert
the feature vectors are identical. This would have failed against the earlier
whole-file voicing threshold — which is exactly why it exists.
"""
from __future__ import annotations

import os

import numpy as np
import pytest

from eot.audio import compute_contours, load_wav
from eot.config import FeatureConfig
from eot.features import N_FEATURES, extract_features

DATA = os.path.join(os.path.dirname(__file__), "..", "eot_handout", "eot_data")
CFG = FeatureConfig()


def _first_wav_and_pause():
    import pandas as pd
    df = pd.read_csv(os.path.join(DATA, "english", "labels.csv"))
    # pick a pause well inside a turn so there IS future audio to corrupt
    row = df[df["pause_index"] == 0].iloc[3]
    wav = os.path.join(DATA, "english", row["audio_file"])
    return load_wav(wav, CFG.sample_rate), float(row["pause_start"])


def test_features_ignore_future_audio():
    x, pause_start = _first_wav_and_pause()
    cut = int(pause_start * CFG.sample_rate)
    assert cut < len(x), "need audio after the pause for a meaningful test"

    base = extract_features(compute_contours(x, CFG), pause_start, 0, CFG)

    rng = np.random.default_rng(0)
    for scale in (0.0, 0.5, 5.0):  # silence, moderate, and very loud futures
        corrupted = x.copy()
        corrupted[cut:] = rng.standard_normal(len(x) - cut).astype(np.float32) * scale
        feat = extract_features(compute_contours(corrupted, CFG), pause_start, 0, CFG)
        np.testing.assert_allclose(
            feat, base, rtol=1e-5, atol=1e-5,
            err_msg=f"features changed when future audio scaled by {scale}")


def test_feature_vector_shape_and_finiteness():
    x, pause_start = _first_wav_and_pause()
    feat = extract_features(compute_contours(x, CFG), pause_start, 0, CFG)
    assert feat.shape == (N_FEATURES,)
    assert np.all(np.isfinite(feat))


def test_zero_context_pause_is_safe():
    """A pause at t≈0 (no prior audio) must not crash and must be finite."""
    x = np.zeros(CFG.sample_rate, dtype=np.float32)
    feat = extract_features(compute_contours(x, CFG), 0.0, 0, CFG)
    assert feat.shape == (N_FEATURES,)
    assert np.all(np.isfinite(feat))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
