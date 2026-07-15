"""Central configuration for the EOT pipeline.

Everything that another engineer might want to tune lives here as a frozen
dataclass, so the rest of the code has no magic numbers and every run is
reproducible from a single object.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

# Global determinism knob. Referenced by every stochastic component.
SEED: int = 42

# Target sample rate. All provided audio is already 16 kHz mono; we resample
# defensively so the pipeline is robust to an unseen folder that is not.
SAMPLE_RATE: int = 16_000


@dataclass(frozen=True)
class FeatureConfig:
    """Parameters for frame-level contour extraction and feature windows.

    Frames use ``center=False`` framing so that frame ``i`` strictly covers
    samples ``[i*hop, i*hop + win)``. Causal slicing then keeps only frames
    whose right edge is <= ``pause_start`` (see ``audio.causal_count``).
    """

    sample_rate: int = SAMPLE_RATE

    # Short-time framing for energy / spectral / mfcc contours.
    frame_length: int = 400          # 25 ms @ 16 kHz
    hop_length: int = 160            # 10 ms @ 16 kHz  (shared frame clock)

    # Pitch (yin) needs a longer analysis frame to resolve low F0 (~60 Hz).
    f0_frame_length: int = 1024      # 64 ms @ 16 kHz
    f0_min_hz: float = 60.0
    f0_max_hz: float = 400.0

    n_mfcc: int = 5                  # keep small: MFCC identity is language-ish

    # Analysis windows measured back from the pause, in seconds.
    recent_window_s: float = 1.5     # local prosody window
    final_window_s: float = 0.20     # "right before the pause" summary
    slope_window_s: float = 0.50     # window for slope / decay fits

    @property
    def hop_s(self) -> float:
        return self.hop_length / self.sample_rate


@dataclass(frozen=True)
class TrainConfig:
    """Training / selection parameters."""

    seed: int = SEED
    n_folds: int = 5                 # GroupKFold over turn_id

    # Metric-aligned sample weighting. Long HOLD pauses are the expensive false
    # cutoffs in the scorer, so we can up-weight them during training. This uses
    # pause duration ONLY as a training-time weight, never as an inference
    # feature (that would violate causality). Toggled for A/B experiments.
    use_duration_weighting: bool = True   # tuned on (see RUNLOG run 3)
    hold_weight_floor: float = 1.0   # weight for a 0-length hold
    hold_weight_per_s: float = 1.0   # extra weight per second of hold silence

    # Candidate model family names evaluated in the bake-off (see model.py).
    candidate_models: Tuple[str, ...] = (
        "logreg", "random_forest", "grad_boost", "ensemble")

    artifact_path: str = "artifacts/eot_model.pkl"
