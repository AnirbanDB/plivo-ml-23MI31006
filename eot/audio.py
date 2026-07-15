"""Audio loading and causality-safe frame-level contours.

This module owns two responsibilities and nothing else:

1. Load a wav to a mono float32 signal at the target sample rate.
2. Compute per-frame contours (energy, pitch, spectral, mfcc) **once** for the
   whole file, using non-centred frames, plus a helper to count how many of
   those frames are causally valid for a given ``pause_start``.

Higher layers (``features.py``) never touch raw audio; they consume contours.
This keeps feature code declarative and makes the causality invariant checkable
in exactly one place: :func:`causal_count`.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import librosa
import numpy as np

from .config import FeatureConfig

logger = logging.getLogger(__name__)


def load_wav(path: str, sample_rate: int) -> np.ndarray:
    """Load ``path`` as mono float32 at ``sample_rate``.

    We use librosa's loader (soxr/soundfile under the hood) so that an unseen
    folder recorded at a different rate still yields a 16 kHz signal, keeping
    every downstream frame-timing constant valid.
    """
    x, _ = librosa.load(path, sr=sample_rate, mono=True)
    return x.astype(np.float32, copy=False)


def causal_count(pause_start_s: float, win: int, cfg: FeatureConfig) -> int:
    """Number of non-centred frames whose right edge is <= ``pause_start``.

    Frame ``i`` spans samples ``[i*hop, i*hop + win)``; it is causally usable
    only if ``i*hop + win <= pause_start`` (it contains no audio at or after the
    pause). This is THE causality guard for the whole pipeline.
    """
    p = int(round(pause_start_s * cfg.sample_rate))
    if p < win:
        return 0
    return (p - win) // cfg.hop_length + 1


@dataclass
class Contours:
    """Per-frame contours for one file on a shared 10 ms hop clock.

    All arrays are indexed by the same frame index (with ``center=False``), so a
    single causal frame count applies to the energy / spectral / mfcc family.
    Pitch uses a longer analysis window and therefore its own valid count.
    """

    rms_db: np.ndarray          # (T,)  short-time energy in dB
    f0_raw: np.ndarray          # (T,)  raw YIN Hz (ungated; voicing is causal)
    zcr: np.ndarray             # (T,)  zero-crossing rate
    centroid: np.ndarray        # (T,)  spectral centroid (Hz)
    rolloff: np.ndarray         # (T,)  spectral rolloff (Hz)
    flatness: np.ndarray        # (T,)  spectral flatness [0,1]
    tilt: np.ndarray            # (T,)  spectral tilt = 10log10(HF/LF) in dB
    mfcc: np.ndarray            # (n_mfcc, T)
    cfg: FeatureConfig

    def energy_valid(self, pause_start_s: float) -> int:
        return min(causal_count(pause_start_s, self.cfg.frame_length, self.cfg),
                   self.rms_db.shape[0])

    def f0_valid(self, pause_start_s: float) -> int:
        return min(causal_count(pause_start_s, self.cfg.f0_frame_length, self.cfg),
                   self.f0_raw.shape[0])


def compute_contours(x: np.ndarray, cfg: FeatureConfig) -> Contours:
    """Compute all frame-level contours for a signal, once.

    Every extractor uses ``center=False`` so frame timing is honest and the
    causal-slice guarantee in :func:`causal_count` holds exactly.
    """
    n_fft = cfg.frame_length
    hop = cfg.hop_length

    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))

    # Energy (dB). Compute RMS per frame then convert to dB.
    rms = librosa.feature.rms(
        y=x, frame_length=n_fft, hop_length=hop, center=False
    )[0]
    rms_db = 20.0 * np.log10(rms + 1e-8)

    zcr = librosa.feature.zero_crossing_rate(
        y=x, frame_length=n_fft, hop_length=hop, center=False
    )[0]
    centroid = librosa.feature.spectral_centroid(
        y=x, sr=cfg.sample_rate, n_fft=n_fft, hop_length=hop, center=False
    )[0]
    rolloff = librosa.feature.spectral_rolloff(
        y=x, sr=cfg.sample_rate, n_fft=n_fft, hop_length=hop, center=False,
        roll_percent=0.85,
    )[0]
    flatness = librosa.feature.spectral_flatness(
        y=x, n_fft=n_fft, hop_length=hop, center=False
    )[0]
    # MFCC via an explicit mel -> dB -> DCT path. We must pass top_db=None:
    # librosa's default power_to_db floors values relative to the GLOBAL max
    # across all frames, which would let loud post-pause audio alter a causal
    # frame's MFCCs (a causality leak). With top_db=None each frame is
    # independent. (Verified by tests/test_causality.py.)
    mel = librosa.feature.melspectrogram(
        y=x, sr=cfg.sample_rate, n_fft=n_fft, hop_length=hop, center=False)
    mel_db = librosa.power_to_db(mel, ref=1.0, top_db=None)
    mfcc = librosa.feature.mfcc(S=mel_db, n_mfcc=cfg.n_mfcc)

    # Spectral tilt: high-band vs low-band energy ratio (dB). Voiced, modal
    # speech is low-tilt (energy dominated by low frequencies); phrase-final
    # creak / breathiness shifts energy and tilt. Per-frame from mel bands, so
    # causally independent (no global statistic).
    mel_f = librosa.mel_frequencies(n_mels=mel.shape[0], fmin=0.0,
                                    fmax=cfg.sample_rate / 2.0)
    lf = mel[mel_f < 1000.0].sum(axis=0)
    hf = mel[mel_f >= 2000.0].sum(axis=0)
    tilt = 10.0 * np.log10((hf + 1e-8) / (lf + 1e-8))

    # Pitch via YIN (algorithmic, no pretrained weights). Longer analysis frame.
    # We store the RAW pitch track and defer voicing to feature time, where the
    # energy reference is computed from causal frames only. Gating here with a
    # whole-file energy percentile would leak post-pause loudness into a causal
    # frame's voicing decision (a subtle causality violation).
    f0_raw = librosa.yin(
        x, fmin=cfg.f0_min_hz, fmax=cfg.f0_max_hz, sr=cfg.sample_rate,
        frame_length=cfg.f0_frame_length, hop_length=hop, center=False,
    )

    return Contours(
        rms_db=rms_db.astype(np.float32),
        f0_raw=f0_raw.astype(np.float32),
        zcr=zcr.astype(np.float32),
        centroid=centroid.astype(np.float32),
        rolloff=rolloff.astype(np.float32),
        flatness=flatness.astype(np.float32),
        tilt=tilt.astype(np.float32),
        mfcc=mfcc.astype(np.float32),
        cfg=cfg,
    )


VOICING_DB_BELOW_REF = 35.0  # a frame is voiced if within this many dB of the
#                              causal 90th-percentile energy (see features.py)

