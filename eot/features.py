"""Causal prosodic feature extraction.

Each feature is a scalar computed from contour frames strictly before
``pause_start``. Every feature carries a one-line hypothesis for *why* it should
separate HOLD (user will continue) from EOT (turn is over). The guiding intuition:

* **Completion cues** (EOT): pitch declination / final fall, energy decay into
  the pause, spectral "trailing off", enough elapsed speech.
* **Continuation cues** (HOLD): level or rising pitch, sustained energy, a
  clipped final voiced run (word cut mid-thought), early position in the turn.

These are prosodic *universals*, chosen to transfer from English to the
mostly-Hindi hidden set rather than to fit lexical content.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

from .audio import VOICING_DB_BELOW_REF, Contours
from .config import FeatureConfig

# ---------------------------------------------------------------------------
# small numeric helpers (pure, side-effect free)
# ---------------------------------------------------------------------------


def _slope_per_s(values: np.ndarray, hop_s: float) -> float:
    """Least-squares slope of ``values`` over time, in units per second.

    Returns 0.0 when there are too few points to define a trend.
    """
    n = len(values)
    if n < 3:
        return 0.0
    t = np.arange(n, dtype=np.float64) * hop_s
    t -= t.mean()
    denom = float(np.dot(t, t))
    if denom <= 1e-12:
        return 0.0
    v = values.astype(np.float64)
    return float(np.dot(t, v - v.mean()) / denom)


def _trailing_run_len(mask: np.ndarray) -> int:
    """Length of the contiguous ``True`` run at the END of ``mask``."""
    if mask.size == 0 or not mask[-1]:
        return 0
    # count Trues from the end until the first False
    idx = np.where(~mask)[0]
    return mask.size if idx.size == 0 else mask.size - int(idx[-1]) - 1


def _count_segments(mask: np.ndarray) -> int:
    """Number of contiguous ``True`` runs (rising edges) in ``mask``."""
    if mask.size == 0:
        return 0
    m = mask.astype(np.int8)
    return int(m[0]) + int(np.sum((m[1:] == 1) & (m[:-1] == 0)))


def _safe(v: float) -> float:
    return float(v) if np.isfinite(v) else 0.0


# ---------------------------------------------------------------------------
# feature schema — order defines the model input vector
# ---------------------------------------------------------------------------

FEATURE_NAMES: List[str] = [
    # energy dynamics
    "e_final_mean",            # loudness right before pause; EOT often trails quiet
    "e_slope",                 # dB/s over last 0.5s; negative => decaying => EOT
    "e_decay",                 # final 0.2s minus preceding; deep decay => EOT
    "e_window_std",            # dynamic vs flat energy in the window
    "e_final_minus_turnmean",  # energy declination vs turn so far
    # pitch / declination
    "f0_final_mean",           # final pitch level (speaker-normalised below too)
    "f0_slope",                # Hz/s over final voiced region; falling => EOT
    "f0_std_window",           # pitch movement; monotone flat can signal hold
    "f0_final_minus_turnmed",  # declination: final below turn median => EOT
    "voiced_frac_recent",      # fraction voiced in last 0.5s
    # voicing / timing
    "final_voiced_run_s",      # trailing voiced duration; lengthening vs clipped
    "trailing_unvoiced_s",     # low-energy lead-in already accrued before pause
    "voiced_unvoiced_ratio",   # speech density in the window
    "n_voiced_segments",       # syllable-ish count in window (rate proxy)
    "voiced_seg_rate",         # segments per second (speaking rate proxy)
    # spectral trailing (language-generic timbre trends)
    "zcr_final_mean",          # frication / breathiness at the tail
    "centroid_final_norm",     # brightness at tail (normalised by SR)
    "rolloff_final_norm",      # high-freq energy extent at tail
    "flatness_final_mean",     # tonal vs noisy tail
    "centroid_slope",          # spectral trend into the pause
    "mfcc1_slope",             # coarse spectral-envelope settling
    "mfcc2_slope",
    # causal turn context
    "pause_index",             # later pauses are likelier to be EOT
    "log1p_pause_index",
    "elapsed_s",               # how long the turn has run (causal)
    "recent_speech_s",         # amount of usable context (<= recent window)
    # gain/speaker-invariant normalisations (for cross-lingual transfer):
    # absolute energy/pitch depend on recording gain and speaker range and do
    # not transfer; these z-score against the turn's OWN stats so only the
    # *relative* trajectory into the pause matters.
    "e_final_znorm",           # (final energy - turn mean) / turn std
    "e_final_minus_peak",      # final energy below the turn's loudest point
    "f0_final_znorm",          # (final pitch - turn median) / turn pitch std
    "f0_range_norm",           # voiced pitch range / median (speaker-relative)
    # whole-turn rhythm, derived from AUDIO up to pause_start (NOT from
    # pause_end). Captures the speaker's pausing style so far: a turn already
    # full of mid-speech gaps behaves differently at its next pause than a
    # single uninterrupted rush of speech.
    "turn_voiced_ratio",       # speech density over the whole causal region
    "turn_n_gaps",             # count of >=100 ms silence gaps observed so far
    "turn_gap_rate",           # gaps per second of elapsed turn
    "turn_speech_time_s",      # total voiced time accumulated before the pause
]

# Optional voice-quality / dynamics block (hypothesis; kept only if it helps).
# These target phrase-final voice quality — creak, the actual final pitch fall,
# and how abruptly the voice cuts into the pause — which are universal
# completion cues not captured by the level/slope features above.
VOICE_QUALITY_NAMES: List[str] = [
    "tilt_final",              # HF/LF energy ratio at the tail (creak/breath)
    "tilt_slope",              # tilt trend into the pause
    "flatness_slope",          # tonal->noisy transition as the voice trails off
    "e_slope_100ms",           # abruptness of energy drop in the last 100 ms
    "f0_final_fall",           # final voiced f0 minus its local peak (declination)
    "f0_jitter",               # cycle-to-cycle f0 variability (creak = high)
]

FEATURE_NAMES = FEATURE_NAMES + VOICE_QUALITY_NAMES

N_FEATURES = len(FEATURE_NAMES)


def extract_features(
    contours: Contours,
    pause_start_s: float,
    pause_index: int,
    cfg: FeatureConfig,
) -> np.ndarray:
    """Return the ordered feature vector for one pause.

    Only contour frames whose right edge is <= ``pause_start`` are read, so the
    output is a pure function of ``audio[0:pause_start]`` plus causal metadata
    (``pause_index``, ``elapsed``). ``pause_end`` is never referenced.
    """
    hop_s = cfg.hop_s
    n_recent = max(1, int(round(cfg.recent_window_s / hop_s)))
    n_final = max(1, int(round(cfg.final_window_s / hop_s)))
    n_slope = max(1, int(round(cfg.slope_window_s / hop_s)))

    # ---- causal slices -----------------------------------------------------
    ne = contours.energy_valid(pause_start_s)
    nf = contours.f0_valid(pause_start_s)
    if ne < 3:
        # not enough audio before this pause to say anything; neutral vector
        vec = np.zeros(N_FEATURES, dtype=np.float32)
        vec[FEATURE_NAMES.index("pause_index")] = float(pause_index)
        vec[FEATURE_NAMES.index("log1p_pause_index")] = float(np.log1p(pause_index))
        vec[FEATURE_NAMES.index("elapsed_s")] = _safe(pause_start_s)
        return vec

    e_all = contours.rms_db[:ne]
    e_recent = e_all[-n_recent:]
    e_final = e_all[-n_final:]
    e_slopewin = e_all[-n_slope:]

    # Causal voicing: reference energy is the 90th percentile of CAUSAL frames
    # only, so no post-pause audio can influence a frame's voicing decision.
    ref_db = float(np.percentile(e_all, 90))
    voiced_thresh = ref_db - VOICING_DB_BELOW_REF
    voiced_all = contours.rms_db[:nf] > voiced_thresh
    f0_all = np.where(voiced_all, contours.f0_raw[:nf], 0.0)
    f0_recent = f0_all[-n_recent:]
    voiced_recent = voiced_all[-n_recent:]

    cen = contours.centroid[:ne]
    roll = contours.rolloff[:ne]
    flat = contours.flatness[:ne]
    zcr = contours.zcr[:ne]
    mfcc = contours.mfcc[:, :ne]

    sr = cfg.sample_rate

    # ---- energy dynamics ---------------------------------------------------
    e_final_mean = float(np.mean(e_final))
    e_slope = _slope_per_s(e_slopewin, hop_s)
    prev = e_all[-2 * n_final: -n_final] if ne >= 2 * n_final else e_all[:-n_final]
    e_decay = e_final_mean - (float(np.mean(prev)) if len(prev) else e_final_mean)
    e_window_std = float(np.std(e_recent))
    e_final_minus_turnmean = e_final_mean - float(np.mean(e_all))

    # ---- pitch / declination ----------------------------------------------
    vr = f0_recent[voiced_recent]
    f0_final_mean = float(np.mean(vr[-n_final:])) if vr.size else 0.0
    # slope over the final voiced stretch within the slope window
    v_slopewin = f0_all[-n_slope:][voiced_all[-n_slope:]]
    f0_slope = _slope_per_s(v_slopewin, hop_s) if v_slopewin.size >= 3 else 0.0
    f0_std_window = float(np.std(vr)) if vr.size else 0.0
    turn_voiced = f0_all[voiced_all]
    turn_med = float(np.median(turn_voiced)) if turn_voiced.size else 0.0
    f0_final_minus_turnmed = f0_final_mean - turn_med
    voiced_frac_recent = float(np.mean(voiced_recent)) if voiced_recent.size else 0.0

    # ---- voicing / timing --------------------------------------------------
    final_voiced_run_s = _trailing_run_len(voiced_recent) * hop_s
    trailing_unvoiced_s = _trailing_run_len(~voiced_recent) * hop_s
    n_v = int(np.sum(voiced_recent))
    n_u = int(voiced_recent.size - n_v)
    voiced_unvoiced_ratio = n_v / (n_u + 1e-6)
    n_segments = _count_segments(voiced_recent)
    window_dur = max(voiced_recent.size * hop_s, 1e-6)
    voiced_seg_rate = n_segments / window_dur

    # ---- spectral trailing -------------------------------------------------
    zcr_final_mean = float(np.mean(zcr[-n_final:]))
    centroid_final_norm = float(np.mean(cen[-n_final:])) / (sr / 2.0)
    rolloff_final_norm = float(np.mean(roll[-n_final:])) / (sr / 2.0)
    flatness_final_mean = float(np.mean(flat[-n_final:]))
    centroid_slope = _slope_per_s(cen[-n_slope:] / (sr / 2.0), hop_s)
    mfcc1_slope = _slope_per_s(mfcc[1, -n_slope:], hop_s) if mfcc.shape[0] > 1 else 0.0
    mfcc2_slope = _slope_per_s(mfcc[2, -n_slope:], hop_s) if mfcc.shape[0] > 2 else 0.0

    # ---- causal turn context ----------------------------------------------
    recent_speech_s = min(pause_start_s, cfg.recent_window_s)

    # ---- gain/speaker-invariant normalisations ----------------------------
    e_turn_std = float(np.std(e_all)) + 1e-6
    e_final_znorm = (e_final_mean - float(np.mean(e_all))) / e_turn_std
    e_final_minus_peak = e_final_mean - float(np.max(e_all))
    if turn_voiced.size >= 3:
        f0_turn_std = float(np.std(turn_voiced)) + 1e-6
        f0_final_znorm = (f0_final_mean - turn_med) / f0_turn_std
        f0_range_norm = (float(np.percentile(turn_voiced, 90)) -
                         float(np.percentile(turn_voiced, 10))) / (turn_med + 1e-6)
    else:
        f0_final_znorm = 0.0
        f0_range_norm = 0.0

    # ---- whole-turn rhythm (causal, audio-derived) ------------------------
    turn_voiced_ratio = float(np.mean(voiced_all)) if voiced_all.size else 0.0
    turn_speech_time_s = float(np.sum(voiced_all)) * hop_s
    min_gap = max(1, int(round(0.100 / hop_s)))     # 100 ms in frames
    unv = ~voiced_all
    turn_n_gaps = 0
    run = 0
    for flag in unv:
        if flag:
            run += 1
        else:
            if run >= min_gap:
                turn_n_gaps += 1
            run = 0
    if run >= min_gap:
        turn_n_gaps += 1
    turn_gap_rate = turn_n_gaps / max(pause_start_s, 1e-6)

    # ---- voice-quality / dynamics block -----------------------------------
    til = contours.tilt[:ne]
    n_100 = max(2, int(round(0.100 / hop_s)))
    tilt_final = float(np.mean(til[-n_final:]))
    tilt_slope = _slope_per_s(til[-n_slope:], hop_s)
    flatness_slope = _slope_per_s(flat[-n_slope:], hop_s)
    e_slope_100ms = _slope_per_s(e_all[-n_100:], hop_s)
    if v_slopewin.size >= 2:
        f0_final_fall = float(v_slopewin[-1]) - float(np.max(v_slopewin))
    else:
        f0_final_fall = 0.0
    if v_slopewin.size >= 3:
        d = np.abs(np.diff(v_slopewin))
        f0_jitter = float(np.mean(d)) / (float(np.mean(v_slopewin)) + 1e-6)
    else:
        f0_jitter = 0.0

    vec = np.array([
        e_final_mean, e_slope, e_decay, e_window_std, e_final_minus_turnmean,
        f0_final_mean, f0_slope, f0_std_window, f0_final_minus_turnmed,
        voiced_frac_recent,
        final_voiced_run_s, trailing_unvoiced_s, voiced_unvoiced_ratio,
        float(n_segments), voiced_seg_rate,
        zcr_final_mean, centroid_final_norm, rolloff_final_norm,
        flatness_final_mean, centroid_slope, mfcc1_slope, mfcc2_slope,
        float(pause_index), float(np.log1p(pause_index)),
        _safe(pause_start_s), _safe(recent_speech_s),
        e_final_znorm, e_final_minus_peak, f0_final_znorm, f0_range_norm,
        turn_voiced_ratio, float(turn_n_gaps), turn_gap_rate, turn_speech_time_s,
        tilt_final, tilt_slope, flatness_slope, e_slope_100ms,
        f0_final_fall, f0_jitter,
    ], dtype=np.float32)

    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
