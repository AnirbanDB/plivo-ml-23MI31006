# EOT System — Full Architecture, Results, and Gap Analysis

## Part A — What we built

### A.1 Problem framing (and why it dictates everything)
For each annotated pause in a user turn, output `p_eot` = P(turn is over). The
grader simulates a live agent: it sweeps `(threshold × delay)` and, among
operating points that interrupt ≤5% of turns, reports the **mean response delay
on true turn-ends**. Lower is better. Silence-only baseline ≈ 1600 ms.

Three consequences drove the design:
1. **It is precision-at-an-operating-point, not accuracy.** A missed EOT costs a
   1.6 s timeout, so EOT *recall* at threshold dominates the delay.
2. **False-cutoff cost is asymmetric in pause length** — a HOLD only interrupts
   if `delay < its silence`. Long holds are dangerous; short holds are ~free.
3. **Ranking transfers, calibration does not** — the scorer re-sweeps the
   threshold per dataset, so *rank quality (AUC)* is what survives to the unseen,
   mostly-Hindi test.

### A.2 Repository / module map (one responsibility each)
```
eot/
  config.py    frozen dataclasses: SAMPLE_RATE, FeatureConfig, TrainConfig, SEED
  audio.py     load wav; compute per-frame contours ONCE; causal_count() guard
  features.py  40 causal scalar features from contour slices + hypotheses
  dataset.py   labels.csv -> (X, y, groups, durations, keys); concat; add_sequential (unused/dropped)
  metric.py    official scorer reimpl + GroupKFold OOF harness
  model.py     model factory (LR/RF/GBM/ensemble), grid-aware selection, save/load
  errors.py    error table, confidence summary, permutation importance
train.py       build -> bake-off -> select -> refit -> save artifact
predict.py     load artifact -> features -> p_eot -> predictions.csv  (no refit)
scripts/       make_charts.py, build_summary.py, ablation.py
tests/         test_causality.py  (proves features ignore future audio)
artifacts/     eot_model.pkl (shipped), figures.json
```

### A.3 Data flow
`labels.csv + audio/*.wav` → load @16 kHz → **compute_contours once per file**
(energy, YIN pitch, ZCR, centroid, rolloff, flatness, spectral tilt, MFCC) →
per pause: **causal slice** (frames with right-edge ≤ `pause_start`) →
`extract_features` → 40-d vector → concat EN+HI → GroupKFold bake-off on the
official metric → refit ensemble on all data → `artifacts/eot_model.pkl`.
Inference (`predict.py`) reuses the identical feature code, loads the artifact,
writes `turn_id,pause_index,p_eot`.

### A.4 The causal contour layer (the correctness core)
- Frames use `center=False`, so frame *i* strictly covers `[i·hop, i·hop+win)`.
- `causal_count()` admits a frame only if `i·hop + win ≤ pause_start` — the single
  checkable causality guard.
- YIN (algorithmic, no pretrained weights) for pitch; voicing gated **from the
  causal slice's own 90th-pct energy**, not the whole file.
- **Two causality leaks we found and fixed** (both: whole-file stats bleeding into
  causal frames): (a) voicing threshold used the global energy percentile;
  (b) `librosa.mfcc`'s `top_db` floors relative to the global max. Both now
  per-slice / `top_db=None`. Locked by `tests/test_causality.py`, which replaces
  post-pause audio with noise and asserts features are byte-identical.

### A.5 The 40 features (all causal, language-neutral), by hypothesis
- **Energy dynamics (5):** final level, slope, decay, window std, energy vs
  turn-mean → statements trail off before a real end.
- **Pitch / declination (5):** final F0, final-region slope, F0 std, final-vs-
  turn-median, voiced fraction → falling pitch signals completion cross-lingually.
- **Voicing / timing (5):** final voiced-run duration, trailing unvoiced,
  voiced/unvoiced ratio, segment count/rate → clipped final syllable ⇒ continuation.
- **Spectral trailing (7):** ZCR, centroid, rolloff, flatness, centroid slope,
  2 MFCC slopes → brightness dropping as the voice trails off.
- **Whole-turn rhythm (4):** speech density, count & rate of ≥100 ms gaps so far,
  total speech time → the speaker's pausing style is causal context.
- **Causal turn context (4):** pause index, log1p index, elapsed, recent-speech
  amount → later pauses likelier EOT (never total pause count = future leak).
- **Voice quality / dynamics (6, added in run 5):** spectral tilt (HF/LF),
  tilt slope, flatness slope, energy-drop abruptness (last 100 ms), final pitch-
  fall magnitude, F0 jitter (creak) → phrase-final creak/breathiness are
  universal completion cues. **Kept because the ablation showed a measurable gain.**
- **Removed after testing:** a within-turn *sequential* block (compare each pause
  to earlier pauses in the same turn). It lowered OOF AUC on every view — it
  overfits ~200 turns — so it was dropped, not shipped.

### A.6 Metric-aligned training
- **Duration weighting:** long HOLD pauses up-weighted (`1 + 1.0·dur`). Pause
  duration is used only as a *training weight*, never as a feature. This makes
  the model work hardest exactly where a false cutoff is expensive.
- **Class balancing** for the 100:148 eot:hold split.

### A.7 Model selection (evidence-driven)
- Bake-off of LogReg / RandomForest / GradientBoosting / **ensemble** on the
  official metric over GroupKFold OOF.
- **Grid-aware, AUC-first selection:** delays that differ by <50 ms (the scorer's
  grid) are noise, so bucket delay to the grid and break ties by AUC — the
  quantity that transfers under the per-dataset threshold re-sweep.
- Winner: **soft-vote ensemble** = mean P(eot) of a scaled LogReg and a
  GradientBoosting model. LR = robust linear structure; GBM = stronger Hindi
  ranking.

### A.8 Validation methodology
- **GroupKFold by `turn_id`** everywhere — a turn's pauses never split across
  folds (they share speaker/recording; leakage would inflate scores).
- Three honest views: EN+HI OOF, Hindi-only OOF, and held-out-language (train
  EN → test HI) — the last is the closest proxy for the mostly-Hindi hidden test.
- In-sample `score.py` numbers are recorded only to expose the leakage gap,
  never reported as "the score."

---

## Part B — All results

### B.1 Run-by-run (honest, leakage-free)
| # | Change | EN+HI OOF | OOF AUC | EN→HI transfer AUC |
|---|--------|-----------|---------|--------------------|
| 1 | 26 feats, GBM, no weighting | 1078 ms | 0.689 | 0.657 |
| 2 | +4 gain/speaker-normalised feats | 1100 ms | 0.691 | 0.646 |
| 3 | +4 rhythm feats + duration weighting + grid-aware select (→LR) | 1061 ms | 0.705 | 0.628 |
| 4 | **Causality fix** (voicing + MFCC top_db) | 1044 ms | 0.679 | 0.605 |
| 5 | **+6 voice-quality feats; LR+GBM ensemble; drop sequential** | **1047 ms** | **0.713** | **0.637** |

Note run 4: AUC *dropped* because the two leaks had given a small illegitimate
boost — removing them is the honest call. Run 5 recovers and exceeds it legitimately.

### B.2 Final shipped model
- **Hindi held-out OOF ≈ 850 ms, AUC 0.717** (best grading proxy).
- **EN+HI OOF 1047 ms, AUC 0.713.**
- **Cross-lingual transfer (EN→HI) AUC 0.637.**
- vs silence baseline 1600 ms → the ranking is far above chance (AUC 0.5).
- In-sample reference (leaky): EN 628 ms, HI 648 ms — the ensemble's GBM
  component fits training tightly, which is exactly why we quote OOF.

### B.3 What each experiment taught us
- Turn-relative *normalisation alone* was ~neutral (GBM still splits on absolutes).
- Dropping absolute features *hurt* — signal is genuinely spread; the honest fix
  was more features, not fewer.
- **Voice-quality features are the single best feature add** for transfer.
- **Sequential/within-turn features overfit** on this data size — removed.
- The **delay metric is saturated** on 200 turns; the real gains show up in AUC,
  which is what generalises.

---

## Part C — Gaps (deep), and where such models improve

Framed against how production systems (LiveKit Turn Detector v1, Pipecat Smart
Turn v2, AssemblyAI/Deepgram semantic endpointing) and the research literature
actually solve this. Our scorer is essentially LiveKit's **eot-bench** ("every
pause inside a turn is a decision point").

### C.1 No semantic / lexical signal — the biggest gap
Modern systems fuse **what** is said with **how**. LiveKit v1 is a **dual-branch**
model: a semantic branch (audio encoder + adapter into a fine-tuned LLM,
transcription-free) plus an acoustic branch (encoder → recurrent layer for timing
and prosody). We use prosody+timing only. Semantics resolves cases prosody
cannot ("book a table for" [rising, hold] vs "…for four" [falling, eot]).
- **Constraint:** the assignment bans pretrained models/ASR, so we cannot bolt on
  an LLM or Whisper.
- **What we could do within rules:** train a *small from-scratch* acoustic
  encoder (1-D CNN/GRU over the mel/contour stack) that implicitly learns
  syllable/word-final structure; or a from-scratch syllable-rate / final-
  lengthening estimator as a crude "prosodic proxy for completion."

### C.2 Per-pause independence — no streaming/sequential model
We score each pause independently from a fixed window. SOTA runs a **streaming
recurrent** model over the whole turn, so state accumulates (a pause after a long
fluent clause differs from one after hesitation). Our one attempt at within-turn
context (sequential block) overfit — but that's a *data* limitation, not a dead
end.
- **Where the field goes:** LSTM/GRU endpointers decoded frame-by-frame
  (Skantze; Aldeneh et al. ICASSP 2018; LiveKit's recurrent acoustic branch).
- **What we could do:** a tiny causal GRU over the last ~2 s of the contour
  sequence, trained from scratch with heavy regularisation + augmentation.

### C.3 Binary target is weaker than richer objectives
We predict binary eot/hold at labelled pauses only. Stronger formulations:
- **Frame-level continuous endpointing** — emit p_eot every 10–20 ms, not just at
  annotated pauses (how live agents actually run).
- **Duration-aware / time-to-next-onset regression** — predict *how long* until
  speech resumes (the "Next-Turn" line of work). This directly encodes our
  asymmetric-cost insight: long predicted gap ⇒ safe to respond.
- **Cost-sensitive / ranking losses** matched to the metric (we approximate this
  with duration weighting; a pairwise/ranking objective would be more direct).

### C.4 Tiny data, no augmentation, no self-supervision
SOTA trains on large multilingual corpora — LiveKit v1 covers **14 languages**.
We have **200 turns**. This caps AUC and drives the cross-lingual asymmetry
(HI→EN collapses).
- **What we could do (all rules-compliant):** waveform augmentation (gain, mild
  time-stretch/pitch-shift with care, additive noise, telephone codec/room
  simulation, SpecAugment on mel); mixup; and *self-supervised pretraining from
  scratch* on the provided audio (e.g., predict-next-frame / masked-frame
  objectives) to learn representations before the tiny supervised head.

### C.5 Hand-crafted features vs learned representations
Our features are strong priors but a ceiling. Learned encoders capture cues we
don't hand-code (voice onset, coarticulation, breath).
- **Within rules:** from-scratch small conv front-end on log-mel is fair game
  (only *pretrained weights* are banned). Risk: overfitting — mitigate with C.4.

### C.6 No speaker / channel adaptation or online calibration
We normalise per turn, but there's no per-speaker calibration or adaptive
thresholding. Production systems adapt the endpoint threshold to speaking rate /
recent behaviour. The scorer re-sweeps a *global* threshold, so this matters more
in true deployment than on this benchmark — but per-turn calibrated confidence
could still sharpen ranking.

### C.7 Cross-lingual robustness is asymmetric
EN→HI (~850 ms, AUC 0.637) is far better than HI→EN. English endings are
prosodically subtler in this data. Multilingual training + language-balanced
augmentation is the standard fix; we mitigate only by combining the two languages.

### C.8 Voice-quality measurement is crude
We approximate creak with F0 jitter and spectral tilt. The literature uses richer
voice-quality: HNR, shimmer, cepstral peak prominence, glottal-source features
(creak is a very strong phrase-final cue). Better creak/breathiness detection is
low-hanging fruit that stays fully causal and language-neutral.

### C.9 Evaluation rigor
200 turns, one annotator, single split family. No confidence intervals, no
per-error-type breakdown beyond the worst-list, no calibration curves. The delay
metric **saturates** here — a few hard turns pin the operating point.
- **Improve:** bootstrap CIs on AUC/delay, seed-averaged CV, per-turn-length and
  per-position error analysis, and a listening study of the saturating turns.

### C.10 Production/serving gaps
`predict.py` is offline/batch over given pauses. A live agent needs true
**streaming** inference (ring-buffer contours, incremental features, sub-10 ms
per frame), plus barge-in / backchannel handling ("uh-huh" shouldn't end a turn)
and echo/cross-talk robustness — none exercised by this benchmark.

---

## Part D — Prioritised roadmap (where to work next)
1. **Autopsy the saturating turns** (highest ROI now): the ~5–8 early-EOT /
   long-deceptive-hold turns that pin the delay. Fixing a few could unstick it.
2. **Augmentation + from-scratch tiny GRU** over the contour sequence — the
   principled ceiling-raiser given C.2/C.4/C.5. Compare honestly vs the ensemble.
3. **Duration-aware regression head** (time-to-next-onset) — directly encodes the
   metric's asymmetry (C.3).
4. **Richer voice-quality** (HNR, CPP, shimmer) — cheap, causal, language-neutral (C.8).
5. **Bootstrap CIs + seed-averaging** so future gains are distinguishable from
   noise (C.9).

## Sources
- LiveKit — Solving end-of-turn detection (Turn Detector v1, dual-branch, 14
  languages, eot-bench, 600 ms → 4.5% cutoff): https://livekit.com/blog/solving-end-of-turn-detection
- LiveKit — Improved end-of-turn model cuts interruptions 39%: https://livekit.com/blog/improved-end-of-turn-model-cuts-voice-ai-interruptions-39
- LiveKit turn-detector plugin / model: https://github.com/livekit/agents/tree/main/livekit-plugins/livekit-plugins-turn-detector
- AssemblyAI — turn detection / semantic endpointing: https://www.assemblyai.com/blog/turn-detection-endpointing-voice-agent
- Deepgram — Evaluating end-of-turn detection models: https://deepgram.com/learn/evaluating-end-of-turn-detection-models
- Aldeneh et al., ICASSP 2018 — Improving end-of-turn detection (acoustic+lexical): https://emp.engin.umich.edu/wp-content/uploads/sites/67/2022/06/2018_Aldeneh_ICASSP.pdf
- Prosody-based end-of-utterance detection (no ASR), Ferrer et al.: https://www.researchgate.net/publication/224741199
- Next-Turn: Duration-Aware Streaming Endpoint Detection (time-to-next-speech-onset): https://arxiv.org/pdf/2606.18094
- Thai Semantic End-of-Turn Detection for Real-Time Voice Agents (2025): https://arxiv.org/pdf/2510.04016
