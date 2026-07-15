# NOTES

1. The model reads only causal prosody and timing from `audio[0:pause_start]`:
   energy level/slope/decay, pitch declination (final F0 vs the turn's own
   median, plus final-region slope and final-fall), voicing/syllable-rate
   timing, spectral trailing and tilt, phrase-final creak (F0 jitter), and
   whole-turn rhythm (speech density, count/rate of ≥100 ms gaps so far).
2. Pitch comes from `librosa.yin` (an algorithm, no pretrained weights); frames
   use `center=False` and we keep only frames whose right edge ≤ `pause_start`,
   so `pause_end` and all future audio are physically unreachable.
3. A grouped-by-turn out-of-fold soft-vote ensemble (LogReg + GradientBoosting)
   scores ~850 ms on held-out Hindi (AUC 0.717) and 1047 ms on EN+HI (AUC
   0.713), versus 1600 ms for silence.
4. The ensemble was selected over either model alone because it has the best
   out-of-fold AUC on EN+HI, Hindi, and held-out cross-lingual transfer — and
   AUC is what the scorer's per-dataset threshold re-sweep rewards on the unseen
   mostly-Hindi test; the delay metric itself is saturated on only 200 turns.
5. Training up-weights long HOLD pauses (duration used only as a weight, never a
   feature) because the scorer punishes false cutoffs on long holds most.
6. It still fails on true turn ends at very early pauses — short turns that end
   after a single phrase and look prosodically like mid-turn holds.
7. Cross-lingual transfer is asymmetric: EN→HI (~850 ms) is much better than
   HI→EN (~1450 ms); English endings are prosodically subtler here.
8. Every feature/model idea was tested as a flagged hypothesis on the official
   metric and kept only if it helped: voice-quality features stayed, a
   within-turn sequential block was measured and dropped (it overfit).
9. With one more day: a from-scratch causal GRU/CNN over the last ~2 s of the
   contour stack, a learned final-lengthening (phone-rate) estimator, and
   per-turn threshold adaptation.
10. Everything is CPU-only, deterministic (seed 42), and inference is a single
    scaled linear model — a few milliseconds per turn.
