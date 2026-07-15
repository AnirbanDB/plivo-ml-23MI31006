# End-of-Turn Detection

A causal, prosody-first model that predicts, for each annotated pause in a user
turn, the probability the turn is over (`p_eot`). Built from scratch — CPU-only,
no pretrained models or downloaded weights.

**Honest performance** (leakage-free): Hindi held-out ≈ **850 ms** (AUC 0.717),
EN+HI out-of-fold **1047 ms** (AUC 0.713), vs the 1600 ms silence-only baseline.
Metric = mean response delay at ≤5% interrupted turns (lower is better). Model:
a soft-vote ensemble of a scaled LogReg and a GradientBoosting classifier over
40 causal prosodic features, selected by grouped-CV ablation on the metric.

## Architecture

```
                      labels.csv + audio/*.wav
                                │
              ┌─────────────────▼──────────────────┐
              │ eot/audio.py                        │  load @16k, frame center=False
              │   compute_contours() (once/file)    │  energy·yin·spectral·mfcc
              │   causal_count()  ── causality guard │  keep frames right-edge ≤ pause_start
              └─────────────────┬──────────────────┘
                                │ contour slices [0:pause_start]
              ┌─────────────────▼──────────────────┐
              │ eot/features.py  extract_features() │  40 causal prosody/timing feats
              └─────────────────┬──────────────────┘
                                │ X, y, groups, durations
        ┌───────────────────────▼───────────────────────┐
        │ eot/dataset.py  build_dataset / concat         │
        └───────┬───────────────────────────────┬────────┘
                │ train                          │ inference
   ┌────────────▼─────────────┐      ┌───────────▼───────────┐
   │ eot/model.py  bake-off    │      │ predict.py            │
   │  GroupKFold OOF + official │      │  load artifact →      │
   │  metric (eot/metric.py) →  │      │  features → p_eot →   │
   │  grid-aware select → save  │      │  predictions.csv      │
   └────────────┬─────────────┘      └───────────────────────┘
                │ artifacts/eot_model.pkl  (shipped, no refit at inference)
```

One responsibility per module: `config` (all knobs), `audio` (I/O + contours +
the causality guard), `features` (feature math + hypotheses), `dataset`
(labels→matrix), `metric` (official scorer reimpl + CV), `model` (factory +
selection + persistence), `errors` (analysis).

## Usage

```bash
pip install -r requirements.txt

# train on both provided languages, save the deployable artifact
python train.py --data_dir eot_handout/eot_data/english \
                --data_dir eot_handout/eot_data/hindi \
                --out artifacts/eot_model.pkl --errors

# score an unseen folder (loads the saved model; never retrains)
python predict.py --data_dir <folder> --out predictions.csv

# official scorer
python eot_handout/starter/score.py --data_dir <folder> --pred predictions.csv

# regenerate report figures + SUMMARY.html
PYTHONPATH=. python scripts/make_charts.py && PYTHONPATH=. python scripts/build_summary.py

# reproduce the feature/model ablation (each idea evaluated on the official metric)
PYTHONWARNINGS=ignore PYTHONPATH=. python scripts/ablation.py
```

## Causality guarantee

Features are a pure function of `audio[0:pause_start]`. Frames are built with
`center=False`, and `eot/audio.causal_count()` admits a frame only if its right
edge ≤ `pause_start`. `pause_end` is never read in any feature (it is used only
as an optional training-time sample weight). Verified by `tests/test_causality.py`.

## Deliverables
`predict.py` · `train.py` · `eot/` package · `predictions_english.csv` ·
`predictions_hindi.csv` · `SUMMARY.html` · `RUNLOG.md` · `NOTES.md`.
