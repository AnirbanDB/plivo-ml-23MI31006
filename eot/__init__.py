"""End-of-Turn (EOT) detection package.

A causal, prosody-first pipeline that predicts, for each annotated pause in a
user turn, the probability that the turn is over (``p_eot``).

Design principles
-----------------
* **Causality first.** Every feature is computed strictly from
  ``audio[0:pause_start]``. Never ``pause_end``, never future frames.
* **Cross-lingual.** Features are prosodic / timing universals (pitch
  declination, energy decay, final-syllable timing) rather than lexical or
  language-specific cues, so the model transfers to the mostly-Hindi hidden set.
* **Small-data discipline.** ~496 pauses total, so we favour regularised linear
  and shallow tree models selected by grouped cross-validation, and keep the
  feature count modest.
"""

__all__ = ["config", "audio", "features", "dataset", "metric", "model", "errors"]
