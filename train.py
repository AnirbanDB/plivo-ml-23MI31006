"""Train the EOT model and persist a deployable artifact.

    python train.py --data_dir eot_handout/eot_data/english \
                     --data_dir eot_handout/eot_data/hindi \
                     --out artifacts/eot_model.pkl

Steps: build features for all data dirs -> concatenate -> GroupKFold bake-off on
the official metric -> refit the winner on all data -> save artifact. Also emits
an out-of-fold error report you can inspect before shipping.
"""
from __future__ import annotations

import argparse
import logging

import numpy as np

from eot.config import SEED, FeatureConfig, TrainConfig
from eot.dataset import build_dataset, concat
from eot.errors import confidence_summary, error_table, feature_importance
from eot.model import (Artifact, build_model, fit_with_weights, sample_weights,
                       save_artifact, select_model)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("train")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", action="append", required=True,
                    help="repeatable; e.g. english and hindi folders")
    ap.add_argument("--out", default="artifacts/eot_model.pkl")
    ap.add_argument("--no_duration_weighting", action="store_true",
                    help="A/B: disable long-HOLD up-weighting (default on)")
    ap.add_argument("--errors", action="store_true", help="print error report")
    args = ap.parse_args()

    np.random.seed(SEED)
    fcfg = FeatureConfig()
    tcfg = TrainConfig(use_duration_weighting=not args.no_duration_weighting)

    datasets = [build_dataset(d, fcfg, require_labels=True) for d in args.data_dir]
    data = concat(datasets) if len(datasets) > 1 else datasets[0]
    logger.info("training on %d pauses / %d turns from %d dir(s)",
                len(data), len(set(data.groups)), len(args.data_dir))

    # ---- model bake-off on the official metric (grouped OOF) --------------
    bake = select_model(data.X, data.y, data.groups, data.hold_durations, tcfg)
    logger.info("selected model: %s (OOF delay=%.0f ms, AUC=%.3f)",
                bake.name, bake.metric.latency_ms, bake.metric.auc)

    # ---- honest OOF report for the winner (reuse bake-off OOF) ------------
    oof = bake.oof
    m = bake.metric
    print("\n=== OOF official metric (winner) ===")
    print(f"model={bake.name}  delay={m.latency_ms:.0f} ms  "
          f"cutoff={m.cutoff_rate*100:.1f}%  AUC={m.auc:.3f}  "
          f"(threshold={m.threshold}, delay_op={m.delay_ms:.0f} ms)")
    print("confidence:", {k: round(v, 3) for k, v in
                          confidence_summary(data.y, oof).items()})

    if args.errors:
        et = error_table(data.keys, data.y, oof, data.hold_durations,
                         threshold=m.threshold)
        print("\n=== worst 12 OOF errors ===")
        print(et.head(12).to_string(index=False))

    # ---- refit winner on ALL data, then save ------------------------------
    final = build_model(bake.name, tcfg.seed)
    w = sample_weights(data.y, data.hold_durations, tcfg)
    fit_with_weights(final, data.X, data.y, w)

    try:
        fi = feature_importance(final, data.X, data.y, data.feature_names, SEED)
        print("\n=== top 12 features (permutation AUC) ===")
        print(fi.head(12).to_string(index=False))
    except Exception as exc:  # importance is diagnostic only
        logger.warning("feature importance skipped: %s", exc)

    art = Artifact(estimator=final, feature_names=data.feature_names,
                   feature_cfg=fcfg, model_name=bake.name,
                   metadata={"oof_delay_ms": m.latency_ms, "oof_auc": m.auc,
                             "n_pauses": len(data), "seed": SEED,
                             "duration_weighting": tcfg.use_duration_weighting})
    save_artifact(art, args.out)
    print(f"\nsaved -> {args.out}")


if __name__ == "__main__":
    main()
