"""Production inference: score every pause in an unseen data folder.

    python predict.py --data_dir <folder> --out predictions.csv

Loads a saved model artifact, extracts the identical causal features used in
training, and writes ``turn_id,pause_index,p_eot``. It NEVER retrains, refits,
or reads labels' ``pause_end`` — it is a pure, deterministic scoring function.
"""
from __future__ import annotations

import argparse
import logging
import os

import pandas as pd

from eot.dataset import build_dataset
from eot.model import load_artifact

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("predict")

DEFAULT_ARTIFACT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "artifacts", "eot_model.pkl")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", default="predictions.csv")
    ap.add_argument("--model", default=DEFAULT_ARTIFACT)
    args = ap.parse_args()

    if not os.path.isfile(args.model):
        raise SystemExit(f"model artifact not found: {args.model}\n"
                         "Run train.py first to produce it.")

    art = load_artifact(args.model)
    # Features are labels-agnostic; we only need pause_start & pause_index.
    data = build_dataset(args.data_dir, art.feature_cfg, require_labels=False)

    if data.feature_names != art.feature_names:
        raise SystemExit("feature schema mismatch between artifact and pipeline")

    probs = art.estimator.predict_proba(data.X)[:, 1]

    out = pd.DataFrame({
        "turn_id": [k[0] for k in data.keys],
        "pause_index": [k[1] for k in data.keys],
        "p_eot": probs,
    })
    out.to_csv(args.out, index=False, float_format="%.4f")
    logger.info("wrote %d predictions (model=%s) -> %s",
                len(out), art.model_name, args.out)


if __name__ == "__main__":
    main()
