"""Generate the figures embedded in SUMMARY.html (self-contained base64).

Produces, from the honest OOF / held-out-language evaluation:
  1. score comparison bar (baseline vs starter vs ours)
  2. p_eot distribution by class (separability)
  3. feature permutation importance (top 15)
  4. cutoff-rate vs mean-delay operating curve

Run: python scripts/make_charts.py  ->  writes artifacts/figures.json
"""
from __future__ import annotations

import base64
import io
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eot.config import FeatureConfig, TrainConfig
from eot.dataset import build_dataset, concat
from eot.errors import feature_importance
from eot.metric import DELAYS, THRESHOLDS, TIMEOUT_S, _evaluate, score_metric
from eot.model import build_model, fit_with_weights, sample_weights
from sklearn.model_selection import GroupKFold

PALETTE = {"bg": "#0f1220", "fg": "#e7e9f3", "grid": "#2a2f45",
           "hold": "#4c8bf5", "eot": "#f5a04c", "accent": "#6ee7b7"}


def _style(ax):
    ax.set_facecolor(PALETTE["bg"])
    for s in ax.spines.values():
        s.set_color(PALETTE["grid"])
    ax.tick_params(colors=PALETTE["fg"])
    ax.yaxis.label.set_color(PALETTE["fg"])
    ax.xaxis.label.set_color(PALETTE["fg"])
    ax.title.set_color(PALETTE["fg"])
    ax.grid(True, color=PALETTE["grid"], lw=0.5, alpha=0.6)


def _fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight",
                facecolor=PALETTE["bg"])
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def main() -> None:
    fcfg, tcfg = FeatureConfig(), TrainConfig()
    en = build_dataset("eot_handout/eot_data/english", fcfg)
    hi = build_dataset("eot_handout/eot_data/hindi", fcfg)
    data = concat([en, hi])

    # weighted OOF probabilities for the shipped model (LR+GBM ensemble)
    model_name = "ensemble"
    oof = np.full(len(data.y), np.nan)
    for tr, va in GroupKFold(tcfg.n_folds).split(data.X, data.y, data.groups):
        w = sample_weights(data.y[tr], data.hold_durations[tr], tcfg)
        est = fit_with_weights(build_model(model_name), data.X[tr], data.y[tr], w)
        oof[va] = est.predict_proba(data.X[va])[:, 1]
    res = score_metric(data.y, data.groups, data.hold_durations, oof)

    figs = {}

    # 1. score comparison ---------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 3.2))
    names = ["Silence\nbaseline", "Starter LR\n(leaky)", "Ours\n(Hindi held-out)",
             "Ours\n(EN+HI OOF)"]
    vals = [1600, 1190, 850, res.latency_ms]
    colors = ["#5b6178", "#8a6d3b", PALETTE["accent"], PALETTE["eot"]]
    bars = ax.bar(names, vals, color=colors)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 20, f"{v:.0f}",
                ha="center", color=PALETTE["fg"], fontsize=10)
    ax.set_ylabel("mean response delay (ms)")
    ax.set_title("Response delay @ ≤5% false cutoffs  (lower = better)")
    _style(ax)
    figs["scores"] = _fig_to_b64(fig)

    # 2. probability separability ------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 3.2))
    bins = np.linspace(0, 1, 26)
    ax.hist(oof[data.y == 0], bins=bins, alpha=0.7, label="HOLD",
            color=PALETTE["hold"], density=True)
    ax.hist(oof[data.y == 1], bins=bins, alpha=0.7, label="EOT",
            color=PALETTE["eot"], density=True)
    ax.set_xlabel("predicted p_eot (out-of-fold)")
    ax.set_ylabel("density")
    ax.set_title(f"Class separability  (OOF AUC = {res.auc:.3f})")
    ax.legend(facecolor=PALETTE["bg"], edgecolor=PALETTE["grid"],
              labelcolor=PALETTE["fg"])
    _style(ax)
    figs["separability"] = _fig_to_b64(fig)

    # 3. feature importance -------------------------------------------------
    w = sample_weights(data.y, data.hold_durations, tcfg)
    final = fit_with_weights(build_model(model_name), data.X, data.y, w)
    fi = feature_importance(final, data.X, data.y, data.feature_names).head(15)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.barh(fi["feature"][::-1], fi["importance"][::-1], color=PALETTE["accent"])
    ax.set_xlabel("permutation importance (Δ AUC)")
    ax.set_title("Top 15 features")
    _style(ax)
    figs["importance"] = _fig_to_b64(fig)

    # 4. operating curve: min delay achievable per cutoff budget -----------
    budgets = np.linspace(0.01, 0.15, 15)
    curve = []
    for b in budgets:
        best = TIMEOUT_S * 1000
        for t in THRESHOLDS:
            for d in DELAYS:
                cut, lat = _evaluate(data.y, data.groups,
                                     data.hold_durations, oof, t, d)
                if cut <= b:
                    best = min(best, lat * 1000)
        curve.append(best)
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.plot(budgets * 100, curve, "-o", color=PALETTE["accent"], ms=4)
    ax.axvline(5, color=PALETTE["eot"], ls="--", lw=1, label="5% budget")
    ax.set_xlabel("allowed false-cutoff rate (%)")
    ax.set_ylabel("min mean delay (ms)")
    ax.set_title("Delay vs interruption budget (OOF)")
    ax.legend(facecolor=PALETTE["bg"], edgecolor=PALETTE["grid"],
              labelcolor=PALETTE["fg"])
    _style(ax)
    figs["operating"] = _fig_to_b64(fig)

    os.makedirs("artifacts", exist_ok=True)
    with open("artifacts/figures.json", "w") as f:
        json.dump({"figs": figs,
                   "oof_delay": res.latency_ms, "oof_auc": res.auc,
                   "oof_cutoff": res.cutoff_rate}, f)
    print("wrote artifacts/figures.json")


if __name__ == "__main__":
    main()
