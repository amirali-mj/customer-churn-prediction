"""Regenerate the validation, holdout and attribution figures after training."""

import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from .data import MODEL, REPORTS, SEED, load, split
from .evaluate import ranking

INK, TEAL, ORANGE, FAINT = "#122942", "#007a74", "#bf502d", "#dce6ee"


def save(fig, name):
    fig.savefig(REPORTS / name, bbox_inches="tight", dpi=145, facecolor="white")
    plt.close(fig)


def diagnostics(y, scores, cutoff):
    fig, axs = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    ax, bx, cx, dx = axs.flat
    p, r, _ = precision_recall_curve(y, scores)
    ax.plot(r, p, color=TEAL)
    ax.axhline(y.mean(), color=ORANGE, ls="--")
    ax.set(title="Precision vs. recall", xlabel="Recall", ylabel="Precision")
    a, b, _ = roc_curve(y, scores)
    bx.plot(a, b, color=TEAL)
    bx.plot([0, 1], [0, 1], "--", color=ORANGE)
    bx.set(title="ROC curve", xlabel="False positive rate", ylabel="True positive rate")
    frac, pred = calibration_curve(y, scores, n_bins=10)
    cx.plot(pred, frac, "o-", color=TEAL)
    cx.plot([0, 1], [0, 1], "--", color=ORANGE)
    cx.set(
        title="Calibration · occupied bins",
        xlabel="Mean score",
        ylabel="Observed churn",
    )
    cuts = np.linspace(0, 1, 301)
    dx.plot(
        cuts, [(scores[y == 1] >= v).mean() for v in cuts], label="Recall", color=TEAL
    )
    dx.plot(
        cuts, [(scores >= v).mean() for v in cuts], label="Flagged share", color=INK
    )
    dx.axvline(cutoff, color=ORANGE, linestyle="--", label="Frozen cutoff")
    dx.set(title="Review workload", xlabel="Threshold", ylabel="Share")
    dx.legend(frameon=False)
    save(fig, "diagnostics.png")


def overview(y, scores, name):
    base = (
        pd.read_csv(REPORTS / "validation.csv")
        .query("stage == 'base'")
        .sort_values("ap")
    )
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.6, 4.25), layout="constrained")
    colors = [TEAL if label == name else "#aec2d2" for label in base.model]
    bars = ax.barh(base.model, base.ap, color=colors, height=0.58)
    ax.bar_label(bars, fmt="%.3f", padding=5, color=INK)
    ax.set(xlim=(0, 1.12), xlabel="Mean average precision across five folds")
    ax.set_title("Grouped validation", loc="left", pad=14)
    n = len(y)
    k = n // 10
    hits = np.r_[0, np.cumsum(y[ranking(scores)])]
    bx.plot(np.arange(n + 1) / n * 100, hits, lw=2.6, color=TEAL)
    bx.plot([0, 100], [0, y.sum()], ls="--", color="#7290aa")
    bx.scatter(k / n * 100, hits[k], s=50, color=ORANGE, zorder=5)
    bx.annotate(
        f"{hits[k]} found in {k} calls",
        (100 * k / n, hits[k]),
        xytext=(13, -4),
        textcoords="offset points",
        color=ORANGE,
        weight="bold",
    )
    bx.text(61, 49, "Random order", color="#526f88")
    bx.set(xlabel="Share of holdout contacted (%)", ylabel="Cumulative churners found")
    bx.set_title("Holdout ranked by risk", loc="left", pad=14)
    for plot in [ax, bx]:
        plot.grid(axis="x", color=FAINT)
        plot.set_axisbelow(True)
    save(fig, "performance.png")


def explain(pipe, train, test, scores):
    # Use the same transformed space as the classifier.
    model = pipe.named_steps["classifier"]
    X = pipe[:-1].transform(test)
    if isinstance(X, np.ndarray):
        names = pipe[0].transform(test).columns
        X = pd.DataFrame(X, columns=names)
        background = pipe[:-1].transform(train)
        explainer = shap.LinearExplainer(model, background)
    else:
        explainer = shap.TreeExplainer(model)
    values = explainer(X)
    if values.values.ndim == 3:
        values = values[:, :, 1]
    shap.plots.beeswarm(values, max_display=12, show=False)
    save(plt.gcf(), "shap.png")
    shap.plots.waterfall(values[int(np.argmax(scores))], max_display=10, show=False)
    save(plt.gcf(), "example.png")


def main():
    np.random.seed(SEED)
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": FAINT,
            "axes.labelcolor": INK,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
        }
    )
    bundle = joblib.load(MODEL)
    pipe = bundle["pipeline"]
    train, test, _, target, _ = split(load())
    scores = pipe.predict_proba(test)[:, 1]
    y = target.to_numpy()
    diagnostics(y, scores, bundle["threshold"])
    overview(y, scores, bundle["name"])
    explain(pipe, train, test, scores)
    metrics = json.loads((REPORTS / "metrics.json").read_text())
    print("Figures saved for", metrics["winner"]["model"])


if __name__ == "__main__":
    main()
