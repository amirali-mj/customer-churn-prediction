"""Separate the threshold decision from a fixed weekly contact budget."""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def choose_threshold(y, scores):
    precision, recall, cutoffs = precision_recall_curve(y, scores)
    f2 = (
        5
        * precision[:-1]
        * recall[:-1]
        / np.maximum(4 * precision[:-1] + recall[:-1], 1e-12)
    )
    return float(cutoffs[np.argmax(f2)])


def ranking(scores):
    """Stable tie break by input order."""
    return np.argsort(-np.asarray(scores), kind="stable")


def evaluate(y, scores, threshold):
    y = np.asarray(y)
    predicted = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    k = max(1, len(y) // 10)
    hits = int(y[ranking(scores)[:k]].sum())
    return {
        "average_precision": average_precision_score(y, scores),
        "roc_auc": roc_auc_score(y, scores),
        "brier": brier_score_loss(y, scores),
        "precision": precision_score(y, predicted, zero_division=0),
        "recall": recall_score(y, predicted),
        "f1": fbeta_score(y, predicted, beta=1),
        "f2": fbeta_score(y, predicted, beta=2),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "contacts": k,
        "hits": hits,
        "precision_at_10": hits / k,
        "recall_at_10": hits / int(y.sum()),
        "lift_at_10": hits / k / y.mean(),
    }
