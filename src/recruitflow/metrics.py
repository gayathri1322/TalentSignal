"""Pair-level evaluation against synthetic ground truth."""
from __future__ import annotations
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

def evaluate_pairs(predicted: set[tuple[str, str]], truth: set[tuple[str, str]], universe: set[tuple[str, str]] | None = None) -> dict[str, int | float]:
    keys = universe if universe is not None else predicted | truth
    if not predicted.issubset(keys) or not truth.issubset(keys):
        raise ValueError("predicted and truth pairs must belong to universe")
    if not keys:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "true_positive": 0, "false_positive": 0, "false_negative": 0, "true_negative": 0}
    y_true = [pair in truth for pair in keys]
    y_pred = [pair in predicted for pair in keys]
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[False, True]).ravel()
    return {"precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            "true_positive": int(tp), "false_positive": int(fp),
            "false_negative": int(fn), "true_negative": int(tn)}
