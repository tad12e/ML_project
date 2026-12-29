"""From-scratch binary classification metrics (NumPy only)."""

from typing import Dict, Optional

import numpy as np


def _safe_div(num: float, den: float) -> float:
    return float(num) / float(den) if den > 0 else 0.0


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute ROC-AUC using average ranks (Mann-Whitney U statistic)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]
    ranks = np.empty(len(y_score), dtype=np.float64)
    i = 0
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    pos_rank_sum = float(np.sum(ranks[y_true == 1]))
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: Optional[np.ndarray] = None,
) -> Dict:
    """Compute Accuracy, Class 1/Class 0 P/R/F1, Macro metrics, Confusion Matrix, and ROC-AUC."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    total = len(y_true)

    acc = _safe_div(tp + tn, total)
    p1 = _safe_div(tp, tp + fp)
    r1 = _safe_div(tp, tp + fn)
    f1_1 = _safe_div(2.0 * p1 * r1, p1 + r1)

    p0 = _safe_div(tn, tn + fn)
    r0 = _safe_div(tn, tn + fp)
    f1_0 = _safe_div(2.0 * p0 * r0, p0 + r0)

    roc_auc: Optional[float] = None
    if y_score is not None:
        arr = np.asarray(y_score, dtype=np.float64)
        if np.all(np.isfinite(arr)):
            roc_auc = compute_roc_auc(y_true, arr)

    return {
        "accuracy": acc,
        "precision_c1": p1,
        "recall_c1": r1,
        "f1_c1": f1_1,
        "precision_c0": p0,
        "recall_c0": r0,
        "f1_c0": f1_0,
        "macro_precision": 0.5 * (p0 + p1),
        "macro_recall": 0.5 * (r0 + r1),
        "macro_f1": 0.5 * (f1_0 + f1_1),
        "roc_auc": roc_auc,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "n_samples": int(total),
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }
