"""From-scratch K-Nearest Neighbors classifier + Val-set and 5-Fold CV K selectors."""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from config import DEFAULT_K_CANDIDATES, KNN_METRICS, RANDOM_STATE, SELECTED_COLS, TARGET_COL
from data_loader import stratified_kfold_indices
from metrics import compute_metrics
from preprocessing import preprocess_splits


class KNNClassifier:
    """K-Nearest Neighbors classifier implemented from scratch in NumPy."""

    def __init__(self, k: int = 5, metric: str = "euclidean"):
        if metric not in KNN_METRICS:
            raise ValueError(f"Unsupported metric '{metric}'. Choose from {KNN_METRICS}.")
        if k < 1:
            raise ValueError("k must be >= 1.")
        self.k = int(k)
        self.metric = metric
        self.X_train: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.y_train: np.ndarray = np.empty((0,), dtype=np.int64)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "KNNClassifier":
        self.X_train = np.asarray(X_train, dtype=np.float64)
        self.y_train = np.asarray(y_train, dtype=np.int64)
        return self

    def compute_distances(self, X_eval: np.ndarray) -> np.ndarray:
        X_eval = np.asarray(X_eval, dtype=np.float64)
        diff = X_eval[:, None, :] - self.X_train[None, :, :]
        if self.metric == "euclidean":
            return np.sqrt(np.maximum(0.0, np.sum(diff * diff, axis=2)))
        return np.sum(np.abs(diff), axis=2)

    @staticmethod
    def predict_sorted_labels(sorted_labels: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        """Majority vote over k nearest neighbors; ties resolved by the single nearest neighbor."""
        top_k = sorted_labels[:, :k]
        votes_1 = np.sum(top_k == 1, axis=1)
        votes_0 = k - votes_1
        nearest_class = top_k[:, 0]
        preds = np.where(votes_1 > votes_0, 1, np.where(votes_0 > votes_1, 0, nearest_class))
        probs = votes_1 / float(k)
        return preds.astype(np.int64), probs

    def predict_and_proba(self, X_eval: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        dists = self.compute_distances(X_eval)
        nn_idx = np.argsort(dists, axis=1, kind="mergesort")[:, : self.k]
        sorted_labels = self.y_train[nn_idx]
        return self.predict_sorted_labels(sorted_labels, self.k)


def select_best_k_val(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    metric: str,
    k_candidates: List[int] = DEFAULT_K_CANDIDATES,
) -> Tuple[int, pd.DataFrame]:
    """Select K by sweeping k_candidates on the single validation set."""
    knn = KNNClassifier(k=1, metric=metric).fit(X_train, y_train)
    dists = knn.compute_distances(X_val)
    nn_idx = np.argsort(dists, axis=1, kind="mergesort")
    sorted_labels = y_train[nn_idx]

    rows = []
    for k in k_candidates:
        if k > len(X_train):
            continue
        preds, probs = knn.predict_sorted_labels(sorted_labels, k)
        m = compute_metrics(y_val, preds, probs)
        rows.append({
            "k": int(k),
            "metric": metric,
            "accuracy": m["accuracy"],
            "f1_c1": m["f1_c1"],
            "macro_f1": m["macro_f1"],
            "roc_auc": m["roc_auc"],
        })

    df = pd.DataFrame(rows)
    best = df.sort_values(["f1_c1", "accuracy", "roc_auc"], ascending=False).iloc[0]
    return int(best["k"]), df


def select_best_k_cv(
    train_df: pd.DataFrame,
    m_method: str,
    e_method: str,
    s_method: str,
    metric: str,
    k_candidates: List[int] = DEFAULT_K_CANDIDATES,
    n_folds: int = 5,
    seed: int = RANDOM_STATE,
) -> Tuple[int, pd.DataFrame]:
    """Select K via leak-free Stratified K-Fold CV strictly inside train_df (pure NumPy)."""
    base_df = (
        train_df.dropna(subset=SELECTED_COLS).reset_index(drop=True)
        if m_method == "M3"
        else train_df.reset_index(drop=True)
    )
    folds = stratified_kfold_indices(base_df[TARGET_COL].to_numpy(dtype=np.int64), n_folds=n_folds, seed=seed)

    fold_cache = []
    for tr_idx, va_idx in folds:
        f_tr = base_df.iloc[tr_idx].reset_index(drop=True)
        f_va = base_df.iloc[va_idx].reset_index(drop=True)
        data = preprocess_splits(f_tr, f_va, None, m_method, e_method, s_method)
        knn = KNNClassifier(k=1, metric=metric).fit(data["X_train"], data["y_train"])
        dists = knn.compute_distances(data["X_val"])
        nn_idx = np.argsort(dists, axis=1, kind="mergesort")
        sorted_labels = data["y_train"][nn_idx]
        fold_cache.append((sorted_labels, data["y_val"], len(data["X_train"])))

    rows = []
    for k in k_candidates:
        f1s, accs, macros, aucs = [], [], [], []
        for sorted_labels, y_f_val, max_k in fold_cache:
            if k > max_k:
                continue
            preds, probs = KNNClassifier.predict_sorted_labels(sorted_labels, k)
            m = compute_metrics(y_f_val, preds, probs)
            f1s.append(m["f1_c1"])
            accs.append(m["accuracy"])
            macros.append(m["macro_f1"])
            aucs.append(m["roc_auc"])
        if f1s:
            rows.append({
                "k": int(k),
                "metric": metric,
                "n_folds": len(f1s),
                "mean_accuracy": float(np.mean(accs)),
                "mean_f1_c1": float(np.mean(f1s)),
                "std_f1_c1": float(np.std(f1s)),
                "mean_macro_f1": float(np.mean(macros)),
                "mean_roc_auc": float(np.mean(aucs)),
            })

    df = pd.DataFrame(rows)
    best = df.sort_values(["mean_f1_c1", "mean_accuracy", "mean_roc_auc"], ascending=False).iloc[0]
    return int(best["k"]), df
