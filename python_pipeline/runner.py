"""Configurable experiment runners (pure Python, NumPy, pandas)."""

import itertools
import time
from typing import Dict, List, Optional

import pandas as pd

from config import DEFAULT_K_CANDIDATES, RANDOM_STATE
from metrics import compute_metrics
from models import (
    KNNClassifier,
    MLPClassifier,
    SingleLayerFeedforward,
    select_best_k_cv,
    select_best_k_val,
)
from preprocessing import preprocess_splits


def _flatten_metrics(prefix: str, m: Dict) -> Dict:
    return {
        f"{prefix}_accuracy": m["accuracy"],
        f"{prefix}_precision_c1": m["precision_c1"],
        f"{prefix}_recall_c1": m["recall_c1"],
        f"{prefix}_f1_c1": m["f1_c1"],
        f"{prefix}_precision_c0": m["precision_c0"],
        f"{prefix}_recall_c0": m["recall_c0"],
        f"{prefix}_f1_c0": m["f1_c0"],
        f"{prefix}_macro_f1": m["macro_f1"],
        f"{prefix}_roc_auc": m["roc_auc"],
        f"{prefix}_tp": m["tp"],
        f"{prefix}_tn": m["tn"],
        f"{prefix}_fp": m["fp"],
        f"{prefix}_fn": m["fn"],
        f"{prefix}_cm": str(m["confusion_matrix"]),
    }


def evaluate_knn(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    m_method: str,
    e_method: str,
    s_method: str,
    metric: str = "manhattan",
    k_method: str = "manual",
    k: int = 11,
    k_candidates: List[int] = DEFAULT_K_CANDIDATES,
    n_folds: int = 5,
    seed: int = RANDOM_STATE,
) -> Dict:
    """Train & evaluate KNN with manual K, Val-set K selection, or Stratified 5-Fold CV."""
    t0 = time.perf_counter()
    data = preprocess_splits(train_df, val_df, test_df, m_method, e_method, s_method)

    if k_method == "val":
        chosen_k, _ = select_best_k_val(
            data["X_train"], data["y_train"], data["X_val"], data["y_val"], metric, k_candidates
        )
    elif k_method == "cv5":
        chosen_k, _ = select_best_k_cv(
            train_df, m_method, e_method, s_method, metric, k_candidates, n_folds=n_folds, seed=seed
        )
    else:
        chosen_k = int(k)

    model = KNNClassifier(k=chosen_k, metric=metric).fit(data["X_train"], data["y_train"])
    val_preds, val_probs = model.predict_and_proba(data["X_val"])
    test_preds, test_probs = model.predict_and_proba(data["X_test"])

    val_m = compute_metrics(data["y_val"], val_preds, val_probs)
    test_m = compute_metrics(data["y_test"], test_preds, test_probs)

    return {
        "model": "KNN",
        "preprocessing": data["exp_id"],
        "missing": m_method,
        "encoding": e_method,
        "scaling": s_method,
        "n_features": len(data["feature_names"]),
        "n_train_used": len(data["X_train"]),
        "k_method": k_method,
        "k": int(chosen_k),
        "metric": metric,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "val_metrics": val_m,
        "test_metrics": test_m,
        "row": {
            "model": "KNN",
            "config": f"K={chosen_k}_{metric}_{k_method}",
            "preprocessing": data["exp_id"],
            "n_features": len(data["feature_names"]),
            "n_train_used": len(data["X_train"]),
            **_flatten_metrics("val", val_m),
            **_flatten_metrics("test", test_m),
        },
    }


def evaluate_feedforward(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    m_method: str,
    e_method: str,
    s_method: str,
    activation: str = "Leaky ReLU",
    lr: float = 0.1,
    epochs: int = 100,
    threshold: float = 0.5,
    seed: int = RANDOM_STATE,
) -> Dict:
    """Train & evaluate a 0-hidden-layer single-unit feedforward model."""
    t0 = time.perf_counter()
    data = preprocess_splits(train_df, val_df, test_df, m_method, e_method, s_method)

    model = SingleLayerFeedforward(
        activation=activation, lr=lr, epochs=epochs, threshold=threshold, seed=seed
    ).fit(data["X_train"], data["y_train"])

    val_preds, val_scores = model.predict_and_score(data["X_val"])
    test_preds, test_scores = model.predict_and_score(data["X_test"])

    val_m = compute_metrics(data["y_val"], val_preds, val_scores)
    test_m = compute_metrics(data["y_test"], test_preds, test_scores)
    final_loss = float(model.loss_history[-1]) if model.loss_history else None

    return {
        "model": "SingleLayerFF",
        "preprocessing": data["exp_id"],
        "missing": m_method,
        "encoding": e_method,
        "scaling": s_method,
        "n_features": len(data["feature_names"]),
        "n_train_used": len(data["X_train"]),
        "activation": activation,
        "lr": lr,
        "epochs": epochs,
        "threshold": threshold,
        "final_train_loss": final_loss,
        "diverged": model.diverged,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "val_metrics": val_m,
        "test_metrics": test_m,
        "row": {
            "model": "SingleLayerFF",
            "config": f"{activation}_LR{lr}_EP{epochs}_THR{threshold}",
            "preprocessing": data["exp_id"],
            "n_features": len(data["feature_names"]),
            "n_train_used": len(data["X_train"]),
            "final_train_loss": final_loss,
            "diverged": model.diverged,
            **_flatten_metrics("val", val_m),
            **_flatten_metrics("test", test_m),
        },
    }


def evaluate_mlp(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    m_method: str,
    e_method: str,
    s_method: str,
    n_hidden: int = 3,
    activation: str = "relu",
    lr: float = 0.5,
    epochs: int = 300,
    threshold: float = 0.5,
    seed: int = RANDOM_STATE,
) -> Dict:
    """Train & evaluate a 1-hidden-layer MLP with BCE loss and backpropagation."""
    t0 = time.perf_counter()
    data = preprocess_splits(train_df, val_df, test_df, m_method, e_method, s_method)

    model = MLPClassifier(
        n_hidden=n_hidden,
        hidden_activation=activation,
        lr=lr,
        epochs=epochs,
        threshold=threshold,
        seed=seed,
    ).fit(data["X_train"], data["y_train"])

    val_preds, val_probs = model.predict_and_proba(data["X_val"])
    test_preds, test_probs = model.predict_and_proba(data["X_test"])

    val_m = compute_metrics(data["y_val"], val_preds, val_probs)
    test_m = compute_metrics(data["y_test"], test_preds, test_probs)
    final_loss = float(model.loss_history[-1]) if model.loss_history else None

    return {
        "model": f"MLP({n_hidden}H)",
        "preprocessing": data["exp_id"],
        "missing": m_method,
        "encoding": e_method,
        "scaling": s_method,
        "n_features": len(data["feature_names"]),
        "n_train_used": len(data["X_train"]),
        "n_hidden": n_hidden,
        "trainable_params": model.trainable_params,
        "activation": activation,
        "lr": lr,
        "epochs": epochs,
        "threshold": threshold,
        "final_train_loss": final_loss,
        "diverged": model.diverged,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "val_metrics": val_m,
        "test_metrics": test_m,
        "row": {
            "model": f"MLP({n_hidden}H)",
            "config": f"{activation}_LR{lr}_EP{epochs}_THR{threshold}",
            "preprocessing": data["exp_id"],
            "n_features": len(data["feature_names"]),
            "n_train_used": len(data["X_train"]),
            "trainable_params": model.trainable_params,
            "final_train_loss": final_loss,
            "diverged": model.diverged,
            **_flatten_metrics("val", val_m),
            **_flatten_metrics("test", test_m),
        },
    }


def sweep_knn(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    missing_list: List[str],
    encoding_list: List[str],
    scaling_list: List[str],
    metrics_list: List[str],
    k_methods: List[str],
    k_values: List[int],
    n_folds: int = 5,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Sweep every requested KNN combination and return a ranked DataFrame."""
    rows = []
    for m, e, s, metric, km in itertools.product(missing_list, encoding_list, scaling_list, metrics_list, k_methods):
        if km == "manual":
            for k in k_values:
                res = evaluate_knn(train_df, val_df, test_df, m, e, s, metric=metric, k_method="manual", k=k, seed=seed)
                rows.append(res["row"])
        else:
            res = evaluate_knn(
                train_df, val_df, test_df, m, e, s,
                metric=metric, k_method=km, k_candidates=k_values, n_folds=n_folds, seed=seed,
            )
            rows.append(res["row"])
    return pd.DataFrame(rows).sort_values(["val_f1_c1", "val_accuracy"], ascending=False).reset_index(drop=True)


def sweep_feedforward(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    missing_list: List[str],
    encoding_list: List[str],
    scaling_list: List[str],
    activations: List[str],
    lrs: List[float],
    epochs_list: List[int],
    thresholds: List[float],
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Sweep every requested single-layer Feedforward combination and return a ranked DataFrame."""
    rows = []
    for m, e, s, act, lr, ep, thr in itertools.product(
        missing_list, encoding_list, scaling_list, activations, lrs, epochs_list, thresholds
    ):
        res = evaluate_feedforward(
            train_df, val_df, test_df, m, e, s,
            activation=act, lr=lr, epochs=ep, threshold=thr, seed=seed,
        )
        rows.append(res["row"])
    return pd.DataFrame(rows).sort_values(["val_f1_c1", "val_accuracy"], ascending=False).reset_index(drop=True)


def sweep_mlp(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    missing_list: List[str],
    encoding_list: List[str],
    scaling_list: List[str],
    hidden_list: List[int],
    activations: List[str],
    lrs: List[float],
    epochs_list: List[int],
    thresholds: List[float],
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Sweep every requested 1-hidden-layer MLP combination and return a ranked DataFrame."""
    rows = []
    for m, e, s, h, act, lr, ep, thr in itertools.product(
        missing_list, encoding_list, scaling_list, hidden_list, activations, lrs, epochs_list, thresholds
    ):
        res = evaluate_mlp(
            train_df, val_df, test_df, m, e, s,
            n_hidden=h, activation=act, lr=lr, epochs=ep, threshold=thr, seed=seed,
        )
        rows.append(res["row"])
    return pd.DataFrame(rows).sort_values(["val_f1_c1", "val_accuracy"], ascending=False).reset_index(drop=True)


def print_single_report(res: Dict) -> None:
    """Pretty-print metrics and confusion matrices for a single model run."""
    print(f"\n=== {res['model']} | {res['preprocessing']} | {res['elapsed_ms']} ms ===")
    print(f"Features: {res['n_features']} | Train used: {res['n_train_used']}")
    for split_name, key in (("Validation", "val_metrics"), ("Held-Out Test", "test_metrics")):
        m = res[key]
        auc = f"{m['roc_auc']:.4f}" if m["roc_auc"] is not None else "N/A"
        print(
            f"  {split_name:13s} | Acc={m['accuracy']:.4f} | P1={m['precision_c1']:.4f} "
            f"| R1={m['recall_c1']:.4f} | F1(C1)={m['f1_c1']:.4f} "
            f"| MacroF1={m['macro_f1']:.4f} | AUC={auc} | CM={m['confusion_matrix']}"
        )
