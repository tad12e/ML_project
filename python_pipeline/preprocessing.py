"""From-scratch preprocessing pipeline (M1-M3, E1-E3, S1-S4) fit strictly on train data."""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import (
    CATEGORICAL_COLS,
    ENCODING_METHODS,
    MISSING_METHODS,
    NUMERICAL_COLS,
    SCALING_METHODS,
    SELECTED_COLS,
    TARGET_COL,
)


def apply_missing_value_method(
    train_df: pd.DataFrame,
    eval_dfs: List[pd.DataFrame],
    m_method: str,
) -> Tuple[pd.DataFrame, List[pd.DataFrame], Dict]:
    """
    Missing-value handling fit strictly on train_df:
      - M1: Mean (numeric) / Mode (categorical) imputation
      - M2: Median (numeric) / Mode (categorical) imputation
      - M3: Drop rows with any missing selected feature (complete-case)
    """
    if m_method not in MISSING_METHODS:
        raise ValueError(f"Unknown missing-value method '{m_method}'. Choose from {MISSING_METHODS}.")

    tr = train_df[SELECTED_COLS + [TARGET_COL]].copy()
    evs = [df[SELECTED_COLS + [TARGET_COL]].copy() for df in eval_dfs]
    params: Dict = {"method": m_method}

    if m_method in ("M1", "M2"):
        num_fill: Dict[str, float] = {}
        cat_fill: Dict[str, str] = {}
        for col in NUMERICAL_COLS:
            val = float(tr[col].mean()) if m_method == "M1" else float(tr[col].median())
            num_fill[col] = val
            tr[col] = tr[col].fillna(val)
            for ev in evs:
                ev[col] = ev[col].fillna(val)
        for col in CATEGORICAL_COLS:
            mode_val = tr[col].mode(dropna=True).iloc[0]
            cat_fill[col] = str(mode_val)
            tr[col] = tr[col].fillna(mode_val)
            for ev in evs:
                ev[col] = ev[col].fillna(mode_val)
        params["num_fill"] = num_fill
        params["cat_fill"] = cat_fill
    else:  # M3
        tr = tr.dropna(subset=SELECTED_COLS).reset_index(drop=True)
        evs = [ev.dropna(subset=SELECTED_COLS).reset_index(drop=True) for ev in evs]

    return tr, evs, params


def apply_encoding_method(
    train_df: pd.DataFrame,
    eval_dfs: List[pd.DataFrame],
    e_method: str,
) -> Tuple[np.ndarray, List[np.ndarray], List[str], Dict]:
    """
    Categorical encoding fit strictly on train_df:
      - E1: One-hot encode Sex, Embarked, and Pclass (12 features)
      - E2: Label encode Sex, Embarked, and Pclass (7 features)
      - E3: Mixed — keep Pclass ordinal (1,2,3) and one-hot Sex & Embarked (10 features)
    """
    if e_method not in ENCODING_METHODS:
        raise ValueError(f"Unknown encoding method '{e_method}'. Choose from {ENCODING_METHODS}.")

    params: Dict = {"method": e_method}

    if e_method in ("E1", "E3"):
        num_cols = ["Age", "SibSp", "Parch", "Fare"] if e_method == "E1" else ["Pclass", "Age", "SibSp", "Parch", "Fare"]
        cat_cols = ["Sex", "Embarked", "Pclass"] if e_method == "E1" else ["Sex", "Embarked"]
        categories = {
            col: sorted(train_df[col].unique().tolist(), key=lambda x: str(x))
            for col in cat_cols
        }
        params["categories"] = {
            k: [v.item() if hasattr(v, "item") else v for v in vals]
            for k, vals in categories.items()
        }

        def _encode_ohe(df: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
            parts = [df[num_cols].to_numpy(dtype=np.float64)]
            names = list(num_cols)
            for col in cat_cols:
                vals = df[col].to_numpy()
                for cat in categories[col]:
                    parts.append((vals == cat).astype(np.float64)[:, None])
                    names.append(f"{col}_{cat}")
            return np.hstack(parts), names

        X_tr, feat_names = _encode_ohe(train_df)
        X_evs = [_encode_ohe(ev)[0] for ev in eval_dfs]
    else:  # E2
        num_cols = ["Age", "SibSp", "Parch", "Fare"]
        cat_cols = ["Sex", "Embarked", "Pclass"]
        mappings = {}
        for col in cat_cols:
            cats = sorted(train_df[col].unique().tolist(), key=lambda x: str(x))
            mappings[col] = {cat: idx for idx, cat in enumerate(cats)}
        params["label_mappings"] = {
            col: {str(k): int(v) for k, v in mp.items()}
            for col, mp in mappings.items()
        }

        def _encode_lbl(df: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
            parts = [df[num_cols].to_numpy(dtype=np.float64)]
            names = list(num_cols)
            for col in cat_cols:
                mp = mappings[col]
                encoded = df[col].map(lambda x: mp.get(x, -1)).to_numpy(dtype=np.float64)[:, None]
                parts.append(encoded)
                names.append(f"{col}_label")
            return np.hstack(parts), names

        X_tr, feat_names = _encode_lbl(train_df)
        X_evs = [_encode_lbl(ev)[0] for ev in eval_dfs]

    params["feature_names"] = feat_names
    return X_tr, X_evs, feat_names, params


def apply_scaling_method(
    X_train: np.ndarray,
    X_evals: List[np.ndarray],
    s_method: str,
) -> Tuple[np.ndarray, List[np.ndarray], Dict]:
    """
    Feature scaling fit strictly on X_train (row-wise L2 for S4):
      - S1: Min-Max scaling to [0, 1]
      - S2: Z-Score standardization (mean=0, std=1)
      - S3: Robust scaling (median / IQR)
      - S4: Row-wise L2 normalization
    """
    if s_method not in SCALING_METHODS:
        raise ValueError(f"Unknown scaling method '{s_method}'. Choose from {SCALING_METHODS}.")

    params: Dict = {"method": s_method}

    if s_method == "S1":
        min_v = X_train.min(axis=0)
        max_v = X_train.max(axis=0)
        rng = max_v - min_v
        scale = np.where(rng == 0.0, 1.0, rng)
        X_tr_s = (X_train - min_v) / scale
        X_evs_s = [(Xe - min_v) / scale for Xe in X_evals]
        params.update({"min": min_v.tolist(), "max": max_v.tolist(), "scale": scale.tolist()})
    elif s_method == "S2":
        mean_v = X_train.mean(axis=0)
        std_v = X_train.std(axis=0, ddof=0)
        scale = np.where(std_v == 0.0, 1.0, std_v)
        X_tr_s = (X_train - mean_v) / scale
        X_evs_s = [(Xe - mean_v) / scale for Xe in X_evals]
        params.update({"mean": mean_v.tolist(), "std": std_v.tolist(), "scale": scale.tolist()})
    elif s_method == "S3":
        med_v = np.median(X_train, axis=0)
        q25 = np.percentile(X_train, 25, axis=0)
        q75 = np.percentile(X_train, 75, axis=0)
        iqr = q75 - q25
        scale = np.where(iqr == 0.0, 1.0, iqr)
        X_tr_s = (X_train - med_v) / scale
        X_evs_s = [(Xe - med_v) / scale for Xe in X_evals]
        params.update({
            "median": med_v.tolist(),
            "q25": q25.tolist(),
            "q75": q75.tolist(),
            "iqr": iqr.tolist(),
            "scale": scale.tolist(),
        })
    else:  # S4
        def _l2_rows(X: np.ndarray) -> np.ndarray:
            norms = np.linalg.norm(X, axis=1, keepdims=True)
            return np.divide(X, norms, out=np.zeros_like(X), where=(norms != 0.0))

        X_tr_s = _l2_rows(X_train)
        X_evs_s = [_l2_rows(Xe) for Xe in X_evals]
        params["norm"] = "l2_rowwise"

    return X_tr_s, X_evs_s, params


def preprocess_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: Optional[pd.DataFrame],
    m_method: str,
    e_method: str,
    s_method: str,
) -> Dict:
    """Fit full M -> E -> S pipeline strictly on train_df and transform val_df (and optional test_df)."""
    eval_dfs = [val_df] if test_df is None else [val_df, test_df]
    tr_imp, ev_imps, m_params = apply_missing_value_method(train_df, eval_dfs, m_method)
    X_tr_enc, X_evs_enc, feat_names, e_params = apply_encoding_method(tr_imp, ev_imps, e_method)
    X_tr_s, X_evs_s, s_params = apply_scaling_method(X_tr_enc, X_evs_enc, s_method)

    result = {
        "exp_id": f"{m_method}_{e_method}_{s_method}",
        "X_train": X_tr_s,
        "y_train": tr_imp[TARGET_COL].to_numpy(dtype=np.int64),
        "X_val": X_evs_s[0],
        "y_val": ev_imps[0][TARGET_COL].to_numpy(dtype=np.int64),
        "feature_names": feat_names,
        "preproc_params": {
            "missing_value": m_params,
            "encoding": e_params,
            "scaling": s_params,
            "feature_names": feat_names,
            "n_train_used": int(len(tr_imp)),
            "n_val_used": int(len(ev_imps[0])),
        },
    }
    if test_df is not None:
        result["X_test"] = X_evs_s[1]
        result["y_test"] = ev_imps[1][TARGET_COL].to_numpy(dtype=np.int64)
        result["preproc_params"]["n_test_used"] = int(len(ev_imps[1]))
    return result
