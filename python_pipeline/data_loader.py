"""Load Titanic dataset and return exact stratified train/val/test splits."""

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from config import DATA_PATH, RANDOM_STATE, SELECTED_COLS, SPLIT_PATH, TARGET_COL


def _stratified_split_indices(
    y: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = RANDOM_STATE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure NumPy stratified 3-way split (fallback if split_indices.json is missing)."""
    rng = np.random.default_rng(seed)
    tr_idx, va_idx, te_idx = [], [], []
    for cls in sorted(np.unique(y)):
        cls_idx = np.where(y == cls)[0].copy()
        rng.shuffle(cls_idx)
        n = len(cls_idx)
        n_tr = int(round(n * train_ratio))
        n_va = int(round(n * val_ratio))
        tr_idx.append(cls_idx[:n_tr])
        va_idx.append(cls_idx[n_tr : n_tr + n_va])
        te_idx.append(cls_idx[n_tr + n_va :])
    return (
        np.sort(np.concatenate(tr_idx)),
        np.sort(np.concatenate(va_idx)),
        np.sort(np.concatenate(te_idx)),
    )


def stratified_kfold_indices(
    y: np.ndarray,
    n_folds: int = 5,
    seed: int = RANDOM_STATE,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Pure NumPy stratified K-fold split returning [(train_idx, val_idx), ...]."""
    y = np.asarray(y, dtype=np.int64)
    rng = np.random.default_rng(seed)
    fold_buckets: List[List[int]] = [[] for _ in range(n_folds)]
    for cls in sorted(np.unique(y)):
        cls_idx = np.where(y == cls)[0].copy()
        rng.shuffle(cls_idx)
        for pos, idx in enumerate(cls_idx):
            fold_buckets[pos % n_folds].append(int(idx))

    folds = []
    for f in range(n_folds):
        val_idx = np.sort(np.array(fold_buckets[f], dtype=np.int64))
        train_list = [i for j, b in enumerate(fold_buckets) if j != f for i in b]
        train_idx = np.sort(np.array(train_list, dtype=np.int64))
        folds.append((train_idx, val_idx))
    return folds


def load_splits(
    data_path: Path = DATA_PATH,
    split_path: Path = SPLIT_PATH,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict]:
    """
    Load train.csv and split into (train_df, val_complete_df, test_complete_df).
    Uses saved data/split_indices.json when available for exact parity with notebooks.
    """
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path}")

    df = pd.read_csv(data_path)

    if split_path.exists():
        split_info = json.loads(split_path.read_text())
        train_df = (
            df[df["PassengerId"].isin(split_info["train_passenger_ids"])]
            .sort_values("PassengerId")
            .reset_index(drop=True)
        )
        val_df = (
            df[df["PassengerId"].isin(split_info["val_complete_passenger_ids"])]
            .sort_values("PassengerId")
            .reset_index(drop=True)
        )
        test_df = (
            df[df["PassengerId"].isin(split_info["test_complete_passenger_ids"])]
            .sort_values("PassengerId")
            .reset_index(drop=True)
        )
        meta = {
            "source": str(split_path),
            "n_train": len(train_df),
            "n_val": len(val_df),
            "n_test": len(test_df),
        }
        return train_df, val_df, test_df, meta

    tr_idx, va_idx, te_idx = _stratified_split_indices(df[TARGET_COL].to_numpy(dtype=np.int64))
    train_df = df.iloc[tr_idx].sort_values("PassengerId").reset_index(drop=True)
    val_df = df.iloc[va_idx].dropna(subset=SELECTED_COLS).sort_values("PassengerId").reset_index(drop=True)
    test_df = df.iloc[te_idx].dropna(subset=SELECTED_COLS).sort_values("PassengerId").reset_index(drop=True)
    meta = {
        "source": "generated_numpy_stratified",
        "n_train": len(train_df),
        "n_val": len(val_df),
        "n_test": len(test_df),
    }
    return train_df, val_df, test_df, meta
