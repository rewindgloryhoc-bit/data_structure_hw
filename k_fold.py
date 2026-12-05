from __future__ import annotations
import numpy as np
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, StratifiedKFold


def stratified_kfold(y, n_folds: int = 5, seed: int = 42):
    # Label-balanced folds for i.i.d. multi-class data (e.g. name-that-llm).
    y = np.asarray(y)
    if y.shape[0] == 0:
        raise ValueError("empty y")
    n_folds = int(n_folds)
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    x = np.zeros(len(y), dtype=np.int8)
    return [(tr, va) for tr, va in skf.split(x, y)]


def group_kfold(groups, y=None, n_folds: int = 10, seed: int = 42):
    # Keep groups intact across train/val. With y, also balance labels (StratifiedGroupKFold).
    groups = np.asarray(groups)
    if groups.shape[0] == 0:
        raise ValueError("empty groups")
    n_folds = int(n_folds)
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")
    n_groups = len(set(groups.tolist()))
    if n_groups < n_folds:
        raise ValueError(
            f"need >= {n_folds} groups for {n_folds}-fold, got {n_groups}"
        )

    x = np.zeros(len(groups), dtype=np.int8)
    if y is None:
        splitter = GroupKFold(n_splits=n_folds)
        raw = splitter.split(x, groups=groups)
    else:
        y = np.asarray(y)
        if y.shape[0] != groups.shape[0]:
            raise ValueError(
                f"y length {y.shape[0]} != groups length {groups.shape[0]}"
            )
        splitter = StratifiedGroupKFold(
            n_splits=n_folds, shuffle=True, random_state=seed
        )
        raw = splitter.split(x, y, groups)

    splits = []
    group_to_fold = {}
    for fold_i, (train_idx, val_idx) in enumerate(raw):
        train_idx = np.asarray(train_idx, dtype=np.int64)
        val_idx = np.asarray(val_idx, dtype=np.int64)
        if train_idx.size == 0 or val_idx.size == 0:
            raise ValueError(f"fold {fold_i} has empty train or val")
        for g in np.unique(groups[val_idx]):
            group_to_fold[g] = fold_i
        splits.append((train_idx, val_idx))
    return splits, group_to_fold
