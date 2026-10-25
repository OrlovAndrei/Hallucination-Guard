"""Small shared utilities: grouped train/val splits."""

from __future__ import annotations

from typing import Any

import numpy as np

import config as C


def group_of(example_id: str) -> str:
    return example_id.split("::", maxsplit=1)[0]


def grouped_split(
    ids: list[str],
    labels: np.ndarray,
    groups: Any | None = None,
    val_share: float = C.VAL_SHARE,
    seed: int = C.SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Grouped 80/20 split so no trajectory leaks across train and val."""
    from sklearn.model_selection import StratifiedGroupKFold

    labels = np.asarray(labels)
    if labels.ndim != 1 or len(labels) != len(ids):
        raise ValueError("labels must be a 1-D array aligned with ids")
    if not 0.0 < val_share < 1.0:
        raise ValueError("val_share must be strictly between 0 and 1")
    if groups is None:
        groups = np.array([group_of(i) for i in ids])
    groups = np.asarray(groups)
    if len(groups) != len(ids):
        raise ValueError("groups must be aligned with ids")

    class_counts = np.bincount(labels.astype(int))
    present = class_counts[class_counts > 0]
    if present.size < 2:
        raise ValueError("grouped_split needs both positive and negative examples")
    n_groups = len(np.unique(groups))
    n_splits = min(max(2, round(1.0 / val_share)), int(present.min()), n_groups)
    if n_splits < 2:
        raise ValueError(
            "not enough groups or per-class examples for a grouped train/val split"
        )

    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_index, val_index = next(iter(splitter.split(np.zeros(len(ids)), labels, groups)))
    return np.asarray(train_index), np.asarray(val_index)
