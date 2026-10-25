"""Metrics and plots for the judge + LoRA + stacker pipeline.

Train and val are scored against the OR of the judge's four answers. For each
split a ``figures/<split>/`` directory is written with ROC/PR curves, a model
comparison, a confusion matrix and a PCA/t-SNE embedding, plus ``metrics.csv``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, cast

import numpy as np
import polars as pl
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

import config as C
from plots import make_embedding_plot, make_plots
from stacker import PROB_COLUMNS

CONTRA_COLUMNS = [f"p_contradiction_{locus}" for locus in ("system", "user")]
UNSUP_COLUMNS = [f"p_unsupported_{locus}" for locus in ("system", "user")]
THRESHOLD = 0.5


def metric_row(name: str, y: np.ndarray, scores: np.ndarray, suffix: str) -> dict[str, Any]:
    labels = (scores >= THRESHOLD).astype(int)
    return {
        "model": name,
        f"roc_auc_{suffix}": float(roc_auc_score(y, scores)) if len(np.unique(y)) == 2 else float("nan"),
        f"pr_auc_{suffix}": float(average_precision_score(y, scores)),
        f"f1_{suffix}": float(f1_score(y, labels, zero_division=cast(Any, 0))),
        f"precision_{suffix}": float(precision_score(y, labels, zero_division=cast(Any, 0))),
        f"recall_{suffix}": float(recall_score(y, labels, zero_division=cast(Any, 0))),
        f"accuracy_{suffix}": float(accuracy_score(y, labels)),
        f"balanced_accuracy_{suffix}": float(balanced_accuracy_score(y, labels)),
    }


def aggregators(frame: pl.DataFrame) -> dict[str, np.ndarray]:
    probs = frame.select(PROB_COLUMNS).to_numpy().astype(float)
    return {
        "Stacker (MLP)": frame["stacker_score"].to_numpy().astype(float),
        "Max of 4 heads": probs.max(axis=1),
        "Mean of 4 heads": probs.mean(axis=1),
        "Contradiction head (max)": frame.select(CONTRA_COLUMNS).to_numpy().astype(float).max(axis=1),
        "Unsupported head (max)": frame.select(UNSUP_COLUMNS).to_numpy().astype(float).max(axis=1),
    }


def run_split(
    frame: pl.DataFrame,
    suffix: str,
    split_label: str,
    out_dir: Path,
) -> pl.DataFrame:
    if frame.height == 0:
        raise ValueError(f"no {suffix} rows found in stacker_predictions.parquet")
    y = frame["judge_or"].to_numpy().astype(int)
    scores_by_model = aggregators(frame)
    metrics = pl.DataFrame([metric_row(name, y, scores, suffix) for name, scores in scores_by_model.items()])
    predictions = {
        name: {"scores": scores, "labels": (scores >= THRESHOLD).astype(int)}
        for name, scores in scores_by_model.items()
    }
    figure_dir = out_dir / "figures" / suffix
    figure_dir.mkdir(parents=True, exist_ok=True)
    make_plots(y, metrics, predictions, figure_dir, metric_suffix=suffix, split_label=split_label, score_prefix=split_label)
    if frame.height >= 3:
        embedding_frame = frame.select(PROB_COLUMNS).with_columns(pl.Series("label", y))
        make_embedding_plot(
            embedding_frame,
            PROB_COLUMNS,
            figure_dir / "feature_embedding.png",
            title=f"Decider outputs embedding ({split_label})",
        )
    else:
        print(f"[{split_label}] skipping embedding plot: need at least 3 examples", flush=True)
    metrics.write_csv(figure_dir / "metrics.csv")
    return metrics.sort([f"f1_{suffix}", f"roc_auc_{suffix}"], descending=[True, True])


def run(out_dir: Path) -> None:
    scored = pl.read_parquet(out_dir / "stacker_predictions.parquet")
    for split in ("train", "val"):
        frame = scored.filter(pl.col("split") == split)
        metrics = run_split(frame, split, split, out_dir)
        print(f"{split.capitalize()} metrics vs judge-OR:\n", metrics, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=C.OUT_DIR)
    parser.add_argument("--log", type=Path, default=None)
    args = parser.parse_args()
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        stream = open(args.log, "w", encoding="utf-8", buffering=1)
        sys.stdout = stream
        sys.stderr = stream
    run(args.out_dir)


if __name__ == "__main__":
    main()
