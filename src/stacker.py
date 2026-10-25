"""Stacker: a small MLP that aggregates the decider's four probabilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import torch
import torch.nn as nn

import config as C

PROB_COLUMNS = [f"p_{name}" for name in C.QUESTION_NAMES]


class Stacker(nn.Module):
    def __init__(self, hidden: int = 8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(len(PROB_COLUMNS), hidden), nn.ReLU(), nn.Linear(hidden, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def train(out_dir: Path, epochs: int = 300, lr: float = 1e-2, hidden: int = 8) -> dict[str, Any]:
    if epochs < 1:
        raise ValueError("epochs must be >= 1")
    if hidden < 1:
        raise ValueError("hidden must be >= 1")
    if lr <= 0:
        raise ValueError("lr must be > 0")

    torch.manual_seed(C.SEED)
    np.random.seed(C.SEED)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    frame = pl.read_parquet(out_dir / "lora_predictions.parquet")
    train_frame = frame.filter(pl.col("split") == "train")
    val_frame = frame.filter(pl.col("split") == "val")
    if train_frame.height == 0 or val_frame.height == 0:
        raise ValueError("lora_predictions.parquet must contain both train and val rows")

    def to_device(frame: pl.DataFrame) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.tensor(frame.select(PROB_COLUMNS).to_numpy().astype(np.float32), device=device)
        y = torch.tensor(frame["judge_or"].to_numpy().astype(np.float32), device=device)
        return x, y

    x_train, y_train = to_device(train_frame)
    x_val, y_val = to_device(val_frame)

    pos = float(y_train.mean())
    if not 0.0 < pos < 1.0:
        raise ValueError("stacker training needs both positive and negative examples")
    pos_weight = torch.tensor([(1 - pos) / max(pos, 1e-6)], device=device)
    print(f"[data] train {train_frame.height} (OR+ {pos:.3f}), val {val_frame.height} (OR+ {float(y_val.mean()):.3f})")

    model = Stacker(hidden).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    history: list[dict[str, Any]] = []
    best_val = float("inf")
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        train_loss = loss_fn(model(x_train), y_train)
        train_loss.backward()
        optimizer.step()
        model.eval()
        with torch.inference_mode():
            val_loss = float(loss_fn(model(x_val), y_val).item())
        history.append({"epoch": epoch, "split": "train", "loss": float(train_loss.item())})
        history.append({"epoch": epoch, "split": "val", "loss": val_loss})
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    x_all, _ = to_device(frame)
    with torch.inference_mode():
        scores = torch.sigmoid(model(x_all)).cpu().numpy()
    del x_all
    if device == "cuda":
        torch.cuda.empty_cache()

    torch.save(
        {"state_dict": best_state, "prob_columns": PROB_COLUMNS, "hidden": hidden},
        out_dir / "stacker.pt",
    )
    pl.DataFrame(history).write_parquet(out_dir / "stacker_loss_history.parquet")

    scored = frame.with_columns(pl.Series("stacker_score", scores))
    scored = scored.with_columns((pl.col("stacker_score") >= 0.5).cast(pl.Int64).alias("stacker_label"))
    scored.write_parquet(out_dir / "stacker_predictions.parquet")

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    hist = pl.DataFrame(history)
    fig, ax = plt.subplots(figsize=(8, 5))
    for split, color in (("train", "#2563EB"), ("val", "#DC2626")):
        part = hist.filter(pl.col("split") == split)
        ax.plot(part["epoch"], part["loss"], color=color, label=split)
    ax.set(xlabel="epoch", ylabel="BCE loss", title="Stacker training loss")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "stacker_loss.png", dpi=160)
    plt.close(fig)

    print(f"[stacker] best val BCE {best_val:.4f}")
    return {"train": train_frame.height, "val": val_frame.height, "best_val_bce": best_val}
