"""Entry point: fine-tune a LoRA adapter on the judge-labeled dataset.

The adapter is trained so the four yes/no probabilities match the judge's four
answers for every example (train) while a grouped 80/20 hold-out measures
generalisation (val). Training can resume from an existing adapter.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from decider.model import collate  # noqa: E402
import config as C  # noqa: E402
import lora  # noqa: E402
import utils  # noqa: E402
from context import extract_history_excerpt, fit_state_to_budget, load_tokenizer  # noqa: E402


def load_merged(out_dir: Path, state_tokens: int) -> pl.DataFrame:
    raw = pl.read_parquet(C.DATA_FILE)
    judge = pl.read_parquet(out_dir / f"judge_{C.DATASET}.parquet").select(["id", *C.QUESTION_NAMES])
    frame = raw.join(judge, on="id", how="inner").filter(
        pl.all_horizontal([pl.col(name).is_not_null() for name in C.QUESTION_NAMES])
    )
    tokenizer = load_tokenizer()
    states = [
        fit_state_to_budget(extract_history_excerpt(prompt), response, tokenizer, state_tokens)
        for prompt, response in zip(frame["prompt"], frame["response"], strict=True)
    ]
    return frame.with_columns(pl.Series("state", states))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--accum", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=4)
    parser.add_argument("--lora-alpha", type=int, default=8)
    parser.add_argument("--lora-dropout", type=float, default=0.1)
    parser.add_argument("--state-tokens", type=int, default=C.TRAIN_STATE_TOKENS)
    parser.add_argument("--limit", type=int, default=0, help="debug: cap train/val examples")
    parser.add_argument("--resume-adapter", type=Path, default=None,
                        help="continue training from an existing LoRA adapter")
    parser.add_argument("--out-dir", type=Path, default=C.OUT_DIR)
    parser.add_argument("--log", type=Path, default=None)
    args = parser.parse_args()
    if args.accum < 1:
        raise SystemExit("--accum must be >= 1")
    if args.epochs < 1:
        raise SystemExit("--epochs must be >= 1")
    if args.limit < 0:
        raise SystemExit("--limit must be >= 0")
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        stream = open(args.log, "w", encoding="utf-8", buffering=1)
        sys.stdout = stream
        sys.stderr = stream
    torch.manual_seed(C.SEED)
    np.random.seed(C.SEED)

    frame = load_merged(args.out_dir, args.state_tokens)
    ids = frame["id"].to_list()
    states = frame["state"].to_list()
    label_matrix = frame.select(C.QUESTION_NAMES).to_numpy().astype(int).tolist()
    y_or = np.array([int(any(row)) for row in label_matrix])

    groups = frame["group_id"].to_numpy() if "group_id" in frame.columns else None
    train_index, val_index = utils.grouped_split(ids, y_or, groups=groups)
    if args.limit:
        train_index = train_index[: args.limit]
        val_index = val_index[: max(4, args.limit // 4)]
    print(f"[data] {frame.height} examples; train {len(train_index)} / val {len(val_index)}; "
          f"OR-positive train {y_or[train_index].mean():.3f} val {y_or[val_index].mean():.3f}", flush=True)

    items = lora.build_items(states, label_matrix, max_ctx_tokens=args.state_tokens + 1024)
    train_items = [items[i] for i in train_index]
    val_items = [items[i] for i in val_index]
    print(f"[data] median train tokens {int(np.median([len(it['ids']) for it in train_items]))}, "
          f"max {int(np.max([len(it['ids']) for it in train_items]))}", flush=True)

    resume_adapter = args.resume_adapter.resolve() if args.resume_adapter is not None else None
    if resume_adapter is not None:
        print(f"[load] resuming from existing adapter {resume_adapter}", flush=True)
        bundle = lora.load_model(adapter_dir=resume_adapter, for_training=True)
    else:
        bundle = lora.load_model(
            adapter_dir=None,
            for_training=True,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
        )
    model = bundle["model"]
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, betas=(0.9, 0.95))
    steps_per_epoch = max(1, (len(train_items) + args.accum - 1) // args.accum)
    total_steps = steps_per_epoch * args.epochs

    def lr_at(step: int) -> float:
        warmup = max(1, int(0.05 * total_steps))
        if step < warmup:
            return args.lr * (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return args.lr * 0.5 * (1 + np.cos(np.pi * min(1.0, progress)))

    history_path = args.out_dir / "lora_loss_history.parquet"
    history: list[dict[str, Any]] = []
    start_epoch = 0
    step_offset = 0
    if resume_adapter is not None and history_path.exists():
        previous = pl.read_parquet(history_path)
        history = previous.to_dicts()
        start_epoch = int(previous.select(pl.col("epoch").max()).item()) + 1
        step_offset = int(previous.select(pl.col("step").max()).item())
    run_step = 0
    rng = np.random.default_rng(C.SEED)

    def forward_loss(chunk: list[dict[str, Any]]) -> torch.Tensor:
        batch = collate(chunk, bundle["pad_id"])
        batch = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in batch.items()}
        logits = lora.slot_logits(bundle, batch)
        golds = batch["golds"]
        assert isinstance(golds, torch.Tensor)
        return F.cross_entropy(logits[:, :2], golds)

    adapter_dir = args.out_dir / "lora_adapter"
    best_val = float("inf")
    scored_adapter: Path | None = None
    if resume_adapter is not None:
        previous_vals = [row["loss"] for row in history if row["split"] == "val"]
        if previous_vals:
            best_val = float(min(previous_vals))
            print(f"[load] resuming; best val loss from history {best_val:.4f}", flush=True)

    for epoch in range(args.epochs):
        model.train()
        order = rng.permutation(len(train_items))
        running, count = 0.0, 0
        for micro, index in enumerate(order):
            loss = forward_loss([train_items[index]]) / args.accum
            loss.backward()
            running += float(loss.item()) * args.accum
            count += 1
            if (micro + 1) % args.accum == 0 or micro == len(order) - 1:
                for group in optimizer.param_groups:
                    group["lr"] = lr_at(run_step)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                run_step += 1
                history.append({"step": step_offset + run_step, "epoch": start_epoch + epoch, "split": "train",
                                "loss": running / max(1, count)})
                if run_step % 10 == 0 or micro + 1 == len(order):
                    print(f"[train] epoch {start_epoch + epoch} step {step_offset + run_step}/{total_steps} "
                          f"loss {running / max(1, count):.4f} lr {lr_at(run_step):.2e} "
                          f"mem {torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)
                running, count = 0.0, 0
        model.eval()
        val_loss = 0.0
        with torch.inference_mode():
            for item in val_items:
                val_loss += float(forward_loss([item]).item())
        val_loss /= max(1, len(val_items))
        history.append({"step": step_offset + run_step, "epoch": start_epoch + epoch, "split": "val", "loss": val_loss})
        print(f"[eval] epoch {start_epoch + epoch} val loss {val_loss:.4f}", flush=True)
        if val_loss < best_val:
            best_val = val_loss
            model.save_pretrained(str(adapter_dir))
            bundle["tok"].save_pretrained(str(adapter_dir))
            scored_adapter = adapter_dir
            print(f"[save] best adapter (val {val_loss:.4f}) -> {adapter_dir}", flush=True)

    del optimizer, model, bundle
    torch.cuda.empty_cache()

    pl.DataFrame(history).write_parquet(history_path)

    fig_dir = args.out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    history_frame = pl.DataFrame(history)
    fig, ax = plt.subplots(figsize=(8, 5))
    for split, color in (("train", "#2563EB"), ("val", "#DC2626")):
        part = history_frame.filter(pl.col("split") == split)
        ax.plot(part["step"], part["loss"], marker="o", markersize=3, color=color, label=split)
    ax.set(xlabel="optimizer step", ylabel="cross-entropy", title="LoRA fine-tune loss")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "lora_loss.png", dpi=160)
    plt.close(fig)

    score_adapter = scored_adapter or resume_adapter
    if score_adapter is None:
        raise RuntimeError("no adapter available for scoring")
    trained = lora.load_model(score_adapter, for_training=False)
    train_probs = lora.score_items(trained, train_items)
    val_probs = lora.score_items(trained, val_items)
    rows = []
    for split, index, probs in (("train", train_index, train_probs), ("val", val_index, val_probs)):
        for position, item_index in enumerate(index):
            row: dict[str, Any] = {"id": ids[item_index], "split": split}
            for column, value in zip(C.QUESTION_NAMES, probs[position], strict=True):
                row[f"p_{column}"] = value
            for column, value in zip(C.QUESTION_NAMES, label_matrix[item_index], strict=True):
                row[f"judge_{column}"] = int(value)
            row["judge_or"] = int(y_or[item_index])
            rows.append(row)
    pl.DataFrame(rows).write_parquet(args.out_dir / "lora_predictions.parquet")
    print(f"[save] predictions -> {args.out_dir / 'lora_predictions.parquet'}", flush=True)


if __name__ == "__main__":
    main()
