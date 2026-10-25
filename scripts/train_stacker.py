"""Entry point: train the stacker on the fine-tuned decider's outputs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import config as C  # noqa: E402
import stacker  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=C.OUT_DIR)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--hidden", type=int, default=8)
    parser.add_argument("--log", type=Path, default=None)
    args = parser.parse_args()
    if args.epochs < 1:
        raise SystemExit("--epochs must be >= 1")
    if args.hidden < 1:
        raise SystemExit("--hidden must be >= 1")
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        stream = open(args.log, "w", encoding="utf-8", buffering=1)
        sys.stdout = stream
        sys.stderr = stream
    stacker.train(args.out_dir, epochs=args.epochs, lr=args.lr, hidden=args.hidden)


if __name__ == "__main__":
    main()
