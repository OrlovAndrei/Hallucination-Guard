"""Entry point: build the training dataset from the raw traces.

See ``src/dataset.py`` for the pipeline and options.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import dataset  # noqa: E402

if __name__ == "__main__":
    dataset.main()
