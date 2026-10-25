"""Entry point: compute metrics and plots for train and val.

See ``src/evaluation.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import evaluation  # noqa: E402

if __name__ == "__main__":
    evaluation.main()
