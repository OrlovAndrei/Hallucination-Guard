"""Entry point: label the dataset with the LLM judge.

See ``src/judge.py`` for the pipeline and options.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import judge  # noqa: E402

if __name__ == "__main__":
    judge.main()
