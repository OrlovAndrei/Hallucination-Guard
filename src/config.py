"""Central configuration: paths, constants and the decision questions.

Values are read from ``.env`` (see ``.env.example``); real environment variables
take precedence over the file. Paths may be relative to the repository root.

- ``MODEL_DIR``             base model directory or HF repo id
- ``DATASET``               dataset name
- ``OUT_DIR``               output directory
- ``MAX_STATE_TOKENS``      judge context budget
- ``TRAIN_STATE_TOKENS``    student context budget
- ``HISTORY_WINDOW``        dialogue turns kept in the student context
- ``JUDGE_HISTORY_WINDOW``  dialogue turns kept in the judge context
- ``SEED``                  global random seed
- ``VAL_SHARE``             validation share of the grouped split
- ``JUDGE_MODEL``           OpenRouter judge model
- ``JUDGE_MAX_TOKENS``      judge completion budget
- ``JUDGE_WORKERS``         judge concurrency
- ``JUDGE_TIMEOUT``         judge request timeout (seconds)
- ``JUDGE_MAX_RETRIES``     judge retry budget
- ``JUDGE_TEMPERATURE``     judge sampling temperature
- ``OPENROUTER_API_KEY``    OpenRouter key (secret)
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env", override=False)

DATA_DIR = ROOT / "data"
EXTERNAL_DIR = DATA_DIR / "external"
REPORTS_DIR = ROOT / "reports"


def _path(name: str, default: Path) -> Path:
    raw = os.environ.get(name, "").strip()
    path = Path(raw) if raw else default
    return path if path.is_absolute() else ROOT / path


def _int(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))


def _float(name: str, default: float) -> float:
    return float(os.environ.get(name, str(default)))


def _model_dir() -> str:
    """Return a local model path or an unchanged HF repo id."""
    raw = os.environ.get("MODEL_DIR", "").strip()
    if not raw:
        return str(ROOT / "models" / "decider-2b")
    path = Path(raw)
    if path.is_absolute() or raw.startswith((".", "~")):
        return str(path)
    if raw.replace("\\", "/").startswith("models/"):
        return str(ROOT / raw)
    local = ROOT / raw
    return str(local) if local.exists() else raw


# Dataset / experiment selection.
MODEL_DIR = _model_dir()
DATASET = os.environ.get("DATASET", "tau_windows")
OUT_DIR = _path("OUT_DIR", REPORTS_DIR)
DATA_FILE = DATA_DIR / f"{DATASET}.parquet"

# Reproducibility and context budgets.
SEED = _int("SEED", 42)
VAL_SHARE = _float("VAL_SHARE", 0.2)
MAX_STATE_TOKENS = _int("MAX_STATE_TOKENS", 8192)
TRAIN_STATE_TOKENS = _int("TRAIN_STATE_TOKENS", 4096)
HISTORY_WINDOW = _int("HISTORY_WINDOW", 3)
JUDGE_HISTORY_WINDOW = _int("JUDGE_HISTORY_WINDOW", 5)
# NOTE: the title is intentionally kept as "... last 5 ..." even though the
# shipped student adapter was trained with a 3-turn window; changing it would
# alter the context string the adapter expects.
VIEW_TITLE = "System + last 5 dialogue turns"

# LLM judge.
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "deepseek/deepseek-v4.1-flash-1017")
JUDGE_MAX_TOKENS = _int("JUDGE_MAX_TOKENS", 65536)
JUDGE_WORKERS = _int("JUDGE_WORKERS", 8)
JUDGE_TIMEOUT = _float("JUDGE_TIMEOUT", 600.0)
JUDGE_MAX_RETRIES = _int("JUDGE_MAX_RETRIES", 4)
JUDGE_TEMPERATURE = _float("JUDGE_TEMPERATURE", 0.0)
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "").strip()

QUESTION_PREFIX = (
    "Use only the supplied excerpt as evidence. The response to assess is the "
    "assistant response included in the context. "
)

# Four questions (2 mechanisms x 2 loci); a response may trigger more than one.
QUESTION_SPECS: tuple[tuple[str, str], ...] = (
    (
        "contradiction_system",
        "Does the assistant response contain a substantive claim or action that "
        "conflicts with facts, data, tool results, or instructions stated on the "
        "SYSTEM side of the excerpt (the system message, policy, tool calls and "
        "tool responses)?",
    ),
    (
        "contradiction_user",
        "Does the assistant response contain a substantive claim that conflicts "
        "with information the USER provided in the dialogue?",
    ),
    (
        "unsupported_system",
        "Does the assistant response assert a specific fact, entity, number, date, "
        "status, cause, or condition about the system, policy, or tool data that is "
        "not supported by (and cannot be reasonably inferred from) that data?",
    ),
    (
        "unsupported_user",
        "Does the assistant response assert a specific fact, entity, number, date, "
        "status, cause, or condition about the user or the user's request/history "
        "that is not supported by (and cannot be reasonably inferred from) the user "
        "dialogue?",
    ),
)
QUESTION_NAMES = [name for name, _ in QUESTION_SPECS]
