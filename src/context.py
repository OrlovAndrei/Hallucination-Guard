"""Build the context string the decider (and the judge) see.

The context is the system message plus the last few dialogue turns (older turns
collapsed into ``...``) followed by the assistant response to assess. Tool calls
and their responses stay inside the assistant turn that produced them.
"""

from __future__ import annotations

import re
from typing import Any

import config as C

ROLE_MARKER = re.compile(r"(?m)^⟦(?P<role>[^⟧]+)⟧[ \t]*(?:\r?\n|$)")
EXCERPT_TRUNCATION = "\n[... excerpt middle truncated to fit budget ...]\n"
RESPONSE_TRUNCATION = "\n[... response middle truncated to fit budget ...]\n"


def load_tokenizer() -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(C.MODEL_DIR))


def extract_history_excerpt(prompt: str, window: int = C.HISTORY_WINDOW) -> str:
    """Return the system message plus the last ``window`` dialogue turns."""
    window = max(0, window)
    matches = list(ROLE_MARKER.finditer(prompt))
    blocks: list[tuple[str, str]] = []
    for index, match in enumerate(matches):
        role = match.group("role").split("·", maxsplit=1)[0].strip()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(prompt)
        blocks.append((role, prompt[match.start() : end].strip()))

    system_blocks = [text for role, text in blocks if role == "SYSTEM"]
    dialogue = [text for role, text in blocks if role != "SYSTEM"]
    truncated = len(dialogue) > window
    tail = dialogue[-window:] if window > 0 else []

    parts: list[str] = []
    if system_blocks:
        parts.append(system_blocks[0])
    if truncated:
        parts.append("...")
    parts.extend(tail)
    return "\n\n".join(parts)


def _take_edges(ids: list[int], budget: int) -> tuple[list[int], list[int]]:
    """Keep ``budget`` tokens split between the head and the tail of ``ids``."""
    if budget <= 0:
        return [], []
    if len(ids) <= budget:
        return list(ids), []
    head = budget // 2
    tail = budget - head
    return list(ids[:head]), (list(ids[-tail:]) if tail else [])


def _render(tokenizer: Any, ids: list[int], budget: int, marker: str) -> str:
    head, tail = _take_edges(ids, budget)
    if not tail and len(head) == len(ids):
        return tokenizer.decode(head)
    text = tokenizer.decode(head)
    if tail:
        text += marker + tokenizer.decode(tail)
    return text


def _token_count(tokenizer: Any, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def fit_state_to_budget(
    excerpt: str,
    response: str,
    tokenizer: Any,
    max_state_tokens: int = C.TRAIN_STATE_TOKENS,
) -> str:
    """Fit the excerpt and response into the model budget, keeping both edges."""
    prefix = f"=== {C.VIEW_TITLE} EXCERPT (the only available evidence) ===\n"
    separator = "\n\n=== ASSISTANT RESPONSE TO ASSESS ===\n"
    response_ids = tokenizer.encode(response, add_special_tokens=False)
    excerpt_ids = tokenizer.encode(excerpt, add_special_tokens=False)
    budget = max(
        0,
        max_state_tokens
        - _token_count(tokenizer, prefix)
        - _token_count(tokenizer, separator),
    )

    if len(response_ids) + len(excerpt_ids) <= budget:
        return prefix + excerpt + separator + response
    if budget == 0:
        return prefix + separator

    if len(response_ids) >= budget:
        response_budget = max(1, budget // 2)
    else:
        response_budget = len(response_ids)
    excerpt_budget = max(0, budget - response_budget)

    response_truncated = response_budget < len(response_ids)
    excerpt_truncated = excerpt_budget < len(excerpt_ids)
    if response_truncated:
        response_budget = max(
            0, response_budget - _token_count(tokenizer, RESPONSE_TRUNCATION)
        )
    if excerpt_truncated:
        excerpt_budget = max(
            0, excerpt_budget - _token_count(tokenizer, EXCERPT_TRUNCATION)
        )
    if response_truncated and excerpt_budget > len(excerpt_ids):
        response_budget += excerpt_budget - len(excerpt_ids)
        excerpt_budget = len(excerpt_ids)

    excerpt = _render(tokenizer, excerpt_ids, excerpt_budget, EXCERPT_TRUNCATION)
    response = _render(tokenizer, response_ids, response_budget, RESPONSE_TRUNCATION)
    return prefix + excerpt + separator + response


def build_state(tokenizer: Any, prompt: str, response: str) -> str:
    """Context used by the judge (wider window and budget)."""
    excerpt = extract_history_excerpt(prompt, C.JUDGE_HISTORY_WINDOW)
    return fit_state_to_budget(excerpt, response, tokenizer, C.MAX_STATE_TOKENS)


def build_student_state(tokenizer: Any, prompt: str, response: str) -> str:
    """Context used to train/evaluate the local decider (narrower budget)."""
    excerpt = extract_history_excerpt(prompt)
    return fit_state_to_budget(excerpt, response, tokenizer, C.TRAIN_STATE_TOKENS)
