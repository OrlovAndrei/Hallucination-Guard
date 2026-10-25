"""Load the base decider, attach LoRA adapters and read ``P(yes)`` per question.

The decider is a multiple-choice scorer: the four answers are read as
probabilities over the option letters at the ``Answer k: (`` slots.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
import torch.nn.functional as F

import config as C

from decider.data import Example, Q
from decider.model import collate
from decider.prompt import build as build_prompt
from decider.prompt import letter_ids

LORA_TARGETS = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj",
    "gate_proj", "up_proj", "down_proj",
]


def question_texts() -> list[str]:
    return [C.QUESTION_PREFIX + text for _, text in C.QUESTION_SPECS]


def make_example(state: str, labels: list[int]) -> Example:
    questions = [
        Q(text=text, options=["no", "yes"], gold=int(label))
        for text, label in zip(question_texts(), labels, strict=True)
    ]
    return Example(context=state, qs=questions, task="hallucination")


class _NoShuffle:
    """RNG stand-in keeping the option order, so ``(A) no`` / ``(B) yes`` is fixed."""

    def shuffle(self, sequence: Any) -> None:
        return None

    def sample(self, population: Any, k: int) -> Any:
        return list(population)[:k]

    def random(self) -> float:
        return 0.0


def build_items(
    states: list[str],
    label_matrix: list[list[int]],
    max_ctx_tokens: int = C.MAX_STATE_TOKENS,
) -> list[dict[str, Any]]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(C.MODEL_DIR))
    items = []
    for state, labels in zip(states, label_matrix, strict=True):
        item = build_prompt(
            make_example(state, labels),
            tokenizer,
            rng=_NoShuffle(),
            max_ctx_tokens=max_ctx_tokens,
            layout="state_first",
        )
        items.append(item)
    return items


def load_model(
    adapter_dir: Path | None = None,
    for_training: bool = False,
    lora_r: int = 4,
    lora_alpha: int = 8,
    lora_dropout: float = 0.1,
) -> dict[str, Any]:
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(C.MODEL_DIR))
    base = AutoModelForCausalLM.from_pretrained(
        str(C.MODEL_DIR), dtype=torch.bfloat16, device_map="cuda"
    )
    base.config.use_cache = False
    if for_training:
        base.gradient_checkpointing_enable()
    if adapter_dir is not None:
        model = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=for_training)
    else:
        config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=LORA_TARGETS,
        )
        model = get_peft_model(base, config)
    pad_id = getattr(tokenizer, "pad_token_id", None) or base.config.eos_token_id
    letters = torch.tensor(letter_ids(tokenizer), device="cuda")
    return {"model": model, "tok": tokenizer, "letters": letters, "pad_id": pad_id}


def slot_logits(bundle: dict[str, Any], batch: dict[str, Any]) -> torch.Tensor:
    model = bundle["model"]
    base = model.get_base_model()
    hidden = base.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).last_hidden_state
    selected = hidden[batch["slot_batch"], batch["slot_idx"]]
    weight = base.lm_head.weight[bundle["letters"]]
    logits = F.linear(selected, weight).float()
    ar = torch.arange(logits.shape[1], device=logits.device)[None, :]
    logits = logits.masked_fill(ar >= batch["nopts"][:, None], float("-inf"))
    return logits


@torch.inference_mode()
def score_items(
    bundle: dict[str, Any],
    items: list[dict[str, Any]],
    batch_size: int = 2,
) -> list[list[float]]:
    model = bundle["model"]
    model.eval()
    out: list[list[float]] = []
    n_batches = (len(items) + batch_size - 1) // batch_size
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        batch = collate(chunk, bundle["pad_id"])
        batch = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in batch.items()}
        logits = slot_logits(bundle, batch)
        softmax = torch.softmax(logits[:, :2], dim=-1)
        yes_positions: list[int] = []
        for item in chunk:
            for perm in item["perms"]:
                yes_positions.append(perm.index(1))
        index = torch.tensor(yes_positions, device=softmax.device)
        probs = softmax[torch.arange(len(yes_positions), device=softmax.device), index].float().cpu().tolist()
        offset = 0
        for item in chunk:
            n = len(item["slots"])
            out.append([float(p) for p in probs[offset : offset + n]])
            offset += n
        batch_number = start // batch_size + 1
        if batch_number % 100 == 0 or batch_number == n_batches:
            print(f"[score] {len(out)}/{len(items)} items ({batch_number}/{n_batches} batches)", flush=True)
    return out
