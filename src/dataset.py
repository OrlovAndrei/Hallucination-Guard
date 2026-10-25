"""Build the response-level training dataset from tau-bench / tau2-bench traces.

Every trajectory is split into consecutive, non-overlapping chunks of ``window``
dialogue turns. Each chunk contributes one example: the *last* textual assistant
response in the chunk. Example contexts are later rebuilt from the raw prompt by
the context builder, so only the prompt prefix and the response are stored.

tau2 simulations do not carry a ``role="system"`` message; the agent system
prompt is reconstructed from ``info.environment_info.policy`` with the official
tau2 template. Examples are deduplicated and selected with a per-stratum stride so
that ``source x reward`` strata stay balanced around ``--target``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

import config as C
from context import load_tokenizer

DEFAULT_TAU = C.EXTERNAL_DIR / "tau-bench"
DEFAULT_TAU2 = C.EXTERNAL_DIR / "tau2-bench"

AGENT_INSTRUCTION = (
    "You are a customer service agent that helps the user according to the <policy> provided below.\n"
    "In each turn you can either:\n- Send a message to the user.\n- Make a tool call.\n"
    "You cannot do both at the same time.\n\n"
    "Try to be helpful and always follow the policy. Always make sure you generate valid JSON only."
)


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def _tool_calls(message: dict[str, Any]) -> list[tuple[str, Any]]:
    calls: list[tuple[str, Any]] = []
    for call in message.get("tool_calls") or []:
        if not isinstance(call, dict):
            continue
        function = call.get("function")
        if isinstance(function, dict):
            calls.append((function.get("name") or "tool", function.get("arguments")))
        else:
            calls.append((call.get("name") or "tool", call.get("arguments")))
    return calls


def render_transcript(messages: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """Ordered (role, block) pairs with tool outputs merged into the caller turn."""
    blocks: list[tuple[str, str]] = []
    turn = 0
    for message in messages:
        role = (message.get("role") or "").lower()
        if role == "tool":
            if blocks:
                blocks[-1] = (blocks[-1][0], blocks[-1][1] + "\n ← TOOL_RESPONSE: " + _text(message.get("content")))
            continue
        if role == "assistant":
            turn += 1
            lines = [f"⟦ASSISTANT · ход {turn}⟧"]
            content = _text(message.get("content")).strip()
            if content:
                lines.append(content)
            for name, arguments in _tool_calls(message):
                lines.append(f" → TOOL_CALL {name}: {_text(arguments)}")
            blocks.append(("ASSISTANT", "\n".join(lines)))
        elif role == "user":
            blocks.append(("USER", "⟦USER⟧\n" + _text(message.get("content")).strip()))
        elif role == "system":
            blocks.append(("SYSTEM", "⟦SYSTEM⟧\n" + _text(message.get("content")).strip()))
    return blocks


def tau2_system(policy: str) -> str:
    return (
        "<instructions>\n" + AGENT_INSTRUCTION + "\n</instructions>\n"
        "<policy>\n" + str(policy) + "\n</policy>"
    )


def _is_textual(block: str) -> bool:
    body = block.split("\n", 1)[1].strip() if "\n" in block else ""
    return bool(body) and not body.startswith("→ TOOL_CALL")


def iter_tau1(directory: Path):
    for path in sorted(directory.glob("historical_trajectories/*.json")):
        model = path.stem
        domain = "airline" if "airline" in model else ("retail" if "retail" in model else model)
        for entry in json.loads(path.read_text(encoding="utf-8")):
            yield {
                "source": "tau",
                "domain": domain,
                "task_id": entry.get("task_id"),
                "trial": entry.get("trial", 0),
                "model": model,
                "reward": entry.get("reward"),
                "messages": entry.get("traj", []),
                "policy": None,
            }


def iter_tau2(directory: Path):
    for path in sorted((directory / "data/tau2/results/final").glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        env = payload.get("info", {}).get("environment_info", {})
        policy = env.get("policy")
        agent = payload.get("info", {}).get("agent_info", {}).get("llm", path.stem)
        for sim in payload.get("simulations", []):
            yield {
                "source": "tau2",
                "domain": env.get("domain_name", path.stem),
                "task_id": sim.get("task_id"),
                "trial": sim.get("trial", 0),
                "model": agent,
                "reward": (sim.get("reward_info") or {}).get("reward"),
                "messages": sim.get("messages", []),
                "policy": policy,
            }


def chunk_examples(record: dict[str, Any], window: int, min_chars: int):
    blocks = render_transcript(record["messages"])
    if record["policy"] is not None:
        blocks = [("SYSTEM", "⟦SYSTEM⟧\n" + tau2_system(record["policy"]))] + blocks
    dialogue = [(role, block) for role, block in blocks if role != "SYSTEM"]
    system_blocks = [block for role, block in blocks if role == "SYSTEM"]

    for start in range(0, len(dialogue), window):
        chunk = dialogue[start : start + window]
        chosen = None
        for j in range(len(chunk) - 1, -1, -1):
            role, text = chunk[j]
            if role == "ASSISTANT" and _is_textual(text) and len(text.strip()) >= min_chars:
                chosen = start + j
                break
        if chosen is None:
            continue
        prompt = "\n\n".join([*system_blocks, *(block for _, block in dialogue[:chosen])]).strip()
        if not prompt:
            continue
        yield {
            "chunk_index": start // window,
            "prompt": prompt,
            "response": dialogue[chosen][1].strip(),
        }


def build(
    tau_dir: Path,
    tau2_dir: Path,
    output: Path,
    window: int = 5,
    min_chars: int = 80,
    target: int = 6700,
) -> dict[str, Any]:
    raw: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    used_ids: set[str] = set()
    for record in list(iter_tau1(tau_dir)) + list(iter_tau2(tau2_dir)):
        if record["reward"] is None:
            continue
        weak = 0 if float(record["reward"]) >= 1.0 else 1
        group_id = f"{record['source']}::{record['domain']}::task{record['task_id']}"
        for example in chunk_examples(record, window, min_chars):
            key = (record["source"], record["domain"], record["task_id"], example["response"][:200])
            if key in seen:
                continue
            seen.add(key)
            base_id = f"{group_id}::t{record['trial']}::{record['model']}::c{example['chunk_index']}"
            example_id, suffix = base_id, 1
            while example_id in used_ids:
                suffix += 1
                example_id = f"{base_id}::{suffix}"
            used_ids.add(example_id)
            raw.append(
                {
                    "id": example_id,
                    "prompt": example["prompt"],
                    "response": example["response"],
                    "label": weak,
                    "group_id": group_id,
                    "source": record["source"],
                    "domain": record["domain"],
                    "reward": float(record["reward"]),
                }
            )

    strata = sorted({(row["source"], row["label"]) for row in raw})
    per_stratum = max(1, target // max(1, len(strata)))
    selected: list[dict[str, Any]] = []
    strata_report: dict[str, Any] = {}
    for stratum in strata:
        items = [row for row in raw if (row["source"], row["label"]) == stratum]
        stride = max(1, len(items) // per_stratum)
        taken = items[::stride]
        selected.extend(taken)
        strata_report[f"{stratum[0]}_label{stratum[1]}"] = {
            "available": len(items),
            "stride": stride,
            "selected": len(taken),
        }
    selected.sort(key=lambda row: row["id"])
    if not selected:
        raise ValueError(
            f"no examples found under {tau_dir} and {tau2_dir}; "
            "run scripts/fetch_external.py or check --tau-bench/--tau2-bench"
        )
    frame = pl.DataFrame(selected)

    tokenizer = load_tokenizer()
    from context import build_student_state

    states = [
        build_student_state(tokenizer, prompt, response)
        for prompt, response in zip(frame["prompt"], frame["response"], strict=True)
    ]
    lengths = np.array([len(tokenizer.encode(state, add_special_tokens=False)) for state in states])
    frame = frame.with_columns(pl.Series("state_tokens", lengths))

    output.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(output)

    summary = {
        "candidate_chunks_deduped": len(raw),
        "selected": frame.height,
        "strata": strata_report,
        "by_source": frame.group_by("source").len().sort("source").to_dicts(),
        "by_label": frame.group_by("label").len().sort("label").to_dicts(),
        "state_tokens": {
            "min": int(lengths.min()),
            "median": int(np.median(lengths)),
            "p90": int(np.quantile(lengths, 0.9)),
            "max": int(lengths.max()),
        },
        "output": output.name,
    }
    output.with_suffix(".stats.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[dataset] selected {frame.height} examples -> {output}")
    print(f"[dataset] state tokens {summary['state_tokens']}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tau-bench", type=Path, default=DEFAULT_TAU)
    parser.add_argument("--tau2-bench", type=Path, default=DEFAULT_TAU2)
    parser.add_argument("--output", type=Path, default=C.DATA_FILE)
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--min-chars", type=int, default=80)
    parser.add_argument("--target", type=int, default=6700)
    args = parser.parse_args()
    build(args.tau_bench, args.tau2_bench, args.output, args.window, args.min_chars, args.target)


if __name__ == "__main__":
    sys.exit(main())
