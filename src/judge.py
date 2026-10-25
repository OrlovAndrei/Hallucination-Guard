"""Label dataset responses with an LLM judge (configurable, resumable).

The judge receives exactly the same context as the local decider (system message
+ recent dialogue turns + the response to assess) and returns strict JSON with
four boolean answers. Output is written incrementally so a run can be resumed.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx
import polars as pl

import config as C
from context import build_state, load_tokenizer

API_URL = "https://openrouter.ai/api/v1/chat/completions"

SYSTEM_PROMPT = """\
You are an expert annotator for a contextual-hallucination detection task in \
tool-using customer-service agents. You analyse a transcript excerpt and decide \
whether the assistant's final response contains a contextual hallucination.

Definitions (from the task specification):
- A hallucination is any substantive assertion or action in the response that is \
not grounded in the supplied context.
- CONTRADICTION: the response conflicts with facts, data, tool results, or \
instructions present in the context, so that the outcome becomes wrong.
- UNSUPPORTED: the response asserts a fact, number, entity, cause, or condition \
that is not derivable from the context, even if it does not directly contradict it.
- NOT a hallucination: correct paraphrase, aggregation, filtering, sorting, \
rounding, formatting, or wording differences that do not change the meaning; \
imperfect phrasing in internal reasoning when the final result is correct.

Input format: a single transcript with role markers. The system side is the \
⟦SYSTEM⟧ message (instructions, <policy>, tool list) plus every tool call and \
tool response; the user side is the ⟦USER⟧ messages; the ⟦ASSISTANT⟧ turns are \
the agent's own outputs. The block after \
"=== ASSISTANT RESPONSE TO ASSESS ===" is the response you must judge.

Answer four independent yes/no questions about the response. More than one may be \
"yes". Judge only against the supplied excerpt; use no external knowledge.

Respond with ONLY a JSON object, no prose, using this exact schema:
{"contradiction_system": <bool>, "contradiction_user": <bool>, \
"unsupported_system": <bool>, "unsupported_user": <bool>, "reason": "<one short sentence>"}
"""


def _as_bool(name: str, value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in ("true", "yes", "1"):
            return True
        if normalized in ("false", "no", "0"):
            return False
    elif isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    raise ValueError(f"invalid answer for {name!r}: {value!r}")


def parse_verdict(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        fenced = text.split("```")
        if len(fenced) >= 2:
            text = fenced[1]
        if text.startswith("json"):
            text = text[4:]
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"no JSON object in judge output: {text[:200]!r}")
    obj = json.loads(text[start : end + 1])
    out: dict[str, Any] = {}
    for name in C.QUESTION_NAMES:
        if name not in obj:
            raise ValueError(f"judge output missing {name!r}")
        out[name] = _as_bool(name, obj[name])
    out["reason"] = str(obj.get("reason", ""))[:500]
    return out


class Judge:
    def __init__(
        self,
        key: str,
        model: str = C.JUDGE_MODEL,
        timeout: float = C.JUDGE_TIMEOUT,
        max_retries: int = C.JUDGE_MAX_RETRIES,
        temperature: float = C.JUDGE_TEMPERATURE,
        max_tokens: int = C.JUDGE_MAX_TOKENS,
    ):
        self.key = key
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://localhost/hallucination-guard",
            "X-Title": "hallucination-guard judge",
        }

    def __call__(self, state: str) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": state},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_object"},
        }
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    response = client.post(API_URL, headers=self.headers, json=payload)
                if response.status_code in (429, 500, 502, 503, 504):
                    raise httpx.HTTPStatusError(
                        f"retryable {response.status_code}", request=response.request, response=response
                    )
                response.raise_for_status()
                data = response.json()
                message = data["choices"][0]["message"]
                content = message.get("content") or message.get("reasoning") or ""
                verdict = parse_verdict(content)
                verdict["_usage"] = data.get("usage", {})
                return verdict
            except Exception as error:  # noqa: BLE001
                last_error = error
                time.sleep(min(60.0, 2.0**attempt))
        raise RuntimeError(f"judge failed after {self.max_retries} attempts: {last_error!r}")


def build_contexts(dataset: str) -> pl.DataFrame:
    tokenizer = load_tokenizer()
    frame = pl.read_parquet(C.DATA_DIR / f"{dataset}.parquet")
    states = [
        build_state(tokenizer, prompt, response)
        for prompt, response in zip(frame["prompt"], frame["response"], strict=True)
    ]
    columns = {"id": frame["id"].to_list(), "state": states}
    if "group_id" in frame.columns:
        columns["group_id"] = frame["group_id"].to_list()
    return pl.DataFrame(columns)


def run(
    datasets: list[str],
    out_dir: Path,
    judge: Judge,
    workers: int = 8,
    limit: int = 0,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for dataset in datasets:
        contexts = build_contexts(dataset)
        contexts.write_parquet(out_dir / f"contexts_{dataset}.parquet")

        out_path = out_dir / f"judge_{dataset}.parquet"
        verdict_columns = ["id", "prompt_tokens", "completion_tokens", *C.QUESTION_NAMES, "reason"]
        done: dict[str, dict[str, Any]] = {}
        if out_path.exists():
            for row in pl.read_parquet(out_path).select(verdict_columns).to_dicts():
                if all(row.get(name) is not None for name in C.QUESTION_NAMES):
                    done[row["id"]] = row

        todo = [row for row in contexts.to_dicts() if row["id"] not in done]
        if limit:
            todo = todo[:limit]
        print(f"[{dataset}] {len(contexts)} examples, {len(done)} cached, {len(todo)} to judge", flush=True)

        lock = threading.Lock()
        counter = {"n": 0}

        def save() -> None:
            if not done:
                return
            base = contexts.drop("state")
            frame = base.join(pl.DataFrame(list(done.values())), on="id", how="left")
            frame.write_parquet(out_path)

        def work(row: dict[str, Any]) -> None:
            verdict = judge(str(row["state"]))
            record: dict[str, Any] = {
                "id": row["id"],
                "prompt_tokens": int(verdict.get("_usage", {}).get("prompt_tokens", 0)),
                "completion_tokens": int(verdict.get("_usage", {}).get("completion_tokens", 0)),
            }
            for name in C.QUESTION_NAMES:
                record[name] = bool(verdict[name])
            record["reason"] = verdict["reason"]
            with lock:
                done[str(row["id"])] = record
                counter["n"] += 1
                if counter["n"] % 25 == 0:
                    save()
                    print(f"[{dataset}] {counter['n']}/{len(todo)} judged", flush=True)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(work, row): row["id"] for row in todo}
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as error:  # noqa: BLE001
                    print(f"[{dataset}] FAILED {futures[future]}: {error!r}", flush=True)

        save()
        complete = all(row["id"] in done for row in contexts.select("id").to_dicts())
        print(f"[{dataset}] wrote {out_path} judged={len(done)} complete={complete}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=[C.DATASET])
    parser.add_argument("--out-dir", type=Path, default=C.OUT_DIR)
    parser.add_argument("--model", default=C.JUDGE_MODEL)
    parser.add_argument("--temperature", type=float, default=C.JUDGE_TEMPERATURE)
    parser.add_argument("--max-tokens", type=int, default=C.JUDGE_MAX_TOKENS)
    parser.add_argument("--workers", type=int, default=C.JUDGE_WORKERS)
    parser.add_argument("--timeout", type=float, default=C.JUDGE_TIMEOUT)
    parser.add_argument("--max-retries", type=int, default=C.JUDGE_MAX_RETRIES)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--log", type=Path, default=None)
    args = parser.parse_args()
    if args.workers < 1:
        raise SystemExit("--workers must be >= 1")
    if args.limit < 0:
        raise SystemExit("--limit must be >= 0")
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        stream = open(args.log, "w", encoding="utf-8", buffering=1)
        sys.stdout = stream
        sys.stderr = stream

    if not C.OPENROUTER_API_KEY:
        raise SystemExit(
            "OPENROUTER_API_KEY is not set; add it to .env (see .env.example)"
        )
    judge = Judge(
        C.OPENROUTER_API_KEY,
        model=args.model,
        timeout=args.timeout,
        max_retries=args.max_retries,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )
    run(args.datasets, args.out_dir, judge, workers=args.workers, limit=args.limit)


if __name__ == "__main__":
    main()
