"""Run GSM8K against one local server and write every answer to a JSONL file (#226).

Standard library only, so the same file runs next to any engine. ``render`` (needs transformers)
writes the prompts once as token ids; every engine then reads the same ids.

    python benchmarks/gsm8k/client.py render --model DIR --dataset test.jsonl --out prompts.jsonl
    python benchmarks/gsm8k/client.py run --prompts prompts.jsonl --api ayaka --port 8123 \
        --concurrency 8 --meta run.json --out RUN.jsonl

The first line of a run file is its metadata, then one line per question in test order,
then a summary. A file without the summary is an incomplete run, and the report refuses it.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from decimal import Decimal
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import scoring

_ERRORS = (OSError, http.client.HTTPException, ValueError, LookupError, TypeError)
#: Where each server takes token ids. ``openai`` is any /v1/completions server; its answer has
#: no token ids, so a token-level comparison needs the ``ayaka`` route.
APIS = {"ayaka": "/generate", "openai": "/v1/completions"}


def render(model: Path, dataset: Path, out: Path) -> None:
    """Write the rendered prompt of every question, thinking disabled."""
    from transformers import AutoTokenizer

    tokenizer: Any = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
    header = {
        "type": "prompts",
        "dataset_sha256": scoring.DATASET_SHA256,
        "template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
        "instruction": scoring.INSTRUCTION,
        "enable_thinking": False,
    }
    with out.open("x", encoding="utf-8") as file:
        print(json.dumps(header), file=file)
        for index, (question, expected) in enumerate(scoring.load_dataset(dataset)):
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": scoring.INSTRUCTION + question}],
                add_generation_prompt=True,
                tokenize=False,
                enable_thinking=False,
            )
            ids = tokenizer.encode(text, add_special_tokens=False)
            row = {"index": index, "expected": str(expected), "prompt_token_ids": ids}
            print(json.dumps(row), file=file)


def load_prompts(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The header and the rows of a prompts file."""
    with path.open(encoding="utf-8") as file:
        header, *rows = [json.loads(line) for line in file]
    if header.get("dataset_sha256") != scoring.DATASET_SHA256:
        raise ValueError(f"{path} was not rendered from the pinned test split")
    return header, rows


def request_body(api: str, model: str, ids: list[int], max_tokens: int) -> dict[str, Any]:
    """The greedy request for one prompt."""
    body: dict[str, Any] = {"model": model, "temperature": 0, "top_p": 1, "max_tokens": max_tokens}
    body["prompt_token_ids" if api == "ayaka" else "prompt"] = ids
    return body


def read_answer(api: str, answer: dict[str, Any]) -> dict[str, Any]:
    """Text, finish reason, token counts and (Ayaka only) token ids of a response."""
    usage = answer["usage"]
    choice = answer["outputs" if api == "ayaka" else "choices"][0]
    result = {
        "text": choice["text"] or "",
        "finish": choice["finish_reason"],
        "prompt_tokens": usage["prompt_tokens"],
        "output_tokens": usage["completion_tokens"],
    }
    if api == "ayaka":
        result["token_ids"] = choice["token_ids"]
    return result


def ask(api: str, port: int, body: dict[str, Any], timeout: float = 900) -> dict[str, Any]:
    """Send one request on its own connection and read the whole answer."""
    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)) as server:
        payload = json.dumps(body).encode()
        server.request("POST", APIS[api], payload, {"Content-Type": "application/json"})
        with server.getresponse() as response:
            if response.status != 200:
                raise ValueError(f"HTTP {response.status}: {response.read(500)!r}")
            return read_answer(api, json.load(response))


def solve(
    api: str, port: int, model: str, row: dict[str, Any], max_tokens: int, origin: float
) -> dict[str, Any]:
    """Ask one question and label the answer; a failure is a record, never a retry."""
    expected = Decimal(row["expected"])
    record: dict[str, Any] = {"type": "answer", "index": row["index"], "expected": row["expected"]}
    record["start"] = time.perf_counter() - origin
    try:
        answer = ask(api, port, request_body(api, model, row["prompt_token_ids"], max_tokens))
        if answer["prompt_tokens"] != len(row["prompt_token_ids"]):
            raise ValueError("the server counted another prompt length")
        record.update(answer)
        text, finish = answer["text"], answer["finish"]
        record["status"] = scoring.classify(text, finish, expected)
        record["flexible"] = scoring.flexible_correct(text, finish, expected)
    except _ERRORS as error:
        record.update(status="request_error", flexible=False, error=f"{error!r}"[:500])
    record["end"] = time.perf_counter() - origin
    return record


def run(args: argparse.Namespace) -> None:
    header, rows = load_prompts(args.prompts)
    rows = rows[: args.limit]
    meta = json.loads(args.meta.read_text(encoding="utf-8")) if args.meta else {}
    meta |= {
        "type": "run",
        "prompts": header,
        "prompts_sha256": hashlib.sha256(args.prompts.read_bytes()).hexdigest(),
        "api": args.api,
        "concurrency": args.concurrency,
        "max_tokens": args.max_tokens,
        "limit": len(rows),
        "started_unix": time.time(),
    }
    for row in rows[: args.warmup]:
        ask(args.api, args.port, request_body(args.api, args.model, row["prompt_token_ids"], 32))
    counts: Counter[str] = Counter()
    flexible = tokens = 0
    with args.out.open("x", encoding="utf-8") as file:
        print(json.dumps(meta), file=file, flush=True)
        origin = time.perf_counter()
        with ThreadPoolExecutor(args.concurrency) as pool:
            jobs = pool.map(
                lambda row: solve(args.api, args.port, args.model, row, args.max_tokens, origin),
                rows,
            )
            for record in jobs:
                print(json.dumps(record), file=file, flush=True)
                counts[record["status"]] += 1
                flexible += record["flexible"]
                tokens += record.get("output_tokens", 0)
        seconds = time.perf_counter() - origin
        summary = {
            "type": "summary",
            "total": len(rows),
            "statuses": {name: counts[name] for name in scoring.STATUSES},
            "flexible_correct": flexible,
            "output_tokens": tokens,
            "seconds": seconds,
        }
        print(json.dumps(summary), file=file)
    print(json.dumps(summary))


def main() -> None:
    parser = argparse.ArgumentParser(description="GSM8K against one local server.")
    modes = parser.add_subparsers(dest="command", required=True)
    rendering = modes.add_parser("render")
    rendering.add_argument("--model", type=Path, required=True)
    rendering.add_argument("--dataset", type=Path, required=True)
    rendering.add_argument("--out", type=Path, required=True)
    running = modes.add_parser("run")
    running.add_argument("--prompts", type=Path, required=True)
    running.add_argument("--api", choices=tuple(APIS), required=True)
    running.add_argument("--port", type=int, required=True)
    running.add_argument("--model", default="test", help="the served model name")
    running.add_argument("--concurrency", type=int, default=8)
    running.add_argument("--max-tokens", type=int, default=1024)
    running.add_argument("--limit", type=int, default=scoring.DATASET_SIZE)
    running.add_argument("--warmup", type=int, default=10)
    running.add_argument("--meta", type=Path, help="JSON the server runner wrote")
    running.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "render":
        render(args.model, args.dataset, args.out)
    else:
        run(args)


if __name__ == "__main__":
    main()
