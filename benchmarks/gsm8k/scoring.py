"""Score GSM8K answers for #226: a strict final-line rule and a separate flexible diagnostic.

Strict is the rule the issue fixed before any run: the answer ends with a line ``#### <number>``.
Flexible takes the last number of a stopped answer. It is a diagnostic, never mixed with strict.
Standard library only, so the client runs in any engine's environment.
"""

from __future__ import annotations

import hashlib
import json
import re
import urllib.request
from decimal import Decimal
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

DATASET_URL = (
    "https://raw.githubusercontent.com/openai/grade-school-math/master/"
    "grade_school_math/data/test.jsonl"
)
DATASET_SHA256 = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
DATASET_SIZE = 1319
INSTRUCTION = (
    "Solve the math problem. Show your work briefly. End with one line containing "
    "#### followed by the numeric answer only.\n\n"
)
#: Every label :func:`classify` gives, plus ``request_error`` from the client.
STATUSES = (
    "correct",
    "incorrect",
    "invalid_format",
    "truncated",
    "unexpected_finish",
    "request_error",
)

_NUMBER = r"[-+]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"
_FINAL_LINE = re.compile(rf"^\s*####[ \t]+({_NUMBER})\s*\Z", re.MULTILINE)
_ANY_NUMBER = re.compile(rf"(?<![0-9.,]){_NUMBER}(?![0-9])")


def extract(text: str) -> Decimal | None:
    """The number of a valid last line ``#### <number>``, or ``None``."""
    match = _FINAL_LINE.search(text)
    return None if match is None else Decimal(match.group(1).replace(",", ""))


def extract_flexible(text: str) -> Decimal | None:
    """The last number written anywhere in ``text``, or ``None``."""
    numbers = _ANY_NUMBER.findall(text)
    return Decimal(numbers[-1].replace(",", "")) if numbers else None


def classify(text: str, finish: str | None, expected: Decimal) -> str:
    """The strict label of one answer; a truncated answer never counts, whatever it contains."""
    if finish == "length":
        return "truncated"
    if finish != "stop":
        return "unexpected_finish"
    answer = extract(text)
    if answer is None:
        return "invalid_format"
    return "correct" if answer == expected else "incorrect"


def flexible_correct(text: str, finish: str | None, expected: Decimal) -> bool:
    """Whether the last number of a stopped answer is the expected one."""
    return finish == "stop" and extract_flexible(text) == expected


def parse_dataset(data: bytes) -> list[tuple[str, Decimal]]:
    """The questions and reference answers of the pinned test split, in file order.

    Raises:
        ValueError: If the bytes are not the pinned revision or a reference cannot be read.
    """
    if hashlib.sha256(data).hexdigest() != DATASET_SHA256:
        raise ValueError("the GSM8K test file is not the pinned revision")
    problems: list[tuple[str, Decimal]] = []
    for line in data.splitlines():
        item = json.loads(line)
        expected = extract(item["answer"])
        if expected is None:
            raise ValueError("cannot parse a reference answer")
        problems.append((item["question"], expected))
    if len(problems) != DATASET_SIZE:
        raise ValueError(f"expected {DATASET_SIZE} problems, got {len(problems)}")
    return problems


def load_dataset(path: Path | None = None) -> list[tuple[str, Decimal]]:
    """The test split from ``path``, or downloaded; the hash is checked either way."""
    if path is not None:
        return parse_dataset(path.read_bytes())
    with urllib.request.urlopen(DATASET_URL, timeout=30) as response:
        return parse_dataset(response.read())
