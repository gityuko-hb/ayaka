"""Write docs/CAPABILITIES.md from docs/capabilities.toml.

    uv run python tools/generate_capabilities.py           # write the file
    uv run python tools/generate_capabilities.py --check   # exit 1 when the file differs

Every number in the table is copied into the source from a published result (``ayaka bench``'s
``results.json``), and its row links that result as ``evidence``: the pull request or issue that
reports it, or a permalink to the file at the commit that held it. Result files are not kept in
the repository. A ``[[quality]]`` entry records the result of ``benchmarks/e2e/quant_kl.py`` for a
quantized checkpoint; the page shows its first-token KL against the 16-bit original in a second
table. A row without evidence says ``untested``; a row that does not run says why. Nothing is
rounded up: "untested" is never shown as "runs".
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from pathlib import Path
from typing import Any, Final

ROOT: Final = Path(__file__).resolve().parents[1]
SOURCE: Final = ROOT / "docs" / "capabilities.toml"
TARGET: Final = ROOT / "docs" / "CAPABILITIES.md"
STATUSES: Final = ("runs", "untested", "does-not-run")
UNTESTED: Final = "untested"
CHECKS: Final = ("pass", "fail", UNTESTED)
#: Evidence is a pull request or issue of this repository, or a permalink to a file at a commit.
EVIDENCE: Final = re.compile(
    r"https://github\.com/gityuko-hb/ayaka/(?:(?:pull|issues)/\d+(?:#[\w-]+)?"
    r"|blob/[0-9a-f]{40}/\S+)"
)
_NUMBERS: Final = {
    "prompt_read_tok_s": (int, float),
    "generation_tok_s": (int, float),
    "context_tokens": (int,),
    "tool_call": (str,),
    "json_answer": (str,),
    "version": (str,),
}
_KEYS: Final = {"model", "precision", "machine", "status", "evidence", "reason", *_NUMBERS}
_INTRO: Final = (
    "What is known about each model, precision and machine: **runs** (a published result shows "
    "it), **untested** (nobody ran it: not a promise either way) or **does not run** (a published "
    "result shows it, and why). Every number is copied from the result linked in its row, with the "
    "version that produced it. Prompt read is the median of the cold 4K-token prose prompt; "
    "generation is the median after a 4K-token context; the context is what one request could hold "
    "on that run; the last two columns are `ayaka bench`'s sanity checks (a forced tool call and a "
    "JSON answer, each checked against its schema)."
)
_QUALITY_NUMBERS: Final = {
    "commit": (str,),
    "prompts": (int,),
    "mean_kl_nats": (int, float),
    "max_kl_nats": (int, float),
    "top1_agreement": (int, float),
    "threshold_nats": (int, float),
    "passes": (bool,),
}
_QUALITY_KEYS: Final = {"model", "precision", "machine", "reference", "evidence", *_QUALITY_NUMBERS}
_QUALITY_INTRO: Final = (
    "First-token quality of quantized checkpoints against their 16-bit original, from "
    "`benchmarks/e2e/quant_kl.py`: on fixed prompts rendered with the chat template, the "
    "distribution of the first generated token, read from Ayaka's own models in turn on the same "
    "card. KL is in nats, KL(16 bit || quantized), averaged over the prompts (the largest in "
    "brackets); top-1 is how often the two most likely tokens agree; the threshold is the one "
    "fixed before the run."
)
_QUALITY_HEADER: Final = (
    "Model",
    "Precision",
    "Machine",
    "Against",
    "Prompts",
    "First-token KL",
    "Top-1 agreement",
    "Threshold",
    "Result",
)
_HEADER: Final = (
    "Model",
    "Precision",
    "Machine",
    "Status",
    "Prompt read (4K)",
    "Generation (after 4K)",
    "Context per request",
    "Tool call",
    "JSON answer",
    "Result",
)


def load(path: Path = SOURCE) -> list[dict[str, Any]]:
    """The rows of the source file, checked.

    Raises:
        ValueError: If the file breaks its own rules.
    """
    return _load(path)[0]


def load_quality(path: Path = SOURCE) -> list[dict[str, Any]]:
    """The ``[[quality]]`` entries of the source file, checked; empty when it has none.

    Raises:
        ValueError: If an entry lacks a key, has an unknown one, a value of the wrong type, or
            evidence that is not a link to this repository.
    """
    return _load(path)[1]


def _check_evidence(where: str, value: object) -> None:
    if not isinstance(value, str) or not EVIDENCE.fullmatch(value):
        raise ValueError(
            f"{where}: evidence must link a pull request, an issue or a file at a commit "
            f"(https://github.com/gityuko-hb/ayaka/blob/<40-hex commit>/...), not {value!r}"
        )


def _check_types(where: str, entry: dict[str, Any], types: dict[str, tuple[type, ...]]) -> None:
    for key, allowed in types.items():
        if key not in entry:
            continue
        value = entry[key]
        if isinstance(value, bool) and bool not in allowed:
            raise ValueError(f"{where}: {key} has the wrong type")
        if not isinstance(value, allowed):
            raise ValueError(f"{where}: {key} has the wrong type")


def _load(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    if data.get("version") != 1:
        raise ValueError(f"{path}: version must be 1")
    rows = data.get("row")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path}: no [[row]]")
    for index, row in enumerate(rows):
        where = f"{path}: row {index + 1}"
        for key in ("model", "precision", "machine", "status"):
            if not isinstance(row.get(key), str) or not row[key]:
                raise ValueError(f"{where}: {key} is required")
        status = row["status"]
        if status not in STATUSES:
            raise ValueError(f"{where}: status must be one of {STATUSES}, not {status!r}")
        unknown = set(row) - _KEYS
        if unknown:
            raise ValueError(f"{where}: unknown keys {sorted(unknown)}")
        if status == UNTESTED:
            if row.get("evidence") or set(row) & set(_NUMBERS):
                raise ValueError(f"{where}: an untested row has no evidence and no numbers")
            continue
        if not row.get("evidence"):
            raise ValueError(f"{where}: a {status} row needs the evidence that shows it")
        _check_evidence(where, row["evidence"])
        if status == "does-not-run":
            if not row.get("reason"):
                raise ValueError(f"{where}: a does-not-run row needs its reason")
            if set(row) & set(_NUMBERS):
                raise ValueError(f"{where}: a does-not-run row has no numbers")
            continue
        if not row.get("version"):
            raise ValueError(f"{where}: a runs row needs the version that produced its result")
        _check_types(where, row, _NUMBERS)
        for key in ("tool_call", "json_answer"):
            if key in row and row[key] not in CHECKS:
                raise ValueError(f"{where}: {key} must be one of {CHECKS}")
    quality = data.get("quality", [])
    if not isinstance(quality, list):
        raise ValueError(f"{path}: quality must be a list of [[quality]] tables")
    for index, entry in enumerate(quality):
        where = f"{path}: quality {index + 1}"
        for key in sorted(_QUALITY_KEYS):
            if key not in entry or entry[key] == "":
                raise ValueError(f"{where}: {key} is required")
        unknown = set(entry) - _QUALITY_KEYS
        if unknown:
            raise ValueError(f"{where}: unknown keys {sorted(unknown)}")
        _check_evidence(where, entry["evidence"])
        _check_types(where, entry, _QUALITY_NUMBERS)
    return rows, quality


def _link(evidence: str) -> str:
    """The evidence as a link: a file's name, or ``#123`` for a pull request or issue."""
    match = re.search(r"/(?:pull|issues)/(\d+)", evidence)
    label = f"#{match.group(1)}" if match else evidence.rsplit("/", 1)[-1]
    return f"[{label}]({evidence})"


def _cells(row: dict[str, Any]) -> list[str]:
    """Prompt read at 4K, generation after 4K, context per request, the two sanity checks."""
    if row["status"] == "does-not-run":
        return ["does not run"] * 5
    if row["status"] != "runs":
        return [UNTESTED] * 5
    read = row.get("prompt_read_tok_s")
    generate = row.get("generation_tok_s")
    context = row.get("context_tokens")
    return [
        f"{read:,.0f} tok/s" if read is not None else UNTESTED,
        f"{generate:,.1f} tok/s" if generate is not None else UNTESTED,
        f"{context:,} tokens" if context else UNTESTED,
        row.get("tool_call", UNTESTED),
        row.get("json_answer", UNTESTED),
    ]


def _source(row: dict[str, Any]) -> str:
    if not row.get("evidence"):
        return ""
    version = row.get("version")
    return _link(row["evidence"]) + (f", {version}" if version else "")


def _quality_cells(entry: dict[str, Any]) -> list[str]:
    commit = entry["commit"]
    verdict = "passes" if entry["passes"] else "fails"
    return [
        entry["model"],
        entry["precision"],
        entry["machine"],
        entry["reference"],
        str(entry["prompts"]),
        f"{entry['mean_kl_nats']:.4f} ({entry['max_kl_nats']:.4f})",
        f"{entry['top1_agreement']:.0%}",
        f"{entry['threshold_nats']} nats: {verdict}",
        _link(entry["evidence"]) + (f", @ {commit}" if commit else ""),
    ]


def render(rows: list[dict[str, Any]], quality: list[dict[str, Any]] | None = None) -> str:
    """The Markdown page."""
    lines = [
        "# Capabilities",
        "",
        "<!-- Generated by tools/generate_capabilities.py from docs/capabilities.toml. -->",
        "<!-- Do not edit: the drift test fails. -->",
        "",
        _INTRO,
        "",
        "| " + " | ".join(_HEADER) + " |",
        "|" + " --- |" * len(_HEADER),
    ]
    for row in rows:
        status = row["status"].replace("-", " ")
        if row["status"] == "does-not-run":
            status += f": {row['reason']}"
        cells = [row["model"], row["precision"], row["machine"], status, *_cells(row), _source(row)]
        lines.append("| " + " | ".join(cells) + " |")
    if quality:
        lines += [
            "",
            "## Quantized against 16 bit",
            "",
            _QUALITY_INTRO,
            "",
            "| " + " | ".join(_QUALITY_HEADER) + " |",
            "|" + " --- |" * len(_QUALITY_HEADER),
        ]
        lines += ["| " + " | ".join(_quality_cells(entry)) + " |" for entry in quality]
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write docs/CAPABILITIES.md.")
    parser.add_argument("--check", action="store_true", help="exit 1 when the file differs")
    args = parser.parse_args(argv)
    page = render(load(), load_quality())
    if args.check:
        current = TARGET.read_text(encoding="utf-8") if TARGET.exists() else ""
        if current != page:
            print(f"{TARGET} is not what the generator writes; run it", file=sys.stderr)
            return 1
        return 0
    TARGET.write_text(page, encoding="utf-8", newline="\n")
    print(f"wrote {TARGET}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
