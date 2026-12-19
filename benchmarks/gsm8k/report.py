"""Build the tables of #226 from run files; no number in them is typed by hand.

    uv run --no-sync python benchmarks/gsm8k/report.py runs R0.jsonl R1.jsonl ...
    uv run --no-sync python benchmarks/gsm8k/report.py pairs R0.jsonl R1.jsonl ...

``runs`` gives one row per file. ``pairs`` compares every two files question by question, with
Holm's correction over all the tests printed. Runs with different prompts or output limits are
refused. Runs on different machines, commits or concurrencies are compared, and the settings
that differ are named, because identical-run noise and a real change look the same otherwise.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import scoring
import stats


@dataclass(frozen=True, slots=True)
class Run:
    """One complete run file."""

    name: str
    sha256: str
    meta: dict[str, Any]
    answers: list[dict[str, Any]]
    summary: dict[str, Any]

    def labels(self, kind: str) -> list[bool]:
        """Whether each question counts, in test order; ``kind`` is ``strict`` or ``flexible``."""
        if kind == "flexible":
            return [bool(answer["flexible"]) for answer in self.answers]
        return [answer["status"] == "correct" for answer in self.answers]


def load_run(path: Path) -> Run:
    """Read and check a run file.

    Raises:
        ValueError: If the run is incomplete or its summary disagrees with its answers.
    """
    data = path.read_bytes()
    meta, *answers, summary = [json.loads(line) for line in data.splitlines()]
    if summary.get("type") != "summary" or meta.get("type") != "run":
        raise ValueError(f"{path} is not a complete run")
    if [answer["index"] for answer in answers] != list(range(summary["total"])):
        raise ValueError(f"{path} does not answer every question once, in order")
    counts = dict.fromkeys(scoring.STATUSES, 0)
    for answer in answers:
        counts[answer["status"]] += 1
    if counts != summary["statuses"]:
        raise ValueError(f"{path}: the summary disagrees with the answers")
    name = str(meta.get("name", path.stem))
    return Run(name, hashlib.sha256(data).hexdigest(), meta, answers, summary)


def _share(count: int, total: int) -> str:
    low, high = stats.wilson(count, total)
    return f"{count} ({100 * count / total:.2f}%, {100 * low:.2f}–{100 * high:.2f})"  # noqa: RUF001


def environment(run: Run) -> str:
    """One line: GPU, driver, CUDA, torch, commit."""
    where = run.meta["machine"]
    return (
        f"{where['gpu']}, driver {where['driver']}, CUDA {where['torch_cuda']}, "
        f"torch {where['torch']}, {where['os']}, commit {where['commit']}"
    )


def runs_table(runs: list[Run]) -> str:
    """A Markdown row per run."""
    lines = [
        "| Run | c | Strict | Flexible | Invalid / truncated / errors / unexpected "
        "| Tokens / seconds | tok/s |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for run in runs:
        s, total = run.summary, run.summary["total"]
        c = s["statuses"]
        tokens, seconds = s["output_tokens"], s["seconds"]
        lines.append(
            f"| {run.name} | {run.meta['concurrency']} | {_share(c['correct'], total)} "
            f"| {_share(s['flexible_correct'], total)} | {c['invalid_format']} / {c['truncated']} "
            f"/ {c['request_error']} / {c['unexpected_finish']} "
            f"| {tokens} / {seconds:.2f} | {tokens / seconds:.2f} |"
        )
    return "\n".join(lines)


def differences(a: Run, b: Run) -> list[str]:
    """The settings that differ between two runs."""
    found: list[str] = []
    for key in ("engine", "command", "concurrency", "cuda_kernels_sha256"):
        if a.meta.get(key) != b.meta.get(key):
            found.append(key)
    for key in ("gpu", "driver", "torch", "torch_cuda", "commit"):
        if a.meta.get("machine", {}).get(key) != b.meta.get("machine", {}).get(key):
            found.append(key)
    return found


def divergence(a: Run, b: Run) -> dict[str, Any]:
    """Different texts and finish reasons, and where the tokens first differ."""
    positions: list[int] = []
    have_ids = True
    for x, y in zip(a.answers, b.answers, strict=True):
        if "token_ids" not in x or "token_ids" not in y:
            have_ids = False
            break
        at = stats.first_divergence(x["token_ids"], y["token_ids"])
        if at is not None:
            positions.append(at)
    pairs = list(zip(a.answers, b.answers, strict=True))
    return {
        "texts": sum(x.get("text") != y.get("text") for x, y in pairs),
        "finishes": sum(x.get("finish") != y.get("finish") for x, y in pairs),
        "positions": sorted(positions) if have_ids else None,
    }


def pairs_table(runs: list[Run]) -> str:
    """Every pair of runs: wins, losses, the interval, the exact test and first divergence."""
    for key in ("prompts_sha256", "max_tokens", "limit"):
        if len({run.meta[key] for run in runs}) != 1:
            raise ValueError(f"the runs differ in {key} and cannot be paired")
    rows: list[tuple[Run, Run, str, stats.Paired]] = []
    for a, b in itertools.combinations(runs, 2):
        for kind in ("strict", "flexible"):
            rows.append((a, b, kind, stats.paired(a.labels(kind), b.labels(kind))))
    adjusted = stats.holm([row[3].p_value for row in rows])
    lines = [
        f"Paired A − B. {len(rows)} exact sign tests, Holm-adjusted together. Bootstrap seed "  # noqa: RUF001
        f"{stats.BOOTSTRAP_SEED}, {stats.BOOTSTRAP_RESAMPLES} resamples. MDE at 80% power.",
        "",
        "| A vs B | Score | Wins / losses | Difference, pp [95% CI] | p | Holm p | MDE, pp |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for (a, b, kind, r), p in zip(rows, adjusted, strict=True):
        lines.append(
            f"| {a.name} vs {b.name} | {kind} | {r.wins} / {r.losses} | {100 * r.difference:+.2f} "
            f"[{100 * r.low:+.2f}, {100 * r.high:+.2f}] | {r.p_value:.4f} | {p:.4f} "
            f"| {100 * r.detectable:.2f} |"
        )
    lines += [
        "",
        "| A vs B | Different texts | Finish reasons | Different tokens "
        "| First difference p5 / p25 / p50 / p75 / p95 | Settings that differ |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for a, b in itertools.combinations(runs, 2):
        d = divergence(a, b)
        positions = d["positions"]
        spread = "—"
        if positions:
            spread = " / ".join(
                str(positions[round(q * (len(positions) - 1))])
                for q in (0.05, 0.25, 0.5, 0.75, 0.95)
            )
        lines.append(
            f"| {a.name} vs {b.name} | {d['texts']} | {d['finishes']} "
            f"| {'—' if positions is None else len(positions)} | {spread} "
            f"| {', '.join(differences(a, b)) or 'none'} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tables of #226 from run files.")
    parser.add_argument("table", choices=("runs", "pairs"))
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    runs = [load_run(path) for path in args.files]
    if args.table == "pairs":
        print(pairs_table(runs))
        return
    for line in dict.fromkeys(environment(run) for run in runs):
        print(line)
    print()
    print(runs_table(runs))
    print("\n```text")
    for run in runs:
        print(f"{run.sha256}  {run.name}.jsonl")
    print("```")


if __name__ == "__main__":
    main()
