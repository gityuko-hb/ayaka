"""Markdown tables and the default-on gates of #127 from ``speculative_sweep.py`` results.

For every arm of each JSON file: one row per prompt class with the ratio (median arm tok/s over
median plain tok/s), the worst and best pair, the noise band, the acceptance and the requests whose
ids differ from plain decoding of the same pair, per concurrency. Then the two gates, read off the
same numbers:

* #127's default-on rule: no class below ``1 - noise`` at one request; one class at least 1.10 with
  its worst pair above 1.0; and at the highest concurrency measured, no class below ``1 - noise``
  (#127 names concurrency 8; the run says which it had);
* the roadmap's lookup gate: at least 1.15 on ``code_edit`` at one request and at least 0.98 at
  concurrency 4 or more.

Usage::

    uv run python benchmarks/e2e/speculative_sweep_report.py results/sweep_*.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


def _cells(results: dict[str, Any]) -> dict[str, dict[int, dict[str, Any]]]:
    by_class: dict[str, dict[int, dict[str, Any]]] = {}
    for key, cell in results.items():
        prompt_class, _, conc = key.partition("/c")
        by_class.setdefault(prompt_class, {})[int(conc)] = cell
    return by_class


def _gates(by_class: dict[str, dict[int, dict[str, Any]]]) -> list[str]:
    concs = sorted({c for cells in by_class.values() for c in cells})
    low, high = concs[0], concs[-1]
    lines: list[str] = []
    below_one = [
        c for c, cells in by_class.items() if cells[low]["ratio"] < 1 - cells[low]["noise"]
    ]
    winners = [
        c
        for c, cells in by_class.items()
        if cells[low]["ratio"] >= 1.10 and cells[low]["worst_pair"] > 1.0
    ]
    below_high = [
        c for c, cells in by_class.items() if cells[high]["ratio"] < 1 - cells[high]["noise"]
    ]
    rule = not below_one and bool(winners) and not below_high
    lines.append(
        f"- #127 default-on rule (speed part): **{'met' if rule else 'not met'}**. "
        f"Classes below `1 - noise` at {low} request(s): {', '.join(below_one) or 'none'}; "
        f"classes at least 1.10 with the worst pair above 1.0: {', '.join(winners) or 'none'}; "
        f"classes below `1 - noise` at concurrency {high}: {', '.join(below_high) or 'none'}."
    )
    if "code_edit" in by_class:
        edit = by_class["code_edit"]
        busy = [c for c in concs if c >= 4]
        busy_ok = all(
            by_class[k][c]["ratio"] >= 0.98 for k in by_class for c in busy if c in by_class[k]
        )
        gate = edit[low]["ratio"] >= 1.15 and bool(busy) and busy_ok
        worst_busy = min(
            (by_class[k][c]["ratio"] for k in by_class for c in busy if c in by_class[k]),
            default=float("nan"),
        )
        lines.append(
            f"- Roadmap lookup gate (1.15x on code_edit at one request, 0.98x at concurrency 4+): "
            f"**{'met' if gate else 'not met'}** (code_edit at {low}: {edit[low]['ratio']:.3f}x; "
            f"lowest ratio at concurrency 4+: {worst_busy:.3f}x)."
        )
    return lines


def _cell(cell: dict[str, Any]) -> str:
    return (
        f"{cell['ratio']:.3f}x ({cell['worst_pair']:.3f}..{cell['best_pair']:.3f}, "
        f"±{cell['noise']:.3f}; {cell['median_plain_tok_per_sec']:.1f}→"
        f"{cell['median_arm_tok_per_sec']:.1f} tok/s; acc {cell['acceptance_rate']:.2f}; "
        f"diff {cell['requests_differing_from_plain']}/{cell['requests_compared']}"
        + (
            f"; answer {cell['median_plain_answer_tokens']:.0f} tok"
            if cell.get("median_plain_answer_tokens") is not None
            else ""
        )
        + ")"
    )


def report(path: Path) -> str:
    data = json.loads(path.read_text(encoding="utf-8"))
    machine = data["machine"]
    protocol = data["protocol"]
    out = [
        f"#### `{path.name}`: {data['model']}",
        "",
        f"{machine['gpu']} ({machine.get('vram_bytes', 0) / 2**30:.1f} GiB), driver "
        f"{machine['driver']}, CUDA {machine['torch_cuda']}, torch {machine['torch']}, "
        f"flashinfer {machine['flashinfer']}, {machine['os']}, commit `{machine['commit']}`. "
        f"{protocol['pairs']} alternating pairs of fresh engines, "
        f"{protocol['max_tokens']} greedy tokens, context {protocol['context_tokens']} tokens, "
        f"prefix cache {'on' if protocol['prefix_cache'] else 'off'}, "
        f"{'answers end at the end of turn' if protocol.get('stop_at_eos') else 'ignore_eos'}.",
        "",
    ]
    for arm, results in data["results"].items():
        by_class = _cells(results)
        concs = sorted({c for cells in by_class.values() for c in cells})
        out.append(f"Arm `{arm}`: `{json.dumps(data['arms'][arm], sort_keys=True)}`")
        out.append("")
        header = "| Class | " + " | ".join(f"c={c}" for c in concs) + " |"
        out += [header, "| --- |" + " ---: |" * len(concs)]
        for prompt_class, cells in by_class.items():
            row = [_cell(cells[c]) for c in concs]
            out.append(f"| {prompt_class} | " + " | ".join(row) + " |")
        out.append("")
        out += _gates(by_class)
        out.append("")
    return "\n".join(out)


def main() -> None:
    for name in sys.argv[1:]:
        print(report(Path(name)))


if __name__ == "__main__":
    main()
