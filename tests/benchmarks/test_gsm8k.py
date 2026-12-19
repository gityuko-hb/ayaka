"""``benchmarks/gsm8k``: the scorer, the statistics, the client and the report of #226.

``data/gsm8k_reference_answers.txt`` holds the text after ``####`` of every reference answer of the
pinned test split, so the 1,319 checks need no network. The integration test checks it against
the download.
"""

from __future__ import annotations

import importlib
import json
import sys
import threading
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator

_ROOT = Path(__file__).resolve().parents[2]


def _load(name: str) -> Any:
    folder = str(_ROOT / "benchmarks" / "gsm8k")
    sys.path.insert(0, folder)
    try:
        return importlib.import_module(name)
    finally:
        sys.path.remove(folder)


scoring = _load("scoring")
stats = _load("stats")
client = _load("client")
report = _load("report")

_ANSWERS = (
    (Path(__file__).parent / "data" / "gsm8k_reference_answers.txt")
    .read_text(encoding="utf-8")
    .splitlines()
)


@pytest.mark.unit
class TestScoring:
    def test_accepts_every_reference_answer(self) -> None:
        assert len(_ANSWERS) == scoring.DATASET_SIZE
        for written in _ANSWERS:
            expected = scoring.extract(f"work\n#### {written}")
            assert expected is not None
            assert scoring.classify(f"work\n#### {written}", "stop", expected) == "correct"
            assert scoring.flexible_correct(f"it is {written}.", "stop", expected)

    def test_rejects_every_wrong_control(self) -> None:
        for written in _ANSWERS:
            expected = Decimal(written.replace(",", ""))
            wrong = f"work\n#### {expected + 1}"
            assert scoring.classify(wrong, "stop", expected) == "incorrect"
            assert not scoring.flexible_correct(wrong, "stop", expected)

    @pytest.mark.parametrize(
        ("text", "finish", "status"),
        [
            ("work\n#### 1,200.00", "stop", "correct"),
            ("#### 1200", "length", "truncated"),
            ("#### 1200", "error", "unexpected_finish"),
            ("#### 12,00", "stop", "invalid_format"),
            ("1200", "stop", "invalid_format"),
            ("#### 1200 USD", "stop", "invalid_format"),
            ("#### -1200", "stop", "incorrect"),
        ],
    )
    def test_edge_cases_of_the_issue(self, text: str, finish: str, status: str) -> None:
        assert scoring.classify(text, finish, Decimal(1200)) == status

    def test_flexible_reads_what_strict_refuses(self) -> None:
        assert scoring.flexible_correct("#### $1,200", "stop", Decimal(1200))
        assert scoring.flexible_correct("5 + 7 = 12 dollars", "stop", Decimal(12))
        assert not scoring.flexible_correct("#### 1200", "length", Decimal(1200))
        assert scoring.extract_flexible("no digits") is None

    def test_refuses_another_dataset(self) -> None:
        with pytest.raises(ValueError, match="pinned revision"):
            scoring.parse_dataset(b'{"question": "q", "answer": "#### 1"}\n')


@pytest.mark.unit
class TestStats:
    def test_wilson_matches_the_published_interval(self) -> None:
        # The pilot of #226: 3 of 20 gives 5.24% to 36.04%.
        low, high = stats.wilson(3, 20)
        assert (round(100 * low, 2), round(100 * high, 2)) == (5.24, 36.04)
        assert stats.wilson(0, 20)[0] == 0.0
        assert stats.wilson(20, 20)[1] == 1.0

    @pytest.mark.parametrize(
        ("wins", "losses", "expected"),
        [(0, 0, 1.0), (5, 0, 0.0625), (0, 5, 0.0625), (7, 18, 0.0433), (4, 4, 1.0)],
    )
    def test_sign_test_is_exact(self, wins: int, losses: int, expected: float) -> None:
        assert stats.sign_test(wins, losses) == pytest.approx(expected, abs=5e-5)

    def test_holm_is_monotone_and_keeps_the_order(self) -> None:
        assert stats.holm([0.04, 0.01, 0.03]) == pytest.approx([0.06, 0.03, 0.06])
        assert stats.holm([0.9, 0.8]) == [1.0, 1.0]

    def test_mde_shrinks_with_the_number_of_questions(self) -> None:
        assert 100 * stats.mde(98, 1319) == pytest.approx(2.10, abs=0.005)
        assert stats.mde(0, 10) == 0.0
        assert stats.mde(40, 4000) < stats.mde(10, 1000)

    def test_paired_counts_and_is_reproducible(self) -> None:
        a = [True] * 60 + [False] * 40
        b = [True] * 50 + [False] * 10 + [True] * 4 + [False] * 36
        result = stats.paired(a, b)
        assert (result.wins, result.losses, result.total) == (10, 4, 100)
        assert result.difference == pytest.approx(0.06)
        assert result.low < result.difference < result.high
        assert result == stats.paired(a, b)

    def test_first_divergence(self) -> None:
        assert stats.first_divergence([1, 2, 3], [1, 2, 3]) is None
        assert stats.first_divergence([1, 2, 3], [1, 9, 3]) == 1
        assert stats.first_divergence([1, 2], [1, 2, 3]) == 2


def _answer(text: str | None, finish: str = "stop") -> dict[str, Any]:
    return {
        "choices": [{"text": text, "finish_reason": finish}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 5},
    }


class _Server(BaseHTTPRequestHandler):
    """Answers every POST with the status and bytes the test put on the server."""

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002  # the base's name
        pass

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers["Content-Length"]))
        status, payload = self.server.reply  # type: ignore[attr-defined]  # set by the fixture
        self.send_response(status)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@pytest.fixture
def server() -> Iterator[Any]:
    with HTTPServer(("127.0.0.1", 0), _Server) as httpd:
        thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        yield httpd
        httpd.shutdown()
        thread.join()


@pytest.mark.unit
class TestClient:
    @pytest.mark.parametrize(
        ("status", "payload", "label"),
        [
            (200, json.dumps(_answer("#### 18")).encode(), "correct"),
            (200, json.dumps(_answer("#### 18", "length")).encode(), "truncated"),
            (200, json.dumps(_answer(None)).encode(), "invalid_format"),
            (500, b"broken", "request_error"),
            (200, b"not json", "request_error"),
            (200, b'{"choices": [], "usage": {}}', "request_error"),
        ],
    )
    def test_labels_the_six_synthetic_responses(
        self, server: Any, status: int, payload: bytes, label: str
    ) -> None:
        server.reply = (status, payload)
        row = {"index": 4, "expected": "18", "prompt_token_ids": [1, 2, 3]}
        record = client.solve("openai", server.server_address[1], "test", row, 64, 0.0)
        assert record["status"] == label
        assert record["index"] == 4
        assert record["flexible"] is (label == "correct")

    def test_another_prompt_length_is_an_error(self, server: Any) -> None:
        server.reply = (200, json.dumps(_answer("#### 18")).encode())
        row = {"index": 0, "expected": "18", "prompt_token_ids": [1, 2]}
        record = client.solve("openai", server.server_address[1], "test", row, 64, 0.0)
        assert record["status"] == "request_error"

    def test_sends_token_ids_under_each_servers_field(self) -> None:
        assert client.request_body("ayaka", "m", [1], 8)["prompt_token_ids"] == [1]
        assert client.request_body("openai", "m", [1], 8)["prompt"] == [1]


def _run_file(path: Path, texts: list[str], *, prompts: str = "p", complete: bool = True) -> Path:
    meta = {"type": "run", "name": path.stem, "prompts_sha256": prompts, "max_tokens": 64}
    lines: list[dict[str, Any]] = [meta | {"limit": len(texts), "concurrency": 1}]
    statuses = dict.fromkeys(scoring.STATUSES, 0)
    for index, text in enumerate(texts):
        status = scoring.classify(text, "stop", Decimal(18))
        statuses[status] += 1
        lines.append(
            {
                "type": "answer",
                "index": index,
                "status": status,
                "flexible": scoring.flexible_correct(text, "stop", Decimal(18)),
                "text": text,
                "finish": "stop",
                "token_ids": [ord(letter) for letter in text],
            }
        )
    if complete:
        flexible = sum(line["flexible"] for line in lines[1:])
        lines.append(
            {
                "type": "summary",
                "total": len(texts),
                "statuses": statuses,
                "flexible_correct": flexible,
                "output_tokens": 10,
                "seconds": 2.0,
            }
        )
    path.write_text("\n".join(json.dumps(line) for line in lines), encoding="utf-8")
    return path


@pytest.mark.unit
class TestReport:
    def test_tables_come_from_the_files(self, tmp_path: Path) -> None:
        a = report.load_run(_run_file(tmp_path / "a.jsonl", ["#### 18", "#### 18", "18"]))
        b = report.load_run(_run_file(tmp_path / "b.jsonl", ["#### 18", "#### 19", "18"]))
        assert "| a | 1 | 2 (66.67%" in report.runs_table([a, b])
        pairs = report.pairs_table([a, b])
        assert "| a vs b | strict | 1 / 0 | +33.33" in pairs
        # One text differs, at its last character.
        assert "| a vs b | 1 | 0 | 1 | 6 / 6 / 6 / 6 / 6 | none |" in pairs

    def test_refuses_an_incomplete_run(self, tmp_path: Path) -> None:
        path = _run_file(tmp_path / "a.jsonl", ["#### 18", "#### 18"], complete=False)
        with pytest.raises(ValueError, match="not a complete run"):
            report.load_run(path)

    def test_refuses_to_pair_different_prompts(self, tmp_path: Path) -> None:
        a = report.load_run(_run_file(tmp_path / "a.jsonl", ["#### 18"]))
        b = report.load_run(_run_file(tmp_path / "b.jsonl", ["#### 18"], prompts="q"))
        with pytest.raises(ValueError, match="prompts_sha256"):
            report.pairs_table([a, b])


@pytest.mark.integration
def test_the_reference_answers_are_the_pinned_dataset() -> None:
    problems = scoring.load_dataset()
    assert [Decimal(text.replace(",", "")) for text in _ANSWERS] == [p[1] for p in problems]
