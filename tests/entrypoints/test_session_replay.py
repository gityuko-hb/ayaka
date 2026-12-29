"""Unit tests for ``ayaka replay`` session recording replay and host-KV CLI flags."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from ayaka.configs.model_source import ModelSourceConfig
from ayaka.core.outputs import RequestOutput
from ayaka.core.params import SamplingParams
from ayaka.engine.recorder import SessionRecorder
from ayaka.entrypoints.cli._replay import replay_lines, replay_session
from ayaka.entrypoints.cli.command import _engine_config, _parser, main

torch: Any = pytest.importorskip("torch")

from ayaka.engine.llm import LLM  # noqa: E402
from tiny_model import (  # noqa: E402
    TinyCheckpoint,
    greedy_reference,
    prompt_ids,
    tiny_engine_config,
    tiny_tokenizer,
    write_tiny_gpt2,
)

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> TinyCheckpoint:
    return write_tiny_gpt2(tmp_path_factory.mktemp("session-replay"))


def _write_recorded_session(tmp_path: Path, checkpoint: TinyCheckpoint) -> Path:
    rec_dir = tmp_path / "rec"
    recorder = SessionRecorder(rec_dir, name="test-session.jsonl")
    cfg = tiny_engine_config(checkpoint.directory)
    with LLM.from_config(cfg, tokenizer=tiny_tokenizer(), recorder=recorder) as llm:
        tokens = tuple(prompt_ids("shared system header for replay verification"))
        llm.generate(tokens, SamplingParams(temperature=0.0, max_tokens=4))
        llm.generate(tokens, SamplingParams(temperature=0.0, max_tokens=4))
    return recorder.path


def test_host_kv_cli_flags_and_replay_parser_wire_config() -> None:
    parser = _parser()
    args = parser.parse_args(
        [
            "serve",
            "org/model",
            "--host-kv",
            "--ram-keep",
            "0.30",
            "--host-kv-max-mb",
            "512",
        ]
    )
    cfg = _engine_config(args)
    assert cfg.host_memory.enabled is True
    assert cfg.host_memory.ram_keep_fraction == pytest.approx(0.30)
    assert cfg.host_memory.max_host_kv_mb == 512

    default_args = parser.parse_args(["serve", "org/model"])
    default_cfg = _engine_config(default_args)
    assert default_cfg.host_memory.enabled is False

    replay_args = parser.parse_args(
        ["replay", "trace.jsonl", "--model", "org/model", "--host-kv", "--output", "json"]
    )
    assert replay_args.command == "replay"
    assert replay_args.output == "json"
    assert replay_args.host_kv is True


def test_replay_session_verifies_exact_token_parity_and_cache_hits(
    tmp_path: Path,
    checkpoint: TinyCheckpoint,
) -> None:
    session_path = _write_recorded_session(tmp_path, checkpoint)
    cfg = tiny_engine_config(checkpoint.directory)

    report = replay_session(
        session_path,
        cfg,
        engine_factory=lambda c: LLM.from_config(c, tokenizer=tiny_tokenizer()),
    )
    assert report.ok
    assert report.total_requests == 2
    assert report.parity_matched == 2
    assert report.parity_mismatched == 0
    assert report.items[1].cached_tokens > 0
    assert report.cache_hit_ratio > 0.0

    # Verify expected greedy oracle matches replayed tokens too.
    expected = greedy_reference(
        checkpoint.state,
        checkpoint.config,
        prompt_ids("shared system header for replay verification"),
        4,
    )
    assert list(report.items[0].actual_tokens) == expected

    lines = replay_lines(report)
    assert "parity: 2/2" in lines[1]
    assert "[MATCH]" in lines[2]


def test_replay_detects_parity_mismatch_and_returns_engine_exit_code(
    tmp_path: Path,
    checkpoint: TinyCheckpoint,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_path = _write_recorded_session(tmp_path, checkpoint)
    lines = session_path.read_text(encoding="utf-8").splitlines()
    second = json.loads(lines[2])
    second["request"]["outputs"][0]["token_ids"] = [0, 0, 0, 0]
    lines[2] = json.dumps(second)
    corrupted = tmp_path / "mismatch.jsonl"
    corrupted.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Stub LLM.from_config so CLI command uses the test tiny tokenizer cleanly.
    orig = LLM.from_config
    monkeypatch.setattr(
        LLM,
        "from_config",
        classmethod(lambda cls, c, **kw: orig(c, tokenizer=tiny_tokenizer())),
    )
    code = main(
        [
            "replay",
            str(corrupted),
            "--model",
            str(checkpoint.directory),
            "--output",
            "json",
        ]
    )
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert code != 0
    assert payload["ok"] is False
    assert payload["parity_matched"] == 1
    assert payload["parity_mismatched"] == 1
    assert isinstance(ModelSourceConfig("org/model").model, str)


def test_replay_restores_logit_bias_allowed_ids_and_checks_all_choices_and_reasons(
    tmp_path: Path,
    checkpoint: TinyCheckpoint,
) -> None:
    rec_dir = tmp_path / "rec-advanced"
    recorder = SessionRecorder(rec_dir, name="advanced.jsonl")
    cfg = tiny_engine_config(checkpoint.directory)
    prompt = tuple(prompt_ids("replay controls and choices"))
    with LLM.from_config(cfg, tokenizer=tiny_tokenizer(), recorder=recorder) as llm:
        out_bias = llm.generate(
            prompt,
            SamplingParams(temperature=0.0, max_tokens=3, logit_bias={65: 50.0}),
        )
        assert isinstance(out_bias, RequestOutput)
        assert out_bias.outputs[0].token_ids == (65, 65, 65)

        out_allowed = llm.generate(
            prompt,
            SamplingParams(temperature=0.0, max_tokens=3, allowed_token_ids=frozenset({66})),
        )
        assert isinstance(out_allowed, RequestOutput)
        assert out_allowed.outputs[0].token_ids == (66, 66, 66)

        out_n2 = llm.generate(
            prompt,
            SamplingParams(n=2, temperature=0.8, top_k=4, seed=1, max_tokens=3, ignore_eos=True),
        )
        assert isinstance(out_n2, RequestOutput)
        assert len(out_n2.outputs) == 2

    # Clean replay succeeds for logit_bias, allowed_token_ids, and n=2.
    report = replay_session(
        recorder.path,
        cfg,
        engine_factory=lambda c: LLM.from_config(c, tokenizer=tiny_tokenizer()),
    )
    assert report.ok
    assert report.total_requests == 3
    assert report.parity_matched == 3

    # Corrupt choice index=1 of the n=2 record -> replay must fail.
    raw_lines = recorder.path.read_text(encoding="utf-8").splitlines()
    bad_choice = list(raw_lines)
    n2_entry = json.loads(bad_choice[3])
    n2_entry["request"]["outputs"][1]["token_ids"] = [999, 999, 999]
    bad_choice[3] = json.dumps(n2_entry)
    bad_choice_path = tmp_path / "bad-choice1.jsonl"
    bad_choice_path.write_text("\n".join(bad_choice) + "\n", encoding="utf-8")
    bad_choice_report = replay_session(
        bad_choice_path,
        cfg,
        engine_factory=lambda c: LLM.from_config(c, tokenizer=tiny_tokenizer()),
    )
    assert not bad_choice_report.ok
    assert bad_choice_report.parity_mismatched == 1

    # Corrupt finish_reason -> replay must fail even when tokens still match.
    bad_reason = list(raw_lines)
    bias_entry = json.loads(bad_reason[1])
    bias_entry["request"]["outputs"][0]["finish_reason"] = "stop"
    bad_reason[1] = json.dumps(bias_entry)
    bad_reason_path = tmp_path / "bad-reason.jsonl"
    bad_reason_path.write_text("\n".join(bad_reason) + "\n", encoding="utf-8")
    bad_reason_report = replay_session(
        bad_reason_path,
        cfg,
        engine_factory=lambda c: LLM.from_config(c, tokenizer=tiny_tokenizer()),
    )
    assert not bad_reason_report.ok
    assert bad_reason_report.parity_mismatched == 1


@pytest.mark.parametrize("n", [2, 3])
@pytest.mark.parametrize("seed", [1, 7, 19])
def test_replay_matches_streaming_multi_choice_and_legacy_null_reasons(
    tmp_path: Path,
    checkpoint: TinyCheckpoint,
    n: int,
    seed: int,
) -> None:
    from ayaka.core.request import GenerateRequest
    from ayaka.core.types import RequestId
    from ayaka.engine.recorder import read_session

    rec_dir = tmp_path / f"rec-n{n}-s{seed}"
    recorder = SessionRecorder(rec_dir, name="stream-multi.jsonl")
    cfg = tiny_engine_config(checkpoint.directory)
    prompt = tuple(prompt_ids("streaming multi choice replay check"))
    req = GenerateRequest(
        request_id=RequestId(f"n{n}-s{seed}"),
        prompt=prompt,
        sampling=SamplingParams(
            n=n, temperature=0.8, top_k=4, seed=seed, max_tokens=5, ignore_eos=True
        ),
    )
    with LLM.from_config(cfg, tokenizer=tiny_tokenizer(), recorder=recorder) as llm:
        chunks = list(llm.stream(req))
        assert chunks[-1].finished is True

    [recorded] = read_session(recorder.path)
    assert len(recorded.outputs) == n
    assert [o["finish_reason"] for o in recorded.outputs] == ["length"] * n

    report = replay_session(
        recorder.path,
        cfg,
        engine_factory=lambda c: LLM.from_config(c, tokenizer=tiny_tokenizer()),
    )
    assert report.ok
    assert report.parity_matched == 1

    # Backward compatibility: legacy multi-choice recordings that only kept the last
    # fragment's finish_reason (e.g. [null, ..., "length"]) still match when tokens match,
    # while corrupting tokens or the recorded non-null reason still fails.
    raw_lines = recorder.path.read_text(encoding="utf-8").splitlines()
    legacy_entry = json.loads(raw_lines[1])
    for idx in range(n - 1):
        legacy_entry["request"]["outputs"][idx]["finish_reason"] = None
    legacy_path = tmp_path / f"legacy-n{n}-s{seed}.jsonl"
    legacy_path.write_text(
        "\n".join([raw_lines[0], json.dumps(legacy_entry)]) + "\n", encoding="utf-8"
    )
    legacy_report = replay_session(
        legacy_path,
        cfg,
        engine_factory=lambda c: LLM.from_config(c, tokenizer=tiny_tokenizer()),
    )
    assert legacy_report.ok

    corrupt_reason = json.loads(json.dumps(legacy_entry))
    corrupt_reason["request"]["outputs"][n - 1]["finish_reason"] = "stop"
    corrupt_reason_path = tmp_path / f"legacy-bad-reason-n{n}-s{seed}.jsonl"
    corrupt_reason_path.write_text(
        "\n".join([raw_lines[0], json.dumps(corrupt_reason)]) + "\n", encoding="utf-8"
    )
    assert not replay_session(
        corrupt_reason_path,
        cfg,
        engine_factory=lambda c: LLM.from_config(c, tokenizer=tiny_tokenizer()),
    ).ok
