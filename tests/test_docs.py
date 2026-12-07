"""The public documentation: the generated table, its source, links, and the commands it names."""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any

import pytest

from ayaka.entrypoints.cli.command import _parser  # pyright: ignore[reportPrivateUsage]

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[1]
PAGES = sorted([ROOT / "README.md", ROOT / "CHANGELOG.md", *(ROOT / "docs").glob("*.md")])
PUBLIC = ("INSTALL.md", "TROUBLESHOOTING.md", "CAPABILITIES.md", "SAFETY.md", "AI_SETUP.md")
_PR = "https://github.com/gityuko-hb/ayaka/pull/105"
_BRANCH_FILE = "https://github.com/gityuko-hb/ayaka/blob/main/benchmarks/results/x.json"


def _generator() -> Any:
    spec = importlib.util.spec_from_file_location(
        "generate_capabilities", ROOT / "tools" / "generate_capabilities.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["generate_capabilities"] = module
    spec.loader.exec_module(module)
    return module


generator = _generator()


def _wire_generator() -> Any:
    spec = importlib.util.spec_from_file_location(
        "generate_wire_reference", ROOT / "tools" / "generate_wire_reference.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["generate_wire_reference"] = module
    spec.loader.exec_module(module)
    return module


class TestWireReference:
    def test_the_request_field_section_is_the_policy_table(self) -> None:
        wire = _wire_generator()
        page = (ROOT / "docs" / "AI_REFERENCE.md").read_text(encoding="utf-8")
        assert wire.render(page) == page, (
            "the request-field section of docs/AI_REFERENCE.md and the wire policy table differ: "
            "run uv run python tools/generate_wire_reference.py"
        )


class TestCapabilities:
    def test_the_page_is_what_the_generator_writes(self) -> None:
        page = (ROOT / "docs" / "CAPABILITIES.md").read_text(encoding="utf-8")

        assert page == generator.render(generator.load(), generator.load_quality()), (
            "docs/CAPABILITIES.md was edited by hand or its source changed: "
            "run uv run python tools/generate_capabilities.py"
        )

    def test_every_number_names_its_evidence_and_version(self) -> None:
        for row in generator.load():
            line = next(
                x
                for x in generator.render([row]).splitlines()
                if x.startswith(f"| {row['model']} | {row['precision']} |")
            )
            if row["status"] == "runs":
                assert f"({row['evidence']})" in line
                assert "ayaka " in line
            else:
                assert not re.search(r"\d tok/s", line)

    @pytest.mark.parametrize(
        ("row", "message"),
        [
            ({"status": "runs"}, "needs the evidence"),
            ({"status": "untested", "evidence": _PR}, "untested row has no evidence"),
            ({"status": "untested", "context_tokens": 9}, "untested row has no evidence"),
            ({"status": "does-not-run", "evidence": _PR}, "needs its reason"),
            ({"status": "supported"}, "status must be one of"),
            ({"status": "untested", "speed": 9}, "unknown keys"),
            ({"status": "runs", "evidence": "benchmarks/results/x.json"}, "evidence must link"),
            ({"status": "runs", "evidence": _BRANCH_FILE}, "evidence must link"),
            ({"status": "runs", "evidence": _PR}, "needs the version"),
            ({"status": "runs", "evidence": _PR, "version": "v", "tool_call": "ok"}, "must be one"),
            (
                {"status": "runs", "evidence": _PR, "version": "v", "context_tokens": "9"},
                "wrong type",
            ),
        ],
    )
    def test_the_source_refuses_rows_that_break_its_rules(
        self, tmp_path: Path, row: dict[str, Any], message: str
    ) -> None:
        fields = {"model": "m", "precision": "fp16", "machine": "x", **row}
        body = "\n".join(f"{key} = {json.dumps(value)}" for key, value in fields.items())
        source = tmp_path / "capabilities.toml"
        source.write_text(f"version = 1\n\n[[row]]\n{body}\n", encoding="utf-8")

        with pytest.raises(ValueError, match=message):
            generator.load(source)

    def test_a_pull_request_shows_as_its_number(self) -> None:
        row = {"model": "m", "precision": "p", "machine": "x", "status": "runs"}

        page = generator.render([{**row, "evidence": _PR, "version": "ayaka 0.1.0"}])

        assert f"[#105]({_PR}), ayaka 0.1.0" in page

    def test_a_quality_entry_shows_its_kl_and_its_evidence(self) -> None:
        for entry in generator.load_quality():
            page = generator.render([], [entry])

            assert f"({entry['evidence']})" in page
            assert " nats: " in page

    @pytest.mark.parametrize(
        ("entry", "message"),
        [
            ({"reference": None}, "reference is required"),
            ({"speed": "9"}, "unknown keys"),
            ({"evidence": "benchmarks/results/quant-kl.json"}, "evidence must link"),
            ({"prompts": "32"}, "wrong type"),
            ({"passes": 1}, "wrong type"),
        ],
    )
    def test_the_source_refuses_quality_entries_that_break_its_rules(
        self, tmp_path: Path, entry: dict[str, Any], message: str
    ) -> None:
        fields: dict[str, Any] = {
            "model": "m",
            "precision": "fp8",
            "machine": "x",
            "reference": "r",
            "evidence": _PR,
            "commit": "abc1234",
            "prompts": 32,
            "mean_kl_nats": 0.01,
            "max_kl_nats": 0.02,
            "top1_agreement": 1.0,
            "threshold_nats": 0.05,
            "passes": True,
            **entry,
        }
        body = "\n".join(
            f"{key} = {json.dumps(value)}" for key, value in fields.items() if value is not None
        )
        row = 'model = "m"\nprecision = "fp16"\nmachine = "x"\nstatus = "untested"'
        source = tmp_path / "capabilities.toml"
        source.write_text(f"version = 1\n\n[[row]]\n{row}\n\n[[quality]]\n{body}\n", "utf-8")

        with pytest.raises(ValueError, match=message):
            generator.load_quality(source)


def _links(page: Path) -> list[str]:
    text = page.read_text(encoding="utf-8")
    return [target for target in re.findall(r"\]\(([^)\s]+)\)", text) if "://" not in target]


class TestPages:
    @pytest.mark.parametrize("name", PUBLIC)
    def test_the_public_pages_exist(self, name: str) -> None:
        assert (ROOT / "docs" / name).is_file()

    @pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
    def test_every_relative_link_resolves(self, page: Path) -> None:
        for target in _links(page):
            path = target.split("#", 1)[0]
            if path:
                assert (page.parent / path).exists(), f"{page.name} links to missing {target}"


def _options(parser: argparse.ArgumentParser) -> dict[str, set[str]]:
    commands: dict[str, set[str]] = {}
    for action in parser._actions:  # pyright: ignore[reportPrivateUsage]
        if isinstance(action, argparse._SubParsersAction):  # pyright: ignore[reportPrivateUsage]
            for name, sub in action.choices.items():  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]
                flags = {
                    option
                    for item in sub._actions  # pyright: ignore[reportPrivateUsage, reportUnknownMemberType, reportUnknownVariableType]
                    for option in item.option_strings  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
                }
                commands[str(name)] = {str(flag) for flag in flags}  # pyright: ignore[reportUnknownArgumentType]
    return commands


def _ayaka_commands(page: Path) -> list[tuple[str, list[str]]]:
    """Every ``ayaka COMMAND --flag ...`` in a page's code: the command and its flags."""
    text = page.read_text(encoding="utf-8").replace("\\\n", " ")
    found: list[tuple[str, list[str]]] = []
    for code in re.findall(r"```[a-z]*\n(.*?)```|`([^`\n]+)`", text, flags=re.DOTALL):
        for line in "".join(code).splitlines():
            for match in re.finditer(r"\bayaka ([a-z][a-z0-9-]*)((?: +[^ |;&]+)*)", line):
                flags = re.findall(r"(?<![\w-])(--[a-z][a-z0-9-]*)", match.group(2))
                found.append((match.group(1), flags))
    return found


class TestCommandsExist:
    @pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
    def test_every_command_and_flag_a_page_names_exists(self, page: Path) -> None:
        options = _options(_parser())
        for command, flags in _ayaka_commands(page):
            if command in ("info", "config") and not flags:
                continue
            assert command in options, f"{page.name} names ayaka {command}, which does not exist"
            missing = [flag for flag in flags if flag not in options[command]]
            assert not missing, f"{page.name}: ayaka {command} has no {missing}"
