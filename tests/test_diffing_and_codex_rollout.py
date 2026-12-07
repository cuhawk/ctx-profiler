"""Regression budget and Codex CLI rollout coverage."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from subprocess import run

import pytest

from ctx_profiler.attribution import analyze_session
from ctx_profiler.cli import main
from ctx_profiler.diffing import diff_sessions
from ctx_profiler.mcp_server import handle_mcp_request
from ctx_profiler.models import CATEGORIES
from ctx_profiler.parsers import parse_session_file

ROLLOUT_EXAMPLE = Path(__file__).parents[1] / "fixtures" / "codex_cli_rollout.jsonl.example"


def write_jsonl(path: Path, records: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")
    return path


def write_session(path: Path, output: str) -> Path:
    return write_jsonl(
        path,
        [
            {"type": "user", "message": {"role": "user", "content": "Run the tests."}},
            {"type": "assistant", "message": {"role": "assistant", "content": [
                {"type": "tool_use", "id": "test-run", "name": "Bash", "input": {"command": "pytest"}},
            ]}},
            {"type": "user", "message": {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "test-run", "content": output},
            ]}},
            {"type": "assistant", "message": {"role": "assistant", "content": "Done."}},
        ],
    )


@pytest.fixture
def logs(tmp_path: Path) -> tuple[Path, Path]:
    baseline = write_session(tmp_path / "baseline" / "session.jsonl", "Tests passed.")
    candidate = write_session(tmp_path / "candidate" / "nested" / "session.jsonl", "Verbose test output.\n" * 100)
    return baseline, candidate


def test_directory_diff_uses_corpus_totals_and_ranks_waste(logs: tuple[Path, Path]) -> None:
    baseline, candidate = logs
    write_session(baseline.parent / "second.jsonl", "Tests passed.")
    report = diff_sessions(baseline.parent, candidate.parents[1], tool_bloat_threshold=20)

    assert report["baseline"]["sessions"] == 2
    assert report["candidate"]["sessions"] == 1
    assert report["delta"]["sessions"] == -1
    delta = report["delta"]
    assert delta["total_tokens"] > 0
    assert delta["wasted_tokens"] > 0
    assert delta["waste_pct"] > 0
    assert delta["estimated_cost_usd"] > 0
    assert tuple(delta["category_tokens"]) == CATEGORIES
    assert sum(delta["category_tokens"].values()) == delta["total_tokens"]
    assert report["top_regressed_categories"] == [
        {"category": "tool_output_bloat", "delta_tokens": delta["wasted_tokens"]},
    ]
    assert report["top_improved_categories"] == []
    assert report["budget"]["passed"]


def test_improvement_passes_strict_gate(logs: tuple[Path, Path]) -> None:
    baseline, candidate = logs
    report = diff_sessions(candidate, baseline, tool_bloat_threshold=20, fail_on_regression=True)
    assert report["delta"]["wasted_tokens"] < 0
    assert report["delta"]["waste_pct"] < 0
    assert report["delta"]["estimated_cost_usd"] < 0
    assert report["top_regressed_categories"] == []
    assert report["top_improved_categories"][0]["category"] == "tool_output_bloat"
    assert report["regression_metrics"] == []
    assert report["budget"]["passed"]


@pytest.mark.parametrize(
    ("flags", "gate"),
    [
        ([], None),
        (["--max-waste-pct", "0"], "max_waste_pct"),
        (["--max-waste-delta-pct", "0"], "max_waste_delta_pct"),
        (["--max-cost-delta-usd", "0"], "max_cost_delta_usd"),
        (["--fail-on-regression"], "fail_on_regression"),
    ],
)
def test_cli_emits_clean_json_and_sets_exit_code(
    logs: tuple[Path, Path], capsys: pytest.CaptureFixture[str], flags: list[str], gate: str | None,
) -> None:
    assert main(["diff", *(str(path) for path in logs), "--format", "json", "--tool-bloat-threshold", "20", *flags]) == (
        2 if gate else 0
    )
    captured = capsys.readouterr()
    assert captured.err == ""
    budget = json.loads(captured.out)["budget"]
    assert budget["passed"] is (gate is None)
    assert [breach["gate"] for breach in budget["breaches"]] == ([gate] if gate else [])


def test_cli_writes_markdown_even_when_budget_fails(logs: tuple[Path, Path], tmp_path: Path) -> None:
    output = tmp_path / "reports" / "diff.md"
    result = run(
        [sys.executable, "-m", "ctx_profiler", "diff", *(str(path) for path in logs), "--out", str(output),
         "--tool-bloat-threshold", "20", "--fail-on-regression"],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 2
    assert result.stdout == result.stderr == ""
    markdown = output.read_text(encoding="utf-8")
    assert markdown.startswith("# Context regression diff\n")
    assert "| Waste rate |" in markdown and " pp |" in markdown
    assert "| tool_output_bloat |" in markdown
    assert "## CI budget failed" in markdown


def test_equal_to_all_budgets_passes(logs: tuple[Path, Path]) -> None:
    report = diff_sessions(*logs, tool_bloat_threshold=20)
    limited = diff_sessions(
        *logs,
        tool_bloat_threshold=20,
        max_waste_pct=report["candidate"]["waste_pct"],
        max_waste_delta_pct=report["delta"]["waste_pct"],
        max_cost_delta_usd=report["delta"]["estimated_cost_usd"],
    )
    assert limited["budget"]["passed"]
    assert diff_sessions(logs[0], logs[0], fail_on_regression=True)["budget"]["passed"]


@pytest.mark.parametrize(("flag", "value"), [("--max-waste-pct", "101"), ("--max-cost-delta-usd", "nan")])
def test_cli_rejects_invalid_budgets(
    logs: tuple[Path, Path], capsys: pytest.CaptureFixture[str], flag: str, value: str,
) -> None:
    assert main(["diff", *(str(path) for path in logs), flag, value]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert flag[2:].replace("-", "_") in captured.err


def test_mcp_diff_matches_python_report(logs: tuple[Path, Path]) -> None:
    options = {"tool_bloat_threshold": 20, "max_waste_delta_pct": 1.0}
    response = handle_mcp_request(
        {
            "jsonrpc": "2.0",
            "id": 42,
            "method": "tools/call",
            "params": {
                "name": "diff_sessions",
                "arguments": {"baseline": str(logs[0]), "candidate": str(logs[1]), **options},
            },
        }
    )
    assert response is not None and response["id"] == 42
    result = response["result"]
    assert result["isError"] is False
    assert result["structuredContent"] == diff_sessions(*logs, **options)
    assert result["structuredContent"]["budget"]["passed"] is False
    assert json.loads(result["content"][1]["text"]) == result["structuredContent"]


def test_codex_rollout_reconciles_usage_and_matches_tool_outputs(tmp_path: Path) -> None:
    path = tmp_path / "rollout-2026-01-14T10-00-00.jsonl"
    path.write_bytes(ROLLOUT_EXAMPLE.read_bytes())
    session = parse_session_file(path)
    assert session.agent_format == "codex"
    assert session.model_hint == "gpt-5"
    first, second, third = session.turns
    assert [block.text for block in first.user_blocks] == ["Inspect sample.py."]
    assert [block.text for block in first.assistant_blocks if block.kind == "thinking"] == ["Read the sample first."]
    assert [block.tool_call_id for block in second.user_blocks] == ["call_read_1"]
    assert second.user_blocks[0].file_path == "/workspace/example/sample.py"
    assert second.user_blocks[0].is_file_read
    assert [(block.tool_name, block.tool_call_id) for block in third.user_blocks] == [
        ("format_preview", "call_preview"), ("exec_command", "call_read_2"),
    ]
    assert third.user_blocks[0].text == "Preview ready."

    report = analyze_session(session, model="gpt-5")
    assert report.usage_source == "api_usage"
    assert [turn.total_tokens for turn in report.per_turn] == [120, 185, 210]
    assert report.total_input_tokens == 460
    assert report.cached_input_tokens == 230
    assert report.total_output_tokens == 55
    assert report.total_session_tokens == 515
    assert report.category_tokens["file_rereads"] > 0
    assert report.category_tokens["reasoning_think_replay"] > 0
    report.verify_invariant()


def test_codex_cumulative_counts_and_unbilled_tail(tmp_path: Path) -> None:
    records = [json.loads(line) for line in ROLLOUT_EXAMPLE.read_text(encoding="utf-8").splitlines()]
    for record in records:
        payload = record["payload"]
        if payload.get("type") == "token_count" and payload["info"]:
            del payload["info"]["last_token_usage"]
    records.append({"type": "event_msg", "payload": {"type": "user_message", "message": "Queued prompt."}})
    report = analyze_session(parse_session_file(write_jsonl(tmp_path / "rollout.jsonl", records)))
    assert report.usage_source == "api_usage"
    assert [turn.total_tokens for turn in report.per_turn] == [120, 185, 210]


def test_codex_durable_usage_is_not_double_counted_with_ui_events(tmp_path: Path) -> None:
    records = []
    for line in ROLLOUT_EXAMPLE.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        info = record["payload"].get("info")
        if info and (not records or records[-1]["payload"].get("info") != info):
            records.append({
                "type": "token_usage_record",
                "payload": {"usage": info["last_token_usage"], "thread_token_usage": info["total_token_usage"]},
            })
        records.append(record)
    report = analyze_session(parse_session_file(write_jsonl(tmp_path / "rollout.jsonl", records)))
    assert report.usage_source == "api_usage"
    assert [turn.total_tokens for turn in report.per_turn] == [120, 185, 210]

def test_codex_patch_invalidates_an_unchanged_file_read(tmp_path: Path) -> None:
    def item(kind: str, **payload: object) -> dict:
        return {"type": "response_item", "payload": {"type": kind, **payload}}

    records = [
        {"type": "session_meta", "payload": {"cwd": "/workspace/example"}},
        item("function_call", name="exec_command", call_id="before", arguments={"cmd": "cat sample.py"}),
        item("function_call_output", call_id="before", output="value = 42"),
        item("custom_tool_call", name="apply_patch", call_id="patch",
             input="*** Begin Patch\n*** Update File: sample.py\n@@\n-value = 42\n+value = 43\n*** End Patch"),
        item("custom_tool_call_output", call_id="patch", output={"content": [{"type": "input_text", "text": "OK"}]}),
        item("function_call", name="exec_command", call_id="after", arguments={"cmd": "cat sample.py"}),
        item("function_call_output", call_id="after", output="value = 43"),
    ]
    session = parse_session_file(write_jsonl(tmp_path / "rollout.jsonl", records))
    patch = session.turns[1].assistant_blocks[0]
    assert patch.is_file_write
    assert patch.file_path == "/workspace/example/sample.py"
    assert session.turns[2].user_blocks[0].text == "OK"
    assert analyze_session(session).category_tokens["file_rereads"] == 0
