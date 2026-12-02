"""Gemini CLI and Antigravity transcript parsing and CLI coverage."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ctx_profiler.attribution import analyze_session
from ctx_profiler.cli import main as cli_main
from ctx_profiler.parsers import SUPPORTED_AGENTS, detect_agent_format, parse_session_file

SAMPLE = Path(__file__).parent / "fixtures" / "gemini_cli_session.json"


def _write_jsonl(path: Path, records: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")
    return path


def test_saved_gemini_cli_json_detects_and_accounts_for_every_reported_token() -> None:
    assert "gemini-cli" in SUPPORTED_AGENTS
    assert detect_agent_format(SAMPLE) == "gemini-cli"
    session = parse_session_file(SAMPLE)
    assert session.agent_format == "gemini-cli"
    assert session.session_id == "gemini-example"
    assert session.model_hint == "gemini-2.5-pro"
    assert len(session.turns) == 4

    first = session.turns[0]
    assert first.usage is not None
    assert first.usage.input_tokens == 70
    assert first.usage.cache_read_tokens == 30
    assert first.usage.output_tokens == 25
    assert any(block.kind == "thinking" for block in first.assistant_blocks)
    assert sum(block.kind == "tool_use" for block in first.assistant_blocks) == 1
    assert session.turns[1].user_blocks[0].file_path == "src/main.py"
    assert session.turns[1].user_blocks[0].is_file_read
    assert session.turns[3].user_blocks[0].is_file_write

    report = analyze_session(session)
    report.verify_invariant()
    assert report.usage_source == "api_usage"
    assert report.total_session_tokens == 752
    assert report.total_input_tokens == 690
    assert report.total_output_tokens == 62
    assert report.cached_input_tokens == 340
    assert report.category_tokens["file_rereads"] > 0
    assert report.top_reread_files[0].path == "src/main.py"
    assert report.top_reread_files[0].duplicate_reads == 1
    assert all(sum(turn.categories.values()) == turn.total_tokens for turn in report.per_turn)


def test_gemini_jsonl_patches_tool_results_and_usage(tmp_path: Path) -> None:
    path = _write_jsonl(
        tmp_path / "session-example.jsonl",
        [
            {"sessionId": "jsonl-session", "projectHash": "project"},
            {"id": "u1", "type": "user", "content": [{"text": "Read a.py"}]},
            {
                "id": "m1",
                "type": "gemini",
                "content": [{"functionCall": {"id": "t1", "name": "read_file", "args": {"path": "a.py"}}}],
                "toolCalls": [{"id": "t1", "name": "read_file", "args": {"path": "a.py"}}],
            },
            {"$patch": {"id": "m1", "toolCalls": [{"id": "t1", "result": [{"text": "a = 1"}]}]}},
            {"$patch": {"id": "m1", "tokens": {"input": 80, "cached": 20, "output": 9, "thoughts": 3, "tool": 4, "total": 96}}},
            {"id": "m2", "type": "gemini", "content": [{"text": "Done"}], "tokens": {"input": 95, "cached": 40, "output": 5}},
        ],
    )
    assert detect_agent_format(path) == "gemini-cli"
    session = parse_session_file(path)
    assert session.session_id == "jsonl-session"
    assert len(session.turns) == 2
    assert session.turns[1].user_blocks[0].text == "a = 1"
    assert session.turns[1].user_blocks[0].is_file_read
    report = analyze_session(session)
    report.verify_invariant()
    assert report.total_session_tokens == 80 + 9 + 3 + 4 + 95 + 5
    assert report.cached_input_tokens == 60


def test_antigravity_parts_usage_and_function_response(tmp_path: Path) -> None:
    path = _write_jsonl(
        tmp_path / "antigravity.jsonl",
        [
            {"role": "user", "parts": [{"text": "Inspect src/app.py"}]},
            {
                "role": "model",
                "parts": [
                    {"text": "Need source", "thought": True},
                    {"functionCall": {"name": "read_file", "args": {"path": "src/app.py"}}},
                ],
                "usageMetadata": {
                    "promptTokenCount": 120,
                    "candidatesTokenCount": 10,
                    "cachedContentTokenCount": 50,
                    "thoughtsTokenCount": 7,
                },
            },
            {"role": "user", "parts": [{"functionResponse": {"name": "read_file", "response": {"output": "x = 1"}}}]},
            {
                "role": "model",
                "parts": [{"text": "The file contains x = 1."}],
                "usageMetadata": {
                    "promptTokenCount": 170,
                    "candidatesTokenCount": 12,
                    "cachedContentTokenCount": 80,
                    "thoughtsTokenCount": 0,
                    "toolUsePromptTokenCount": 5,
                    "totalTokenCount": 187,
                },
            },
        ],
    )
    assert detect_agent_format(path) == "gemini-cli"
    session = parse_session_file(path)
    assert session.turns[1].user_blocks[0].file_path == "src/app.py"
    assert session.turns[1].user_blocks[0].text == "x = 1"
    report = analyze_session(session)
    report.verify_invariant()
    assert report.total_session_tokens == 120 + 10 + 7 + 170 + 12 + 5
    assert report.cached_input_tokens == 130
    assert report.usage_source == "api_usage"


def test_gemini_candidate_response_json_and_missing_usage(tmp_path: Path) -> None:
    path = tmp_path / "candidate.json"
    path.write_text(
        json.dumps(
            {
                "agent": "antigravity",
                "candidates": [{"content": {"role": "model", "parts": [{"text": "Hello"}]}}],
                "usageMetadata": {"promptTokenCount": 11, "candidatesTokenCount": 2},
            }
        ),
        encoding="utf-8",
    )
    session = parse_session_file(path)
    assert len(session.turns) == 1
    assert session.turns[0].usage is not None
    assert session.turns[0].usage.total_input_tokens == 11
    assert analyze_session(session).total_session_tokens == 13

    no_usage = tmp_path / "no_usage.jsonl"
    _write_jsonl(no_usage, [{"role": "user", "parts": [{"text": "Hi"}]}, {"role": "model", "parts": [{"text": "Hello"}]}])
    report = analyze_session(parse_session_file(no_usage))
    report.verify_invariant()
    assert report.usage_source == "estimated"
    assert report.total_session_tokens > 0


def test_nested_antigravity_response_envelopes_and_json_array(tmp_path: Path) -> None:
    path = tmp_path / "responses.jsonl"
    _write_jsonl(
        path,
        [
            {
                "request": {"contents": [{"role": "user", "parts": [{"text": "Read a.py"}]}]},
                "response": {
                    "modelVersion": "gemini-test",
                    "candidates": [{"content": {"role": "model", "parts": [{"functionCall": {"id": "c1", "name": "read_file", "args": {"file_path": "a.py"}}}]}}],
                    "usageMetadata": {"promptTokenCount": 30, "candidatesTokenCount": 5, "cachedContentTokenCount": 10, "totalTokenCount": 35},
                },
            },
            {
                "request": {"contents": [{"role": "user", "parts": [{"functionResponse": {"id": "c1", "name": "read_file", "response": {"output": "a = 1"}}}]}]},
                "response": {
                    "candidates": [{"content": {"role": "model", "parts": [{"text": "Done"}]}}],
                    "usageMetadata": {"promptTokenCount": 40, "candidatesTokenCount": 4, "cachedContentTokenCount": 20, "totalTokenCount": 44},
                },
            },
        ],
    )
    assert detect_agent_format(path) == "gemini-cli"
    session = parse_session_file(path)
    assert session.model_hint == "gemini-test"
    assert session.turns[1].user_blocks[0].is_file_read
    report = analyze_session(session)
    report.verify_invariant()
    assert report.total_session_tokens == 79

    array_path = tmp_path / "messages.json"
    array_path.write_text(json.dumps([{"role": "user", "parts": [{"text": "Hi"}]}, {"role": "model", "parts": [{"text": "Hello"}]}]), encoding="utf-8")
    assert detect_agent_format(array_path) == "gemini-cli"
    assert parse_session_file(array_path).agent_format == "gemini-cli"


def test_gemini_file_write_resets_reread_detection(tmp_path: Path) -> None:
    records = [{"role": "user", "parts": [{"text": "Inspect and edit"}]}]
    for name, args, response in [
        ("read_file", {"path": "src/app.py"}, "a = 1"),
        ("write_file", {"path": "src/app.py", "content": "a = 2"}, "ok"),
        ("read_file", {"path": "src/app.py"}, "a = 2"),
    ]:
        records.append({"role": "model", "parts": [{"functionCall": {"name": name, "args": args}}]})
        records.append({"role": "user", "parts": [{"functionResponse": {"name": name, "response": {"output": response}}}]})
    records.append({"role": "model", "parts": [{"text": "Done"}]})
    path = _write_jsonl(tmp_path / "edit.jsonl", records)
    report = analyze_session(parse_session_file(path))
    report.verify_invariant()
    assert report.category_tokens["file_rereads"] == 0


@pytest.mark.parametrize("agent_args", [[], ["--agent", "gemini-cli"]])
def test_cli_analyze_gemini_json_and_mece(capsys: pytest.CaptureFixture[str], agent_args: list[str]) -> None:
    assert cli_main(["analyze", str(SAMPLE), "--format", "json", *agent_args]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["total_sessions"] == 1
    assert data["sessions"][0]["agent_format"] == "gemini-cli"
    assert data["total_session_tokens"] == 752
    assert sum(data["category_tokens"].values()) == data["total_session_tokens"]


def test_cli_simulate_gemini_json(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main(["simulate", str(SAMPLE), "--agent", "gemini-cli", "--format", "json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["session_count"] == 1
    assert data["baseline_tokens"] == 752
    assert len(data["policies"]) == 5
