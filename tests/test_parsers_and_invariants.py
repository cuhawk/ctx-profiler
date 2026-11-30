"""Tests for multi-agent parsers, golden MECE invariant, and edge cases."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ctx_profiler.attribution import analyze_path, analyze_session, apportion_exact
from ctx_profiler.models import CATEGORIES, WASTE_CATEGORIES
from ctx_profiler.parsers import (
    detect_agent_format,
    discover_log_files,
    normalize_file_path,
    parse_session_file,
)
from ctx_profiler.tokenizer import count_tokens, truncate_text_to_tokens

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES_DIR = REPO_ROOT / "fixtures"

EXPECTED_FIXTURES = {
    "01_claude_code_fastapi_debug.jsonl": "claude-code",
    "02_codex_ts_refactor.jsonl": "codex",
    "03_cline_multi_file_search_edit.json": "cline",
    "04_claude_code_mcp_heavy_workspace.jsonl": "claude-code",
    "05_openclaw_qwen_think_loop.jsonl": "openclaw",
    "06_openai_trace_monorepo_migration.jsonl": "openai",
}


@pytest.mark.parametrize("filename,expected_fmt", list(EXPECTED_FIXTURES.items()))
def test_auto_detect_and_golden_invariant_per_fixture(filename: str, expected_fmt: str) -> None:
    path = FIXTURES_DIR / filename
    assert path.exists(), f"Missing fixture: {path}"
    assert detect_agent_format(path) == expected_fmt

    session = parse_session_file(path, agent="auto")
    assert session.agent_format == expected_fmt
    assert len(session.turns) >= 25

    report = analyze_session(session)
    report.verify_invariant()
    assert tuple(report.category_tokens.keys()) == CATEGORIES
    assert sum(report.category_tokens.values()) == report.total_session_tokens
    assert report.total_session_tokens > 0
    assert abs(sum(report.category_pct.values()) - 100.0) < 1e-6

    # Check exact waste ratio definition
    expected_waste = sum(report.category_tokens[c] for c in WASTE_CATEGORIES)
    assert report.waste_tokens == expected_waste
    assert abs(report.waste_ratio_pct - (100.0 * expected_waste / report.total_session_tokens)) < 1e-9

    # Check per-turn invariant on every single turn
    for turn_attr in report.per_turn:
        assert sum(turn_attr.categories.values()) == turn_attr.total_tokens
        assert turn_attr.input_tokens + turn_attr.output_tokens == turn_attr.total_tokens


def test_corpus_golden_invariant_across_all_fixtures() -> None:
    corpus = analyze_path(FIXTURES_DIR)
    corpus.verify_invariant()
    assert corpus.total_sessions == 6
    assert sum(corpus.category_tokens.values()) == corpus.total_session_tokens
    assert corpus.total_session_tokens == sum(s.total_session_tokens for s in corpus.sessions)


def test_fixture_specific_dominant_waste_signatures() -> None:
    f1 = analyze_session(parse_session_file(FIXTURES_DIR / "01_claude_code_fastapi_debug.jsonl"))
    assert f1.category_tokens["file_rereads"] > 500_000
    assert f1.category_tokens["tool_output_bloat"] > 100_000

    f4 = analyze_session(parse_session_file(FIXTURES_DIR / "04_claude_code_mcp_heavy_workspace.jsonl"))
    assert f4.unique_tools_defined >= 40
    assert f4.unique_tools_called <= 6
    assert f4.category_pct["system_and_tool_schemas"] > 25.0

    f5 = analyze_session(parse_session_file(FIXTURES_DIR / "05_openclaw_qwen_think_loop.jsonl"))
    assert f5.category_pct["reasoning_think_replay"] > 40.0


def test_normalize_file_path_variants() -> None:
    assert normalize_file_path("./app\\routes//orders.py") == "app/routes/orders.py"
    assert normalize_file_path("'src/index.ts'") == "src/index.ts"
    assert normalize_file_path("   ") is None
    assert normalize_file_path(None) is None


@pytest.mark.parametrize(
    "weights,target",
    [
        ({"file_rereads": 1, "tool_output_bloat": 1, "reasoning_think_replay": 1}, 10),
        ({"file_rereads": 333, "tool_output_bloat": 333, "history_replay": 334}, 1001),
        ({"useful_new_work": 7, "history_replay": 13}, 999999),
        ({}, 42),
        ({"useful_new_work": 100}, 0),
    ],
)
def test_apportion_exact_invariant(weights: dict[str, int], target: int) -> None:
    full_weights = {c: weights.get(c, 0) for c in CATEGORIES}
    apportioned = apportion_exact(full_weights, target)
    assert sum(apportioned.values()) == target
    assert all(v >= 0 for v in apportioned.values())


def test_empty_session_log_handles_zero_tokens_gracefully(tmp_path: Path) -> None:
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    session = parse_session_file(empty, agent="auto")
    report = analyze_session(session)
    report.verify_invariant()
    assert report.total_session_tokens == 0
    assert report.waste_ratio_pct == 0.0
    assert report.cost.total_cost_usd == 0.0


def test_edited_file_reread_is_not_counted_as_duplicate(tmp_path: Path) -> None:
    log_path = tmp_path / "edit_then_read.jsonl"
    body = "def hello():\n    return 'world'\n" * 40
    lines = [
        {"type": "user", "message": {"role": "user", "content": "Inspect app.py"}},
        {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "Read", "input": {"file_path": "app.py"}}]}},
        {"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": body}]}},
        {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "tool_use", "id": "t2", "name": "Edit", "input": {"file_path": "app.py", "old_string": "world", "new_string": "earth"}}]}},
        {"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t2", "content": "ok"}]}},
        {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "tool_use", "id": "t3", "name": "Read", "input": {"file_path": "app.py"}}]}},
        {"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t3", "content": body}]}},
        {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "Done."}]}},
    ]
    log_path.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")

    report = analyze_session(parse_session_file(log_path, agent="claude-code"))
    report.verify_invariant()
    assert report.category_tokens["file_rereads"] == 0


def test_unchanged_file_reread_via_shell_cat_is_detected(tmp_path: Path) -> None:
    log_path = tmp_path / "cat_reread.jsonl"
    body = "x = 1\ny = 2\n" * 120
    lines = [
        {"type": "user", "message": {"role": "user", "content": "Check main.py"}},
        {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "Read", "input": {"file_path": "./src/main.py"}}]}},
        {"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": body}]}},
        {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "tool_use", "id": "t2", "name": "Bash", "input": {"command": "cat src/main.py"}}]}},
        {"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t2", "content": body}]}},
        {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "Verified."}]}},
    ]
    log_path.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")

    report = analyze_session(parse_session_file(log_path, agent="claude-code"))
    report.verify_invariant()
    assert report.category_tokens["file_rereads"] > 0
    assert report.top_reread_files[0].path == "src/main.py"
    assert report.top_reread_files[0].duplicate_reads == 1


def test_compaction_boundary_resets_rolling_history(tmp_path: Path) -> None:
    log_path = tmp_path / "compact.jsonl"
    big_output = "ERROR line detail token payload\n" * 600
    lines = [
        {"type": "user", "message": {"role": "user", "content": "Run test"}},
        {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "tool_use", "id": "c1", "name": "Bash", "input": {"command": "pytest"}}]}},
        {"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": big_output}]}},
        {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "Compacting context."}]}},
        {"type": "summary", "summary": "Short summary of prior debugging."},
        {"type": "user", "message": {"role": "user", "content": "Continue."}},
        {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "All fixed."}]}},
    ]
    log_path.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")

    report = analyze_session(parse_session_file(log_path, agent="claude-code"))
    report.verify_invariant()
    # After compaction reset on turn 3, tool_output_bloat should not carry over
    assert report.per_turn[-1].categories["tool_output_bloat"] == 0


def test_openai_request_response_envelope_parser(tmp_path: Path) -> None:
    trace = tmp_path / "proxy_trace.jsonl"
    rec1 = {
        "request": {
            "model": "gpt-5",
            "messages": [
                {"role": "system", "content": "You are a coding assistant."},
                {"role": "user", "content": "List files"},
            ],
            "tools": [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}],
        },
        "response": {
            "choices": [{"message": {"role": "assistant", "content": "<think>Need to inspect</think>OK"}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 25},
        },
    }
    rec2 = {
        "request": {
            "model": "gpt-5",
            "messages": [
                {"role": "system", "content": "You are a coding assistant."},
                {"role": "user", "content": "List files"},
                {"role": "assistant", "content": "<think>Need to inspect</think>OK"},
                {"role": "user", "content": "Now summarize"},
            ],
        },
        "response": {
            "choices": [{"message": {"role": "assistant", "content": "Summary complete."}}],
            "usage": {"prompt_tokens": 165, "completion_tokens": 12, "prompt_tokens_details": {"cached_tokens": 100}},
        },
    }
    trace.write_text(json.dumps(rec1) + "\n" + json.dumps(rec2) + "\n", encoding="utf-8")
    assert detect_agent_format(trace) == "openai"
    report = analyze_session(parse_session_file(trace, agent="auto"))
    report.verify_invariant()
    assert report.total_session_tokens == 120 + 25 + 165 + 12
    assert report.category_tokens["reasoning_think_replay"] > 0


def test_invalid_jsonl_raises_value_error(tmp_path: Path) -> None:
    bad = tmp_path / "broken.jsonl"
    bad.write_text("{not valid json}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON"):
        parse_session_file(bad, agent="claude-code")


def test_discover_log_files_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        discover_log_files(tmp_path / "does_not_exist")


def test_truncate_text_to_tokens_respects_budget() -> None:
    long_text = "token_alpha beta_gamma 123456\n" * 800
    assert count_tokens(long_text) > 3000
    clipped = truncate_text_to_tokens(long_text, 2000)
    assert count_tokens(clipped) <= 2000
    assert "truncated" in clipped
