"""Tests for the 5-policy compaction simulator, pricing catalog, and renderers."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pytest

from ctx_profiler.attribution import analyze_path
from ctx_profiler.pricing import MODEL_PRICING_CATALOG, resolve_pricing
from ctx_profiler.renderers import (
    render_analyze,
    render_simulate,
    render_simulate_csv,
)
from ctx_profiler.simulator import POLICIES, simulate_path

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES_DIR = REPO_ROOT / "fixtures"


def test_simulate_all_five_policies_on_corpus() -> None:
    sim = simulate_path(FIXTURES_DIR, model="claude-sonnet-4")
    assert sim.session_count == 6
    assert [p.policy for p in sim.policies] == [name for name, _ in POLICIES]

    by_name = {p.policy: p for p in sim.policies}
    for p in sim.policies:
        assert p.before_tokens == sim.baseline_tokens
        assert 0 <= p.after_tokens <= p.before_tokens
        assert p.tokens_saved == p.before_tokens - p.after_tokens
        assert 0.0 <= p.reduction_pct <= 100.0
        assert p.savings_per_100_sessions_usd >= 0.0

    # Each policy yields positive savings on the shipped multi-agent corpus
    assert by_name["dedup-rereads"].tokens_saved > 0
    assert by_name["cap-tool-output-2k"].tokens_saved > 0
    assert by_name["strip-think-replay"].tokens_saved > 0
    assert by_name["lazy-mcp-schemas"].tokens_saved > 0

    # Combined policy beats every single policy individually and eliminates avoidable waste
    comb = by_name["combined-all"]
    for name in ("dedup-rereads", "cap-tool-output-2k", "strip-think-replay", "lazy-mcp-schemas"):
        assert comb.tokens_saved >= by_name[name].tokens_saved
    assert comb.reduction_pct > 50.0
    assert comb.after_waste_ratio_pct < 1.0


def test_lazy_mcp_schemas_targets_40_tool_workspace() -> None:
    sim_mcp = simulate_path(FIXTURES_DIR / "04_claude_code_mcp_heavy_workspace.jsonl")
    by_name = {p.policy: p for p in sim_mcp.policies}
    assert by_name["lazy-mcp-schemas"].reduction_pct > 25.0

    # Codex fixture only has 4 non-MCP core tools, so lazy-mcp-schemas makes zero fake savings
    sim_codex = simulate_path(FIXTURES_DIR / "02_codex_ts_refactor.jsonl")
    codex_lazy = {p.policy: p for p in sim_codex.policies}["lazy-mcp-schemas"]
    assert codex_lazy.tokens_saved == 0


def test_strip_think_replay_targets_qwen_think_loop() -> None:
    sim = simulate_path(FIXTURES_DIR / "05_openclaw_qwen_think_loop.jsonl", model="qwen3.8-27b")
    by_name = {p.policy: p for p in sim.policies}
    assert by_name["strip-think-replay"].reduction_pct > 45.0


@pytest.mark.parametrize("model_name", list(MODEL_PRICING_CATALOG.keys()))
def test_builtin_pricing_profiles(model_name: str) -> None:
    pricing = resolve_pricing(model=model_name)
    assert pricing.name == model_name
    assert pricing.input_price_per_m >= pricing.cached_price_per_m >= 0.0
    assert pricing.output_price_per_m > 0.0


def test_custom_pricing_overrides_and_zero_cost_local() -> None:
    report = analyze_path(
        FIXTURES_DIR / "05_openclaw_qwen_think_loop.jsonl",
        model="qwen3.8-27b",
        input_price=0.0,
        cached_price=0.0,
        output_price=0.0,
    )
    assert report.cost.total_cost_usd == 0.0
    assert report.cost.uncached_list_cost_usd == 0.0

    custom = resolve_pricing(model="gpt-5", input_price=5.0, cached_price=0.5, output_price=20.0)
    assert custom.input_price_per_m == 5.0
    assert custom.cached_price_per_m == 0.5
    assert custom.output_price_per_m == 20.0


def test_unknown_model_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Unsupported model"):
        resolve_pricing(model="nonexistent-model")


@pytest.mark.parametrize("fmt", ["table", "json", "markdown", "svg"])
def test_analyze_renderers_all_formats(fmt: str) -> None:
    report = analyze_path(FIXTURES_DIR)
    rendered = render_analyze(report, fmt=fmt)
    assert len(rendered) > 100
    if fmt == "json":
        parsed = json.loads(rendered)
        assert parsed["total_session_tokens"] == report.total_session_tokens
    elif fmt == "svg":
        assert rendered.startswith("<svg ")
        assert rendered.strip().endswith("</svg>")
    elif fmt == "markdown":
        assert "| Category |" in rendered
    elif fmt == "table":
        assert "TOTAL (exact MECE sum)" in rendered


@pytest.mark.parametrize("fmt", ["table", "json", "markdown", "csv"])
def test_simulate_renderers_all_formats(fmt: str) -> None:
    sim = simulate_path(FIXTURES_DIR)
    rendered = render_simulate(sim, fmt=fmt)
    assert len(rendered) > 80
    if fmt == "json":
        parsed = json.loads(rendered)
        assert len(parsed["policies"]) == 5
    elif fmt == "csv":
        rows = list(csv.DictReader(io.StringIO(rendered)))
        assert len(rows) == 5
        assert {r["policy"] for r in rows} == {name for name, _ in POLICIES}


def test_simulate_csv_values_match_report() -> None:
    sim = simulate_path(FIXTURES_DIR, model="gpt-5")
    csv_text = render_simulate_csv(sim)
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(rows) == 5
    for row, pol in zip(rows, sim.policies):
        assert row["policy"] == pol.policy
        assert int(row["before_tokens"]) == pol.before_tokens
        assert int(row["after_tokens"]) == pol.after_tokens
        assert int(row["tokens_saved"]) == pol.tokens_saved
