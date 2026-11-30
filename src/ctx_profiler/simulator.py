"""Deterministic 5-policy context compaction simulator."""

from __future__ import annotations

import copy
from pathlib import Path

from ctx_profiler.attribution import aggregate_reports, analyze_session
from ctx_profiler.models import (
    DEFAULT_TOOL_BLOAT_THRESHOLD,
    ContentBlock,
    ModelPricing,
    ParsedSession,
    SimulationPolicyResult,
    SimulationReport,
    ToolSchema,
    UsageInfo,
)
from ctx_profiler.parsers import discover_log_files, parse_session_file
from ctx_profiler.pricing import DEFAULT_MODEL, resolve_pricing
from ctx_profiler.tokenizer import count_tokens, truncate_text_to_tokens

POLICIES: tuple[tuple[str, str], ...] = (
    ("dedup-rereads", "Replace duplicate unchanged file reads with a compact context pointer"),
    ("cap-tool-output-2k", "Cap oversized shell/grep/ls/test tool outputs at 2,000 tokens (head+tail)"),
    ("strip-think-replay", "Strip prior-turn <think>/reasoning blocks from subsequent prompt history"),
    ("lazy-mcp-schemas", "Defer unused MCP/tool JSON schemas via on-demand lazy tool loading"),
    ("combined-all", "Apply all four compaction policies simultaneously"),
)

_TOOL_SEARCH_META_SCHEMA = ToolSchema(name="tool_search", tokens=140, is_mcp=False)
_CAP_2K_TOKENS = 2000


def _apply_dedup_rereads(session: ParsedSession) -> None:
    seen_files: dict[str, dict[str, int | bool]] = {}
    for turn in session.turns:
        if turn.is_compaction_reset:
            seen_files.clear()
        for block in turn.user_blocks:
            if block.kind == "tool_result" and block.is_file_read and block.file_path:
                fp = block.file_path
                state = seen_files.get(fp)
                if state is not None and not bool(state["modified"]):
                    first_t = int(state["first_turn"])
                    stub = f"[ctx-profiler: omitted duplicate read of {fp}; already loaded at turn {first_t}]"
                    stub_tok = count_tokens(stub)
                    if stub_tok < block.tokens:
                        block.text = stub
                        block.tokens = stub_tok
                        block.is_file_read = False
                else:
                    seen_files[fp] = {"first_turn": turn.turn_index, "modified": False}
            elif block.kind == "tool_result" and block.is_file_write and block.file_path:
                if block.file_path in seen_files:
                    seen_files[block.file_path]["modified"] = True
        for block in turn.assistant_blocks:
            if block.kind == "tool_use" and block.is_file_write and block.file_path:
                if block.file_path in seen_files:
                    seen_files[block.file_path]["modified"] = True


def _apply_cap_tool_output_2k(session: ParsedSession, cap_tokens: int = _CAP_2K_TOKENS) -> None:
    for turn in session.turns:
        for block in turn.user_blocks:
            if block.kind == "tool_result" and not block.is_file_read and block.tokens > cap_tokens:
                truncated = truncate_text_to_tokens(block.text, cap_tokens)
                block.text = truncated
                block.tokens = min(cap_tokens, count_tokens(truncated))


def _apply_strip_think_replay(session: ParsedSession) -> None:
    for turn in session.turns:
        for block in turn.assistant_blocks:
            if block.kind == "thinking":
                block.retained_in_history = False


def _apply_lazy_mcp_schemas(session: ParsedSession) -> None:
    """Keep core built-in schemas + lazy-load remaining tools/MCP schemas only once invoked."""
    all_schemas = list(session.tool_schemas)
    if not all_schemas:
        return

    schema_by_name = {s.name: s for s in all_schemas}
    non_mcp = [s for s in all_schemas if not s.is_mcp]
    has_mcp = any(s.is_mcp for s in all_schemas)

    # If the session already has a tiny tool surface (<=4 non-MCP tools), leave untouched.
    if not has_mcp and len(all_schemas) <= 4:
        return

    core_schemas = non_mcp[:4]
    core_names = {s.name for s in core_schemas}
    loaded_names: set[str] = set(core_names)

    # Check if lazy loading actually saves tokens compared to eager loading.
    eager_total = sum(s.tokens for s in all_schemas)
    base_lazy = sum(s.tokens for s in core_schemas) + _TOOL_SEARCH_META_SCHEMA.tokens
    if base_lazy >= eager_total:
        return

    for turn in session.turns:
        if turn.is_compaction_reset:
            loaded_names = set(core_names)

        # Build the active schema set for this turn before tools called during this turn hydrate.
        turn_schemas: list[ToolSchema] = list(core_schemas)
        turn_schemas.append(_TOOL_SEARCH_META_SCHEMA)
        for name in sorted(loaded_names - core_names):
            if name in schema_by_name:
                turn_schemas.append(schema_by_name[name])

        # Never exceed eager cost on any turn.
        if sum(s.tokens for s in turn_schemas) < eager_total:
            turn.tool_schemas = turn_schemas
        else:
            turn.tool_schemas = list(all_schemas)

        # Hydrate any tool invoked in this turn for subsequent turns.
        for block in turn.assistant_blocks:
            if block.kind == "tool_use" and block.tool_name and block.tool_name in schema_by_name:
                loaded_names.add(block.tool_name)


def _transform_session(session: ParsedSession, policy: str) -> ParsedSession:
    """Return a deep-copied ParsedSession transformed according to the named policy."""
    clone = copy.deepcopy(session)
    if policy == "dedup-rereads":
        _apply_dedup_rereads(clone)
    elif policy == "cap-tool-output-2k":
        _apply_cap_tool_output_2k(clone)
    elif policy == "strip-think-replay":
        _apply_strip_think_replay(clone)
    elif policy == "lazy-mcp-schemas":
        _apply_lazy_mcp_schemas(clone)
    elif policy == "combined-all":
        _apply_dedup_rereads(clone)
        _apply_cap_tool_output_2k(clone)
        _apply_strip_think_replay(clone)
        _apply_lazy_mcp_schemas(clone)
    else:
        valid = ", ".join(name for name, _ in POLICIES)
        raise ValueError(f"Unknown simulation policy '{policy}'. Choose from: {valid}")
    return clone


def _recalibrate_usage_for_simulation(
    original: ParsedSession,
    transformed: ParsedSession,
    *,
    pricing: ModelPricing,
    tool_bloat_threshold: int,
) -> ParsedSession:
    """Recalibrate API usage on a transformed session proportionally to raw context delta.

    If a turn had authoritative API usage, we preserve its exact tokenizer ratio against
    the baseline raw text count while applying the simulated input token reduction cleanly.
    """
    raw_base = analyze_session(
        original,
        pricing=pricing,
        tool_bloat_threshold=tool_bloat_threshold,
        ignore_api_usage=True,
    )
    raw_sim = analyze_session(
        transformed,
        pricing=pricing,
        tool_bloat_threshold=tool_bloat_threshold,
        ignore_api_usage=True,
    )

    for idx, turn in enumerate(transformed.turns):
        if turn.usage is None or not turn.usage.has_input_usage or turn.usage.total_input_tokens is None:
            continue
        orig_total_in = turn.usage.total_input_tokens
        orig_cached_in = min(turn.usage.cache_read_tokens, orig_total_in)
        raw_base_in = raw_base.per_turn[idx].input_tokens
        raw_sim_in = raw_sim.per_turn[idx].input_tokens

        if raw_base_in > 0:
            ratio = min(1.0, raw_sim_in / raw_base_in)
            new_total_in = max(0, min(orig_total_in, int(round(orig_total_in * ratio))))
        else:
            new_total_in = orig_total_in

        saved_in = max(0, orig_total_in - new_total_in)
        # Prompt cache shrinks at most by the removed prefix tokens.
        new_cached_in = min(new_total_in, max(0, orig_cached_in - int(round(saved_in * (orig_cached_in / max(1, orig_total_in))))))
        new_uncached_in = max(0, new_total_in - new_cached_in)

        turn.usage = UsageInfo(
            input_tokens=new_uncached_in,
            cache_read_tokens=new_cached_in,
            cache_creation_tokens=0,
            output_tokens=turn.usage.output_tokens,
        )
    return transformed


def simulate_sessions(
    sessions: list[ParsedSession],
    *,
    target: str = "",
    model: str = DEFAULT_MODEL,
    pricing: ModelPricing | None = None,
    input_price: float | None = None,
    cached_price: float | None = None,
    output_price: float | None = None,
    tool_bloat_threshold: int = DEFAULT_TOOL_BLOAT_THRESHOLD,
) -> SimulationReport:
    """Simulate all 5 compaction policies across one or more parsed sessions."""
    resolved_pricing = (
        pricing
        if pricing is not None
        else resolve_pricing(
            model=model,
            input_price=input_price,
            cached_price=cached_price,
            output_price=output_price,
        )
    )
    baseline_reports = [
        analyze_session(s, pricing=resolved_pricing, tool_bloat_threshold=tool_bloat_threshold)
        for s in sessions
    ]
    baseline_corpus = aggregate_reports(
        target,
        baseline_reports,
        pricing=resolved_pricing,
        tool_bloat_threshold=tool_bloat_threshold,
    )

    session_count = max(1, len(sessions))
    policy_results: list[SimulationPolicyResult] = []

    for policy_name, description in POLICIES:
        sim_reports = []
        for s in sessions:
            transformed = _transform_session(s, policy_name)
            transformed = _recalibrate_usage_for_simulation(
                s,
                transformed,
                pricing=resolved_pricing,
                tool_bloat_threshold=tool_bloat_threshold,
            )
            sim_reports.append(
                analyze_session(
                    transformed,
                    pricing=resolved_pricing,
                    tool_bloat_threshold=tool_bloat_threshold,
                )
            )
        sim_corpus = aggregate_reports(
            target,
            sim_reports,
            pricing=resolved_pricing,
            tool_bloat_threshold=tool_bloat_threshold,
        )

        before_tok = baseline_corpus.total_session_tokens
        after_tok = sim_corpus.total_session_tokens
        saved_tok = max(0, before_tok - after_tok)
        reduction_pct = (100.0 * saved_tok / before_tok) if before_tok > 0 else 0.0

        before_cost = baseline_corpus.cost.total_cost_usd
        after_cost = sim_corpus.cost.total_cost_usd
        saved_total_cost = max(0.0, before_cost - after_cost)
        savings_per_session = saved_total_cost / session_count
        savings_per_100 = savings_per_session * 100.0

        policy_results.append(
            SimulationPolicyResult(
                policy=policy_name,
                description=description,
                before_tokens=before_tok,
                after_tokens=after_tok,
                tokens_saved=saved_tok,
                reduction_pct=reduction_pct,
                before_waste_ratio_pct=baseline_corpus.waste_ratio_pct,
                after_waste_ratio_pct=sim_corpus.waste_ratio_pct,
                before_cost_usd=before_cost,
                after_cost_usd=after_cost,
                savings_per_session_usd=savings_per_session,
                savings_per_100_sessions_usd=savings_per_100,
            )
        )

    return SimulationReport(
        target=target,
        session_count=len(sessions),
        model=resolved_pricing.name,
        pricing=resolved_pricing,
        baseline_tokens=baseline_corpus.total_session_tokens,
        baseline_cost_usd=baseline_corpus.cost.total_cost_usd,
        baseline_waste_ratio_pct=baseline_corpus.waste_ratio_pct,
        policies=policy_results,
    )


def simulate_path(
    target: str | Path,
    *,
    agent: str = "auto",
    model: str = DEFAULT_MODEL,
    input_price: float | None = None,
    cached_price: float | None = None,
    output_price: float | None = None,
    tool_bloat_threshold: int = DEFAULT_TOOL_BLOAT_THRESHOLD,
) -> SimulationReport:
    """Parse log file(s) at target and simulate all 5 compaction policies."""
    files = discover_log_files(target)
    if not files:
        raise FileNotFoundError(f"No .jsonl or .json session log files found under: {target}")
    sessions = [parse_session_file(f, agent=agent) for f in files]
    return simulate_sessions(
        sessions,
        target=str(target),
        model=model,
        input_price=input_price,
        cached_price=cached_price,
        output_price=output_price,
        tool_bloat_threshold=tool_bloat_threshold,
    )
