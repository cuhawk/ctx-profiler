"""MECE 6-category token attribution engine with exact integer reconciliation."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from ctx_profiler.models import (
    CATEGORIES,
    DEFAULT_TOOL_BLOAT_THRESHOLD,
    WASTE_CATEGORIES,
    BloatEventStat,
    CorpusReport,
    FileRereadStat,
    ModelPricing,
    ParsedSession,
    SessionReport,
    TurnAttribution,
)
from ctx_profiler.parsers import discover_log_files, parse_session_file
from ctx_profiler.pricing import DEFAULT_MODEL, compute_cost_estimate, resolve_pricing


def apportion_exact(
    weights: dict[str, int],
    target_total: int,
    fallback_key: str = "useful_new_work",
) -> dict[str, int]:
    """Largest-Remainder (Hamilton) integer apportionment guaranteeing sum == target_total."""
    result = {k: 0 for k in CATEGORIES}
    if target_total <= 0:
        return result

    positive_sum = sum(max(0, int(weights.get(k, 0))) for k in CATEGORIES)
    if positive_sum <= 0:
        result[fallback_key] = int(target_total)
        return result

    floors: dict[str, int] = {}
    remainders: list[tuple[float, int, int, str]] = []
    for idx, cat in enumerate(CATEGORIES):
        w = max(0, int(weights.get(cat, 0)))
        exact = (w * target_total) / positive_sum
        fl = int(exact)
        floors[cat] = fl
        remainders.append((exact - fl, w, -idx, cat))

    deficit = int(target_total) - sum(floors.values())
    remainders.sort(reverse=True)
    for i in range(deficit):
        _, _, _, cat = remainders[i]
        floors[cat] += 1

    return floors


def analyze_session(
    session: ParsedSession,
    *,
    model: str = DEFAULT_MODEL,
    pricing: ModelPricing | None = None,
    input_price: float | None = None,
    cached_price: float | None = None,
    output_price: float | None = None,
    tool_bloat_threshold: int = DEFAULT_TOOL_BLOAT_THRESHOLD,
    ignore_api_usage: bool = False,
) -> SessionReport:
    """Attribute every single token in a ParsedSession across the 6 MECE categories."""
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
    threshold = max(1, int(tool_bloat_threshold))

    # Rolling context window state carried across turns.
    history_origin: dict[str, int] = {
        "file_rereads": 0,
        "tool_output_bloat": 0,
        "reasoning_think_replay": 0,
        "history_replay": 0,
    }
    tool_loop_think_tokens = 0

    # Per-file state: path -> {"reads": int, "modified": bool}
    seen_files: dict[str, dict[str, int | bool]] = {}
    reread_emission: dict[str, int] = defaultdict(int)
    reread_dup_count: dict[str, int] = defaultdict(int)
    reread_total_count: dict[str, int] = defaultdict(int)
    reread_impact: dict[str, int] = defaultdict(int)
    active_reread_in_ctx: dict[str, int] = defaultdict(int)

    # Bloat tracking
    bloat_records: list[dict[str, int | str]] = []
    active_bloat_indices: list[tuple[int, int]] = []  # (record_idx, excess_tokens)

    unique_tools_defined = {s.name for s in session.tool_schemas}
    unique_tools_called: set[str] = set()

    totals = {k: 0 for k in CATEGORIES}
    total_input_tokens = 0
    total_output_tokens = 0
    cached_input_tokens = 0
    uncached_input_tokens = 0
    per_turn: list[TurnAttribution] = []

    api_usage_turns = 0
    estimated_turns = 0

    for turn in session.turns:
        if turn.is_compaction_reset:
            for key in history_origin:
                history_origin[key] = 0
            tool_loop_think_tokens = 0
            seen_files.clear()
            active_reread_in_ctx.clear()
            active_bloat_indices.clear()

        active_schemas = turn.tool_schemas if turn.tool_schemas is not None else session.tool_schemas
        for s in active_schemas:
            unique_tools_defined.add(s.name)

        sys_prompt_tok = (
            turn.system_prompt_tokens
            if turn.system_prompt_tokens is not None
            else session.system_prompt_tokens
        )
        schema_tok = sum(max(0, s.tokens) for s in active_schemas)
        sys_and_tools_tok = max(0, sys_prompt_tok) + schema_tok

        # Replay of existing items already sitting in context at turn start.
        prior_prefix_tokens = (
            sys_and_tools_tok
            + history_origin["file_rereads"]
            + history_origin["tool_output_bloat"]
            + history_origin["reasoning_think_replay"]
            + tool_loop_think_tokens
            + history_origin["history_replay"]
        )

        # Track replay impact per reread file and bloat event on this turn.
        for fp, tok in active_reread_in_ctx.items():
            reread_impact[fp] += tok
        for rec_idx, ex_tok in active_bloat_indices:
            bloat_records[rec_idx]["total_impact_tokens"] = int(bloat_records[rec_idx]["total_impact_tokens"]) + ex_tok

        raw_in: dict[str, int] = {
            "file_rereads": history_origin["file_rereads"],
            "tool_output_bloat": history_origin["tool_output_bloat"],
            "reasoning_think_replay": history_origin["reasoning_think_replay"] + tool_loop_think_tokens,
            "system_and_tool_schemas": sys_and_tools_tok,
            "history_replay": history_origin["history_replay"],
            "useful_new_work": 0,
        }

        add_to_history: dict[str, int] = {
            "file_rereads": 0,
            "tool_output_bloat": 0,
            "reasoning_think_replay": 0,
            "history_replay": 0,
        }

        # Process newly arriving user / tool_result blocks on this turn.
        for block in turn.user_blocks:
            tok = max(0, int(block.tokens))
            if tok == 0:
                continue

            if block.kind == "tool_result" and block.is_file_read and block.file_path:
                fp = block.file_path
                reread_total_count[fp] += 1
                state = seen_files.get(fp)
                if state is not None and not bool(state["modified"]):
                    # Duplicate read of an already-in-context unchanged file.
                    raw_in["file_rereads"] += tok
                    add_to_history["file_rereads"] += tok
                    reread_dup_count[fp] += 1
                    reread_emission[fp] += tok
                    reread_impact[fp] += tok
                    active_reread_in_ctx[fp] += tok
                else:
                    seen_files[fp] = {"reads": int(state["reads"]) + 1 if state else 1, "modified": False}
                    raw_in["useful_new_work"] += tok
                    add_to_history["history_replay"] += tok
            elif block.kind == "tool_result":
                if block.is_file_write and block.file_path and block.file_path in seen_files:
                    seen_files[block.file_path]["modified"] = True
                if tok > threshold:
                    kept = threshold
                    excess = tok - threshold
                    raw_in["useful_new_work"] += kept
                    raw_in["tool_output_bloat"] += excess
                    add_to_history["history_replay"] += kept
                    add_to_history["tool_output_bloat"] += excess
                    rec_idx = len(bloat_records)
                    bloat_records.append(
                        {
                            "turn_index": turn.turn_index,
                            "tool_name": block.tool_name or "tool",
                            "total_tokens": tok,
                            "excess_tokens": excess,
                            "total_impact_tokens": excess,
                        }
                    )
                    active_bloat_indices.append((rec_idx, excess))
                else:
                    raw_in["useful_new_work"] += tok
                    add_to_history["history_replay"] += tok
            else:
                raw_in["useful_new_work"] += tok
                add_to_history["history_replay"] += tok

        # Process newly generated assistant output blocks on this turn.
        raw_out_tokens = 0
        turn_has_tool_use = any(b.kind == "tool_use" for b in turn.assistant_blocks)
        turn_loop_think_added = 0

        for block in turn.assistant_blocks:
            tok = max(0, int(block.tokens))
            if block.kind == "tool_use":
                if block.tool_name:
                    unique_tools_called.add(block.tool_name)
                if block.is_file_write and block.file_path and block.file_path in seen_files:
                    seen_files[block.file_path]["modified"] = True
            if tok == 0:
                continue

            raw_out_tokens += tok
            if block.kind == "thinking":
                if block.retained_in_history:
                    # Inline <think> or session-retained reasoning persists across all later turns.
                    if "<think" in block.text.lower() or session.agent_format in ("cline", "openclaw", "openai", "codex"):
                        add_to_history["reasoning_think_replay"] += tok
                    else:
                        # Claude Code structured thinking blocks stay within the active tool loop.
                        turn_loop_think_added += tok
            else:
                add_to_history["history_replay"] += tok

        # Reconcile turn input & output against API usage if present and enabled.
        use_api_in = (
            not ignore_api_usage
            and turn.usage is not None
            and turn.usage.has_input_usage
            and turn.usage.total_input_tokens is not None
        )
        use_api_out = (
            not ignore_api_usage
            and turn.usage is not None
            and turn.usage.has_output_usage
            and turn.usage.output_tokens is not None
        )

        if use_api_in and turn.usage is not None and turn.usage.total_input_tokens is not None:
            turn_in_total = int(turn.usage.total_input_tokens)
            fallback = "history_replay" if turn.turn_index > 1 else "system_and_tool_schemas"
            final_in_cats = apportion_exact(raw_in, turn_in_total, fallback_key=fallback)
            turn_cached_in = min(max(0, int(turn.usage.cache_read_tokens)), turn_in_total)
            turn_uncached_in = turn_in_total - turn_cached_in
            api_usage_turns += 1
        else:
            final_in_cats = dict(raw_in)
            turn_in_total = sum(final_in_cats.values())
            # Realistic prompt-cache prefix estimate when API usage metadata is unavailable.
            if turn.turn_index > 1 and prior_prefix_tokens >= 1024:
                turn_cached_in = min(turn_in_total, prior_prefix_tokens)
            else:
                turn_cached_in = 0
            turn_uncached_in = turn_in_total - turn_cached_in
            estimated_turns += 1

        if use_api_out and turn.usage is not None and turn.usage.output_tokens is not None:
            turn_out_total = max(0, int(turn.usage.output_tokens))
        else:
            turn_out_total = raw_out_tokens

        turn_cats = {
            cat: final_in_cats[cat] + (turn_out_total if cat == "useful_new_work" else 0)
            for cat in CATEGORIES
        }
        turn_total = turn_in_total + turn_out_total

        per_turn.append(
            TurnAttribution(
                turn_index=turn.turn_index,
                input_tokens=turn_in_total,
                cached_input_tokens=turn_cached_in,
                uncached_input_tokens=turn_uncached_in,
                output_tokens=turn_out_total,
                total_tokens=turn_total,
                categories=turn_cats,
            )
        )

        for cat in CATEGORIES:
            totals[cat] += turn_cats[cat]
        total_input_tokens += turn_in_total
        total_output_tokens += turn_out_total
        cached_input_tokens += turn_cached_in
        uncached_input_tokens += turn_uncached_in

        # Advance rolling context window for turn t + 1.
        for key, delta in add_to_history.items():
            history_origin[key] += delta
        if turn_has_tool_use:
            tool_loop_think_tokens += turn_loop_think_added
        else:
            tool_loop_think_tokens = 0

    total_session_tokens = total_input_tokens + total_output_tokens
    category_pct = {
        cat: (100.0 * totals[cat] / total_session_tokens) if total_session_tokens > 0 else 0.0
        for cat in CATEGORIES
    }
    waste_tokens = sum(totals[k] for k in WASTE_CATEGORIES)
    waste_ratio_pct = (100.0 * waste_tokens / total_session_tokens) if total_session_tokens > 0 else 0.0

    cost = compute_cost_estimate(
        pricing=resolved_pricing,
        uncached_input_tokens=uncached_input_tokens,
        cached_input_tokens=cached_input_tokens,
        output_tokens=total_output_tokens,
        category_tokens=totals,
    )

    if api_usage_turns > 0 and estimated_turns == 0:
        usage_source = "api_usage"
    elif api_usage_turns == 0:
        usage_source = "estimated"
    else:
        usage_source = "mixed"

    top_rereads = sorted(
        [
            FileRereadStat(
                path=fp,
                total_reads=reread_total_count[fp],
                duplicate_reads=dup_cnt,
                duplicate_emission_tokens=reread_emission[fp],
                duplicate_total_tokens=reread_impact[fp],
            )
            for fp, dup_cnt in reread_dup_count.items()
            if dup_cnt > 0
        ],
        key=lambda item: (-item.duplicate_total_tokens, item.path),
    )[:10]

    top_bloat = sorted(
        [
            BloatEventStat(
                turn_index=int(r["turn_index"]),
                tool_name=str(r["tool_name"]),
                total_tokens=int(r["total_tokens"]),
                excess_tokens=int(r["excess_tokens"]),
                total_impact_tokens=int(r["total_impact_tokens"]),
            )
            for r in bloat_records
        ],
        key=lambda item: (-item.total_impact_tokens, item.turn_index),
    )[:10]

    report = SessionReport(
        path=session.path,
        session_id=session.session_id,
        agent_format=session.agent_format,
        turns=len(session.turns),
        total_session_tokens=total_session_tokens,
        total_input_tokens=total_input_tokens,
        total_output_tokens=total_output_tokens,
        cached_input_tokens=cached_input_tokens,
        uncached_input_tokens=uncached_input_tokens,
        usage_source=usage_source,
        tool_bloat_threshold=threshold,
        category_tokens=totals,
        category_pct=category_pct,
        waste_tokens=waste_tokens,
        waste_ratio_pct=waste_ratio_pct,
        cost=cost,
        top_reread_files=top_rereads,
        top_bloat_events=top_bloat,
        unique_tools_defined=len(unique_tools_defined),
        unique_tools_called=len(unique_tools_called),
        per_turn=per_turn,
    )
    report.verify_invariant()
    return report


def aggregate_reports(
    target: str,
    reports: list[SessionReport],
    *,
    pricing: ModelPricing,
    tool_bloat_threshold: int = DEFAULT_TOOL_BLOAT_THRESHOLD,
) -> CorpusReport:
    """Aggregate multiple SessionReports into a single CorpusReport with exact integer sum."""
    totals = {k: sum(r.category_tokens[k] for r in reports) for k in CATEGORIES}
    total_input = sum(r.total_input_tokens for r in reports)
    total_output = sum(r.total_output_tokens for r in reports)
    cached_in = sum(r.cached_input_tokens for r in reports)
    uncached_in = sum(r.uncached_input_tokens for r in reports)
    total_tokens = total_input + total_output
    category_pct = {
        cat: (100.0 * totals[cat] / total_tokens) if total_tokens > 0 else 0.0
        for cat in CATEGORIES
    }
    waste_tokens = sum(totals[k] for k in WASTE_CATEGORIES)
    waste_ratio_pct = (100.0 * waste_tokens / total_tokens) if total_tokens > 0 else 0.0

    cost = compute_cost_estimate(
        pricing=pricing,
        uncached_input_tokens=uncached_in,
        cached_input_tokens=cached_in,
        output_tokens=total_output,
        category_tokens=totals,
    )

    corpus = CorpusReport(
        target=target,
        sessions=reports,
        total_sessions=len(reports),
        total_turns=sum(r.turns for r in reports),
        total_session_tokens=total_tokens,
        total_input_tokens=total_input,
        total_output_tokens=total_output,
        cached_input_tokens=cached_in,
        uncached_input_tokens=uncached_in,
        tool_bloat_threshold=tool_bloat_threshold,
        category_tokens=totals,
        category_pct=category_pct,
        waste_tokens=waste_tokens,
        waste_ratio_pct=waste_ratio_pct,
        cost=cost,
    )
    corpus.verify_invariant()
    return corpus


def analyze_path(
    target: str | Path,
    *,
    agent: str = "auto",
    model: str = DEFAULT_MODEL,
    input_price: float | None = None,
    cached_price: float | None = None,
    output_price: float | None = None,
    tool_bloat_threshold: int = DEFAULT_TOOL_BLOAT_THRESHOLD,
) -> CorpusReport:
    """Parse and analyze a single log file or a directory of session logs."""
    pricing = resolve_pricing(
        model=model,
        input_price=input_price,
        cached_price=cached_price,
        output_price=output_price,
    )
    files = discover_log_files(target)
    if not files:
        raise FileNotFoundError(f"No .jsonl or .json session log files found under: {target}")

    reports: list[SessionReport] = []
    for file_path in files:
        session = parse_session_file(file_path, agent=agent)
        reports.append(
            analyze_session(
                session,
                pricing=pricing,
                tool_bloat_threshold=tool_bloat_threshold,
            )
        )
    return aggregate_reports(
        str(target),
        reports,
        pricing=pricing,
        tool_bloat_threshold=tool_bloat_threshold,
    )
