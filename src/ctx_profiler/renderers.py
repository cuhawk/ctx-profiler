"""Output formatters (table, json, markdown, standalone SVG, and CSV) using pure stdlib."""

from __future__ import annotations

import csv
import html
import io
import json
from typing import Any

from ctx_profiler.models import (
    CATEGORIES,
    CATEGORY_LABELS,
    WASTE_CATEGORIES,
    CorpusReport,
    SimulationReport,
)

CATEGORY_COLORS: dict[str, str] = {
    "file_rereads": "#EF4444",          # Coral Red (Avoidable Waste)
    "tool_output_bloat": "#F97316",     # Amber Orange (Avoidable Waste)
    "reasoning_think_replay": "#A855F7",# Violet (Avoidable Waste)
    "system_and_tool_schemas": "#3B82F6",# Cobalt Blue (Structural Overhead)
    "history_replay": "#64748B",        # Slate (Structural Overhead)
    "useful_new_work": "#10B981",       # Emerald Green (Productive Work)
}

_BAR_GLYPHS: dict[str, str] = {
    "file_rereads": "R",
    "tool_output_bloat": "B",
    "reasoning_think_replay": "T",
    "system_and_tool_schemas": "S",
    "history_replay": "H",
    "useful_new_work": "W",
}


def _fmt_int(n: int) -> str:
    return f"{n:,}"


def _fmt_usd(v: float) -> str:
    if v >= 100:
        return f"${v:,.2f}"
    if v >= 1:
        return f"${v:,.3f}"
    return f"${v:,.4f}"


def _ascii_stacked_bar(category_pct: dict[str, float], width: int = 56) -> str:
    """Build a crisp ASCII stacked bar summing to exactly `width` characters."""
    raw = [(cat, (category_pct.get(cat, 0.0) / 100.0) * width) for cat in CATEGORIES]
    floors = {cat: int(val) for cat, val in raw}
    deficit = width - sum(floors.values())
    rem = sorted(((val - int(val), idx, cat) for idx, (cat, val) in enumerate(raw)), reverse=True)
    for i in range(max(0, deficit)):
        floors[rem[i][2]] += 1
    bar = "".join(_BAR_GLYPHS[cat] * floors[cat] for cat in CATEGORIES)
    return f"[{bar}]"


def render_analyze_table(report: CorpusReport) -> str:
    """Render a clean, scannable terminal table report."""
    lines: list[str] = []
    header_title = (
        f"ctx-profiler  |  {report.total_sessions} session(s)  |  "
        f"{report.total_turns} turns  |  model={report.cost.model}"
    )
    lines.append("=" * max(76, len(header_title)))
    lines.append(header_title)
    lines.append("=" * max(76, len(header_title)))
    lines.append(
        f"Total Tokens : {_fmt_int(report.total_session_tokens)} "
        f"(input: {_fmt_int(report.total_input_tokens)} "
        f"[cached: {_fmt_int(report.cached_input_tokens)}], "
        f"output: {_fmt_int(report.total_output_tokens)})"
    )
    lines.append(
        f"Waste Ratio  : {report.waste_ratio_pct:5.2f}% "
        f"({_fmt_int(report.waste_tokens)} tokens across file_rereads + tool_output_bloat + reasoning_think_replay)"
    )
    lines.append(
        f"Est. Cost    : {_fmt_usd(report.cost.total_cost_usd)} cache-aware "
        f"(uncached list: {_fmt_usd(report.cost.uncached_list_cost_usd)} | "
        f"avoidable waste cost: {_fmt_usd(report.cost.waste_cost_usd)})"
    )
    lines.append(
        f"Pricing      : in=${report.cost.input_price_per_m:.3f}/1M  "
        f"cached=${report.cost.cached_price_per_m:.3f}/1M  "
        f"out=${report.cost.output_price_per_m:.3f}/1M  "
        f"(bloat threshold={_fmt_int(report.tool_bloat_threshold)} tok)"
    )
    lines.append("")
    lines.append("Token Distribution Bar:")
    lines.append("  " + _ascii_stacked_bar(report.category_pct, width=60))
    lines.append("  Legend: R=file_rereads  B=tool_output_bloat  T=think_replay  S=schemas  H=history  W=useful")
    lines.append("")

    # 6-category MECE breakdown table
    lines.append(f"{'Category':<28} {'Kind':<10} {'Tokens':>14} {'Share':>9}")
    lines.append("-" * 65)
    for cat in CATEGORIES:
        kind = "WASTE" if cat in WASTE_CATEGORIES else ("OVERHEAD" if cat != "useful_new_work" else "USEFUL")
        lines.append(
            f"{cat:<28} {kind:<10} {_fmt_int(report.category_tokens[cat]):>14} {report.category_pct[cat]:>8.2f}%"
        )
    lines.append("-" * 65)
    lines.append(
        f"{'TOTAL (exact MECE sum)':<39} {_fmt_int(report.total_session_tokens):>14} {'100.00%':>9}"
    )

    if report.total_sessions > 1:
        lines.append("")
        lines.append("Per-Session Summary:")
        lines.append(
            f"{'Session':<34} {'Agent':<11} {'Turns':>5} {'Total Tok':>12} {'Waste %':>9} {'Cost':>10}"
        )
        lines.append("-" * 86)
        for s in report.sessions:
            sid = s.session_id if len(s.session_id) <= 33 else s.session_id[:30] + "..."
            lines.append(
                f"{sid:<34} {s.agent_format:<11} {s.turns:>5} "
                f"{_fmt_int(s.total_session_tokens):>12} {s.waste_ratio_pct:>8.2f}% "
                f"{_fmt_usd(s.cost.total_cost_usd):>10}"
            )

    # Top offenders across corpus
    all_rereads = []
    for s in report.sessions:
        for item in s.top_reread_files:
            all_rereads.append((s.session_id, item))
    all_rereads.sort(key=lambda x: (-x[1].duplicate_total_tokens, x[1].path))
    if all_rereads:
        lines.append("")
        lines.append("Top Duplicate File Re-reads (emission + context replay impact):")
        for sid, item in all_rereads[:5]:
            prefix = f"[{sid}] " if report.total_sessions > 1 else ""
            lines.append(
                f"  - {prefix}{item.path}: {item.total_reads} reads ({item.duplicate_reads} dup) -> "
                f"{_fmt_int(item.duplicate_total_tokens)} tokens"
            )

    return "\n".join(lines)


def render_analyze_markdown(report: CorpusReport) -> str:
    """Render a clean GitHub-flavored Markdown report."""
    lines: list[str] = [
        f"# ctx-profiler Report (`{report.target}`)",
        "",
        f"- **Sessions:** {report.total_sessions} ({report.total_turns} turns)",
        f"- **Total Tokens:** `{_fmt_int(report.total_session_tokens)}` (Input: `{_fmt_int(report.total_input_tokens)}`, Cached: `{_fmt_int(report.cached_input_tokens)}`, Output: `{_fmt_int(report.total_output_tokens)}`)",
        f"- **Waste Ratio:** **{report.waste_ratio_pct:.2f}%** (`{_fmt_int(report.waste_tokens)}` tokens)",
        f"- **Estimated Cost (`{report.cost.model}`):** `{_fmt_usd(report.cost.total_cost_usd)}` cache-aware (`{_fmt_usd(report.cost.uncached_list_cost_usd)}` uncached list; `{_fmt_usd(report.cost.waste_cost_usd)}` avoidable waste)",
        "",
        "## MECE 6-Category Token Breakdown",
        "",
        "| Category | Classification | Tokens | Share |",
        "| :--- | :--- | ---: | ---: |",
    ]
    for cat in CATEGORIES:
        kind = "Waste" if cat in WASTE_CATEGORIES else ("Overhead" if cat != "useful_new_work" else "Useful")
        lines.append(
            f"| `{cat}` | {kind} | {_fmt_int(report.category_tokens[cat])} | {report.category_pct[cat]:.2f}% |"
        )
    lines.append(f"| **Total** | **Exact Sum** | **{_fmt_int(report.total_session_tokens)}** | **100.00%** |")

    if report.total_sessions > 1:
        lines.extend(
            [
                "",
                "## Per-Session Breakdown",
                "",
                "| Session | Agent | Turns | Total Tokens | Waste % | File Re-reads | Tool Bloat | Think Replay | Schemas | History | Useful | Est. Cost |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for s in report.sessions:
            c = s.category_tokens
            lines.append(
                f"| `{s.session_id}` | `{s.agent_format}` | {s.turns} | {_fmt_int(s.total_session_tokens)} | "
                f"{s.waste_ratio_pct:.2f}% | {_fmt_int(c['file_rereads'])} | {_fmt_int(c['tool_output_bloat'])} | "
                f"{_fmt_int(c['reasoning_think_replay'])} | {_fmt_int(c['system_and_tool_schemas'])} | "
                f"{_fmt_int(c['history_replay'])} | {_fmt_int(c['useful_new_work'])} | {_fmt_usd(s.cost.total_cost_usd)} |"
            )
    return "\n".join(lines)


def render_analyze_svg(report: CorpusReport) -> str:
    """Render a standalone dark-mode SVG stacked bar chart using pure stdlib."""
    width = 920
    row_height = 42
    rows = [(s.session_id, s.agent_format, s.total_session_tokens, s.waste_ratio_pct, s.category_pct) for s in report.sessions]
    if len(rows) > 1:
        rows.append(("CORPUS TOTAL", "all", report.total_session_tokens, report.waste_ratio_pct, report.category_pct))

    top_pad = 105
    bottom_pad = 84
    height = top_pad + len(rows) * row_height + bottom_pad

    bar_x = 270
    bar_w = 510

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        "text { font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, 'Inter', sans-serif; }",
        ".mono { font-family: 'Consolas', 'SFMono-Regular', monospace; }",
        "</style>",
        f'<rect width="{width}" height="{height}" rx="12" fill="#0F172A"/>',
        '<text x="28" y="38" fill="#F8FAFC" font-size="20" font-weight="700">ctx-profiler: Coding-Agent Context Token Breakdown</text>',
        (
            f'<text x="28" y="62" fill="#94A3B8" font-size="13">'
            f'{report.total_sessions} session(s) · {report.total_turns} turns · '
            f'{_fmt_int(report.total_session_tokens)} total tokens · '
            f'Waste Ratio: {report.waste_ratio_pct:.1f}% · '
            f'Est. Cost ({html.escape(report.cost.model)}): {_fmt_usd(report.cost.total_cost_usd)}</text>'
        ),
    ]

    # Column headers
    parts.append('<text x="28" y="92" fill="#64748B" font-size="11" font-weight="600">SESSION</text>')
    parts.append(f'<text x="{bar_x}" y="92" fill="#64748B" font-size="11" font-weight="600">MECE TOKEN SHARE (100%)</text>')
    parts.append(f'<text x="{bar_x + bar_w + 16}" y="92" fill="#64748B" font-size="11" font-weight="600">WASTE / TOTAL</text>')

    for idx, (sid, fmt, tot, waste_pct, pct_map) in enumerate(rows):
        y = top_pad + idx * row_height
        is_total = sid == "CORPUS TOTAL"
        if is_total:
            parts.append(f'<line x1="28" y1="{y - 6}" x2="{width - 28}" y2="{y - 6}" stroke="#334155" stroke-width="1"/>')
        label = sid if len(sid) <= 28 else sid[:25] + "..."
        fill = "#F8FAFC" if is_total else "#E2E8F0"
        weight = "700" if is_total else "500"
        parts.append(f'<text x="28" y="{y + 18}" fill="{fill}" font-size="12" font-weight="{weight}" class="mono">{html.escape(label)}</text>')
        parts.append(f'<text x="28" y="{y + 32}" fill="#64748B" font-size="10">{html.escape(fmt)}</text>')

        # Background bar
        parts.append(f'<rect x="{bar_x}" y="{y + 7}" width="{bar_w}" height="22" rx="4" fill="#1E293B"/>')
        cursor = float(bar_x)
        for cat in CATEGORIES:
            seg_w = (pct_map.get(cat, 0.0) / 100.0) * bar_w
            if seg_w > 0.4:
                parts.append(
                    f'<rect x="{cursor:.2f}" y="{y + 7}" width="{seg_w:.2f}" height="22" fill="{CATEGORY_COLORS[cat]}">'
                    f'<title>{html.escape(CATEGORY_LABELS[cat])}: {pct_map.get(cat, 0.0):.2f}%</title></rect>'
                )
                cursor += seg_w

        waste_color = "#F87171" if waste_pct >= 35 else ("#FBBF24" if waste_pct >= 20 else "#34D399")
        parts.append(
            f'<text x="{bar_x + bar_w + 16}" y="{y + 22}" fill="{waste_color}" font-size="12" font-weight="700" class="mono">'
            f'{waste_pct:5.1f}%</text>'
        )
        parts.append(
            f'<text x="{bar_x + bar_w + 70}" y="{y + 22}" fill="#94A3B8" font-size="11" class="mono">'
            f'{tot / 1000:.1f}k</text>'
        )

    # Legend
    legend_y = height - 48
    lx = 28
    for idx, cat in enumerate(CATEGORIES):
        if idx == 3:
            legend_y += 22
            lx = 28
        parts.append(f'<rect x="{lx}" y="{legend_y - 10}" width="12" height="12" rx="2" fill="{CATEGORY_COLORS[cat]}"/>')
        parts.append(
            f'<text x="{lx + 18}" y="{legend_y}" fill="#CBD5E1" font-size="11">'
            f'{html.escape(CATEGORY_LABELS[cat])} ({report.category_pct[cat]:.1f}%)</text>'
        )
        lx += 290

    parts.append("</svg>")
    return "\n".join(parts)


def render_analyze(report: CorpusReport, fmt: str = "table") -> str:
    """Dispatch analyze rendering by format."""
    fmt_norm = fmt.strip().lower()
    if fmt_norm == "table":
        return render_analyze_table(report)
    if fmt_norm == "json":
        return json.dumps(report.to_dict(include_per_turn=False), indent=2)
    if fmt_norm == "markdown":
        return render_analyze_markdown(report)
    if fmt_norm == "svg":
        return render_analyze_svg(report)
    raise ValueError(f"Unsupported analyze format '{fmt}'. Choose from: table, json, markdown, svg")


def render_simulate_table(sim: SimulationReport) -> str:
    """Render a clean compaction simulation comparison table."""
    lines: list[str] = []
    title = (
        f"ctx-profiler simulate  |  {sim.session_count} session(s)  |  "
        f"model={sim.model}  |  baseline={_fmt_int(sim.baseline_tokens)} tok ({sim.baseline_waste_ratio_pct:.2f}% waste)"
    )
    lines.append("=" * max(92, len(title)))
    lines.append(title)
    lines.append("=" * max(92, len(title)))
    lines.append(
        f"{'Policy':<22} {'Before Tok':>13} {'After Tok':>13} {'Saved Tok':>13} "
        f"{'Reduction':>10} {'After Waste':>12} {'$/100 Sess':>12}"
    )
    lines.append("-" * 100)
    for p in sim.policies:
        lines.append(
            f"{p.policy:<22} {_fmt_int(p.before_tokens):>13} {_fmt_int(p.after_tokens):>13} "
            f"{_fmt_int(p.tokens_saved):>13} {p.reduction_pct:>9.2f}% "
            f"{p.after_waste_ratio_pct:>11.2f}% {_fmt_usd(p.savings_per_100_sessions_usd):>12}"
        )
    lines.append("-" * 100)
    lines.append(
        f"Pricing ({sim.model}): input=${sim.pricing.input_price_per_m:.3f}/1M, "
        f"cached=${sim.pricing.cached_price_per_m:.3f}/1M, output=${sim.pricing.output_price_per_m:.3f}/1M"
    )
    return "\n".join(lines)


def render_simulate_markdown(sim: SimulationReport) -> str:
    """Render simulation table as Markdown."""
    lines = [
        f"# ctx-profiler Compaction Simulation (`{sim.target}`)",
        "",
        f"- **Sessions:** {sim.session_count} | **Model:** `{sim.model}` | **Baseline:** `{_fmt_int(sim.baseline_tokens)}` tokens (`{sim.baseline_waste_ratio_pct:.2f}%` waste, `{_fmt_usd(sim.baseline_cost_usd)}` total)",
        "",
        "| Policy | Before Tokens | After Tokens | Tokens Saved | Reduction % | After Waste % | Est. Savings / 100 Sessions |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for p in sim.policies:
        lines.append(
            f"| `{p.policy}` | {_fmt_int(p.before_tokens)} | {_fmt_int(p.after_tokens)} | "
            f"{_fmt_int(p.tokens_saved)} | {p.reduction_pct:.2f}% | {p.after_waste_ratio_pct:.2f}% | "
            f"{_fmt_usd(p.savings_per_100_sessions_usd)} |"
        )
    return "\n".join(lines)


def render_simulate_csv(sim: SimulationReport) -> str:
    """Render simulation comparison rows as CSV."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        [
            "policy",
            "description",
            "model",
            "session_count",
            "before_tokens",
            "after_tokens",
            "tokens_saved",
            "reduction_pct",
            "before_waste_ratio_pct",
            "after_waste_ratio_pct",
            "before_cost_usd",
            "after_cost_usd",
            "savings_per_session_usd",
            "savings_per_100_sessions_usd",
        ]
    )
    for p in sim.policies:
        writer.writerow(
            [
                p.policy,
                p.description,
                sim.model,
                sim.session_count,
                p.before_tokens,
                p.after_tokens,
                p.tokens_saved,
                f"{p.reduction_pct:.4f}",
                f"{p.before_waste_ratio_pct:.4f}",
                f"{p.after_waste_ratio_pct:.4f}",
                f"{p.before_cost_usd:.6f}",
                f"{p.after_cost_usd:.6f}",
                f"{p.savings_per_session_usd:.6f}",
                f"{p.savings_per_100_sessions_usd:.4f}",
            ]
        )
    return buf.getvalue()


def render_simulate(sim: SimulationReport, fmt: str = "table") -> str:
    """Dispatch simulation rendering by format."""
    fmt_norm = fmt.strip().lower()
    if fmt_norm == "table":
        return render_simulate_table(sim)
    if fmt_norm == "json":
        return json.dumps(sim.to_dict(), indent=2)
    if fmt_norm == "markdown":
        return render_simulate_markdown(sim)
    if fmt_norm == "csv":
        return render_simulate_csv(sim)
    raise ValueError(f"Unsupported simulate format '{fmt}'. Choose from: table, json, markdown, csv")
