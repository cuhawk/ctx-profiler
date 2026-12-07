"""Compare context usage and evaluate CI budgets for two transcript corpora."""

from __future__ import annotations

import json
import math
from html import escape
from pathlib import Path
from typing import Any

from ctx_profiler.attribution import analyze_path
from ctx_profiler.models import CATEGORIES, DEFAULT_TOOL_BLOAT_THRESHOLD, WASTE_CATEGORIES, CorpusReport
from ctx_profiler.pricing import DEFAULT_MODEL


def _summarize(report: CorpusReport) -> dict[str, Any]:
    return {
        "path": report.target,
        "sessions": report.total_sessions,
        "total_tokens": report.total_session_tokens,
        "wasted_tokens": report.waste_tokens,
        "waste_pct": report.waste_ratio_pct,
        "estimated_cost_usd": report.cost.total_cost_usd,
        "category_tokens": report.category_tokens,
    }


def _exceeds(value: float, limit: float) -> bool:
    # Treat floating-point rounding at an exact budget boundary as equality.
    return value > limit and not math.isclose(value, limit, rel_tol=1e-12)


def diff_sessions(
    baseline: str | Path,
    candidate: str | Path,
    *,
    agent: str = "auto",
    model: str = DEFAULT_MODEL,
    input_price: float | None = None,
    cached_price: float | None = None,
    output_price: float | None = None,
    tool_bloat_threshold: int = DEFAULT_TOOL_BLOAT_THRESHOLD,
    max_waste_pct: float | None = None,
    max_waste_delta_pct: float | None = None,
    max_cost_delta_usd: float | None = None,
    fail_on_regression: bool = False,
) -> dict[str, Any]:
    """Compare corpus totals. Waste-rate deltas are in percentage points."""
    limits = {
        "max_waste_pct": max_waste_pct,
        "max_waste_delta_pct": max_waste_delta_pct,
        "max_cost_delta_usd": max_cost_delta_usd,
    }
    for name, value in limits.items():
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
            raise ValueError(f"{name} must be a finite number")
    if max_waste_pct is not None and not 0 <= max_waste_pct <= 100:
        raise ValueError("max_waste_pct must be between 0 and 100")
    for name, value in (
        ("input_price", input_price), ("cached_price", cached_price), ("output_price", output_price)
    ):
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
            raise ValueError(f"{name} must be a finite non-negative number")
    if not isinstance(fail_on_regression, bool):
        raise ValueError("fail_on_regression must be a boolean")

    options = {
        "agent": agent,
        "model": model,
        "input_price": input_price,
        "cached_price": cached_price,
        "output_price": output_price,
        "tool_bloat_threshold": tool_bloat_threshold,
    }
    before = _summarize(analyze_path(baseline, **options))
    after = _summarize(analyze_path(candidate, **options))
    delta = {
        metric: after[metric] - before[metric]
        for metric in ("sessions", "total_tokens", "wasted_tokens", "waste_pct", "estimated_cost_usd")
    }
    delta["category_tokens"] = {
        category: after["category_tokens"][category] - before["category_tokens"][category]
        for category in CATEGORIES
    }
    waste_changes = [
        {"category": name, "delta_tokens": delta["category_tokens"][name]}
        for name in WASTE_CATEGORIES
        if delta["category_tokens"][name]
    ]
    ranked = sorted(waste_changes, key=lambda item: (-abs(item["delta_tokens"]), item["category"]))
    regressions = [
        metric for metric in ("wasted_tokens", "waste_pct", "estimated_cost_usd")
        if _exceeds(delta[metric], 0)
    ]
    budget_values = {
        "max_waste_pct": after["waste_pct"],
        "max_waste_delta_pct": delta["waste_pct"],
        "max_cost_delta_usd": delta["estimated_cost_usd"],
    }
    breaches = [
        {"gate": name, "actual": budget_values[name], "limit": limit}
        for name, limit in limits.items()
        if limit is not None and _exceeds(budget_values[name], limit)
    ]
    if fail_on_regression and regressions:
        breaches.append({"gate": "fail_on_regression", "metrics": regressions})

    return {
        "baseline": before,
        "candidate": after,
        "delta": delta,
        "top_regressed_categories": [item for item in ranked if item["delta_tokens"] > 0],
        "top_improved_categories": [item for item in ranked if item["delta_tokens"] < 0],
        "regression_metrics": regressions,
        "budget": {
            "passed": not breaches,
            "limits": {**limits, "fail_on_regression": fail_on_regression},
            "breaches": breaches,
        },
    }


def render_diff(report: dict[str, Any], fmt: str = "markdown") -> str:
    """Render the comparison and any breaches as Markdown or JSON."""
    if fmt == "json":
        return json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    if fmt != "markdown":
        raise ValueError(f"Unsupported diff format '{fmt}'")

    baseline, candidate, delta = (report[key] for key in ("baseline", "candidate", "delta"))
    lines = ["# Context regression diff", ""]
    for label, side in (("Baseline", baseline), ("Candidate", candidate)):
        path = escape(side["path"]).replace("\n", " ").replace("\r", " ").replace("`", "&#96;")
        lines.append(f"- {label} <code>{path}</code>")
    lines.extend([
        "",
        "| Metric | Baseline | Candidate | Change |",
        "| --- | ---: | ---: | ---: |",
        f'| Sessions | {baseline["sessions"]:,} | {candidate["sessions"]:,} | {delta["sessions"]:+,} |',
        f'| Total tokens | {baseline["total_tokens"]:,} | {candidate["total_tokens"]:,} | {delta["total_tokens"]:+,} |',
        f'| Wasted tokens | {baseline["wasted_tokens"]:,} | {candidate["wasted_tokens"]:,} | {delta["wasted_tokens"]:+,} |',
        f'| Waste rate | {baseline["waste_pct"]:.3f}% | {candidate["waste_pct"]:.3f}% | {delta["waste_pct"]:+.3f} pp |',
        f'| Estimated cost (USD) | {baseline["estimated_cost_usd"]:.8g} | {candidate["estimated_cost_usd"]:.8g} | {delta["estimated_cost_usd"]:+.8g} |',
        "",
        "## MECE token attribution",
        "",
        "| Category | Baseline | Candidate | Change |",
        "| --- | ---: | ---: | ---: |",
    ])
    for name in CATEGORIES:
        start, end, change = (side["category_tokens"][name] for side in (baseline, candidate, delta))
        lines.append(f"| {name} | {start:,} | {end:,} | {change:+,} |")

    for title, key in (
        ("Top waste regressions", "top_regressed_categories"),
        ("Top waste improvements", "top_improved_categories"),
    ):
        lines.extend(["", f"## {title}", ""])
        changes = [f'- {item["category"]} ({item["delta_tokens"]:+,} tokens)' for item in report[key]]
        lines.extend(changes or ["None."])

    budget = report["budget"]
    lines.extend(["", f'## CI budget {"passed" if budget["passed"] else "failed"}'])
    if budget["breaches"]:
        lines.append("")
    for breach in budget["breaches"]:
        if breach["gate"] == "fail_on_regression":
            lines.append(f'- fail_on_regression detected increases in {", ".join(breach["metrics"])}.')
        else:
            lines.append(f'- {breach["gate"]} measured {breach["actual"]:.8g} against a limit of {breach["limit"]:.8g}.')
    return "\n".join(lines)
