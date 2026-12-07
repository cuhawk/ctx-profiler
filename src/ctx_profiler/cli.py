"""Command-line interface for ctx-profiler."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from ctx_profiler import __version__
from ctx_profiler.attribution import analyze_path
from ctx_profiler.bench import run_benchmark
from ctx_profiler.diffing import diff_sessions, render_diff
from ctx_profiler.mcp_server import serve_stdio
from ctx_profiler.models import DEFAULT_TOOL_BLOAT_THRESHOLD
from ctx_profiler.parsers import SUPPORTED_AGENTS
from ctx_profiler.pricing import DEFAULT_MODEL, MODEL_PRICING_CATALOG
from ctx_profiler.renderers import render_analyze, render_simulate, render_simulate_csv
from ctx_profiler.simulator import simulate_path


def _add_common_pricing_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--agent",
        choices=list(SUPPORTED_AGENTS),
        default="auto",
        help="Agent transcript format (default: auto).",
    )
    parser.add_argument(
        "--model",
        choices=list(MODEL_PRICING_CATALOG.keys()),
        default=DEFAULT_MODEL,
        help=f"Model pricing profile (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--input-price",
        type=float,
        default=None,
        help="Override uncached input price in USD per 1M tokens.",
    )
    parser.add_argument(
        "--cached-price",
        type=float,
        default=None,
        help="Override cached input price in USD per 1M tokens.",
    )
    parser.add_argument(
        "--output-price",
        type=float,
        default=None,
        help="Override output price in USD per 1M tokens.",
    )
    parser.add_argument(
        "--tool-bloat-threshold",
        type=int,
        default=DEFAULT_TOOL_BLOAT_THRESHOLD,
        help=f"Token threshold above which tool output counts as bloat (default: {DEFAULT_TOOL_BLOAT_THRESHOLD}).",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ctx-profiler",
        description="Context engineering & token economics profiler for coding agents.",
    )
    parser.add_argument("--version", action="version", version=f"ctx-profiler {__version__}")

    subparsers = parser.add_subparsers(dest="command", required=True)

    # analyze
    p_analyze = subparsers.add_parser(
        "analyze",
        help="Attribute every token in coding-agent session log(s) across 6 MECE categories.",
    )
    p_analyze.add_argument("path", help="Path to a session log file (.jsonl/.json) or directory.")
    p_analyze.add_argument(
        "--format",
        choices=["table", "json", "markdown", "svg"],
        default="table",
        help="Output format (default: table).",
    )
    _add_common_pricing_args(p_analyze)
    p_analyze.add_argument("--out", default=None, help="Write formatted report to a file.")

    # simulate
    p_sim = subparsers.add_parser(
        "simulate",
        help="Simulate 5 deterministic context-compaction policies and estimate dollar savings.",
    )
    p_sim.add_argument("path", help="Path to a session log file (.jsonl/.json) or directory.")
    p_sim.add_argument(
        "--format",
        choices=["table", "json", "markdown", "csv"],
        default="table",
        help="Output format (default: table).",
    )
    _add_common_pricing_args(p_sim)
    p_sim.add_argument("--csv", dest="csv_out", default=None, help="Also export simulation table to CSV file.")
    p_sim.add_argument("--out", default=None, help="Write formatted output to a file.")

    p_diff = subparsers.add_parser("diff", help="Compare baseline and candidate session logs and enforce CI budgets.")
    p_diff.add_argument("baseline", help="Baseline transcript file or directory.")
    p_diff.add_argument("candidate", help="Candidate transcript file or directory.")
    p_diff.add_argument("--format", choices=["markdown", "json"], default="markdown", help="Output format (default: markdown).")
    p_diff.add_argument("--out", help="Write the report to this file instead of stdout.")
    p_diff.add_argument("--max-waste-pct", type=float, help="Maximum candidate waste rate in percent.")
    p_diff.add_argument("--max-waste-delta-pct", type=float, help="Maximum waste-rate increase in percentage points.")
    p_diff.add_argument("--max-cost-delta-usd", type=float, help="Maximum estimated cost increase in USD.")
    p_diff.add_argument(
        "--fail-on-regression", action="store_true", help="Require waste tokens, waste rate, and cost to stay flat or decrease."
    )
    _add_common_pricing_args(p_diff)

    # mcp
    subparsers.add_parser(
        "mcp",
        help="Start minimal stdio JSON-RPC 2.0 MCP server (analyze_session_log, simulate_compaction, diff_sessions).",
    )

    # bench
    p_bench = subparsers.add_parser(
        "bench",
        help="Run the reproducible E2 Context Waste Benchmark across shipped fixtures.",
    )
    p_bench.add_argument("--fixtures", default=None, help="Path to fixture log directory (default: ./fixtures).")
    p_bench.add_argument("--out-dir", default=None, help="Project output root (default: parent of fixtures).")
    p_bench.add_argument(
        "--model",
        choices=list(MODEL_PRICING_CATALOG.keys()),
        default=DEFAULT_MODEL,
        help=f"Model pricing profile for benchmark (default: {DEFAULT_MODEL}).",
    )
    p_bench.add_argument(
        "--tool-bloat-threshold",
        type=int,
        default=DEFAULT_TOOL_BLOAT_THRESHOLD,
        help=f"Token threshold for tool output bloat (default: {DEFAULT_TOOL_BLOAT_THRESHOLD}).",
    )
    p_bench.add_argument(
        "--no-assets",
        action="store_true",
        help="Skip generating PNG/GIF visual assets (CSV + JSON only).",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "analyze":
            report = analyze_path(
                args.path,
                agent=args.agent,
                model=args.model,
                input_price=args.input_price,
                cached_price=args.cached_price,
                output_price=args.output_price,
                tool_bloat_threshold=args.tool_bloat_threshold,
            )
            rendered = render_analyze(report, fmt=args.format)
            if args.out:
                out_path = Path(args.out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(rendered + "\n", encoding="utf-8")
                sys.stdout.write(f"Wrote {args.format} report to {out_path}\n")
            else:
                sys.stdout.write(rendered + "\n")
            return 0

        if args.command == "simulate":
            sim = simulate_path(
                args.path,
                agent=args.agent,
                model=args.model,
                input_price=args.input_price,
                cached_price=args.cached_price,
                output_price=args.output_price,
                tool_bloat_threshold=args.tool_bloat_threshold,
            )
            rendered = render_simulate(sim, fmt=args.format)
            if args.csv_out:
                csv_path = Path(args.csv_out)
                csv_path.parent.mkdir(parents=True, exist_ok=True)
                csv_path.write_text(render_simulate_csv(sim), encoding="utf-8")
            if args.out:
                out_path = Path(args.out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(rendered + "\n", encoding="utf-8")
                sys.stdout.write(f"Wrote {args.format} simulation report to {out_path}\n")
            else:
                sys.stdout.write(rendered + "\n")
            return 0

        if args.command == "diff":
            comparison = diff_sessions(
                args.baseline,
                args.candidate,
                agent=args.agent,
                model=args.model,
                input_price=args.input_price,
                cached_price=args.cached_price,
                output_price=args.output_price,
                tool_bloat_threshold=args.tool_bloat_threshold,
                max_waste_pct=args.max_waste_pct,
                max_waste_delta_pct=args.max_waste_delta_pct,
                max_cost_delta_usd=args.max_cost_delta_usd,
                fail_on_regression=args.fail_on_regression,
            )
            rendered = render_diff(comparison, fmt=args.format)
            if args.out:
                out_path = Path(args.out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(rendered + "\n", encoding="utf-8")
            else:
                sys.stdout.write(rendered + "\n")
            return 0 if comparison["budget"]["passed"] else 2

        if args.command == "mcp":
            return serve_stdio()

        if args.command == "bench":
            result = run_benchmark(
                fixtures_dir=args.fixtures,
                out_dir=args.out_dir,
                model=args.model,
                tool_bloat_threshold=args.tool_bloat_threshold,
                generate_assets=not args.no_assets,
            )
            sys.stdout.write(render_analyze(result["corpus"], fmt="table") + "\n\n")
            sys.stdout.write(render_simulate(result["simulation"], fmt="table") + "\n\n")
            sys.stdout.write(f"CSV  : {result['csv_path']}\n")
            sys.stdout.write(f"JSON : {result['json_path']}\n")
            if result["png_path"]:
                sys.stdout.write(f"PNG  : {result['png_path']}\n")
            if result["gif_path"]:
                sys.stdout.write(f"GIF  : {result['gif_path']}\n")
            return 0

    except (FileNotFoundError, ValueError) as exc:
        sys.stderr.write(f"ctx-profiler error: {exc}\n")
        return 2
    except Exception as exc:
        sys.stderr.write(f"ctx-profiler unexpected error: {exc}\n")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
