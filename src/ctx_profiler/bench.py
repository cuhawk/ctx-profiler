"""Reproducible E2 Context Waste Benchmark runner."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from ctx_profiler.attribution import analyze_path
from ctx_profiler.models import CATEGORIES, DEFAULT_TOOL_BLOAT_THRESHOLD
from ctx_profiler.pricing import DEFAULT_MODEL
from ctx_profiler.simulator import simulate_path


def _resolve_default_fixtures_dir() -> Path:
    cwd_fixtures = Path.cwd() / "fixtures"
    if cwd_fixtures.is_dir():
        return cwd_fixtures
    pkg_root = Path(__file__).resolve().parents[2]
    repo_fixtures = pkg_root / "fixtures"
    if repo_fixtures.is_dir():
        return repo_fixtures
    raise FileNotFoundError(
        "Could not locate fixtures/ directory. Pass --fixtures <dir> explicitly."
    )


def run_benchmark(
    *,
    fixtures_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    model: str = DEFAULT_MODEL,
    tool_bloat_threshold: int = DEFAULT_TOOL_BLOAT_THRESHOLD,
    generate_assets: bool = True,
) -> dict[str, Any]:
    """Run the reproducible E2 benchmark over fixtures and write CSV, JSON, PNG, and GIF."""
    fix_dir = Path(fixtures_dir) if fixtures_dir is not None else _resolve_default_fixtures_dir()
    base_out = Path(out_dir) if out_dir is not None else fix_dir.parent

    bench_dir = base_out / "benchmarks"
    assets_dir = base_out / "assets"
    bench_dir.mkdir(parents=True, exist_ok=True)

    corpus = analyze_path(
        fix_dir,
        agent="auto",
        model=model,
        tool_bloat_threshold=tool_bloat_threshold,
    )
    sim = simulate_path(
        fix_dir,
        agent="auto",
        model=model,
        tool_bloat_threshold=tool_bloat_threshold,
    )

    # Also compute per-session combined-all reduction for the CSV breakdown.
    per_session_combined: dict[str, tuple[int, float]] = {}
    for s in corpus.sessions:
        s_sim = simulate_path(
            s.path,
            agent=s.agent_format,
            model=model,
            tool_bloat_threshold=tool_bloat_threshold,
        )
        comb = next(p for p in s_sim.policies if p.policy == "combined-all")
        per_session_combined[s.session_id] = (comb.tokens_saved, comb.reduction_pct)

    csv_path = bench_dir / "context_waste_report.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(
            [
                "session_id",
                "agent_format",
                "turns",
                "total_session_tokens",
                "total_input_tokens",
                "cached_input_tokens",
                "total_output_tokens",
                *CATEGORIES,
                "waste_tokens",
                "waste_ratio_pct",
                "est_cost_usd",
                "uncached_list_cost_usd",
                "combined_all_tokens_saved",
                "combined_all_reduction_pct",
            ]
        )
        for s in corpus.sessions:
            saved_tok, red_pct = per_session_combined[s.session_id]
            writer.writerow(
                [
                    s.session_id,
                    s.agent_format,
                    s.turns,
                    s.total_session_tokens,
                    s.total_input_tokens,
                    s.cached_input_tokens,
                    s.total_output_tokens,
                    *(s.category_tokens[c] for c in CATEGORIES),
                    s.waste_tokens,
                    f"{s.waste_ratio_pct:.4f}",
                    f"{s.cost.total_cost_usd:.6f}",
                    f"{s.cost.uncached_list_cost_usd:.6f}",
                    saved_tok,
                    f"{red_pct:.4f}",
                ]
            )
        corpus_comb = next(p for p in sim.policies if p.policy == "combined-all")
        writer.writerow(
            [
                "CORPUS_TOTAL",
                "all",
                corpus.total_turns,
                corpus.total_session_tokens,
                corpus.total_input_tokens,
                corpus.cached_input_tokens,
                corpus.total_output_tokens,
                *(corpus.category_tokens[c] for c in CATEGORIES),
                corpus.waste_tokens,
                f"{corpus.waste_ratio_pct:.4f}",
                f"{corpus.cost.total_cost_usd:.6f}",
                f"{corpus.cost.uncached_list_cost_usd:.6f}",
                corpus_comb.tokens_saved,
                f"{corpus_comb.reduction_pct:.4f}",
            ]
        )

    json_path = bench_dir / "context_waste_report.json"
    json_payload = {
        "benchmark": "E2 Context Waste Benchmark",
        "model": model,
        "tool_bloat_threshold": tool_bloat_threshold,
        "corpus": corpus.to_dict(include_per_turn=False),
        "simulation": sim.to_dict(),
    }
    json_path.write_text(json.dumps(json_payload, indent=2) + "\n", encoding="utf-8")

    png_path: Path | None = None
    gif_path: Path | None = None
    if generate_assets:
        assets_dir.mkdir(parents=True, exist_ok=True)
        from ctx_profiler.visuals import generate_breakdown_png, generate_demo_gif

        png_path = generate_breakdown_png(corpus, sim, assets_dir / "context_waste_breakdown.png")
        gif_path = generate_demo_gif(corpus, sim, assets_dir / "demo.gif")

    return {
        "csv_path": str(csv_path),
        "json_path": str(json_path),
        "png_path": str(png_path) if png_path else None,
        "gif_path": str(gif_path) if gif_path else None,
        "corpus": corpus,
        "simulation": sim,
    }
