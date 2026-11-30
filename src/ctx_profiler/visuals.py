"""Publication-ready chart (matplotlib) and animated terminal demo GIF (Pillow)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ctx_profiler.models import (
    CATEGORIES,
    CATEGORY_LABELS,
    WASTE_CATEGORIES,
    CorpusReport,
    SimulationReport,
)
from ctx_profiler.renderers import CATEGORY_COLORS


def _short_session_label(session_id: str, agent_format: str) -> str:
    clean = session_id
    for prefix in ("01_", "02_", "03_", "04_", "05_", "06_"):
        if clean.startswith(prefix):
            clean = clean[len(prefix) :]
            break
    label_map = {
        "claude_code_fastapi_debug": "FastAPI Debug",
        "codex_ts_refactor": "TS Refactor",
        "cline_multi_file_search_edit": "React Grid Edit",
        "claude_code_mcp_heavy_workspace": "40-MCP Workspace",
        "openclaw_qwen_think_loop": "Qwen <think> Loop",
        "openai_trace_monorepo_migration": "Monorepo Migration",
    }
    base = label_map.get(clean, clean.replace("_", " "))
    return f"{base}\n({agent_format})"


def _fmt_tok(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}k"
    return str(n)


def generate_breakdown_png(
    report: CorpusReport,
    sim: SimulationReport,
    out_path: str | Path,
) -> Path:
    """Render a publication-grade 2-panel context waste breakdown & compaction chart."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    target_path = Path(out_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    bg = "#0B1120"
    panel_bg = "#111827"
    text_primary = "#F8FAFC"
    text_muted = "#94A3B8"
    grid_color = "#1F2937"

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#1F2937",
            "axes.linewidth": 0.9,
        }
    )

    fig = plt.figure(figsize=(15.5, 7.6), dpi=180, facecolor=bg)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.38, 1.0], wspace=0.30, left=0.145, right=0.955, top=0.80, bottom=0.17)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    for ax in (ax1, ax2):
        ax.set_facecolor(panel_bg)
        ax.tick_params(colors=text_muted, labelsize=9.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#334155")
        ax.spines["bottom"].set_color("#334155")

    # --- Left Panel: 100% Stacked Horizontal Bars ---
    rows: list[tuple[str, dict[str, float], float, int]] = [
        (
            _short_session_label(s.session_id, s.agent_format),
            s.category_pct,
            s.waste_ratio_pct,
            s.total_session_tokens,
        )
        for s in report.sessions
    ]
    rows.append(("CORPUS TOTAL\n(all 6 logs)", report.category_pct, report.waste_ratio_pct, report.total_session_tokens))
    rows_rev = list(reversed(rows))

    y_pos = list(range(len(rows_rev)))
    left_accum = [0.0] * len(rows_rev)

    for cat in CATEGORIES:
        vals = [r[1][cat] for r in rows_rev]
        ax1.barh(
            y_pos,
            vals,
            left=left_accum,
            height=0.60,
            color=CATEGORY_COLORS[cat],
            edgecolor=panel_bg,
            linewidth=0.7,
            label=CATEGORY_LABELS[cat],
        )
        # In-bar percentage labels for prominent slices (>=11%)
        for idx, val in enumerate(vals):
            if val >= 11.0:
                ax1.text(
                    left_accum[idx] + val / 2.0,
                    y_pos[idx],
                    f"{val:.0f}%",
                    ha="center",
                    va="center",
                    color="#FFFFFF",
                    fontsize=8.5,
                    fontweight="bold",
                )
        left_accum = [a + b for a, b in zip(left_accum, vals)]

    # Annotate exact Waste % and token volume on the right of each bar
    for idx, (_, _, waste_pct, tot_tok) in enumerate(rows_rev):
        w_color = "#F87171" if waste_pct >= 35 else ("#FBBF24" if waste_pct >= 20 else "#34D399")
        ax1.text(
            101.8,
            y_pos[idx] + 0.11,
            f"{waste_pct:.1f}% waste",
            ha="left",
            va="center",
            color=w_color,
            fontsize=8.6,
            fontweight="bold",
        )
        ax1.text(
            101.8,
            y_pos[idx] - 0.16,
            f"{_fmt_tok(tot_tok)} tok",
            ha="left",
            va="center",
            color=text_muted,
            fontsize=8.0,
        )

    # Separator above CORPUS TOTAL
    ax1.axhline(0.5, color="#475569", linestyle="--", linewidth=0.9, alpha=0.8)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([r[0] for r in rows_rev], color=text_primary, fontsize=9.2)
    ax1.set_xlim(0, 124)
    ax1.set_xticks([0, 25, 50, 75, 100])
    ax1.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax1.xaxis.grid(True, color=grid_color, linestyle="-", linewidth=0.7)
    ax1.set_axisbelow(True)
    ax1.set_title(
        "MECE Token Attribution by Coding-Agent Session (100% Exact Sum)",
        color=text_primary,
        fontsize=11.5,
        fontweight="bold",
        loc="left",
        pad=12,
    )

    # --- Right Panel: Compaction Simulator Reductions ---
    pols = list(reversed(sim.policies))
    p_y = list(range(len(pols)))
    p_reds = [p.reduction_pct for p in pols]
    p_colors = ["#10B981" if p.policy == "combined-all" else "#38BDF8" for p in pols]

    bars = ax2.barh(p_y, p_reds, height=0.56, color=p_colors, edgecolor=panel_bg, linewidth=0.8)
    max_red = max(p_reds) if p_reds else 50.0
    ax2.set_xlim(0, max(65.0, max_red * 1.46))

    for bar, pol in zip(bars, pols):
        w = bar.get_width()
        is_comb = pol.policy == "combined-all"
        ax2.text(
            w + 1.2,
            bar.get_y() + bar.get_height() / 2.0 + 0.11,
            f"-{pol.reduction_pct:.1f}%  ({_fmt_tok(pol.tokens_saved)} tok)",
            ha="left",
            va="center",
            color="#34D399" if is_comb else text_primary,
            fontsize=8.8,
            fontweight="bold" if is_comb else "normal",
        )
        ax2.text(
            w + 1.2,
            bar.get_y() + bar.get_height() / 2.0 - 0.16,
            f"saves ${pol.savings_per_100_sessions_usd:.2f} / 100 sessions",
            ha="left",
            va="center",
            color=text_muted,
            fontsize=8.0,
        )

    ax2.set_yticks(p_y)
    ax2.set_yticklabels([p.policy for p in pols], color=text_primary, fontsize=9.3, family="DejaVu Sans Mono")
    ax2.xaxis.grid(True, color=grid_color, linestyle="-", linewidth=0.7)
    ax2.set_axisbelow(True)
    ax2.set_xlabel("Total Token Reduction (%)", color=text_muted, fontsize=9.5, labelpad=6)
    ax2.set_title(
        f"Compaction Simulator Impact ({sim.model})",
        color=text_primary,
        fontsize=11.5,
        fontweight="bold",
        loc="left",
        pad=12,
    )

    # --- Header & Unified Legend ---
    combined = next((p for p in sim.policies if p.policy == "combined-all"), sim.policies[-1])
    fig.text(
        0.04,
        0.935,
        "ctx-profiler  |  E2 Coding-Agent Context Waste Benchmark",
        color=text_primary,
        fontsize=17,
        fontweight="bold",
    )
    fig.text(
        0.04,
        0.885,
        (
            f"{report.total_sessions} realistic multi-agent sessions ({report.total_turns} turns)  ·  "
            f"{report.total_session_tokens:,} total tokens  ·  "
            f"{report.waste_ratio_pct:.1f}% pure waste  ·  "
            f"combined-all cuts {combined.reduction_pct:.1f}% tokens (${combined.savings_per_100_sessions_usd:.2f} saved / 100 sessions)"
        ),
        color="#CBD5E1",
        fontsize=10.5,
    )

    legend_handles = [
        mpatches.Patch(
            color=CATEGORY_COLORS[cat],
            label=(
                f"{CATEGORY_LABELS[cat]} ({report.category_pct[cat]:.1f}%)"
                + (" [Waste]" if cat in WASTE_CATEGORIES else "")
            ),
        )
        for cat in CATEGORIES
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.50, 0.035),
        ncol=3,
        frameon=True,
        facecolor="#111827",
        edgecolor="#334155",
        labelcolor=text_primary,
        fontsize=9.0,
        handlelength=1.4,
        columnspacing=1.8,
    )

    fig.text(
        0.955,
        0.012,
        "Generated deterministically via `ctx-profiler bench`  |  Exact invariant: sum(category_tokens) == total_session_tokens",
        color="#64748B",
        fontsize=8.0,
        ha="right",
    )

    fig.savefig(target_path, dpi=180, facecolor=bg)
    plt.close(fig)
    return target_path


def _load_mono_font(size: int) -> Any:
    from PIL import ImageFont

    candidates = [
        "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/CascadiaMono.ttf",
        "C:/Windows/Fonts/lucon.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        "/System/Library/Fonts/Menlo.ttc",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _load_mono_bold_font(size: int) -> Any:
    from PIL import ImageFont

    candidates = [
        "C:/Windows/Fonts/consolab.ttf",
        "C:/Windows/Fonts/CascadiaMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return _load_mono_font(size)


def generate_demo_gif(
    report: CorpusReport,
    sim: SimulationReport,
    out_path: str | Path,
) -> Path:
    """Render an authentic dark-mode terminal animation GIF using Pillow."""
    from PIL import Image, ImageDraw

    target_path = Path(out_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    width, height = 980, 620
    bg_outer = "#090D16"
    bg_term = "#0F172A"
    bg_titlebar = "#1E293B"
    border_col = "#334155"

    c_text = "#E2E8F0"
    c_dim = "#94A3B8"
    c_prompt = "#38BDF8"
    c_cmd = "#F8FAFC"
    c_green = "#34D399"
    c_red = "#F87171"
    c_amber = "#FBBF24"
    c_purple = "#C084FC"
    c_cyan = "#22D3EE"

    font = _load_mono_font(15)
    font_bold = _load_mono_bold_font(15)
    font_title = _load_mono_bold_font(13)
    font_small = _load_mono_font(13)

    def make_canvas() -> tuple[Any, Any]:
        img = Image.new("RGB", (width, height), bg_outer)
        draw = ImageDraw.Draw(img)
        # Terminal card
        draw.rounded_rectangle([14, 14, width - 14, height - 14], radius=14, fill=bg_term, outline=border_col, width=2)
        # Titlebar
        draw.rounded_rectangle([14, 14, width - 14, 52], radius=14, fill=bg_titlebar)
        draw.rectangle([14, 38, width - 14, 52], fill=bg_titlebar)
        draw.line([(16, 52), (width - 16, 52)], fill=border_col, width=1)
        # Traffic lights
        draw.ellipse([32, 27, 44, 39], fill="#EF4444")
        draw.ellipse([52, 27, 64, 39], fill="#F59E0B")
        draw.ellipse([72, 27, 84, 39], fill="#10B981")
        draw.text((385, 25), "ctx-profiler  —  zsh  —  108x34", fill=c_dim, font=font_title)
        return img, draw

    def draw_stacked_bar(draw: Any, x: int, y: int, bar_w: int, bar_h: int) -> None:
        draw.rounded_rectangle([x, y, x + bar_w, y + bar_h], radius=5, fill="#1E293B")
        cursor = float(x)
        for cat in CATEGORIES:
            seg = (report.category_pct[cat] / 100.0) * bar_w
            if seg > 1.0:
                draw.rectangle([int(round(cursor)), y, int(round(cursor + seg)), y + bar_h], fill=CATEGORY_COLORS[cat])
                cursor += seg

    def draw_analyze_screen(
        cmd_typed: str,
        show_output_lines: int = 0,
        cursor_on: bool = True,
    ) -> Any:
        img, draw = make_canvas()
        x0 = 32
        y = 70
        draw.text((x0, y), "$ ", fill=c_prompt, font=font_bold)
        draw.text((x0 + 18, y), cmd_typed, fill=c_cmd, font=font_bold)
        if show_output_lines == 0 and cursor_on:
            cx = x0 + 18 + int(draw.textlength(cmd_typed, font=font_bold)) + 2
            draw.rectangle([cx, y + 2, cx + 9, y + 18], fill=c_prompt)
            return img

        if show_output_lines <= 0:
            return img

        y += 30
        lines: list[tuple[str, str, bool]] = [
            (
                f"ctx-profiler  |  {report.total_sessions} sessions  |  {report.total_turns} turns  |  model={report.cost.model}",
                c_cyan,
                True,
            ),
            (
                f"Total Tokens : {report.total_session_tokens:,}   "
                f"Waste Ratio : {report.waste_ratio_pct:.1f}% ({report.waste_tokens:,} tok)   "
                f"Cost : ${report.cost.total_cost_usd:.3f}",
                c_amber,
                True,
            ),
            ("__BAR__", "", False),
            (
                f"{'Category':<27} {'Type':<10} {'Tokens':>13} {'Share':>9}",
                c_dim,
                True,
            ),
            ("-" * 64, "#334155", False),
        ]
        for cat in CATEGORIES:
            kind = "WASTE" if cat in WASTE_CATEGORIES else ("OVERHEAD" if cat != "useful_new_work" else "USEFUL")
            col = c_red if cat == "file_rereads" else (
                c_amber if cat == "tool_output_bloat" else (
                    c_purple if cat == "reasoning_think_replay" else (
                        c_green if cat == "useful_new_work" else c_text
                    )
                )
            )
            lines.append(
                (
                    f"{cat:<27} {kind:<10} {report.category_tokens[cat]:>13,} {report.category_pct[cat]:>8.2f}%",
                    col,
                    cat in WASTE_CATEGORIES or cat == "useful_new_work",
                )
            )
        lines.append(("-" * 64, "#334155", False))
        lines.append(
            (
                f"{'TOTAL (exact MECE sum)':<38} {report.total_session_tokens:>13,} {'100.00%':>9}",
                c_cmd,
                True,
            )
        )
        lines.append(("", c_text, False))
        lines.append(("Top Sessions by Waste Ratio:", c_dim, True))
        top_sessions = sorted(report.sessions, key=lambda s: -s.waste_ratio_pct)[:4]
        for s in top_sessions:
            col = c_red if s.waste_ratio_pct >= 35 else c_amber
            lines.append(
                (
                    f"  {s.session_id:<36} [{s.agent_format:<11}]  {s.waste_ratio_pct:5.1f}% waste  ({s.total_session_tokens:>9,} tok)",
                    col,
                    False,
                )
            )

        for idx, (text, color, bold) in enumerate(lines[:show_output_lines]):
            if text == "__BAR__":
                draw_stacked_bar(draw, x0, y + 4, width - 64, 22)
                # Mini color legend right below bar with measured spacing (zero overlap)
                lx = x0
                ly = y + 32
                short_names = {
                    "file_rereads": "rereads",
                    "tool_output_bloat": "tool_bloat",
                    "reasoning_think_replay": "think_replay",
                    "system_and_tool_schemas": "schemas",
                    "history_replay": "history",
                    "useful_new_work": "useful",
                }
                for cat in CATEGORIES:
                    draw.rectangle([lx, ly + 2, lx + 10, ly + 12], fill=CATEGORY_COLORS[cat])
                    lbl = f"{short_names[cat]} {report.category_pct[cat]:.0f}%"
                    draw.text((lx + 14, ly), lbl, fill=c_dim, font=font_small)
                    lx += 14 + int(draw.textlength(lbl, font=font_small)) + 20
                y += 58
            else:
                draw.text((x0, y), text, fill=color, font=font_bold if bold else font)
                y += 23
        return img

    def draw_simulate_screen(
        cmd_typed: str,
        show_output_lines: int = 0,
        cursor_on: bool = True,
    ) -> Any:
        img, draw = make_canvas()
        x0 = 32
        y = 70
        draw.text((x0, y), "$ ", fill=c_prompt, font=font_bold)
        draw.text((x0 + 18, y), cmd_typed, fill=c_cmd, font=font_bold)
        if show_output_lines == 0 and cursor_on:
            cx = x0 + 18 + int(draw.textlength(cmd_typed, font=font_bold)) + 2
            draw.rectangle([cx, y + 2, cx + 9, y + 18], fill=c_prompt)
            return img

        if show_output_lines <= 0:
            return img

        y += 32
        combined = next((p for p in sim.policies if p.policy == "combined-all"), sim.policies[-1])
        lines: list[tuple[str, str, bool]] = [
            (
                f"ctx-profiler simulate  |  {sim.session_count} sessions  |  model={sim.model}",
                c_cyan,
                True,
            ),
            (
                f"Baseline : {sim.baseline_tokens:,} tokens  ({sim.baseline_waste_ratio_pct:.2f}% waste  |  ${sim.baseline_cost_usd:.3f})",
                c_dim,
                False,
            ),
            ("", c_text, False),
            (
                f"{'Policy':<21} {'Before Tok':>12} {'After Tok':>12} {'Saved':>12} {'Cut':>8} {'$/100 Sess':>12}",
                c_dim,
                True,
            ),
            ("-" * 82, "#334155", False),
        ]
        for p in sim.policies:
            is_comb = p.policy == "combined-all"
            col = c_green if is_comb else c_text
            lines.append(
                (
                    f"{p.policy:<21} {p.before_tokens:>12,} {p.after_tokens:>12,} "
                    f"{p.tokens_saved:>12,} {p.reduction_pct:>7.1f}% {'$' + f'{p.savings_per_100_sessions_usd:.2f}':>12}",
                    col,
                    is_comb,
                )
            )
        lines.append(("-" * 82, "#334155", False))
        lines.append(("", c_text, False))
        lines.append(
            (
                f"RESULT: combined-all eliminates {combined.tokens_saved:,} tokens (-{combined.reduction_pct:.1f}%)",
                c_green,
                True,
            )
        )
        lines.append(
            (
                f"        Waste Ratio drops {combined.before_waste_ratio_pct:.1f}% -> {combined.after_waste_ratio_pct:.1f}%   "
                f"Savings: ${combined.savings_per_100_sessions_usd:.2f} / 100 sessions",
                c_green,
                True,
            )
        )
        lines.append(("", c_text, False))
        lines.append(("__SAVINGS_BAR__", "", False))

        for text, color, bold in lines[:show_output_lines]:
            if text == "__SAVINGS_BAR__":
                bw = width - 64
                draw.text((x0, y), "Before vs After (combined-all):", fill=c_dim, font=font_small)
                y += 22
                # Before bar
                draw.rounded_rectangle([x0, y, x0 + bw, y + 20], radius=4, fill="#EF4444")
                draw.text((x0 + 10, y + 2), f"BEFORE  {combined.before_tokens:,} tok (100%)", fill="#FFFFFF", font=font_small)
                y += 28
                after_w = max(80, int(bw * (combined.after_tokens / max(1, combined.before_tokens))))
                draw.rounded_rectangle([x0, y, x0 + bw, y + 20], radius=4, fill="#1E293B")
                draw.rounded_rectangle([x0, y, x0 + after_w, y + 20], radius=4, fill="#10B981")
                draw.text(
                    (x0 + 10, y + 2),
                    f"AFTER   {combined.after_tokens:,} tok ({100.0 - combined.reduction_pct:.1f}%)",
                    fill="#052E16",
                    font=font_small,
                )
                draw.text(
                    (x0 + after_w + 12, y + 2),
                    f"-{combined.reduction_pct:.1f}% saved",
                    fill=c_green,
                    font=font_small,
                )
                y += 30
            else:
                draw.text((x0, y), text, fill=color, font=font_bold if bold else font)
                y += 25
        return img

    frames: list[Any] = []
    durations: list[int] = []

    # Scene 1: Type `ctx-profiler analyze fixtures/`
    cmd1 = "ctx-profiler analyze fixtures/"
    for step in (0, 6, 13, 21, len(cmd1)):
        frames.append(draw_analyze_screen(cmd1[:step], show_output_lines=0, cursor_on=True))
        durations.append(160 if step < len(cmd1) else 320)

    # Reveal analyze output progressively
    for reveal in (3, 9, 13, 19):
        frames.append(draw_analyze_screen(cmd1, show_output_lines=reveal, cursor_on=False))
        durations.append(180 if reveal < 19 else 2600)

    # Scene 2: Type `ctx-profiler simulate fixtures/ --model claude-sonnet-4`
    cmd2 = "ctx-profiler simulate fixtures/ --model claude-sonnet-4"
    for step in (0, 12, 24, 38, len(cmd2)):
        frames.append(draw_simulate_screen(cmd2[:step], show_output_lines=0, cursor_on=True))
        durations.append(150 if step < len(cmd2) else 320)

    # Reveal simulate output progressively
    for reveal in (5, 10, 14, 16):
        frames.append(draw_simulate_screen(cmd2, show_output_lines=reveal, cursor_on=False))
        durations.append(190 if reveal < 16 else 3200)

    palette_frames = [f.convert("P", palette=Image.ADAPTIVE, colors=64) for f in frames]
    palette_frames[0].save(
        target_path,
        save_all=True,
        append_images=palette_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    return target_path
