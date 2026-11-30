---
name: ctx-profiler
description: Profile coding-agent session logs (Claude Code, Codex, Cline/Roo, OpenClaw, OpenAI traces) to attribute every single token across 6 MECE categories, compute waste ratio and dollar cost, and simulate 5 compaction policies.
---

# ctx-profiler Agent Skill

Use `ctx-profiler` whenever you want to diagnose why a coding-agent session burned too many tokens, hit context-window limits early, or incurred unexpected API spend.

## Quick Commands

1. **Profile a single session or directory of logs:**
   ```bash
   ctx-profiler analyze ~/.claude/projects/<project>/ --model claude-sonnet-4
   ctx-profiler analyze ~/.codex/sessions/ --agent codex --model gpt-5
   ctx-profiler analyze path/to/api_conversation_history.json --agent cline
   ```
   Supported `--format`: `table`, `json`, `markdown`, `svg` (with optional `--out <file>`).

2. **Simulate 5 deterministic compaction policies:**
   ```bash
   ctx-profiler simulate <path_or_dir> --model claude-sonnet-4 --csv compaction_savings.csv
   ```
   Policies simulated:
   - `dedup-rereads` — omit unchanged duplicate file reads with a context pointer
   - `cap-tool-output-2k` — cap oversized shell/grep/ls/test dumps at 2,000 tokens (head+tail)
   - `strip-think-replay` — prevent prior-turn `<think>` / reasoning blocks from re-entering history
   - `lazy-mcp-schemas` — defer unused MCP/tool JSON schemas via on-demand tool search
   - `combined-all` — apply all four optimizations together

3. **Run natively as an MCP server (`stdio` JSON-RPC 2.0):**
   ```bash
   ctx-profiler mcp
   ```
   Exposes `analyze_session_log` and `simulate_compaction`.

## Decision Rules After Profiling

- **`file_rereads > 15%`**: Stop re-reading unchanged files; cite line ranges already in context or use targeted grep/slices.
- **`tool_output_bloat > 15%`**: Pipe verbose `pytest -vv`, `tsc`, `rg`, or `ls -R` outputs through `tail -n 60`, `-q`, or targeted filters before returning to the model.
- **`reasoning_think_replay > 10%`**: Strip `<think>...</think>` and prior reasoning blocks from assistant history before the next turn.
- **`system_and_tool_schemas > 20%`**: Disable unused MCP servers for the task or switch to lazy on-demand tool loading.
