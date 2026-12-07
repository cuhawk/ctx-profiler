# Changelog

## 0.2.0

- Add `ctx-profiler diff` for transcript files and directories, with Markdown and JSON reports, MECE token deltas, and ranked waste changes.
- Add configurable CI budget gates for candidate waste rate, waste-rate change, estimated cost change, and any regression in waste or cost.
- Expose the comparison and budget results through the MCP `diff_sessions` tool.
- Harden Codex CLI rollout parsing for out-of-order tool results, duplicate token snapshots, mirrored events, and custom tool outputs. Include a sanitized rollout example.

- Add Gemini CLI and Gemini/Antigravity JSON/JSONL session parsing, including tool parts, file read/write tracking, cached and thinking token usage, and auto-detection.
- Add focused parser and CLI tests without changing the shipped benchmark fixtures.
