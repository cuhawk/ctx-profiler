"""Minimal stdio JSON-RPC 2.0 MCP server for context profiling."""

from __future__ import annotations

import json
import sys
from typing import Any, BinaryIO, TextIO

from ctx_profiler import __version__ as SERVER_VERSION
from ctx_profiler.attribution import analyze_path
from ctx_profiler.diffing import diff_sessions, render_diff
from ctx_profiler.models import DEFAULT_TOOL_BLOAT_THRESHOLD
from ctx_profiler.parsers import SUPPORTED_AGENTS
from ctx_profiler.pricing import DEFAULT_MODEL, MODEL_PRICING_CATALOG
from ctx_profiler.renderers import render_analyze_table, render_simulate_table
from ctx_profiler.simulator import simulate_path

PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "ctx-profiler"

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "analyze_session_log",
        "description": (
            "Parse a coding-agent session log file or directory (Claude Code, Codex, Cline/Roo, "
            "OpenClaw, OpenAI trace) and return exact MECE 6-category token attribution, waste ratio %, "
            "and estimated dollar cost."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Absolute or relative path to a session log file (.jsonl/.json) or directory.",
                },
                "agent": {
                    "type": "string",
                    "enum": ["auto", "claude-code", "codex", "cline", "openclaw", "openai"],
                    "default": "auto",
                    "description": "Agent log format (defaults to auto-detection).",
                },
                "model": {
                    "type": "string",
                    "enum": ["claude-sonnet-4", "gpt-5", "qwen3.8-27b"],
                    "default": DEFAULT_MODEL,
                    "description": "Pricing profile used for cost estimation.",
                },
                "tool_bloat_threshold": {
                    "type": "integer",
                    "minimum": 1,
                    "default": DEFAULT_TOOL_BLOAT_THRESHOLD,
                    "description": "Token threshold above which non-file-read tool output is counted as bloat.",
                },
                "input_price": {"type": "number", "minimum": 0},
                "cached_price": {"type": "number", "minimum": 0},
                "output_price": {"type": "number", "minimum": 0},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "simulate_compaction",
        "description": (
            "Simulate 5 deterministic context-compaction policies (dedup-rereads, cap-tool-output-2k, "
            "strip-think-replay, lazy-mcp-schemas, combined-all) on coding-agent logs and return exact "
            "before/after token counts, reduction %, and estimated USD savings per 100 sessions."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Absolute or relative path to a session log file (.jsonl/.json) or directory.",
                },
                "agent": {
                    "type": "string",
                    "enum": ["auto", "claude-code", "codex", "cline", "openclaw", "openai"],
                    "default": "auto",
                },
                "model": {
                    "type": "string",
                    "enum": ["claude-sonnet-4", "gpt-5", "qwen3.8-27b"],
                    "default": DEFAULT_MODEL,
                },
                "tool_bloat_threshold": {
                    "type": "integer",
                    "minimum": 1,
                    "default": DEFAULT_TOOL_BLOAT_THRESHOLD,
                },
                "input_price": {"type": "number", "minimum": 0},
                "cached_price": {"type": "number", "minimum": 0},
                "output_price": {"type": "number", "minimum": 0},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "diff_sessions",
        "description": (
            "Compare baseline and candidate transcript files or directories. Return token and cost deltas, "
            "MECE waste regressions and improvements, and CI budget results."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "baseline": {"type": "string", "description": "Baseline transcript file or directory."},
                "candidate": {"type": "string", "description": "Candidate transcript file or directory."},
                "agent": {"type": "string", "enum": list(SUPPORTED_AGENTS), "default": "auto"},
                "model": {"type": "string", "enum": list(MODEL_PRICING_CATALOG), "default": DEFAULT_MODEL},
                "tool_bloat_threshold": {"type": "integer", "minimum": 1, "default": DEFAULT_TOOL_BLOAT_THRESHOLD},
                "input_price": {"type": "number", "minimum": 0},
                "cached_price": {"type": "number", "minimum": 0},
                "output_price": {"type": "number", "minimum": 0},
                "max_waste_pct": {"type": "number", "minimum": 0, "maximum": 100},
                "max_waste_delta_pct": {"type": "number", "description": "Maximum waste-rate change in percentage points."},
                "max_cost_delta_usd": {"type": "number", "description": "Maximum cost change in USD."},
                "fail_on_regression": {"type": "boolean", "default": False},
            },
            "required": ["baseline", "candidate"],
            "additionalProperties": False,
        },
    },
]


def _jsonrpc_result(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def handle_mcp_request(request: dict[str, Any]) -> dict[str, Any] | None:
    """Process a single JSON-RPC 2.0 MCP message and return response dict (or None for notifications)."""
    if not isinstance(request, dict) or request.get("jsonrpc") != "2.0":
        return _jsonrpc_error(request.get("id") if isinstance(request, dict) else None, -32600, "Invalid Request")

    method = request.get("method")
    req_id = request.get("id")
    params = request.get("params") or {}
    is_notification = "id" not in request

    if method == "initialize":
        client_proto = params.get("protocolVersion") if isinstance(params, dict) else None
        return _jsonrpc_result(
            req_id,
            {
                "protocolVersion": str(client_proto or PROTOCOL_VERSION),
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            },
        )

    if method in ("notifications/initialized", "initialized"):
        return None if is_notification else _jsonrpc_result(req_id, {})

    if method == "ping":
        return _jsonrpc_result(req_id, {})

    if method == "tools/list":
        return _jsonrpc_result(req_id, {"tools": TOOL_DEFINITIONS})

    if method == "tools/call":
        if not isinstance(params, dict):
            return _jsonrpc_error(req_id, -32602, "Invalid params: expected object")
        tool_name = params.get("name")
        arguments = params.get("arguments") or {}
        if not isinstance(arguments, dict):
            return _jsonrpc_error(req_id, -32602, "Invalid params: arguments must be an object")

        if tool_name == "analyze_session_log":
            path = arguments.get("path")
            if not isinstance(path, str) or not path.strip():
                return _jsonrpc_error(req_id, -32602, "Missing required argument 'path'")
            try:
                report = analyze_path(
                    path,
                    agent=str(arguments.get("agent", "auto")),
                    model=str(arguments.get("model", DEFAULT_MODEL)),
                    input_price=arguments.get("input_price"),
                    cached_price=arguments.get("cached_price"),
                    output_price=arguments.get("output_price"),
                    tool_bloat_threshold=int(arguments.get("tool_bloat_threshold", DEFAULT_TOOL_BLOAT_THRESHOLD)),
                )
                payload = report.to_dict(include_per_turn=False)
                summary = render_analyze_table(report)
                return _jsonrpc_result(
                    req_id,
                    {
                        "content": [
                            {"type": "text", "text": summary},
                            {"type": "text", "text": json.dumps(payload, indent=2)},
                        ],
                        "structuredContent": payload,
                        "isError": False,
                    },
                )
            except Exception as exc:
                return _jsonrpc_result(
                    req_id,
                    {
                        "content": [{"type": "text", "text": f"Error analyzing '{path}': {exc}"}],
                        "isError": True,
                    },
                )

        if tool_name == "simulate_compaction":
            path = arguments.get("path")
            if not isinstance(path, str) or not path.strip():
                return _jsonrpc_error(req_id, -32602, "Missing required argument 'path'")
            try:
                sim = simulate_path(
                    path,
                    agent=str(arguments.get("agent", "auto")),
                    model=str(arguments.get("model", DEFAULT_MODEL)),
                    input_price=arguments.get("input_price"),
                    cached_price=arguments.get("cached_price"),
                    output_price=arguments.get("output_price"),
                    tool_bloat_threshold=int(arguments.get("tool_bloat_threshold", DEFAULT_TOOL_BLOAT_THRESHOLD)),
                )
                payload = sim.to_dict()
                summary = render_simulate_table(sim)
                return _jsonrpc_result(
                    req_id,
                    {
                        "content": [
                            {"type": "text", "text": summary},
                            {"type": "text", "text": json.dumps(payload, indent=2)},
                        ],
                        "structuredContent": payload,
                        "isError": False,
                    },
                )
            except Exception as exc:
                return _jsonrpc_result(
                    req_id,
                    {
                        "content": [{"type": "text", "text": f"Error simulating compaction for '{path}': {exc}"}],
                        "isError": True,
                    },
                )

        if tool_name == "diff_sessions":
            for key in ("baseline", "candidate"):
                path = arguments.get(key)
                if not isinstance(path, str) or not path.strip():
                    return _jsonrpc_error(req_id, -32602, f"Missing required argument '{key}'")
            try:
                comparison = diff_sessions(**arguments)
                return _jsonrpc_result(
                    req_id,
                    {
                        "content": [
                            {"type": "text", "text": render_diff(comparison)},
                            {"type": "text", "text": render_diff(comparison, fmt="json")},
                        ],
                        "structuredContent": comparison,
                        "isError": False,
                    },
                )
            except (OSError, TypeError, ValueError) as exc:
                return _jsonrpc_result(
                    req_id,
                    {
                        "content": [{"type": "text", "text": f"Error comparing session logs: {exc}"}],
                        "isError": True,
                    },
                )

        return _jsonrpc_error(req_id, -32601, f"Unknown tool: {tool_name}")

    if is_notification:
        return None
    return _jsonrpc_error(req_id, -32601, f"Method not found: {method}")


def _read_message(stream: BinaryIO) -> tuple[dict[str, Any] | None, str]:
    """Read either newline-delimited JSON-RPC or Content-Length framed JSON-RPC from binary stdin."""
    while True:
        line = stream.readline()
        if not line:
            return None, "ndjson"
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower().startswith(b"content-length:"):
            length = int(stripped.split(b":", 1)[1].strip())
            # Consume remaining header lines until blank line
            while True:
                hdr = stream.readline()
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
            body = stream.read(length)
            if not body:
                return None, "framed"
            return json.loads(body.decode("utf-8")), "framed"
        return json.loads(stripped.decode("utf-8")), "ndjson"


def _write_message(stream: BinaryIO, payload: dict[str, Any], framing: str) -> None:
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if framing == "framed":
        header = f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii")
        stream.write(header + encoded)
    else:
        stream.write(encoded + b"\n")
    stream.flush()


def serve_stdio(
    in_stream: BinaryIO | None = None,
    out_stream: BinaryIO | None = None,
    err_stream: TextIO | None = None,
) -> int:
    """Run the stdio MCP server loop until EOF."""
    inp = in_stream if in_stream is not None else sys.stdin.buffer
    out = out_stream if out_stream is not None else sys.stdout.buffer
    err = err_stream if err_stream is not None else sys.stderr

    while True:
        try:
            msg, framing = _read_message(inp)
        except json.JSONDecodeError as exc:
            _write_message(out, _jsonrpc_error(None, -32700, f"Parse error: {exc}"), "ndjson")
            continue
        except Exception as exc:
            err.write(f"ctx-profiler mcp read error: {exc}\n")
            err.flush()
            return 1

        if msg is None:
            return 0

        resp = handle_mcp_request(msg)
        if resp is not None:
            _write_message(out, resp, framing)
