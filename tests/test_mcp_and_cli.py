"""Tests for MCP stdio JSON-RPC 2.0 server and CLI subcommands."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path

from ctx_profiler.cli import main as cli_main
from ctx_profiler.mcp_server import handle_mcp_request, serve_stdio

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES_DIR = REPO_ROOT / "fixtures"
SAMPLE_LOG = FIXTURES_DIR / "01_claude_code_fastapi_debug.jsonl"


def test_mcp_initialize_and_tools_list() -> None:
    init_resp = handle_mcp_request(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "pytest"}},
        }
    )
    assert init_resp is not None
    assert init_resp["id"] == 1
    assert init_resp["result"]["serverInfo"]["name"] == "ctx-profiler"

    # Notification returns None
    notif_resp = handle_mcp_request({"jsonrpc": "2.0", "method": "notifications/initialized"})
    assert notif_resp is None

    list_resp = handle_mcp_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert list_resp is not None
    tool_names = {t["name"] for t in list_resp["result"]["tools"]}
    assert tool_names == {"analyze_session_log", "simulate_compaction", "diff_sessions"}


def test_mcp_tools_call_analyze_and_simulate() -> None:
    analyze_resp = handle_mcp_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "analyze_session_log",
                "arguments": {"path": str(SAMPLE_LOG), "model": "claude-sonnet-4"},
            },
        }
    )
    assert analyze_resp is not None
    result = analyze_resp["result"]
    assert result["isError"] is False
    sc = result["structuredContent"]
    assert sum(sc["category_tokens"].values()) == sc["total_session_tokens"]
    assert sc["total_sessions"] == 1

    sim_resp = handle_mcp_request(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "simulate_compaction",
                "arguments": {"path": str(FIXTURES_DIR), "model": "gpt-5"},
            },
        }
    )
    assert sim_resp is not None
    sim_res = sim_resp["result"]
    assert sim_res["isError"] is False
    assert len(sim_res["structuredContent"]["policies"]) == 5


def test_mcp_error_handling_unknown_method_and_missing_file() -> None:
    bad_method = handle_mcp_request({"jsonrpc": "2.0", "id": 10, "method": "unknown/method"})
    assert bad_method is not None
    assert bad_method["error"]["code"] == -32601

    missing_file = handle_mcp_request(
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {"name": "analyze_session_log", "arguments": {"path": "/nonexistent/log.jsonl"}},
        }
    )
    assert missing_file is not None
    assert missing_file["result"]["isError"] is True


def test_mcp_stdio_ndjson_and_content_length_framing() -> None:
    # 1. NDJSON framing
    req1 = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}) + "\n"
    req2 = json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}) + "\n"
    out_buf = io.BytesIO()
    rc = serve_stdio(in_stream=io.BytesIO((req1 + req2).encode("utf-8")), out_stream=out_buf)
    assert rc == 0
    out_lines = [json.loads(line) for line in out_buf.getvalue().decode("utf-8").splitlines() if line.strip()]
    assert len(out_lines) == 2
    assert out_lines[0]["id"] == 1
    assert out_lines[1]["id"] == 2

    # 2. Content-Length LSP framing
    body = json.dumps({"jsonrpc": "2.0", "id": 7, "method": "ping"}).encode("utf-8")
    framed = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body
    out_framed = io.BytesIO()
    rc2 = serve_stdio(in_stream=io.BytesIO(framed), out_stream=out_framed)
    assert rc2 == 0
    raw_out = out_framed.getvalue()
    assert raw_out.startswith(b"Content-Length:")
    _, json_part = raw_out.split(b"\r\n\r\n", 1)
    assert json.loads(json_part.decode("utf-8"))["id"] == 7


def test_cli_analyze_and_out_file(tmp_path: Path, capsys) -> None:
    svg_out = tmp_path / "breakdown.svg"
    rc = cli_main(["analyze", str(SAMPLE_LOG), "--format", "svg", "--out", str(svg_out)])
    assert rc == 0
    assert svg_out.exists()
    assert svg_out.read_text(encoding="utf-8").startswith("<svg ")

    rc_json = cli_main(["analyze", str(FIXTURES_DIR), "--format", "json", "--model", "gpt-5"])
    assert rc_json == 0
    captured = capsys.readouterr()
    parsed = json.loads(captured.out.splitlines()[-1] if False else captured.out[captured.out.index("{") :])
    assert parsed["total_sessions"] == 6
    assert sum(parsed["category_tokens"].values()) == parsed["total_session_tokens"]


def test_cli_simulate_csv_export(tmp_path: Path) -> None:
    csv_out = tmp_path / "sim.csv"
    rc = cli_main(["simulate", str(FIXTURES_DIR), "--csv", str(csv_out), "--format", "table"])
    assert rc == 0
    assert csv_out.exists()
    text = csv_out.read_text(encoding="utf-8")
    assert "combined-all" in text
    assert "savings_per_100_sessions_usd" in text


def test_cli_missing_path_returns_exit_code_2() -> None:
    rc = cli_main(["analyze", "/definitely/does/not/exist.jsonl"])
    assert rc == 2


def test_cli_bench_no_assets_in_tmp_dir(tmp_path: Path) -> None:
    rc = cli_main(["bench", "--fixtures", str(FIXTURES_DIR), "--out-dir", str(tmp_path), "--no-assets"])
    assert rc == 0
    assert (tmp_path / "benchmarks" / "context_waste_report.csv").exists()
    assert (tmp_path / "benchmarks" / "context_waste_report.json").exists()


def test_python_m_ctx_profiler_subprocess() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "ctx_profiler", "analyze", str(SAMPLE_LOG), "--format", "json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    data = json.loads(proc.stdout)
    assert data["total_sessions"] == 1
    assert sum(data["category_tokens"].values()) == data["total_session_tokens"]


def test_mcp_registry_manifest_and_pypi_marker() -> None:
    from ctx_profiler import __version__
    from ctx_profiler.mcp_server import SERVER_VERSION

    assert SERVER_VERSION == __version__
    manifest = json.loads((REPO_ROOT / "server.json").read_text(encoding="utf-8"))
    assert manifest["name"] == "io.github.cuhawk/ctx-profiler"
    assert manifest["version"] == __version__
    assert len(manifest["description"]) <= 100
    assert manifest["packages"][0]["registryType"] == "pypi"
    assert manifest["packages"][0]["identifier"] == "ctx-profiler"
    assert manifest["packages"][0]["version"] == __version__
    assert manifest["packages"][0]["transport"]["type"] == "stdio"
    assert manifest["packages"][0]["packageArguments"] == [{"type": "positional", "value": "mcp"}]

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert f"mcp-name: {manifest['name']}" in readme
