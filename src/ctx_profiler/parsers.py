"""Multi-agent session log parsers (Claude Code, Codex, Cline/Roo, OpenClaw, OpenAI traces)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ctx_profiler.models import (
    ContentBlock,
    ParsedSession,
    ParsedTurn,
    ToolSchema,
    UsageInfo,
)
from ctx_profiler.tokenizer import count_json_tokens, count_tokens

SUPPORTED_AGENTS: tuple[str, ...] = (
    "auto",
    "claude-code",
    "codex",
    "cline",
    "openclaw",
    "openai",
)

_READ_TOOL_NAMES = {
    "read",
    "read_file",
    "view_file",
    "open_file",
    "get_file",
    "get_file_contents",
    "file_read",
    "cat_file",
    "read_file_content",
    "read_text_file",
}

_WRITE_TOOL_NAMES = {
    "edit",
    "edit_file",
    "multi_edit",
    "multiedit",
    "write",
    "write_file",
    "write_to_file",
    "replace_in_file",
    "apply_patch",
    "patch_file",
    "create_file",
    "str_replace",
    "str_replace_editor",
    "save_file",
    "update_file",
}

_SHELL_TOOL_NAMES = {
    "bash",
    "shell",
    "shell_command",
    "execute_command",
    "run_command",
    "exec_command",
    "terminal",
    "local_shell",
    "container_exec",
}

_THINK_TAG_RE = re.compile(
    r"<(think|thinking)\b[^>]*>(.*?)</\1>",
    flags=re.IGNORECASE | re.DOTALL,
)

_CLINE_RESULT_RE = re.compile(
    r"^\[(?P<tool>[a-zA-Z0-9_]+)(?:\s+for\s+['\"](?P<arg>[^'\"]+)['\"])?\]\s*Result:\s*",
    flags=re.IGNORECASE | re.DOTALL,
)

_CLINE_XML_READ_RE = re.compile(
    r"<read_file>\s*<path>(?P<path>[^<]+)</path>.*?</read_file>",
    flags=re.IGNORECASE | re.DOTALL,
)

_CLINE_XML_WRITE_RE = re.compile(
    r"<(?:write_to_file|replace_in_file)>\s*<path>(?P<path>[^<]+)</path>",
    flags=re.IGNORECASE | re.DOTALL,
)

_SHELL_READ_CMD_RE = re.compile(
    r"^\s*(?:cat|nl(?:\s+-[A-Za-z0-9]+)*|head(?:\s+-[nc]\s*\d+)?|tail(?:\s+-[nc]\s*\d+)?|sed\s+-n\s+['\"][^'\"]+['\"])\s+['\"]?(?P<path>[A-Za-z0-9_./\\:-]+\.[A-Za-z0-9_+-]+)['\"]?\s*$"
)


def normalize_file_path(raw: str | None) -> str | None:
    """Normalize a file path so ./a/b.py and a\\b.py map to the same canonical key."""
    if not raw:
        return None
    cleaned = raw.strip().strip("'\"")
    if not cleaned:
        return None
    cleaned = cleaned.replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    cleaned = re.sub(r"/{2,}", "/", cleaned)
    return cleaned


def _base_tool_name(name: str | None) -> str:
    if not name:
        return ""
    lowered = name.strip().lower()
    if "__" in lowered:
        return lowered.split("__")[-1]
    if "." in lowered:
        return lowered.split(".")[-1]
    return lowered


def _is_mcp_tool(name: str) -> bool:
    lowered = name.lower()
    return lowered.startswith("mcp__") or lowered.startswith("mcp_") or lowered.startswith("mcp.") or "::" in lowered


def _extract_file_path_from_input(tool_name: str, tool_input: dict[str, Any] | None) -> tuple[str | None, bool, bool]:
    """Return (normalized_file_path, is_file_read, is_file_write)."""
    base = _base_tool_name(tool_name)
    inp = tool_input or {}

    if base in _READ_TOOL_NAMES:
        for key in ("file_path", "path", "filepath", "filename", "target_file", "uri"):
            val = inp.get(key)
            if isinstance(val, str) and val.strip():
                return normalize_file_path(val), True, False
        return None, True, False

    if base in _WRITE_TOOL_NAMES:
        for key in ("file_path", "path", "filepath", "filename", "target_file"):
            val = inp.get(key)
            if isinstance(val, str) and val.strip():
                return normalize_file_path(val), False, True
        return None, False, True

    if base in _SHELL_TOOL_NAMES:
        cmd = inp.get("command") or inp.get("cmd") or inp.get("script")
        if isinstance(cmd, str):
            m = _SHELL_READ_CMD_RE.match(cmd.strip())
            if m:
                return normalize_file_path(m.group("path")), True, False
    return None, False, False


def _extract_inline_think_blocks(text: str, retained: bool = True) -> list[ContentBlock]:
    """Split text containing <think>...</think> or <thinking>...</thinking> into typed blocks."""
    if not text:
        return []
    blocks: list[ContentBlock] = []
    pos = 0
    for match in _THINK_TAG_RE.finditer(text):
        start, end = match.span()
        if start > pos:
            pre = text[pos:start].strip()
            if pre:
                blocks.append(ContentBlock(kind="text", text=pre, tokens=count_tokens(pre)))
        think_raw = match.group(0)
        blocks.append(
            ContentBlock(
                kind="thinking",
                text=think_raw,
                tokens=count_tokens(think_raw),
                retained_in_history=retained,
            )
        )
        pos = end
    if pos < len(text):
        tail = text[pos:].strip()
        if tail:
            blocks.append(ContentBlock(kind="text", text=tail, tokens=count_tokens(tail)))
    return blocks


def _flatten_content_text(content: Any) -> str:
    """Flatten string or structured content list into readable text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if "text" in item and isinstance(item["text"], str):
                    parts.append(item["text"])
                elif "content" in item:
                    parts.append(_flatten_content_text(item["content"]))
                else:
                    parts.append(json.dumps(item, ensure_ascii=False))
        return "\n".join(p for p in parts if p)
    if isinstance(content, dict):
        if "text" in content and isinstance(content["text"], str):
            return content["text"]
        return json.dumps(content, ensure_ascii=False)
    return str(content)


def _parse_tool_schemas(raw_tools: Any) -> list[ToolSchema]:
    """Convert provider tool/MCP schema definitions into ToolSchema entries."""
    schemas: list[ToolSchema] = []
    if not isinstance(raw_tools, list):
        return schemas
    for item in raw_tools:
        if isinstance(item, dict):
            if "function" in item and isinstance(item["function"], dict):
                name = str(item["function"].get("name") or item.get("name") or "unnamed_tool")
            else:
                name = str(item.get("name") or "unnamed_tool")
            is_mcp = bool(item.get("is_mcp")) or _is_mcp_tool(name)
            tokens = int(item["tokens"]) if isinstance(item.get("tokens"), int) else count_json_tokens(item)
            schemas.append(ToolSchema(name=name, tokens=max(1, tokens), is_mcp=is_mcp))
        elif isinstance(item, str):
            schemas.append(ToolSchema(name=item, tokens=max(1, count_tokens(item)), is_mcp=_is_mcp_tool(item)))
    return schemas


def _parse_usage(raw: Any) -> UsageInfo | None:
    """Normalize Anthropic / OpenAI / Codex usage dicts."""
    if not isinstance(raw, dict):
        return None
    # Anthropic / Claude Code style
    if "input_tokens" in raw or "output_tokens" in raw:
        in_tok = raw.get("input_tokens")
        out_tok = raw.get("output_tokens")
        cache_read = int(raw.get("cache_read_input_tokens") or raw.get("cached_input_tokens") or 0)
        cache_create = int(raw.get("cache_creation_input_tokens") or 0)
        # Codex / OpenAI Responses API includes cached_input_tokens INSIDE input_tokens.
        if "cached_input_tokens" in raw and "cache_read_input_tokens" not in raw and in_tok is not None:
            uncached = max(0, int(in_tok) - cache_read)
            return UsageInfo(
                input_tokens=uncached,
                cache_read_tokens=cache_read,
                cache_creation_tokens=0,
                output_tokens=int(out_tok) if out_tok is not None else None,
            )
        return UsageInfo(
            input_tokens=int(in_tok) if in_tok is not None else None,
            cache_read_tokens=cache_read,
            cache_creation_tokens=cache_create,
            output_tokens=int(out_tok) if out_tok is not None else None,
        )

    # OpenAI Chat Completions style
    if "prompt_tokens" in raw or "completion_tokens" in raw:
        prompt_tok = raw.get("prompt_tokens")
        comp_tok = raw.get("completion_tokens")
        details = raw.get("prompt_tokens_details") or {}
        cached = int(details.get("cached_tokens") or raw.get("cached_tokens") or 0)
        uncached = max(0, int(prompt_tok) - cached) if prompt_tok is not None else None
        return UsageInfo(
            input_tokens=uncached,
            cache_read_tokens=cached,
            cache_creation_tokens=0,
            output_tokens=int(comp_tok) if comp_tok is not None else None,
        )

    return None


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
            if isinstance(obj, dict):
                records.append(obj)
    return records


def detect_agent_format(path: Path) -> str:
    """Auto-detect which coding agent produced a session log file."""
    suffix = path.suffix.lower()
    if suffix == ".json":
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, list):
            return "cline"
        if isinstance(data, dict):
            fmt = str(data.get("agent") or data.get("agent_format") or "").lower()
            if fmt in ("cline", "roo", "roo-code"):
                return "cline"
            if fmt == "openclaw":
                return "openclaw"
            if "api_conversation_history" in data or "cline_version" in data:
                return "cline"
            if "messages" in data and isinstance(data["messages"], list):
                # Check for Cline XML tags or Anthropic-style blocks
                sample = json.dumps(data["messages"][:4])
                if "<read_file>" in sample or "[read_file for" in sample or "<thinking>" in sample:
                    return "cline"
                return "openai"
        return "cline"

    # JSONL formats
    records = _read_jsonl(path)
    if not records:
        return "openai"

    for rec in records[:12]:
        agent_hint = str(rec.get("agent") or rec.get("harness") or "").lower()
        if "openclaw" in agent_hint:
            return "openclaw"
        if "claude" in agent_hint:
            return "claude-code"
        if "codex" in agent_hint:
            return "codex"

        rtype = str(rec.get("type") or "")
        if rtype in ("session_meta", "response_item", "event_msg", "turn_context"):
            return "codex"
        if rtype == "session" and ("mcp_tools" in rec or "skills" in rec or "openclaw_version" in rec):
            return "openclaw"
        if rtype in ("user", "assistant", "system", "summary") and (
            "message" in rec or "sessionId" in rec or "isCompactSummary" in rec or "subtype" in rec
        ):
            return "claude-code"

    # Fallback inspection for OpenAI traces
    first = records[0]
    if "request" in first and "response" in first:
        return "openai"
    if "role" in first:
        return "openai"
    return "claude-code"


def discover_log_files(target: str | Path) -> list[Path]:
    """Return sorted list of session log files for a file or directory path."""
    p = Path(target)
    if not p.exists():
        raise FileNotFoundError(f"Path not found: {p}")
    if p.is_file():
        return [p]
    files = [
        f
        for f in sorted(p.rglob("*"))
        if f.is_file() and f.suffix.lower() in {".jsonl", ".json"} and not f.name.startswith(".")
    ]
    return files


def _parse_claude_code(path: Path, records: list[dict[str, Any]]) -> ParsedSession:
    session_id = path.stem
    model_hint: str | None = None
    system_prompt_tokens = 0
    tool_schemas: list[ToolSchema] = []

    turns: list[ParsedTurn] = []
    pending_user_blocks: list[ContentBlock] = []
    pending_compaction = False
    pending_compaction_tokens = 0
    tool_call_registry: dict[str, tuple[str, dict[str, Any] | None]] = {}

    for rec in records:
        if rec.get("sessionId") and session_id == path.stem:
            session_id = str(rec["sessionId"])
        if rec.get("systemPrompt") or rec.get("system"):
            sys_text = _flatten_content_text(rec.get("systemPrompt") or rec.get("system"))
            system_prompt_tokens = max(system_prompt_tokens, count_tokens(sys_text))
        if rec.get("tools"):
            parsed_tools = _parse_tool_schemas(rec["tools"])
            if parsed_tools:
                tool_schemas = parsed_tools

        rtype = str(rec.get("type") or "")
        subtype = str(rec.get("subtype") or "")

        if rtype == "system":
            if subtype == "compact_boundary":
                pending_compaction = True
            continue

        if rtype == "summary" or rec.get("isCompactSummary"):
            summary_text = _flatten_content_text(rec.get("summary") or rec.get("message", {}).get("content"))
            pending_compaction = True
            pending_compaction_tokens = count_tokens(summary_text)
            if summary_text:
                pending_user_blocks.append(
                    ContentBlock(kind="text", text=summary_text, tokens=pending_compaction_tokens)
                )
            continue

        msg = rec.get("message") if isinstance(rec.get("message"), dict) else rec
        role = str(msg.get("role") or rtype)

        if role == "user":
            content = msg.get("content")
            if isinstance(content, str):
                pending_user_blocks.append(ContentBlock(kind="text", text=content, tokens=count_tokens(content)))
            elif isinstance(content, list):
                for item in content:
                    if not isinstance(item, dict):
                        text = str(item)
                        pending_user_blocks.append(ContentBlock(kind="text", text=text, tokens=count_tokens(text)))
                        continue
                    itype = str(item.get("type") or "text")
                    if itype == "tool_result":
                        call_id = str(item.get("tool_use_id") or "")
                        tool_name, tool_input = tool_call_registry.get(call_id, (str(item.get("tool_name") or "tool"), None))
                        result_text = _flatten_content_text(item.get("content"))
                        file_path, is_read, is_write = _extract_file_path_from_input(tool_name, tool_input)
                        pending_user_blocks.append(
                            ContentBlock(
                                kind="tool_result",
                                text=result_text,
                                tokens=count_tokens(result_text),
                                tool_name=tool_name,
                                tool_call_id=call_id or None,
                                tool_input=tool_input,
                                file_path=file_path,
                                is_file_read=is_read,
                                is_file_write=is_write,
                            )
                        )
                    else:
                        text = _flatten_content_text(item)
                        if text:
                            pending_user_blocks.append(ContentBlock(kind="text", text=text, tokens=count_tokens(text)))
            continue

        if role == "assistant":
            if msg.get("model") and not model_hint:
                model_hint = str(msg["model"])
            content = msg.get("content")
            assistant_blocks: list[ContentBlock] = []
            has_tool_use = False
            if isinstance(content, list):
                has_tool_use = any(isinstance(b, dict) and b.get("type") == "tool_use" for b in content)

            if isinstance(content, str):
                assistant_blocks.extend(_extract_inline_think_blocks(content, retained=True))
            elif isinstance(content, list):
                for item in content:
                    if not isinstance(item, dict):
                        text = str(item)
                        assistant_blocks.append(ContentBlock(kind="text", text=text, tokens=count_tokens(text)))
                        continue
                    itype = str(item.get("type") or "text")
                    if itype in ("thinking", "redacted_thinking"):
                        think_text = str(item.get("thinking") or item.get("text") or item.get("data") or "")
                        # Claude retains thinking blocks across tool loops or when explicitly marked retained.
                        retained = bool(item.get("retained_in_history", has_tool_use or bool(item.get("signature"))))
                        assistant_blocks.append(
                            ContentBlock(
                                kind="thinking",
                                text=think_text,
                                tokens=count_tokens(think_text),
                                retained_in_history=retained,
                            )
                        )
                    elif itype == "tool_use":
                        call_id = str(item.get("id") or "")
                        tool_name = str(item.get("name") or "tool")
                        tool_input = item.get("input") if isinstance(item.get("input"), dict) else {}
                        if call_id:
                            tool_call_registry[call_id] = (tool_name, tool_input)
                        file_path, is_read, is_write = _extract_file_path_from_input(tool_name, tool_input)
                        payload_str = json.dumps({"name": tool_name, "input": tool_input}, ensure_ascii=False)
                        assistant_blocks.append(
                            ContentBlock(
                                kind="tool_use",
                                text=payload_str,
                                tokens=count_tokens(payload_str),
                                tool_name=tool_name,
                                tool_call_id=call_id or None,
                                tool_input=tool_input,
                                file_path=file_path,
                                is_file_read=is_read,
                                is_file_write=is_write,
                            )
                        )
                    else:
                        text = _flatten_content_text(item)
                        if text:
                            assistant_blocks.extend(_extract_inline_think_blocks(text, retained=True))

            usage = _parse_usage(msg.get("usage") or rec.get("usage"))
            turns.append(
                ParsedTurn(
                    turn_index=len(turns) + 1,
                    timestamp=rec.get("timestamp"),
                    user_blocks=pending_user_blocks,
                    assistant_blocks=assistant_blocks,
                    usage=usage,
                    is_compaction_reset=pending_compaction,
                    compaction_summary_tokens=pending_compaction_tokens,
                )
            )
            pending_user_blocks = []
            pending_compaction = False
            pending_compaction_tokens = 0

    if pending_user_blocks:
        turns.append(
            ParsedTurn(
                turn_index=len(turns) + 1,
                user_blocks=pending_user_blocks,
                assistant_blocks=[],
                is_compaction_reset=pending_compaction,
                compaction_summary_tokens=pending_compaction_tokens,
            )
        )

    return ParsedSession(
        path=str(path),
        session_id=session_id,
        agent_format="claude-code",
        model_hint=model_hint,
        system_prompt_tokens=system_prompt_tokens,
        tool_schemas=tool_schemas,
        turns=turns,
    )


def _parse_codex(path: Path, records: list[dict[str, Any]]) -> ParsedSession:
    session_id = path.stem
    model_hint: str | None = None
    system_prompt_tokens = 0
    tool_schemas: list[ToolSchema] = []

    turns: list[ParsedTurn] = []
    pending_user_blocks: list[ContentBlock] = []
    pending_assistant_blocks: list[ContentBlock] = []
    pending_compaction = False
    pending_compaction_tokens = 0
    tool_call_registry: dict[str, tuple[str, dict[str, Any] | None]] = {}

    def _flush_turn(usage: UsageInfo | None = None, ts: str | None = None) -> None:
        nonlocal pending_user_blocks, pending_assistant_blocks, pending_compaction, pending_compaction_tokens
        if not pending_user_blocks and not pending_assistant_blocks and usage is None:
            return
        turns.append(
            ParsedTurn(
                turn_index=len(turns) + 1,
                timestamp=ts,
                user_blocks=pending_user_blocks,
                assistant_blocks=pending_assistant_blocks,
                usage=usage,
                is_compaction_reset=pending_compaction,
                compaction_summary_tokens=pending_compaction_tokens,
            )
        )
        pending_user_blocks = []
        pending_assistant_blocks = []
        pending_compaction = False
        pending_compaction_tokens = 0

    for rec in records:
        rtype = str(rec.get("type") or "")
        payload = rec.get("payload") if isinstance(rec.get("payload"), dict) else rec
        ts = rec.get("timestamp")

        if rtype in ("session_meta", "turn_context"):
            if payload.get("id") and session_id == path.stem:
                session_id = str(payload["id"])
            if payload.get("model"):
                model_hint = str(payload["model"])
            instr = payload.get("instructions") or payload.get("base_instructions") or payload.get("system_prompt")
            if instr:
                system_prompt_tokens = max(system_prompt_tokens, count_tokens(_flatten_content_text(instr)))
            if payload.get("tools"):
                parsed_tools = _parse_tool_schemas(payload["tools"])
                if parsed_tools:
                    tool_schemas = parsed_tools
            continue

        if rtype == "event_msg":
            etype = str(payload.get("type") or "")
            if etype == "context_compacted":
                if pending_assistant_blocks:
                    _flush_turn(None, ts)
                pending_compaction = True
                summary = _flatten_content_text(payload.get("summary"))
                pending_compaction_tokens = count_tokens(summary)
                if summary:
                    pending_user_blocks.append(
                        ContentBlock(kind="text", text=summary, tokens=pending_compaction_tokens)
                    )
            elif etype == "token_count":
                info = payload.get("info") if isinstance(payload.get("info"), dict) else payload
                last_usage = info.get("last_token_usage") or info.get("usage")
                usage = _parse_usage(last_usage)
                if usage is not None:
                    if pending_assistant_blocks or pending_user_blocks:
                        _flush_turn(usage, ts)
                    elif turns and turns[-1].usage is None:
                        turns[-1].usage = usage
            elif etype == "user_message":
                if pending_assistant_blocks:
                    _flush_turn(None, ts)
                text = _flatten_content_text(payload.get("message") or payload.get("text"))
                if text:
                    pending_user_blocks.append(ContentBlock(kind="text", text=text, tokens=count_tokens(text)))
            elif etype == "agent_reasoning":
                text = _flatten_content_text(payload.get("text"))
                if text:
                    pending_assistant_blocks.append(
                        ContentBlock(
                            kind="thinking",
                            text=text,
                            tokens=count_tokens(text),
                            retained_in_history=bool(payload.get("retained_in_history", True)),
                        )
                    )
            continue

        if rtype == "response_item":
            item_type = str(payload.get("type") or "")
            if item_type == "message":
                role = str(payload.get("role") or "")
                text = _flatten_content_text(payload.get("content"))
                if role in ("developer", "system"):
                    system_prompt_tokens = max(system_prompt_tokens, count_tokens(text))
                elif role == "user":
                    if pending_assistant_blocks:
                        _flush_turn(None, ts)
                    if text:
                        pending_user_blocks.append(ContentBlock(kind="text", text=text, tokens=count_tokens(text)))
                elif role == "assistant":
                    if text:
                        pending_assistant_blocks.extend(_extract_inline_think_blocks(text, retained=True))
            elif item_type == "reasoning":
                summary_text = _flatten_content_text(payload.get("summary") or payload.get("content") or "")
                enc = str(payload.get("encrypted_content") or "")
                combined = summary_text if summary_text else enc
                if combined:
                    pending_assistant_blocks.append(
                        ContentBlock(
                            kind="thinking",
                            text=combined,
                            tokens=count_tokens(combined),
                            retained_in_history=bool(payload.get("retained_in_history", True)),
                        )
                    )
            elif item_type in ("function_call", "custom_tool_call"):
                call_id = str(payload.get("call_id") or payload.get("id") or "")
                tool_name = str(payload.get("name") or "tool")
                raw_args = payload.get("arguments") or payload.get("input") or {}
                if isinstance(raw_args, str):
                    try:
                        parsed_args = json.loads(raw_args)
                        if not isinstance(parsed_args, dict):
                            parsed_args = {"raw": raw_args}
                    except json.JSONDecodeError:
                        parsed_args = {"command": raw_args}
                elif isinstance(raw_args, dict):
                    parsed_args = raw_args
                else:
                    parsed_args = {}
                if call_id:
                    tool_call_registry[call_id] = (tool_name, parsed_args)
                file_path, is_read, is_write = _extract_file_path_from_input(tool_name, parsed_args)
                call_str = json.dumps({"name": tool_name, "arguments": parsed_args}, ensure_ascii=False)
                pending_assistant_blocks.append(
                    ContentBlock(
                        kind="tool_use",
                        text=call_str,
                        tokens=count_tokens(call_str),
                        tool_name=tool_name,
                        tool_call_id=call_id or None,
                        tool_input=parsed_args,
                        file_path=file_path,
                        is_file_read=is_read,
                        is_file_write=is_write,
                    )
                )
            elif item_type in ("function_call_output", "custom_tool_call_output"):
                # A tool output starts the next model turn!
                if pending_assistant_blocks:
                    _flush_turn(None, ts)
                call_id = str(payload.get("call_id") or "")
                tool_name, tool_input = tool_call_registry.get(call_id, ("shell_command", None))
                out_text = _flatten_content_text(payload.get("output"))
                file_path, is_read, is_write = _extract_file_path_from_input(tool_name, tool_input)
                pending_user_blocks.append(
                    ContentBlock(
                        kind="tool_result",
                        text=out_text,
                        tokens=count_tokens(out_text),
                        tool_name=tool_name,
                        tool_call_id=call_id or None,
                        tool_input=tool_input,
                        file_path=file_path,
                        is_file_read=is_read,
                        is_file_write=is_write,
                    )
                )

    if pending_user_blocks or pending_assistant_blocks:
        _flush_turn(None, None)

    return ParsedSession(
        path=str(path),
        session_id=session_id,
        agent_format="codex",
        model_hint=model_hint,
        system_prompt_tokens=system_prompt_tokens,
        tool_schemas=tool_schemas,
        turns=turns,
    )


def _parse_cline_user_text_block(text: str) -> ContentBlock:
    """Parse Cline's `[tool_name for 'arg'] Result: ...` blocks inside user messages."""
    match = _CLINE_RESULT_RE.match(text.strip())
    if not match:
        return ContentBlock(kind="text", text=text, tokens=count_tokens(text))

    tool_name = match.group("tool")
    arg = match.group("arg")
    tool_input: dict[str, Any] = {}
    if arg:
        base = _base_tool_name(tool_name)
        if base in _SHELL_TOOL_NAMES:
            tool_input["command"] = arg
        else:
            tool_input["path"] = arg
    file_path, is_read, is_write = _extract_file_path_from_input(tool_name, tool_input)
    return ContentBlock(
        kind="tool_result",
        text=text,
        tokens=count_tokens(text),
        tool_name=tool_name,
        tool_input=tool_input or None,
        file_path=file_path,
        is_file_read=is_read,
        is_file_write=is_write,
    )


def _parse_cline(path: Path) -> ParsedSession:
    with path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)

    session_id = path.stem
    model_hint: str | None = None
    system_prompt_tokens = 0
    tool_schemas: list[ToolSchema] = []

    if isinstance(raw, list):
        messages = raw
    elif isinstance(raw, dict):
        session_id = str(raw.get("session_id") or raw.get("task_id") or path.stem)
        model_hint = raw.get("model")
        if raw.get("system_prompt"):
            system_prompt_tokens = count_tokens(_flatten_content_text(raw["system_prompt"]))
        if raw.get("tools"):
            tool_schemas = _parse_tool_schemas(raw["tools"])
        messages = raw.get("api_conversation_history") or raw.get("messages") or []
    else:
        messages = []

    turns: list[ParsedTurn] = []
    pending_user_blocks: list[ContentBlock] = []
    tool_call_registry: dict[str, tuple[str, dict[str, Any] | None]] = {}

    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "")
        content = msg.get("content")
        if role == "system":
            system_prompt_tokens = max(system_prompt_tokens, count_tokens(_flatten_content_text(content)))
            continue

        if role == "user":
            if isinstance(content, str):
                pending_user_blocks.append(_parse_cline_user_text_block(content))
            elif isinstance(content, list):
                for item in content:
                    if isinstance(item, str):
                        pending_user_blocks.append(_parse_cline_user_text_block(item))
                    elif isinstance(item, dict):
                        itype = str(item.get("type") or "text")
                        if itype == "tool_result":
                            call_id = str(item.get("tool_use_id") or "")
                            tool_name, tool_input = tool_call_registry.get(
                                call_id, (str(item.get("tool_name") or "tool"), None)
                            )
                            result_text = _flatten_content_text(item.get("content"))
                            file_path, is_read, is_write = _extract_file_path_from_input(tool_name, tool_input)
                            pending_user_blocks.append(
                                ContentBlock(
                                    kind="tool_result",
                                    text=result_text,
                                    tokens=count_tokens(result_text),
                                    tool_name=tool_name,
                                    tool_call_id=call_id or None,
                                    tool_input=tool_input,
                                    file_path=file_path,
                                    is_file_read=is_read,
                                    is_file_write=is_write,
                                )
                            )
                        else:
                            text = _flatten_content_text(item)
                            if text:
                                pending_user_blocks.append(_parse_cline_user_text_block(text))
            continue

        if role == "assistant":
            assistant_blocks: list[ContentBlock] = []
            if isinstance(content, str):
                blocks = _extract_inline_think_blocks(content, retained=True)
                for b in blocks:
                    if b.kind == "text":
                        rm = _CLINE_XML_READ_RE.search(b.text)
                        wm = _CLINE_XML_WRITE_RE.search(b.text)
                        if rm:
                            b.kind = "tool_use"
                            b.tool_name = "read_file"
                            b.file_path = normalize_file_path(rm.group("path"))
                            b.is_file_read = True
                        elif wm:
                            b.kind = "tool_use"
                            b.tool_name = "replace_in_file"
                            b.file_path = normalize_file_path(wm.group("path"))
                            b.is_file_write = True
                    assistant_blocks.append(b)
            elif isinstance(content, list):
                for item in content:
                    if isinstance(item, str):
                        assistant_blocks.extend(_extract_inline_think_blocks(item, retained=True))
                    elif isinstance(item, dict):
                        itype = str(item.get("type") or "text")
                        if itype == "thinking":
                            ttext = str(item.get("thinking") or item.get("text") or "")
                            assistant_blocks.append(
                                ContentBlock(
                                    kind="thinking",
                                    text=ttext,
                                    tokens=count_tokens(ttext),
                                    retained_in_history=True,
                                )
                            )
                        elif itype == "tool_use":
                            call_id = str(item.get("id") or "")
                            tool_name = str(item.get("name") or "tool")
                            tool_input = item.get("input") if isinstance(item.get("input"), dict) else {}
                            if call_id:
                                tool_call_registry[call_id] = (tool_name, tool_input)
                            file_path, is_read, is_write = _extract_file_path_from_input(tool_name, tool_input)
                            payload_str = json.dumps({"name": tool_name, "input": tool_input}, ensure_ascii=False)
                            assistant_blocks.append(
                                ContentBlock(
                                    kind="tool_use",
                                    text=payload_str,
                                    tokens=count_tokens(payload_str),
                                    tool_name=tool_name,
                                    tool_call_id=call_id or None,
                                    tool_input=tool_input,
                                    file_path=file_path,
                                    is_file_read=is_read,
                                    is_file_write=is_write,
                                )
                            )
                        else:
                            text = _flatten_content_text(item)
                            if text:
                                for b in _extract_inline_think_blocks(text, retained=True):
                                    if b.kind == "text":
                                        rm = _CLINE_XML_READ_RE.search(b.text)
                                        wm = _CLINE_XML_WRITE_RE.search(b.text)
                                        if rm:
                                            b.kind = "tool_use"
                                            b.tool_name = "read_file"
                                            b.file_path = normalize_file_path(rm.group("path"))
                                            b.is_file_read = True
                                        elif wm:
                                            b.kind = "tool_use"
                                            b.tool_name = "replace_in_file"
                                            b.file_path = normalize_file_path(wm.group("path"))
                                            b.is_file_write = True
                                    assistant_blocks.append(b)

            turns.append(
                ParsedTurn(
                    turn_index=len(turns) + 1,
                    timestamp=msg.get("ts") or msg.get("timestamp"),
                    user_blocks=pending_user_blocks,
                    assistant_blocks=assistant_blocks,
                    usage=_parse_usage(msg.get("usage")),
                )
            )
            pending_user_blocks = []

    if pending_user_blocks:
        turns.append(ParsedTurn(turn_index=len(turns) + 1, user_blocks=pending_user_blocks))

    return ParsedSession(
        path=str(path),
        session_id=session_id,
        agent_format="cline",
        model_hint=model_hint,
        system_prompt_tokens=system_prompt_tokens,
        tool_schemas=tool_schemas,
        turns=turns,
    )


def _parse_openai_like(path: Path, records: list[dict[str, Any]], agent_format: str) -> ParsedSession:
    """Parse OpenClaw or generic OpenAI-compatible chat/tool JSONL traces."""
    session_id = path.stem
    model_hint: str | None = None
    system_prompt_tokens = 0
    tool_schemas: list[ToolSchema] = []

    turns: list[ParsedTurn] = []
    pending_user_blocks: list[ContentBlock] = []
    pending_compaction = False
    pending_compaction_tokens = 0
    tool_call_registry: dict[str, tuple[str, dict[str, Any] | None]] = {}

    for rec in records:
        if rec.get("session_id") and session_id == path.stem:
            session_id = str(rec["session_id"])
        if rec.get("model") and not model_hint:
            model_hint = str(rec["model"])

        # Session header (OpenClaw or trace metadata)
        if rec.get("type") in ("session", "meta", "init"):
            if rec.get("system_prompt"):
                system_prompt_tokens = max(
                    system_prompt_tokens, count_tokens(_flatten_content_text(rec["system_prompt"]))
                )
            raw_tools = rec.get("tools") or rec.get("mcp_tools")
            if raw_tools:
                tool_schemas = _parse_tool_schemas(raw_tools)
            if rec.get("skills"):
                system_prompt_tokens += count_json_tokens(rec["skills"])
            continue

        if rec.get("type") == "compaction":
            pending_compaction = True
            summary = _flatten_content_text(rec.get("summary"))
            pending_compaction_tokens = count_tokens(summary)
            if summary:
                pending_user_blocks.append(ContentBlock(kind="text", text=summary, tokens=pending_compaction_tokens))
            continue

        # Request/Response envelope trace per line (e.g. proxy trace)
        if "request" in rec and "response" in rec:
            req = rec["request"] or {}
            resp = rec["response"] or {}
            if req.get("model") and not model_hint:
                model_hint = str(req["model"])
            if req.get("tools"):
                tool_schemas = _parse_tool_schemas(req["tools"])
            msgs = req.get("messages") or []
            for m in msgs:
                if isinstance(m, dict) and m.get("role") == "system":
                    system_prompt_tokens = max(
                        system_prompt_tokens, count_tokens(_flatten_content_text(m.get("content")))
                    )
            # Extract delta messages added since previous turn
            turn_user_blocks: list[ContentBlock] = []
            if msgs:
                # Take trailing non-assistant messages as the new turn inputs
                trailing: list[dict[str, Any]] = []
                for m in reversed(msgs):
                    if m.get("role") in ("assistant", "system"):
                        break
                    trailing.append(m)
                for m in reversed(trailing):
                    if m.get("role") == "tool":
                        call_id = str(m.get("tool_call_id") or "")
                        tool_name, tool_input = tool_call_registry.get(call_id, (str(m.get("name") or "tool"), None))
                        txt = _flatten_content_text(m.get("content"))
                        fp, is_r, is_w = _extract_file_path_from_input(tool_name, tool_input)
                        turn_user_blocks.append(
                            ContentBlock(
                                kind="tool_result",
                                text=txt,
                                tokens=count_tokens(txt),
                                tool_name=tool_name,
                                tool_call_id=call_id or None,
                                tool_input=tool_input,
                                file_path=fp,
                                is_file_read=is_r,
                                is_file_write=is_w,
                            )
                        )
                    else:
                        txt = _flatten_content_text(m.get("content"))
                        if txt:
                            turn_user_blocks.append(ContentBlock(kind="text", text=txt, tokens=count_tokens(txt)))

            choices = resp.get("choices") or []
            assistant_msg = choices[0].get("message", {}) if choices and isinstance(choices[0], dict) else {}
            assistant_blocks = _parse_openai_assistant_message(assistant_msg, tool_call_registry)
            turns.append(
                ParsedTurn(
                    turn_index=len(turns) + 1,
                    timestamp=rec.get("timestamp"),
                    user_blocks=turn_user_blocks,
                    assistant_blocks=assistant_blocks,
                    usage=_parse_usage(resp.get("usage") or rec.get("usage")),
                )
            )
            continue

        # Message-per-line format
        if rec.get("tools"):
            tool_schemas = _parse_tool_schemas(rec["tools"])
        role = str(rec.get("role") or "")
        if role == "system":
            system_prompt_tokens = max(system_prompt_tokens, count_tokens(_flatten_content_text(rec.get("content"))))
            continue

        if role == "user":
            txt = _flatten_content_text(rec.get("content"))
            if txt:
                pending_user_blocks.append(ContentBlock(kind="text", text=txt, tokens=count_tokens(txt)))
            continue

        if role == "tool":
            call_id = str(rec.get("tool_call_id") or "")
            tool_name, tool_input = tool_call_registry.get(call_id, (str(rec.get("name") or "tool"), None))
            txt = _flatten_content_text(rec.get("content"))
            file_path, is_read, is_write = _extract_file_path_from_input(tool_name, tool_input)
            pending_user_blocks.append(
                ContentBlock(
                    kind="tool_result",
                    text=txt,
                    tokens=count_tokens(txt),
                    tool_name=tool_name,
                    tool_call_id=call_id or None,
                    tool_input=tool_input,
                    file_path=file_path,
                    is_file_read=is_read,
                    is_file_write=is_write,
                )
            )
            continue

        if role == "assistant":
            assistant_blocks = _parse_openai_assistant_message(rec, tool_call_registry)
            turns.append(
                ParsedTurn(
                    turn_index=len(turns) + 1,
                    timestamp=rec.get("timestamp"),
                    user_blocks=pending_user_blocks,
                    assistant_blocks=assistant_blocks,
                    usage=_parse_usage(rec.get("usage")),
                    is_compaction_reset=pending_compaction,
                    compaction_summary_tokens=pending_compaction_tokens,
                )
            )
            pending_user_blocks = []
            pending_compaction = False
            pending_compaction_tokens = 0

    if pending_user_blocks:
        turns.append(
            ParsedTurn(
                turn_index=len(turns) + 1,
                user_blocks=pending_user_blocks,
                assistant_blocks=[],
                is_compaction_reset=pending_compaction,
                compaction_summary_tokens=pending_compaction_tokens,
            )
        )

    return ParsedSession(
        path=str(path),
        session_id=session_id,
        agent_format=agent_format,
        model_hint=model_hint,
        system_prompt_tokens=system_prompt_tokens,
        tool_schemas=tool_schemas,
        turns=turns,
    )


def _parse_openai_assistant_message(
    msg: dict[str, Any],
    tool_call_registry: dict[str, tuple[str, dict[str, Any] | None]],
) -> list[ContentBlock]:
    blocks: list[ContentBlock] = []
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or msg.get("thinking")
    if isinstance(reasoning, str) and reasoning.strip():
        blocks.append(
            ContentBlock(
                kind="thinking",
                text=reasoning,
                tokens=count_tokens(reasoning),
                retained_in_history=bool(msg.get("retained_in_history", True)),
            )
        )

    content = msg.get("content")
    if isinstance(content, str) and content.strip():
        blocks.extend(_extract_inline_think_blocks(content, retained=True))
    elif isinstance(content, list):
        for item in content:
            if isinstance(item, dict) and item.get("type") == "thinking":
                ttext = str(item.get("thinking") or item.get("text") or "")
                blocks.append(
                    ContentBlock(
                        kind="thinking",
                        text=ttext,
                        tokens=count_tokens(ttext),
                        retained_in_history=bool(item.get("retained_in_history", True)),
                    )
                )
            else:
                txt = _flatten_content_text(item)
                if txt:
                    blocks.extend(_extract_inline_think_blocks(txt, retained=True))

    tool_calls = msg.get("tool_calls") or []
    if isinstance(tool_calls, list):
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            call_id = str(tc.get("id") or "")
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
            tool_name = str(fn.get("name") or "tool")
            raw_args = fn.get("arguments") or fn.get("input") or {}
            if isinstance(raw_args, str):
                try:
                    parsed_args = json.loads(raw_args)
                    if not isinstance(parsed_args, dict):
                        parsed_args = {"raw": raw_args}
                except json.JSONDecodeError:
                    parsed_args = {"command": raw_args}
            elif isinstance(raw_args, dict):
                parsed_args = raw_args
            else:
                parsed_args = {}
            if call_id:
                tool_call_registry[call_id] = (tool_name, parsed_args)
            file_path, is_read, is_write = _extract_file_path_from_input(tool_name, parsed_args)
            call_str = json.dumps({"name": tool_name, "arguments": parsed_args}, ensure_ascii=False)
            blocks.append(
                ContentBlock(
                    kind="tool_use",
                    text=call_str,
                    tokens=count_tokens(call_str),
                    tool_name=tool_name,
                    tool_call_id=call_id or None,
                    tool_input=parsed_args,
                    file_path=file_path,
                    is_file_read=is_read,
                    is_file_write=is_write,
                )
            )
    return blocks


def parse_session_file(path: str | Path, agent: str = "auto") -> ParsedSession:
    """Parse a single coding-agent log file into a normalized ParsedSession."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Session log not found: {file_path}")

    agent_norm = agent.strip().lower()
    if agent_norm not in SUPPORTED_AGENTS:
        raise ValueError(f"Unsupported agent '{agent}'. Choose from: {', '.join(SUPPORTED_AGENTS)}")

    resolved = detect_agent_format(file_path) if agent_norm == "auto" else agent_norm

    if resolved == "cline":
        return _parse_cline(file_path)

    if file_path.suffix.lower() == ".json":
        with file_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, list):
            records = [r for r in data if isinstance(r, dict)]
        elif isinstance(data, dict) and isinstance(data.get("messages"), list):
            records = []
            if data.get("system_prompt") or data.get("tools"):
                records.append(
                    {
                        "type": "session",
                        "session_id": data.get("session_id", file_path.stem),
                        "model": data.get("model"),
                        "system_prompt": data.get("system_prompt"),
                        "tools": data.get("tools"),
                    }
                )
            records.extend(r for r in data["messages"] if isinstance(r, dict))
        else:
            records = [data] if isinstance(data, dict) else []
    else:
        records = _read_jsonl(file_path)

    if resolved == "claude-code":
        return _parse_claude_code(file_path, records)
    if resolved == "codex":
        return _parse_codex(file_path, records)
    if resolved in ("openclaw", "openai"):
        return _parse_openai_like(file_path, records, agent_format=resolved)

    raise ValueError(f"Unhandled agent format: {resolved}")
