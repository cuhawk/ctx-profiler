"""Multi-agent session log parsers for coding-agent transcripts."""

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
    "gemini-cli",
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
    "read_many_files",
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
    "replace",
    "replace_file",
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
        for key in ("file_path", "path", "absolute_path", "filepath", "filename", "target_file", "uri"):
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
    """Normalize Anthropic, OpenAI, Codex, and Gemini usage dicts."""
    if not isinstance(raw, dict):
        return None
    # Gemini promptTokenCount includes cachedContentTokenCount. Thinking tokens
    # are generated output in addition to candidatesTokenCount.
    if "promptTokenCount" in raw or "candidatesTokenCount" in raw:
        prompt = raw.get("promptTokenCount")
        candidates = raw.get("candidatesTokenCount")
        cached = max(0, int(raw.get("cachedContentTokenCount") or 0))
        thoughts = max(0, int(raw.get("thoughtsTokenCount") or 0))
        tool_input = max(0, int(raw.get("toolUsePromptTokenCount") or 0))
        prompt_count = max(0, int(prompt)) if prompt is not None else None
        if prompt_count is not None:
            cached = min(cached, prompt_count)
        input_total = prompt_count + tool_input if prompt_count is not None else None
        output = max(0, int(candidates)) + thoughts if candidates is not None else None
        total = raw.get("totalTokenCount")
        if total is not None and input_total is not None and int(total) >= input_total + (output or 0):
            output = int(total) - input_total
        return UsageInfo(
            input_tokens=input_total - cached if input_total is not None else None,
            cache_read_tokens=cached,
            output_tokens=output,
        )

    # Gemini CLI's persisted message summary uses shorter field names.
    if "input" in raw and "output" in raw and "cached" in raw:
        prompt_count = max(0, int(raw["input"]))
        cached = min(prompt_count, max(0, int(raw.get("cached") or 0)))
        input_total = prompt_count + max(0, int(raw.get("tool") or 0))
        output = max(0, int(raw["output"])) + max(0, int(raw.get("thoughts") or 0))
        if raw.get("total") is not None and int(raw["total"]) >= input_total + output:
            output = int(raw["total"]) - input_total
        return UsageInfo(
            input_tokens=input_total - cached,
            cache_read_tokens=cached,
            output_tokens=output,
        )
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


def _looks_like_gemini_record(rec: dict[str, Any]) -> bool:
    """Recognize Gemini session/API records without stealing OpenAI traces."""
    hint = str(rec.get("agent") or rec.get("agent_format") or rec.get("harness") or "").lower()
    if "gemini" in hint or "antigravity" in hint:
        return True
    if "projectHash" in rec and ("sessionId" in rec or "messages" in rec):
        return True
    if isinstance(rec.get("usageMetadata"), dict):
        return True
    if isinstance(rec.get("tokens"), dict) and "cached" in rec["tokens"]:
        return True
    if rec.get("type") == "gemini" or rec.get("role") == "model":
        return True
    if "candidates" in rec and isinstance(rec.get("candidates"), list):
        return True
    if isinstance(rec.get("parts"), list):
        return True
    content = rec.get("content")
    if isinstance(content, dict) and isinstance(content.get("parts"), list):
        return True
    message = rec.get("message")
    if isinstance(message, dict) and _looks_like_gemini_record(message):
        return True
    response = rec.get("response")
    if isinstance(response, dict) and _looks_like_gemini_record(response):
        return True
    messages = rec.get("messages")
    if isinstance(messages, list):
        return any(isinstance(msg, dict) and _looks_like_gemini_record(msg) for msg in messages[:4])
    return False


def detect_agent_format(path: Path) -> str:
    """Auto-detect which coding agent produced a session log file."""
    suffix = path.suffix.lower()
    if suffix == ".json":
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, list):
            if any(isinstance(item, dict) and _looks_like_gemini_record(item) for item in data[:12]):
                return "gemini-cli"
            return "cline"
        if isinstance(data, dict):
            fmt = str(data.get("agent") or data.get("agent_format") or "").lower()
            if _looks_like_gemini_record(data):
                return "gemini-cli"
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
        if _looks_like_gemini_record(rec):
            return "gemini-cli"
        agent_hint = str(rec.get("agent") or rec.get("harness") or "").lower()
        if "openclaw" in agent_hint:
            return "openclaw"
        if "claude" in agent_hint:
            return "claude-code"
        if "codex" in agent_hint:
            return "codex"

        rtype = str(rec.get("type") or "")
        if rtype in ("session_meta", "response_item", "event_msg", "turn_context", "token_usage_record"):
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


def _codex_usage_counts(raw: Any) -> tuple[int, int, int] | None:
    """Return reported (input, cached input, output) without adding reasoning twice."""
    if not isinstance(raw, dict):
        return None
    prompt = raw.get("input_tokens")
    cached = raw.get("cached_input_tokens", 0)
    output = raw.get("output_tokens")
    if not all(type(value) is int and value >= 0 for value in (prompt, cached, output)):
        return None
    # Some imported transcripts record estimated context length only.
    if raw.get("total_tokens", prompt + output) != prompt + output:
        return None
    return prompt, min(cached, prompt), output


def _codex_tool_file_path(
    name: str, arguments: dict[str, Any], cwd: str | None,
) -> tuple[str | None, bool, bool]:
    path, is_read, is_write = _extract_file_path_from_input(name, arguments)
    if _base_tool_name(name) == "apply_patch" and path is None:
        patch = arguments.get("command")
        if isinstance(patch, str):
            paths = re.findall(r"^\*\*\* (?:Add File|Update File|Delete File|Move to): (.+)$", patch, re.MULTILINE)
            if len(paths) == 1:
                path = normalize_file_path(paths[0])
    workdir = arguments.get("workdir")
    workdir = normalize_file_path(workdir if isinstance(workdir, str) else cwd)
    if path and workdir and not re.match(r"^(?:/|[A-Za-z]:/)", path):
        path = normalize_file_path(f"{workdir}/{path}")
    return path, is_read, is_write


def _parse_codex(path: Path, records: list[dict[str, Any]]) -> ParsedSession:
    session_id = path.stem
    model_hint: str | None = None
    cwd: str | None = None
    system_prompt_tokens = 0
    tool_schemas: list[ToolSchema] = []

    turns: list[ParsedTurn] = []
    pending_user_blocks: list[ContentBlock] = []
    pending_assistant_blocks: list[ContentBlock] = []
    pending_event_reasoning: list[ContentBlock] = []
    user_message_sources: dict[str, str] = {}
    cumulative_usage: tuple[int, int, int] | None = None
    saw_reported_usage = False
    saw_durable_usage = False
    pending_compaction = False
    pending_compaction_tokens = 0
    tool_call_registry: dict[str, ContentBlock] = {}

    def _has_response() -> bool:
        return bool(pending_assistant_blocks or pending_event_reasoning)

    def _flush_turn(usage: UsageInfo | None = None, ts: str | None = None) -> None:
        nonlocal pending_user_blocks, pending_assistant_blocks, pending_compaction, pending_compaction_tokens
        if not pending_user_blocks and not _has_response() and usage is None:
            return
        if not any(block.kind == "thinking" for block in pending_assistant_blocks):
            pending_assistant_blocks[:0] = pending_event_reasoning
        pending_event_reasoning.clear()
        user_message_sources.clear()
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

    def _add_user_message(text: str, source: str, ts: str | None) -> None:
        if not text:
            return
        key = text.strip()
        previous_source = user_message_sources.get(key)
        if previous_source is not None and previous_source != source:
            # A response item and its UI event describe one user message.
            del user_message_sources[key]
            return
        if _has_response():
            _flush_turn(ts=ts)
        user_message_sources[key] = source
        pending_user_blocks.append(ContentBlock(kind="text", text=text, tokens=count_tokens(text)))

    def _record_usage(last: Any, total: Any, ts: str | None) -> None:
        nonlocal cumulative_usage, saw_reported_usage
        counts = _codex_usage_counts(last)
        snapshot = _codex_usage_counts(total)
        if snapshot is not None:
            if snapshot == cumulative_usage:
                # Rate-limit events may repeat the last reported token snapshot.
                return
            if cumulative_usage is not None:
                difference = tuple(current - previous for current, previous in zip(snapshot, cumulative_usage))
                if min(difference) >= 0 and difference[1] <= difference[0]:
                    counts = difference
            cumulative_usage = snapshot
            counts = counts or snapshot
        if counts is None:
            # Preserve the earlier flattened usage format, including partial counters.
            usage = _parse_usage(last) if snapshot is None and isinstance(last, dict) and "total_tokens" not in last else None
        elif any(counts):
            prompt, cached, output = counts
            usage = UsageInfo(input_tokens=prompt - cached, cache_read_tokens=cached, output_tokens=output)
        else:
            usage = None
        if usage is None:
            return
        saw_reported_usage = True
        if not _has_response() and turns and turns[-1].usage is None:
            # A fast tool result can be saved ahead of the usage for the call
            # that launched it. Keep that result in the next request's input.
            turns[-1].usage = usage
        elif _has_response() or pending_user_blocks or snapshot is not None:
            _flush_turn(usage, ts)

    for rec in records:
        rtype = str(rec.get("type") or "")
        payload = rec.get("payload") if isinstance(rec.get("payload"), dict) else rec
        ts = rec.get("timestamp")

        if rtype in ("session_meta", "turn_context"):
            if payload.get("id") and session_id == path.stem:
                session_id = str(payload["id"])
            if isinstance(payload.get("cwd"), str):
                cwd = payload["cwd"]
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

        etype = payload.get("type") if rtype == "event_msg" else None
        if rtype == "compacted" or etype == "context_compacted":
            if _has_response():
                _flush_turn(ts=ts)
            pending_compaction = True
            summary = _flatten_content_text(payload.get("summary") or payload.get("message"))
            if summary and not pending_compaction_tokens:
                pending_compaction_tokens = count_tokens(summary)
                pending_user_blocks.append(ContentBlock(kind="text", text=summary, tokens=pending_compaction_tokens))
            continue

        if rtype == "token_usage_record":
            if _codex_usage_counts(payload.get("usage")) is not None:
                saw_durable_usage = True
                _record_usage(payload["usage"], payload.get("thread_token_usage"), ts)
            continue

        if rtype == "event_msg":
            if etype == "token_count" and not saw_durable_usage:
                info = payload.get("info") if isinstance(payload.get("info"), dict) else payload
                _record_usage(info.get("last_token_usage") or info.get("usage"), info.get("total_token_usage"), ts)
            elif etype == "user_message":
                _add_user_message(_flatten_content_text(payload.get("message") or payload.get("text")), rtype, ts)
            elif etype == "agent_reasoning":
                text = _flatten_content_text(payload.get("text"))
                if text:
                    pending_event_reasoning.append(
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
                    _add_user_message(text, rtype, ts)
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
                file_path, is_read, is_write = _codex_tool_file_path(tool_name, parsed_args, cwd)
                call_str = json.dumps({"name": tool_name, "arguments": parsed_args}, ensure_ascii=False)
                call = ContentBlock(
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
                if call_id:
                    tool_call_registry[call_id] = call
                pending_assistant_blocks.append(call)
            elif item_type in ("function_call_output", "custom_tool_call_output"):
                # A tool output starts the next model turn!
                if _has_response():
                    _flush_turn(ts=ts)
                call_id = str(payload.get("call_id") or payload.get("id") or "")
                call = tool_call_registry.get(call_id)
                output = payload.get("output")
                if isinstance(output, dict) and "content" in output:
                    output = output["content"]
                out_text = _flatten_content_text(output)
                pending_user_blocks.append(
                    ContentBlock(
                        kind="tool_result",
                        text=out_text,
                        tokens=count_tokens(out_text),
                        tool_name=call.tool_name if call else str(payload.get("name") or "tool"),
                        tool_call_id=call_id or None,
                        tool_input=call.tool_input if call else None,
                        file_path=call.file_path if call else None,
                        is_file_read=bool(call and call.is_file_read),
                        is_file_write=bool(call and call.is_file_write),
                    )
                )

    # A transcript may end after a tool result or queued prompt. Only estimate
    # an input-only tail when there was no usage stream to establish a boundary.
    if _has_response() or (pending_user_blocks and not saw_reported_usage):
        _flush_turn()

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


def _gemini_parts(message: dict[str, Any]) -> list[Any]:
    """Return Parts from a saved CLI message or a Gemini API Content."""
    content = message.get("content")
    if isinstance(content, dict):
        content = content.get("parts", content)
    if content is None:
        content = message.get("parts")
    if isinstance(content, list):
        return content
    return [content] if content is not None else []


def _gemini_result_text(value: Any) -> str:
    if isinstance(value, dict):
        value = value.get("output", value.get("llmContent", value.get("content", value.get("result", value))))
    return _flatten_content_text(value)


def _gemini_tool_block(
    kind: str, name: str, args: dict[str, Any], call_id: str | None, text: str
) -> ContentBlock:
    file_path, is_read, is_write = _extract_file_path_from_input(name, args)
    return ContentBlock(
        kind=kind,
        text=text,
        tokens=count_tokens(text),
        tool_name=name,
        tool_call_id=call_id,
        tool_input=args,
        file_path=file_path,
        is_file_read=is_read,
        is_file_write=is_write,
    )


def _parse_gemini_cli(path: Path, records: list[dict[str, Any]]) -> ParsedSession:
    """Parse saved Gemini CLI sessions and Gemini/Antigravity content streams."""
    session_id = path.stem
    model_hint: str | None = None
    system_prompt_tokens = 0
    tool_schemas: list[ToolSchema] = []
    messages: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}

    def add_message(message: dict[str, Any]) -> None:
        messages.append(message)
        if message.get("id") is not None:
            by_id[str(message["id"])] = message

    for rec in records:
        if rec.get("sessionId"):
            session_id = str(rec["sessionId"])
        elif rec.get("session_id"):
            session_id = str(rec["session_id"])
        if rec.get("model") and model_hint is None:
            model_hint = str(rec["model"])
        if rec.get("system_prompt") or rec.get("systemPrompt"):
            prompt = rec.get("system_prompt") or rec.get("systemPrompt")
            system_prompt_tokens = max(system_prompt_tokens, count_tokens(_flatten_content_text(prompt)))
        if isinstance(rec.get("tools"), list):
            tool_schemas = _parse_tool_schemas(rec["tools"])

        # Current CLI JSONL files start with metadata, then append messages and
        # patch earlier messages when tool results or displayed text arrive.
        if isinstance(rec.get("$set"), dict):
            metadata = rec["$set"]
            if metadata.get("sessionId"):
                session_id = str(metadata["sessionId"])
            if isinstance(metadata.get("messages"), list):
                messages.clear()
                by_id.clear()
                for msg in metadata["messages"]:
                    if isinstance(msg, dict):
                        add_message(dict(msg))
            continue
        if isinstance(rec.get("$patch"), dict):
            patch = rec["$patch"]
            updates = patch.get("updates") if isinstance(patch.get("updates"), list) else [patch]
            for update in updates:
                if not isinstance(update, dict):
                    continue
                target = by_id.get(str(update.get("id") or ""))
                if target is None:
                    continue
                for key, value in update.items():
                    if key == "toolCalls" and isinstance(value, list):
                        calls = target.get("toolCalls")
                        if not isinstance(calls, list):
                            calls = []
                            target["toolCalls"] = calls
                        for call_update in value:
                            if not isinstance(call_update, dict):
                                continue
                            existing = next(
                                (call for call in calls if isinstance(call, dict) and call.get("id") == call_update.get("id")),
                                None,
                            )
                            if existing is not None:
                                existing.update(call_update)
                            else:
                                calls.append(call_update)
                    elif key != "id":
                        target[key] = value
            remove_ids = patch.get("removeIds")
            if isinstance(remove_ids, list):
                removed = {str(item) for item in remove_ids}
                messages[:] = [msg for msg in messages if str(msg.get("id")) not in removed]
                for item in removed:
                    by_id.pop(item, None)
            order_ids = patch.get("orderIds")
            if isinstance(order_ids, list):
                ordered = [by_id[str(item)] for item in order_ids if str(item) in by_id]
                ordered_ids = {id(msg) for msg in ordered}
                messages[:] = ordered + [msg for msg in messages if id(msg) not in ordered_ids]
            continue
        if rec.get("$rewindTo"):
            target_id = str(rec["$rewindTo"])
            index = next((i for i, msg in enumerate(messages) if str(msg.get("id")) == target_id), None)
            if index is not None:
                messages[:] = messages[: index + 1]
                by_id = {str(msg["id"]): msg for msg in messages if msg.get("id") is not None}
            continue
        if isinstance(rec.get("messages"), list):
            for msg in rec["messages"]:
                if isinstance(msg, dict):
                    add_message(dict(msg))
            continue
        response = rec.get("response") if isinstance(rec.get("response"), dict) else rec
        if isinstance(response.get("candidates"), list):
            request = rec.get("request") if isinstance(rec.get("request"), dict) else {}
            contents = request.get("contents")
            if isinstance(contents, list):
                trailing: list[dict[str, Any]] = []
                for content in reversed(contents):
                    if not isinstance(content, dict) or content.get("role") == "model":
                        break
                    trailing.append(content)
                for content in reversed(trailing):
                    add_message(dict(content))
            candidates = response["candidates"]
            if candidates and isinstance(candidates[0], dict):
                candidate_content = candidates[0].get("content")
                if isinstance(candidate_content, dict):
                    msg = dict(candidate_content)
                    msg["usageMetadata"] = response.get("usageMetadata") or response.get("cpaUsageMetadata")
                    msg["timestamp"] = rec.get("timestamp")
                    if response.get("modelVersion"):
                        msg["model"] = response["modelVersion"]
                    add_message(msg)
            continue
        if isinstance(rec.get("message"), dict) and rec.get("type") == "message":
            add_message(dict(rec["message"]))
            continue
        if rec.get("role") or rec.get("type") in ("user", "gemini", "model", "assistant", "system"):
            add_message(dict(rec))

    turns: list[ParsedTurn] = []
    pending_user_blocks: list[ContentBlock] = []
    tool_registry: dict[str, tuple[str, dict[str, Any]]] = {}
    latest_by_name: dict[str, tuple[str | None, dict[str, Any]]] = {}
    seen_results: set[str] = set()

    for msg in messages:
        role = str(msg.get("role") or msg.get("type") or "").lower()
        parts = _gemini_parts(msg)
        if role == "system":
            system_prompt_tokens = max(system_prompt_tokens, count_tokens(_flatten_content_text(parts)))
            continue
        if role not in ("user", "gemini", "model", "assistant"):
            continue

        assistant_blocks: list[ContentBlock] = []
        for part in parts:
            if isinstance(part, str):
                if part:
                    block = ContentBlock(kind="text", text=part, tokens=count_tokens(part))
                    (pending_user_blocks if role == "user" else assistant_blocks).append(block)
                continue
            if not isinstance(part, dict):
                continue
            call = part.get("functionCall")
            if isinstance(call, dict) and role != "user":
                name = str(call.get("name") or "tool")
                args = call.get("args") if isinstance(call.get("args"), dict) else {}
                call_id = str(call["id"]) if call.get("id") is not None else None
                if call_id:
                    tool_registry[call_id] = (name, args)
                latest_by_name[name] = (call_id, args)
                text = json.dumps({"name": name, "args": args}, ensure_ascii=False)
                assistant_blocks.append(_gemini_tool_block("tool_use", name, args, call_id, text))
                continue
            response = part.get("functionResponse")
            if isinstance(response, dict):
                name = str(response.get("name") or "tool")
                call_id = str(response["id"]) if response.get("id") is not None else None
                registered = tool_registry.get(call_id or "") or latest_by_name.get(name)
                if call_id is None and registered:
                    call_id = registered[0]
                if call_id and call_id in seen_results:
                    continue
                args = registered[1] if registered else {}
                text = _gemini_result_text(response.get("response"))
                pending_user_blocks.append(_gemini_tool_block("tool_result", name, args, call_id, text))
                if call_id:
                    seen_results.add(call_id)
                continue
            value = part.get("text")
            if isinstance(value, str) and value:
                is_thought = bool(part.get("thought"))
                block = ContentBlock(
                    kind="thinking" if is_thought else "text",
                    text=value,
                    tokens=count_tokens(value),
                )
                (pending_user_blocks if role == "user" else assistant_blocks).append(block)
            elif isinstance(part.get("thought"), str) and part["thought"]:
                thought = part["thought"]
                assistant_blocks.append(ContentBlock(kind="thinking", text=thought, tokens=count_tokens(thought)))

        if role == "user":
            continue

        pending_result_blocks: list[ContentBlock] = []
        # Saved CLI messages may keep tool calls outside content, including
        # their result. These results feed the next model request.
        for call in msg.get("toolCalls") or []:
            if not isinstance(call, dict):
                continue
            name = str(call.get("name") or "tool")
            args = call.get("args") if isinstance(call.get("args"), dict) else {}
            call_id = str(call["id"]) if call.get("id") is not None else None
            if call_id:
                tool_registry[call_id] = (name, args)
            latest_by_name[name] = (call_id, args)
            if not any(b.kind == "tool_use" and b.tool_call_id == call_id and b.tool_name == name for b in assistant_blocks):
                text = json.dumps({"name": name, "args": args}, ensure_ascii=False)
                assistant_blocks.append(_gemini_tool_block("tool_use", name, args, call_id, text))
            if call.get("result") is not None and (not call_id or call_id not in seen_results):
                result_text = _gemini_result_text(call["result"])
                result_block = _gemini_tool_block("tool_result", name, args, call_id, result_text)
                # Append after creating this model turn, below.
                pending_result_blocks.append(result_block)
                if call_id:
                    seen_results.add(call_id)

        usage = _parse_usage(msg.get("usageMetadata") or msg.get("tokens") or msg.get("usage"))
        if msg.get("model"):
            model_hint = str(msg["model"])
        turns.append(
            ParsedTurn(
                turn_index=len(turns) + 1,
                timestamp=msg.get("timestamp"),
                user_blocks=pending_user_blocks,
                assistant_blocks=assistant_blocks,
                usage=usage,
            )
        )
        pending_user_blocks = pending_result_blocks

    if pending_user_blocks:
        turns.append(ParsedTurn(turn_index=len(turns) + 1, user_blocks=pending_user_blocks))

    return ParsedSession(
        path=str(path),
        session_id=session_id,
        agent_format="gemini-cli",
        model_hint=model_hint,
        system_prompt_tokens=system_prompt_tokens,
        tool_schemas=tool_schemas,
        turns=turns,
    )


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

    if resolved == "gemini-cli":
        if file_path.suffix.lower() == ".json":
            with file_path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            records = data if isinstance(data, list) else [data]
            return _parse_gemini_cli(file_path, [r for r in records if isinstance(r, dict)])
        return _parse_gemini_cli(file_path, _read_jsonl(file_path))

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
