"""Deterministic, zero-dependency token estimator aligned with modern BPE tokenizers."""

from __future__ import annotations

import json
import math
import re
from typing import Any

# Matches BPE-like chunks: identifiers/words, numbers, punctuation runs, whitespace runs.
_TOKEN_CHUNK_RE = re.compile(
    r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+|[^\sA-Za-z0-9_]+|\n+|[ \t]+"
)


def count_tokens(text: str | None) -> int:
    """Return a deterministic integer token estimate for text using pure stdlib.

    Calibrated closely against cl100k_base / o200k_base / Claude BPE tokenizers on
    source code, JSON tool schemas, terminal stack traces, and English prose:
    - Short words/identifiers (<=6 chars) -> 1 token; longer camelCase/snake_case split smoothly
    - Indentation/whitespace runs -> ~1 token per 4 spaces, 1 per newline cluster
    - Code punctuation runs -> ~1 token per 2 punctuation characters
    - Non-ASCII UTF-8 bytes -> ~1 token per 1.5 bytes
    """
    if not text:
        return 0

    total = 0
    for match in _TOKEN_CHUNK_RE.finditer(text):
        chunk = match.group(0)
        first = chunk[0]
        length = len(chunk)
        if first == "\n":
            total += max(1, (length + 1) // 2)
        elif first in " \t":
            # Single leading space usually merges with the next word in BPE.
            if length > 1:
                total += max(1, (length + 3) // 4)
        elif first.isdigit():
            # Modern BPE tokenizers group 1-3 digits per token.
            total += max(1, math.ceil(length / 3))
        elif first.isalpha() or first == "_":
            if length <= 6:
                total += 1
            else:
                total += max(1, math.ceil(length / 4.2))
        else:
            # Punctuation or non-ASCII
            if ord(first) > 127:
                utf8_len = len(chunk.encode("utf-8"))
                total += max(1, math.ceil(utf8_len / 1.5))
            else:
                total += max(1, math.ceil(length / 2.2))

    return max(1, total)


def count_json_tokens(obj: Any) -> int:
    """Count tokens for an arbitrary JSON-serializable object."""
    if obj is None:
        return 0
    if isinstance(obj, str):
        return count_tokens(obj)
    serialized = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    return count_tokens(serialized)


def truncate_text_to_tokens(text: str, max_tokens: int) -> str:
    """Deterministically keep head + tail of text so it stays within max_tokens."""
    current = count_tokens(text)
    if current <= max_tokens or max_tokens <= 0:
        return text if max_tokens > 0 else ""

    # Preserve 50% head and 50% tail (matching real coding-agent truncation).
    marker = f"\n... [ctx-profiler: truncated {current - max_tokens} excess tokens] ...\n"
    marker_tokens = count_tokens(marker)
    budget = max(2, max_tokens - marker_tokens)
    half_budget = budget // 2

    # Approximate char ratio from measured text.
    chars_per_token = max(1.0, len(text) / max(1, current))
    head_chars = int(half_budget * chars_per_token)
    tail_chars = int((budget - half_budget) * chars_per_token)

    head = text[:head_chars]
    tail = text[-tail_chars:] if tail_chars > 0 else ""
    candidate = head + marker + tail

    # Refine downward if slightly over budget.
    while count_tokens(candidate) > max_tokens and (len(head) > 16 or len(tail) > 16):
        head = head[: max(0, int(len(head) * 0.9))]
        tail = tail[len(tail) - max(0, int(len(tail) * 0.9)) :] if tail else ""
        candidate = head + marker + tail

    return candidate
