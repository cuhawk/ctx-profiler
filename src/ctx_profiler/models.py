"""Core data models for ctx-profiler."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

CATEGORIES: tuple[str, ...] = (
    "file_rereads",
    "tool_output_bloat",
    "reasoning_think_replay",
    "system_and_tool_schemas",
    "history_replay",
    "useful_new_work",
)

WASTE_CATEGORIES: tuple[str, ...] = (
    "file_rereads",
    "tool_output_bloat",
    "reasoning_think_replay",
)

CATEGORY_LABELS: dict[str, str] = {
    "file_rereads": "File Re-reads",
    "tool_output_bloat": "Tool Output Bloat",
    "reasoning_think_replay": "Reasoning <think> Replay",
    "system_and_tool_schemas": "System & Tool Schemas",
    "history_replay": "History Replay",
    "useful_new_work": "Useful New Work",
}

DEFAULT_TOOL_BLOAT_THRESHOLD: int = 2000


@dataclass(slots=True)
class ModelPricing:
    """Per-million-token pricing in USD."""

    name: str
    input_price_per_m: float
    cached_price_per_m: float
    output_price_per_m: float
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ToolSchema:
    """A single tool or MCP function schema sent in the prompt."""

    name: str
    tokens: int
    is_mcp: bool = False


@dataclass(slots=True)
class ContentBlock:
    """Normalized atomic block within a user or assistant message."""

    kind: str  # "text" | "tool_use" | "tool_result" | "thinking"
    text: str
    tokens: int
    tool_name: str | None = None
    tool_call_id: str | None = None
    tool_input: dict[str, Any] | None = None
    file_path: str | None = None
    is_file_read: bool = False
    is_file_write: bool = False
    retained_in_history: bool = True


@dataclass(slots=True)
class UsageInfo:
    """API-reported token counts for a single model turn."""

    input_tokens: int | None = None
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    output_tokens: int | None = None

    @property
    def has_input_usage(self) -> bool:
        return self.input_tokens is not None

    @property
    def total_input_tokens(self) -> int | None:
        if self.input_tokens is None:
            return None
        return max(0, self.input_tokens) + max(0, self.cache_read_tokens) + max(0, self.cache_creation_tokens)

    @property
    def has_output_usage(self) -> bool:
        return self.output_tokens is not None


@dataclass(slots=True)
class ParsedTurn:
    """A normalized turn representing one model request + response cycle."""

    turn_index: int
    timestamp: str | None = None
    user_blocks: list[ContentBlock] = field(default_factory=list)
    assistant_blocks: list[ContentBlock] = field(default_factory=list)
    system_prompt_tokens: int | None = None
    tool_schemas: list[ToolSchema] | None = None
    usage: UsageInfo | None = None
    is_compaction_reset: bool = False
    compaction_summary_tokens: int = 0


@dataclass(slots=True)
class ParsedSession:
    """Normalized coding-agent session ready for attribution or simulation."""

    path: str
    session_id: str
    agent_format: str
    model_hint: str | None = None
    system_prompt_tokens: int = 0
    tool_schemas: list[ToolSchema] = field(default_factory=list)
    turns: list[ParsedTurn] = field(default_factory=list)


@dataclass(slots=True)
class TurnAttribution:
    """Exact per-turn token attribution across the 6 MECE categories."""

    turn_index: int
    input_tokens: int
    cached_input_tokens: int
    uncached_input_tokens: int
    output_tokens: int
    total_tokens: int
    categories: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class FileRereadStat:
    """Per-file duplicate read statistics."""

    path: str
    total_reads: int
    duplicate_reads: int
    duplicate_emission_tokens: int
    duplicate_total_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class BloatEventStat:
    """Per-tool oversized output bloat statistics."""

    turn_index: int
    tool_name: str
    total_tokens: int
    excess_tokens: int
    total_impact_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class CostEstimate:
    """Dollar cost estimates for a session or corpus."""

    model: str
    input_price_per_m: float
    cached_price_per_m: float
    output_price_per_m: float
    uncached_input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    total_cost_usd: float
    uncached_list_cost_usd: float
    waste_cost_usd: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SessionReport:
    """Full MECE token attribution report for a single coding-agent session."""

    path: str
    session_id: str
    agent_format: str
    turns: int
    total_session_tokens: int
    total_input_tokens: int
    total_output_tokens: int
    cached_input_tokens: int
    uncached_input_tokens: int
    usage_source: str  # "api_usage" | "estimated" | "mixed"
    tool_bloat_threshold: int
    category_tokens: dict[str, int]
    category_pct: dict[str, float]
    waste_tokens: int
    waste_ratio_pct: float
    cost: CostEstimate
    top_reread_files: list[FileRereadStat] = field(default_factory=list)
    top_bloat_events: list[BloatEventStat] = field(default_factory=list)
    unique_tools_defined: int = 0
    unique_tools_called: int = 0
    per_turn: list[TurnAttribution] = field(default_factory=list)

    def verify_invariant(self) -> None:
        """Assert the exact integer MECE golden invariant."""
        if tuple(self.category_tokens.keys()) != CATEGORIES:
            missing = set(CATEGORIES) - set(self.category_tokens.keys())
            extra = set(self.category_tokens.keys()) - set(CATEGORIES)
            raise AssertionError(f"Category keys mismatch: missing={missing}, extra={extra}")
        cat_sum = sum(self.category_tokens.values())
        if cat_sum != self.total_session_tokens:
            raise AssertionError(
                f"Golden invariant violated for {self.session_id}: "
                f"sum(category_tokens)={cat_sum} != total_session_tokens={self.total_session_tokens}"
            )
        if any(v < 0 for v in self.category_tokens.values()):
            raise AssertionError(f"Negative category tokens in {self.session_id}: {self.category_tokens}")

    def to_dict(self, include_per_turn: bool = False) -> dict[str, Any]:
        data: dict[str, Any] = {
            "path": self.path,
            "session_id": self.session_id,
            "agent_format": self.agent_format,
            "turns": self.turns,
            "total_session_tokens": self.total_session_tokens,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "uncached_input_tokens": self.uncached_input_tokens,
            "usage_source": self.usage_source,
            "tool_bloat_threshold": self.tool_bloat_threshold,
            "category_tokens": dict(self.category_tokens),
            "category_pct": dict(self.category_pct),
            "waste_tokens": self.waste_tokens,
            "waste_ratio_pct": round(self.waste_ratio_pct, 4),
            "cost": self.cost.to_dict(),
            "unique_tools_defined": self.unique_tools_defined,
            "unique_tools_called": self.unique_tools_called,
            "top_reread_files": [item.to_dict() for item in self.top_reread_files],
            "top_bloat_events": [item.to_dict() for item in self.top_bloat_events],
        }
        if include_per_turn:
            data["per_turn"] = [turn.to_dict() for turn in self.per_turn]
        return data


@dataclass(slots=True)
class CorpusReport:
    """Aggregate report across one or more sessions."""

    target: str
    sessions: list[SessionReport]
    total_sessions: int
    total_turns: int
    total_session_tokens: int
    total_input_tokens: int
    total_output_tokens: int
    cached_input_tokens: int
    uncached_input_tokens: int
    tool_bloat_threshold: int
    category_tokens: dict[str, int]
    category_pct: dict[str, float]
    waste_tokens: int
    waste_ratio_pct: float
    cost: CostEstimate

    def verify_invariant(self) -> None:
        for s in self.sessions:
            s.verify_invariant()
        cat_sum = sum(self.category_tokens.values())
        if cat_sum != self.total_session_tokens:
            raise AssertionError(
                f"Corpus golden invariant violated: sum(category_tokens)={cat_sum} != "
                f"total_session_tokens={self.total_session_tokens}"
            )

    def to_dict(self, include_per_turn: bool = False) -> dict[str, Any]:
        return {
            "target": self.target,
            "total_sessions": self.total_sessions,
            "total_turns": self.total_turns,
            "total_session_tokens": self.total_session_tokens,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "uncached_input_tokens": self.uncached_input_tokens,
            "tool_bloat_threshold": self.tool_bloat_threshold,
            "category_tokens": dict(self.category_tokens),
            "category_pct": dict(self.category_pct),
            "waste_tokens": self.waste_tokens,
            "waste_ratio_pct": round(self.waste_ratio_pct, 4),
            "cost": self.cost.to_dict(),
            "sessions": [s.to_dict(include_per_turn=include_per_turn) for s in self.sessions],
        }


@dataclass(slots=True)
class SimulationPolicyResult:
    """Before/after impact of a single compaction policy."""

    policy: str
    description: str
    before_tokens: int
    after_tokens: int
    tokens_saved: int
    reduction_pct: float
    before_waste_ratio_pct: float
    after_waste_ratio_pct: float
    before_cost_usd: float
    after_cost_usd: float
    savings_per_session_usd: float
    savings_per_100_sessions_usd: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "description": self.description,
            "before_tokens": self.before_tokens,
            "after_tokens": self.after_tokens,
            "tokens_saved": self.tokens_saved,
            "reduction_pct": round(self.reduction_pct, 4),
            "before_waste_ratio_pct": round(self.before_waste_ratio_pct, 4),
            "after_waste_ratio_pct": round(self.after_waste_ratio_pct, 4),
            "before_cost_usd": round(self.before_cost_usd, 6),
            "after_cost_usd": round(self.after_cost_usd, 6),
            "savings_per_session_usd": round(self.savings_per_session_usd, 6),
            "savings_per_100_sessions_usd": round(self.savings_per_100_sessions_usd, 4),
        }


@dataclass(slots=True)
class SimulationReport:
    """Complete 5-policy compaction simulation report."""

    target: str
    session_count: int
    model: str
    pricing: ModelPricing
    baseline_tokens: int
    baseline_cost_usd: float
    baseline_waste_ratio_pct: float
    policies: list[SimulationPolicyResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "session_count": self.session_count,
            "model": self.model,
            "pricing": self.pricing.to_dict(),
            "baseline_tokens": self.baseline_tokens,
            "baseline_cost_usd": round(self.baseline_cost_usd, 6),
            "baseline_waste_ratio_pct": round(self.baseline_waste_ratio_pct, 4),
            "policies": [p.to_dict() for p in self.policies],
        }
