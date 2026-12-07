"""ctx-profiler: Context engineering & token economics profiler for coding agents."""

from __future__ import annotations

__version__ = "0.2.0"

from ctx_profiler.attribution import analyze_path, analyze_session
from ctx_profiler.models import (
    CATEGORIES,
    CATEGORY_LABELS,
    DEFAULT_TOOL_BLOAT_THRESHOLD,
    WASTE_CATEGORIES,
    CorpusReport,
    ModelPricing,
    ParsedSession,
    SessionReport,
    SimulationPolicyResult,
    SimulationReport,
)
from ctx_profiler.parsers import detect_agent_format, discover_log_files, parse_session_file
from ctx_profiler.pricing import MODEL_PRICING_CATALOG, resolve_pricing
from ctx_profiler.simulator import POLICIES, simulate_path, simulate_sessions

__all__ = [
    "__version__",
    "CATEGORIES",
    "CATEGORY_LABELS",
    "WASTE_CATEGORIES",
    "DEFAULT_TOOL_BLOAT_THRESHOLD",
    "MODEL_PRICING_CATALOG",
    "POLICIES",
    "ModelPricing",
    "ParsedSession",
    "SessionReport",
    "CorpusReport",
    "SimulationPolicyResult",
    "SimulationReport",
    "detect_agent_format",
    "discover_log_files",
    "parse_session_file",
    "resolve_pricing",
    "analyze_session",
    "analyze_path",
    "simulate_sessions",
    "simulate_path",
]
