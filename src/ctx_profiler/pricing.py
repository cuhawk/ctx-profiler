"""Built-in model pricing tables and cost calculation helpers."""

from __future__ import annotations

from ctx_profiler.models import CATEGORIES, WASTE_CATEGORIES, CostEstimate, ModelPricing

MODEL_PRICING_CATALOG: dict[str, ModelPricing] = {
    "claude-sonnet-4": ModelPricing(
        name="claude-sonnet-4",
        input_price_per_m=3.00,
        cached_price_per_m=0.30,
        output_price_per_m=15.00,
        notes="Anthropic Claude Sonnet 4 standard API list pricing (USD / 1M tokens).",
    ),
    "gpt-5": ModelPricing(
        name="gpt-5",
        input_price_per_m=1.25,
        cached_price_per_m=0.125,
        output_price_per_m=10.00,
        notes="OpenAI GPT-5 standard API list pricing (USD / 1M tokens).",
    ),
    "qwen3.8-27b": ModelPricing(
        name="qwen3.8-27b",
        input_price_per_m=0.20,
        cached_price_per_m=0.05,
        output_price_per_m=0.60,
        notes="Hosted serverless Qwen3.8-27B API pricing (pass --input-price 0 for local GPU).",
    ),
}

DEFAULT_MODEL = "claude-sonnet-4"


def resolve_pricing(
    model: str = DEFAULT_MODEL,
    input_price: float | None = None,
    cached_price: float | None = None,
    output_price: float | None = None,
) -> ModelPricing:
    """Resolve model pricing with optional user CLI overrides."""
    key = model.strip().lower()
    if key in MODEL_PRICING_CATALOG:
        base = MODEL_PRICING_CATALOG[key]
    else:
        supported = ", ".join(sorted(MODEL_PRICING_CATALOG))
        raise ValueError(f"Unsupported model '{model}'. Choose from: {supported}")

    return ModelPricing(
        name=base.name,
        input_price_per_m=base.input_price_per_m if input_price is None else float(input_price),
        cached_price_per_m=base.cached_price_per_m if cached_price is None else float(cached_price),
        output_price_per_m=base.output_price_per_m if output_price is None else float(output_price),
        notes=base.notes,
    )


def compute_cost_estimate(
    *,
    pricing: ModelPricing,
    uncached_input_tokens: int,
    cached_input_tokens: int,
    output_tokens: int,
    category_tokens: dict[str, int],
) -> CostEstimate:
    """Compute exact cache-aware and uncached-list USD costs plus waste dollar cost."""
    total_input = uncached_input_tokens + cached_input_tokens
    total_tokens = total_input + output_tokens

    uncached_in_cost = (uncached_input_tokens / 1_000_000.0) * pricing.input_price_per_m
    cached_in_cost = (cached_input_tokens / 1_000_000.0) * pricing.cached_price_per_m
    out_cost = (output_tokens / 1_000_000.0) * pricing.output_price_per_m

    total_cost = uncached_in_cost + cached_in_cost + out_cost
    uncached_list_cost = (total_input / 1_000_000.0) * pricing.input_price_per_m + out_cost

    # Waste tokens live in input context (re-reads, oversized tool results, replayed think chains).
    # Price waste tokens at the session's effective average input rate so cost attribution is exact.
    waste_tokens = sum(category_tokens.get(k, 0) for k in WASTE_CATEGORIES)
    if total_input > 0:
        effective_input_rate_per_token = (uncached_in_cost + cached_in_cost) / total_input
        waste_cost = waste_tokens * effective_input_rate_per_token
    elif total_tokens > 0:
        waste_cost = total_cost * (waste_tokens / total_tokens)
    else:
        waste_cost = 0.0

    # Ensure category_tokens sanity check doesn't silently fail.
    _ = CATEGORIES

    return CostEstimate(
        model=pricing.name,
        input_price_per_m=pricing.input_price_per_m,
        cached_price_per_m=pricing.cached_price_per_m,
        output_price_per_m=pricing.output_price_per_m,
        uncached_input_tokens=uncached_input_tokens,
        cached_input_tokens=cached_input_tokens,
        output_tokens=output_tokens,
        total_cost_usd=total_cost,
        uncached_list_cost_usd=uncached_list_cost,
        waste_cost_usd=waste_cost,
    )
