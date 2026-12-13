"""List prices used to put a dollar figure on each trial.

USD per million tokens: (input, output, cache read, 5-minute cache write).
Models not listed get cost None; collect can price them later from the token counts.
"""

from __future__ import annotations

from .common import Usage

PRICES: dict[str, tuple[float, float, float, float]] = {
    # Anthropic list prices (claude-api skill model catalog, 2026-12). Cache reads 0.1x input unless the
    # catalog says otherwise; 5-minute cache writes 1.25x input.
    "anthropic/claude-fable-5-2": (8.0, 40.0, 0.20, 10.0),
    "anthropic/claude-fable-5-1": (10.0, 50.0, 0.25, 12.5),
    "anthropic/claude-fable-5": (10.0, 50.0, 1.00, 12.5),
    "anthropic/claude-opus-5-5": (4.0, 20.0, 0.20, 5.0),
    "anthropic/claude-opus-5": (5.0, 25.0, 0.50, 6.25),
    "anthropic/claude-opus-4-8": (5.0, 25.0, 0.50, 6.25),
    "anthropic/claude-opus-4-7": (5.0, 25.0, 0.50, 6.25),
    "anthropic/claude-opus-4-6": (5.0, 25.0, 0.50, 6.25),
    "anthropic/claude-opus-4-5-20251101": (5.0, 25.0, 0.50, 6.25),
    "anthropic/claude-sonnet-5-5": (2.0, 10.0, 0.10, 2.5),
    "anthropic/claude-sonnet-5": (2.0, 10.0, 0.20, 2.5),
    "anthropic/claude-sonnet-4-6": (3.0, 15.0, 0.30, 3.75),
    # Haiku 5.5 is $0.10 / $0.50 up to 100K prompt tokens and $0.50 / $2.50 above; the low tier is used here.
    "anthropic/claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
    "anthropic/claude-haiku-4-5-20251001": (1.0, 5.0, 0.10, 1.25),
    # OpenAI list prices from LiteLLM's model_cost table (the copy in the host's Harbor install,
    # 2026-12-11). OpenAI does not charge for cache writes, so that column is the plain input price.
    "openai/gpt-6.2-sol": (2.0, 10.0, 0.1, 2.0),
    "openai/gpt-6.3-astra": (8.0, 40.0, 0.4, 8.0),  # OpenAI, 2026-12-11 launch: unchanged from 6.2
    "openai/gpt-6.2-astra": (8.0, 40.0, 0.4, 8.0),
    "openai/gpt-6.1-sol": (2.0, 10.0, 0.1, 2.0),
    "openai/gpt-6.1-terra": (1.0, 5.0, 0.05, 1.0),
    "openai/gpt-6-sol": (2.0, 10.0, 0.2, 2.0),
    "openai/gpt-6-astra": (10.0, 50.0, 1.0, 10.0),
    "openai/gpt-6-luna": (0.1, 0.5, 0.01, 0.1),
    "openai/gpt-5.6-sol": (4.0, 20.0, 0.4, 4.0),
    "openai/gpt-5.6-terra": (2.0, 12.0, 0.2, 2.0),
    "openai/gpt-5.6-luna": (0.2, 1.2, 0.02, 0.2),
    "openai/gpt-5.5": (5.0, 30.0, 0.5, 5.0),
    "openai/gpt-5.4": (2.5, 15.0, 0.25, 2.5),
    "openai/gpt-5.4-mini": (0.75, 4.5, 0.075, 0.75),
    "openai/gpt-5.4-nano": (0.2, 1.25, 0.02, 0.2),
    "openai/gpt-5.3-codex": (1.75, 14.0, 0.175, 1.75),
    "openai/gpt-5.2": (1.75, 14.0, 0.175, 1.75),
    "openai/gpt-5.1": (1.25, 10.0, 0.125, 1.25),
    "openai/gpt-5": (1.25, 10.0, 0.125, 1.25),
    "openai/gpt-5-mini": (0.25, 2.0, 0.025, 0.25),
    "openai/gpt-5-nano": (0.05, 0.4, 0.005, 0.05),
    "openai/o3": (2.0, 8.0, 0.5, 2.0),
    "openai/gpt-4.1": (2.0, 8.0, 0.5, 2.0),
    "openai/gpt-4.1-mini": (0.4, 1.6, 0.1, 0.4),
    "openai/gpt-4o": (2.5, 10.0, 1.25, 2.5),
    "openai/gpt-4o-mini": (0.15, 0.6, 0.075, 0.15),
    "openai/chat-latest": (5.0, 30.0, 0.5, 5.0),
}


def cost_usd(model_key: str, usage: Usage) -> float | None:
    price = PRICES.get(model_key)
    if price is None:
        return None
    p_in, p_out, p_read, p_write = price
    fresh = max(usage.input - usage.cache_read - usage.cache_write, 0)
    total = fresh * p_in + usage.cache_read * p_read + usage.cache_write * p_write + usage.output * p_out
    return round(total / 1e6, 6)
