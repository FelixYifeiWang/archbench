"""Provider-neutral types shared by the agent loop and the two provider adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from .tools import ToolCall, ToolResult


class ProviderRefusalError(RuntimeError):
    """The provider's safety system stopped the model. An infrastructure outcome, not a score of 0."""


class ProviderError(RuntimeError):
    """The provider API kept failing after the SDK's own retries."""


_CONTEXT_OVERFLOW_MARKERS = ("context_length_exceeded", "prompt is too long", "context window",
                             "maximum context length", "input is too long")


def _api_400(err: BaseException) -> BaseException | None:
    """The SDK's 400 error behind `err`: the adapters wrap it, so follow the cause chain."""
    seen = 0
    cur: BaseException | None = err
    while cur is not None and seen < 5:
        if getattr(cur, "status_code", None) == 400:
            return cur
        cur, seen = cur.__cause__, seen + 1
    return None


def is_context_overflow(err: BaseException) -> bool:
    """True for a 400 from either provider saying the conversation no longer fits the model's window."""
    api = _api_400(err)
    return api is not None and any(m in str(api).lower() for m in _CONTEXT_OVERFLOW_MARKERS)


def is_request_blocked(err: BaseException) -> bool:
    """True for a 400 'Request blocked': the provider's safety system refused the request outright."""
    api = _api_400(err)
    return api is not None and "request blocked" in str(api).lower()


class HarnessConfigError(ValueError):
    """The requested model or effort cannot run as configured."""


@dataclass
class Usage:
    """Token counts for one model call. `input` includes cached and cache-written tokens."""

    input: int = 0
    cache_read: int = 0
    cache_write: int = 0
    output: int = 0
    reasoning: int = 0

    def add(self, other: "Usage") -> None:
        self.input += other.input
        self.cache_read += other.cache_read
        self.cache_write += other.cache_write
        self.output += other.output
        self.reasoning += other.reasoning


@dataclass
class Turn:
    """One model response, already parsed.

    stop is one of: "tool_use" (calls to run), "end" (the model finished),
    "max_tokens" (visible output cut off), "empty_cutoff" (the whole output limit went on
    hidden reasoning; the adapter dropped the turn), "pause", "refusal" (provider safety stop).
    """

    stop: str
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    refusal: dict[str, Any] | None = None
    response_id: str | None = None


class Adapter(Protocol):
    """What the loop needs from a provider. Adapters keep their own message history."""

    provider: str
    settings: dict[str, Any]
    max_output: int  # output tokens each reply may use, hidden reasoning included

    async def prepare(self) -> None: ...

    def start(self, system: str, user: str) -> None: ...

    async def step(self) -> Turn: ...

    def add_results(self, results: list[ToolResult]) -> None: ...

    def add_user_text(self, text: str) -> None: ...
