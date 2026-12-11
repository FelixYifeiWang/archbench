"""Anthropic adapter: Messages API with native tool use, adaptive thinking and streaming.

Choices made on purpose for a fair benchmark:
- Thinking follows what the model supports (adaptive where offered); depth is set
  only through `output_config.effort`, the same knob for every run.
- No server-side `fallbacks`: a fallback would answer with a different model.
- Assistant turns are appended exactly as returned, thinking blocks included, and
  earlier turns are never edited, so preserved thinking stays valid.
"""

from __future__ import annotations

from typing import Any

import anthropic

from .common import HarnessConfigError, ProviderError, Turn, Usage
from .tools import TOOLS, ToolCall, ToolResult, validate

CUT_OFF = (
    "This tool call was not run: your reply reached the output length limit and the input "
    "was cut off. Write large files in several smaller parts."
)


def _supported(caps: Any, *path: str) -> bool:
    """Walk the Models API capability tree; a missing leaf counts as unsupported."""
    node = caps
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return False
        node = node[key]
    return isinstance(node, dict) and bool(node.get("supported"))


class AnthropicAdapter:
    provider = "anthropic"

    def __init__(self, model: str, api_key: str, effort: str | None, max_output_tokens: int):
        self.client = anthropic.AsyncAnthropic(api_key=api_key, max_retries=6, timeout=1800.0)
        self.model = model
        self.effort = effort
        self.max_output_tokens = max_output_tokens
        self.tools = [
            {
                "name": t["name"],
                "description": t["description"],
                "input_schema": t["schema"],
                "eager_input_streaming": True,  # stream large file contents as they are generated
            }
            for t in TOOLS
        ]
        self.system = ""
        self.messages: list[Any] = []  # MessageParam dicts and returned content blocks
        self.params: dict[str, Any] = {}
        self.settings: dict[str, Any] = {}
        self.max_output = max_output_tokens  # the limit each reply actually gets; set in prepare()

    async def prepare(self) -> None:
        try:
            info = await self.client.models.retrieve(self.model)
        except anthropic.NotFoundError as exc:
            raise HarnessConfigError(f"Anthropic has no model '{self.model}'.") from exc
        except anthropic.APIError as exc:
            raise ProviderError(f"Could not read model info for '{self.model}': {exc}") from exc
        raw_caps = getattr(info, "capabilities", None)
        caps = raw_caps.model_dump() if raw_caps is not None and hasattr(raw_caps, "model_dump") else (raw_caps or {})
        max_tokens = min(self.max_output_tokens, getattr(info, "max_tokens", None) or self.max_output_tokens)
        self.max_output = max_tokens

        thinking: dict[str, Any] | None
        if self.effort == "none":
            if not _supported(caps, "thinking", "types", "disabled"):
                raise HarnessConfigError(f"{self.model} cannot run with thinking turned off.")
            thinking = {"type": "disabled"}
        elif _supported(caps, "thinking", "types", "adaptive"):
            thinking = {"type": "adaptive"}
        else:
            thinking = None
        if self.effort not in (None, "none") and not _supported(caps, "effort", self.effort):
            raise HarnessConfigError(f"{self.model} does not support effort '{self.effort}'.")

        self.params = {
            "model": self.model,
            "max_tokens": max_tokens,
            "tools": self.tools,
            "cache_control": {"type": "ephemeral"},  # cache the growing history between turns
        }
        if thinking is not None:
            self.params["thinking"] = thinking
        if self.effort not in (None, "none"):
            self.params["output_config"] = {"effort": self.effort}
        self.settings = {
            "api": "anthropic.messages (streaming)",
            "model": self.model,
            "max_tokens": max_tokens,
            "thinking": thinking,
            "effort": self.effort or "provider default",
            "fallbacks": "off",
            "prompt_cache": "automatic",
        }

    def start(self, system: str, user: str) -> None:
        self.system = system
        self.messages = [{"role": "user", "content": user}]

    async def step(self) -> Turn:
        msg = None
        for attempt in range(3):
            try:
                async with self.client.messages.stream(
                    system=self.system, messages=self.messages, **self.params
                ) as stream:
                    msg = await stream.get_final_message()
                break
            except anthropic.BadRequestError as exc:
                raise HarnessConfigError(f"Anthropic rejected the request: {exc}") from exc
            except anthropic.APIError as exc:
                raise ProviderError(f"Anthropic API error after retries: {exc}") from exc
            except ValueError as exc:
                # Tool-input JSON the SDK could not parse at all: there is no tool_use id to
                # answer, so the turn is generated again (bounded).
                if attempt == 2:
                    raise ProviderError(f"Unparseable tool input three times in a row: {exc}") from exc
        if msg is None:
            raise ProviderError("No message returned.")

        u = msg.usage
        cache_read = u.cache_read_input_tokens or 0
        cache_write = u.cache_creation_input_tokens or 0
        usage = Usage(input=u.input_tokens + cache_read + cache_write, cache_read=cache_read,
                      cache_write=cache_write, output=u.output_tokens)
        text = "".join(b.text for b in msg.content if b.type == "text")

        if msg.stop_reason == "refusal":
            details = msg.stop_details
            return Turn(stop="refusal", text=text, usage=usage, response_id=msg.id, refusal={
                "category": getattr(details, "category", None),
                "explanation": getattr(details, "explanation", None),
            })

        cut = msg.stop_reason == "max_tokens"
        has_tool_use = any(b.type == "tool_use" for b in msg.content)
        if cut and not has_tool_use and not text.strip():
            # The whole output limit went on hidden reasoning. The turn is dropped, never
            # appended with a request to "continue" it: asking a model to carry on its own
            # hidden reasoning is what a reasoning-extraction attempt looks like.
            return Turn(stop="empty_cutoff", usage=usage, response_id=msg.id)

        self.messages.append({"role": "assistant", "content": msg.content})
        calls = []
        for block in msg.content:
            if block.type != "tool_use":
                continue
            error = CUT_OFF if cut else validate(block.name, block.input)
            calls.append(ToolCall(block.id, block.name, None if error else block.input, error))

        if calls:
            stop = "tool_use"
        elif msg.stop_reason == "pause_turn":
            stop = "pause"
        elif cut:
            stop = "max_tokens"
        else:
            stop = "end"
        return Turn(stop=stop, text=text, tool_calls=calls, usage=usage, response_id=msg.id)

    def add_results(self, results: list[ToolResult]) -> None:
        self.messages.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": r.call_id, "content": r.content, "is_error": r.is_error}
            for r in results
        ]})

    def add_user_text(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})
