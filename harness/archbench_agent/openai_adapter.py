"""OpenAI adapter: Responses API with function tools and an explicit reasoning effort.

Turns are chained with `previous_response_id`, so the model's reasoning items stay
on the server between turns and each request only sends the new tool outputs.
`instructions` is not carried over by chaining, so it is sent on every request.
"""

from __future__ import annotations

import json
from typing import Any

import openai

from .common import HarnessConfigError, ProviderError, Turn, Usage
from .tools import TOOLS, ToolCall, ToolResult, validate


# Each model's own output limit per reply (LiteLLM's model_cost table, 2026-12-11). OpenAI's model
# endpoint does not report it; models not listed get the harness limit.
OUTPUT_CAPS = {"o3": 100_000, "gpt-4.1": 32_768, "gpt-4.1-mini": 32_768, "gpt-4o": 16_384,
               "gpt-4o-mini": 16_384}


class OpenAIAdapter:
    provider = "openai"

    def __init__(self, model: str, api_key: str, effort: str | None, max_output_tokens: int, cache_key: str):
        self.client = openai.AsyncOpenAI(api_key=api_key, max_retries=6, timeout=1800.0)
        self.model = model
        self.effort = effort
        self.max_output_tokens = min(max_output_tokens, OUTPUT_CAPS.get(model, max_output_tokens))
        self.cache_key = cache_key
        self.tools = [
            {"type": "function", "name": t["name"], "description": t["description"],
             "parameters": t["schema"], "strict": False}
            for t in TOOLS
        ]
        self.system = ""
        self.pending: list[dict[str, Any]] = []
        self.previous_id: str | None = None
        self.settings: dict[str, Any] = {}
        self.max_output = self.max_output_tokens  # the limit each reply gets

    async def prepare(self) -> None:
        try:
            await self.client.models.retrieve(self.model)
        except openai.NotFoundError as exc:
            raise HarnessConfigError(f"OpenAI has no model '{self.model}'.") from exc
        except openai.APIError as exc:
            raise ProviderError(f"Could not read model info for '{self.model}': {exc}") from exc
        self.settings = {
            "api": "openai.responses",
            "model": self.model,
            "max_output_tokens": self.max_output_tokens,
            "reasoning_effort": self.effort or "provider default",
            "parallel_tool_calls": True,
            "chaining": "previous_response_id",
        }

    def start(self, system: str, user: str) -> None:
        self.system = system
        self.pending = [{"role": "user", "content": user}]

    async def step(self) -> Turn:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "instructions": self.system,
            "input": self.pending,
            "tools": self.tools,
            "max_output_tokens": self.max_output_tokens,
            "parallel_tool_calls": True,
            "store": True,  # required for previous_response_id chaining
            "prompt_cache_key": self.cache_key,
        }
        if self.previous_id:
            kwargs["previous_response_id"] = self.previous_id
        if self.effort:
            kwargs["reasoning"] = {"effort": self.effort}
        try:
            resp = await self.client.responses.create(**kwargs)
        except openai.BadRequestError as exc:
            raise HarnessConfigError(f"OpenAI rejected the request: {exc}") from exc
        except openai.APIError as exc:
            raise ProviderError(f"OpenAI API error after retries: {exc}") from exc

        sent = self.pending
        usage = Usage()
        if resp.usage is not None:
            u = resp.usage
            usage = Usage(
                input=u.input_tokens,
                cache_read=getattr(u.input_tokens_details, "cached_tokens", 0) or 0,
                output=u.output_tokens,
                reasoning=getattr(u.output_tokens_details, "reasoning_tokens", 0) or 0,
            )

        texts: list[str] = []
        refusal_text: str | None = None
        calls: list[ToolCall] = []
        for item in resp.output:
            if item.type == "message":
                for part in item.content:
                    if part.type == "output_text":
                        texts.append(part.text)
                    elif part.type == "refusal":
                        refusal_text = part.refusal
            elif item.type == "function_call":
                try:
                    args = json.loads(item.arguments) if item.arguments else {}
                except json.JSONDecodeError:
                    calls.append(ToolCall(item.call_id, item.name, None,
                                          "This tool call was not run: its input was not valid JSON."))
                    continue
                error = validate(item.name, args)
                calls.append(ToolCall(item.call_id, item.name, None if error else args, error))
        text = "".join(texts)

        reason = getattr(resp.incomplete_details, "reason", None) if resp.incomplete_details else None
        if refusal_text is not None or reason == "content_filter":
            return Turn(stop="refusal", text=text, usage=usage, response_id=resp.id, refusal={
                "category": reason, "explanation": refusal_text,
            })
        if resp.status == "failed":
            raise ProviderError(f"OpenAI response failed: {resp.error}")
        if reason == "max_output_tokens" and not calls and not text.strip():
            # All output went on hidden reasoning: drop this response and keep the chain as it
            # was, so the same request can be sent again (see the Anthropic adapter).
            self.pending = sent
            return Turn(stop="empty_cutoff", usage=usage, response_id=resp.id)

        self.previous_id = resp.id
        self.pending = []
        if calls:
            stop = "tool_use"
        elif reason == "max_output_tokens":
            stop = "max_tokens"
        else:
            stop = "end"
        return Turn(stop=stop, text=text, tool_calls=calls, usage=usage, response_id=resp.id)

    def add_results(self, results: list[ToolResult]) -> None:
        for r in results:
            output = f"[error] {r.content}" if r.is_error else r.content
            self.pending.append({"type": "function_call_output", "call_id": r.call_id, "output": output})

    def add_user_text(self, text: str) -> None:
        self.pending.append({"role": "user", "content": text})
