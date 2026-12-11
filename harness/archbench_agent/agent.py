"""archbench harness v2: one native tool-use loop for every model.

Run with Harbor:
    harbor run -a archbench_agent.agent:ArchbenchAgent -m anthropic/claude-opus-5-5 \
        --ak reasoning_effort=high ...

What it deliberately does not do: ask the model to write out its analysis or plan.
The v1 harness (terminus-2) demanded "analysis" and "plan" fields in every reply;
on Opus 5.5 and Sonnet 5.5 that tripped the provider's reasoning-extraction
classifier, and it is not needed for scoring. The model just calls tools.

API keys are read on the host and never enter the task container.
"""

from __future__ import annotations

import re

from typing import Any

from harbor.agents.base import BaseAgent
from harbor.agents.capabilities import AgentCapabilities
from harbor.agents.options import AgentOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from .common import (Adapter, HarnessConfigError, ProviderRefusalError, Usage, is_context_overflow,
                     is_request_blocked)
from .pricing import cost_usd
from .tools import TOOLS, ToolResult, run_tool
from .trajectory import Recorder

SYSTEM = (
    "You are working in a Linux container. Use the bash tool to run commands and the write_file "
    "tool to create files. Nobody will answer questions during the task, so make your own "
    "decisions and keep working until the task is done. When it is done, reply with a short "
    "final message and no tool call.\n\n"
    "Each reply you write, hidden reasoning included, is limited to {limit:,} tokens. A reply that "
    "reaches the limit is lost with nothing done. So work in steps: write part of the work, run "
    "it, check the result and build on it, rather than working everything out before the first "
    "tool call."
)


def says_done(text: str) -> bool:
    """The answer to CONFIRM: 'done' (or yes, or nothing more to say) ends the run; anything else,
    such as 'not finished, I will now ...', means the model wants to go on."""
    words = re.sub(r"[^a-z ]", " ", text.lower()).split()
    return not words or words[0] in ("done", "yes")


def system_prompt(max_output: int) -> str:
    """The same words for every model; only the reply limit, which the model cannot otherwise see,
    is that model's own."""
    return SYSTEM.format(limit=max_output)


CONFIRM = "Is the task finished? If it is, reply with just the word: done. If it is not, keep working."
CONTINUE = "Your last reply was cut off at the output length limit. Continue from where it stopped."
KEEP_GOING = "Then keep working: use the tools to carry on with the task."
NOT_DONE_LIMIT = 3  # replies in a row that say the task is unfinished but call no tool
INVALID_STREAK_LIMIT = 5
EMPTY_CUTOFF_LIMIT = 1  # a reply that spends the whole limit on hidden reasoning ends the run:
                        # sending the same request again repeats it, and its cost


class ArchbenchOptions(AgentOptions):
    """Agent kwargs (`--ak name=value`). `reasoning_effort` comes from AgentOptions."""

    max_turns: int = 150
    max_output_tokens: int = 128000  # capped by each model's own maximum
    output_limit_chars: int = 30000
    confirm_done: bool = True


class ArchbenchAgent(BaseAgent):
    capabilities = AgentCapabilities(reasoning_effort=True, atif=True)
    options_model = ArchbenchOptions

    @staticmethod
    def name() -> str:
        return "archbench-native"

    def version(self) -> str:
        return "2.2.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        await environment.exec("mkdir -p /app", timeout_sec=60)

    def _opts(self) -> ArchbenchOptions:
        if not isinstance(self.options, ArchbenchOptions):
            raise HarnessConfigError("Agent options did not parse.")
        return self.options

    def _adapter(self, opts: ArchbenchOptions) -> Adapter:
        if not self.model_name or "/" not in self.model_name:
            raise HarnessConfigError(f"Model must look like provider/model, got {self.model_name!r}.")
        provider, model = self.model_name.split("/", 1)
        effort = opts.reasoning_effort
        if provider == "anthropic":
            from .anthropic_adapter import AnthropicAdapter
            key = self._get_env("ANTHROPIC_API_KEY")
            if not key:
                raise HarnessConfigError("ANTHROPIC_API_KEY is not set on the host.")
            return AnthropicAdapter(model, key, effort, opts.max_output_tokens)
        if provider == "openai":
            from .openai_adapter import OpenAIAdapter
            key = self._get_env("OPENAI_API_KEY")
            if not key:
                raise HarnessConfigError("OPENAI_API_KEY is not set on the host.")
            return OpenAIAdapter(model, key, effort, opts.max_output_tokens,
                                 cache_key=self.session_id or "archbench")
        raise HarnessConfigError(f"Unsupported provider '{provider}'.")

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        opts = self._opts()
        adapter = self._adapter(opts)
        await adapter.prepare()
        system = system_prompt(getattr(adapter, "max_output", None) or opts.max_output_tokens)
        adapter.start(system, instruction)

        rec = Recorder(self.logs_dir / "trajectory.json", self.name(), self.version(), self.model_name,
                       opts.reasoning_effort, adapter.settings,
                       [{"name": t["name"], "description": t["description"], "parameters": t["schema"]}
                        for t in TOOLS])
        rec.system(system)
        rec.user(instruction)

        total = Usage()
        state: dict[str, Any] = {"stop_reason": "max_turns", "turns": 0, "tool_calls": 0,
                                 "tool_errors": 0, "invalid_calls": 0, "empty_cutoffs": 0, "refusal": None}
        model_key = self.model_name or ""

        def summary() -> dict[str, Any]:
            return {**state, "provider": adapter.provider, "settings": adapter.settings,
                    "reasoning_tokens": total.reasoning, "cache_write_tokens": total.cache_write}

        def save() -> None:
            cost = cost_usd(model_key, total)
            rec.dump(total, cost, summary())
            context.n_input_tokens = total.input
            context.n_cache_tokens = total.cache_read
            context.n_output_tokens = total.output
            context.cost_usd = cost
            context.metadata = summary()

        awaiting_confirm = False
        not_done_streak = 0
        invalid_streak = 0
        empty_streak = 0
        try:
            for _ in range(opts.max_turns):
                try:
                    turn = await adapter.step()
                except Exception as err:
                    if is_context_overflow(err):
                        # The model's own window is full: what it built so far is graded as it stands.
                        state["stop_reason"] = "context_limit"
                        break
                    if is_request_blocked(err):
                        # The provider refused the request itself: a refusal, counted as infrastructure.
                        state["stop_reason"] = "provider_refusal"
                        state["refusal"] = {"category": "request_blocked", "explanation": str(err)[:300]}
                        raise ProviderRefusalError(
                            f"{adapter.provider} blocked the request at turn {state['turns'] + 1}: {err}") from err
                    raise
                state["turns"] += 1
                total.add(turn.usage)
                step = rec.turn(turn, cost_usd(model_key, turn.usage))

                if turn.stop == "refusal":
                    state["stop_reason"] = "provider_refusal"
                    state["refusal"] = turn.refusal
                    raise ProviderRefusalError(
                        f"{adapter.provider} stopped the model at turn {state['turns']}: {turn.refusal}")
                if turn.stop == "pause":
                    continue
                if turn.stop == "empty_cutoff":
                    # The adapter dropped the reply (all hidden reasoning, cut at the limit).
                    state["empty_cutoffs"] += 1
                    empty_streak += 1
                    if empty_streak >= EMPTY_CUTOFF_LIMIT:
                        state["stop_reason"] = "output_limit"
                        break
                    continue
                empty_streak = 0
                if not turn.tool_calls:
                    if turn.stop == "max_tokens":
                        adapter.add_user_text(CONTINUE)
                        rec.user(CONTINUE)
                        continue
                    if opts.confirm_done and not awaiting_confirm:
                        awaiting_confirm = True
                        adapter.add_user_text(CONFIRM)
                        rec.user(CONFIRM)
                        continue
                    if opts.confirm_done and not says_done(turn.text):
                        # It answered that the task is not finished, without acting: let it go on.
                        not_done_streak += 1
                        if not_done_streak > NOT_DONE_LIMIT:
                            state["stop_reason"] = "stalled"
                            break
                        adapter.add_user_text(KEEP_GOING)
                        rec.user(KEEP_GOING)
                        continue
                    state["stop_reason"] = "finished"
                    break

                awaiting_confirm = False  # it kept working, so ask again next time it stops
                not_done_streak = 0
                results: list[ToolResult] = []
                for call in turn.tool_calls:
                    if call.error:
                        results.append(ToolResult(call.id, call.error, True))
                    else:
                        results.append(await run_tool(environment, call, opts.output_limit_chars))
                rec.observe(step, results)
                adapter.add_results(results)
                state["tool_calls"] += len(results)
                state["tool_errors"] += sum(r.is_error for r in results)
                n_invalid = sum(1 for c in turn.tool_calls if c.error)
                state["invalid_calls"] += n_invalid
                invalid_streak = invalid_streak + 1 if n_invalid == len(turn.tool_calls) else 0
                if invalid_streak >= INVALID_STREAK_LIMIT:
                    state["stop_reason"] = "invalid_tool_calls"
                    break
                save()
        finally:
            save()
