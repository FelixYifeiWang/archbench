"""Harness v2 loop tests with a scripted fake provider and a fake container.

Run on the host, where Harbor is installed:
    PYTHONPATH=~/archbench/src/harness <harbor python> -m pytest -q ~/archbench/src/harness/tests
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from harbor.environments.base import ExecResult
from harbor.models.agent.context import AgentContext

from archbench_agent.agent import CONFIRM, CONTINUE, KEEP_GOING, ArchbenchAgent
from archbench_agent.common import HarnessConfigError, ProviderRefusalError, Turn, Usage
from archbench_agent.tools import ToolCall, ToolResult, shorten, validate


class FakeAdapter:
    provider = "fake"

    def __init__(self, turns: list[Turn | Exception]):
        self.turns = list(turns)
        self.settings = {"api": "fake"}
        self.max_output = 32000
        self.results: list[list[ToolResult]] = []
        self.user_texts: list[str] = []

    async def prepare(self) -> None:
        pass

    def start(self, system: str, user: str) -> None:
        self.system, self.user = system, user

    async def step(self) -> Turn:
        nxt = self.turns.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    def add_results(self, results: list[ToolResult]) -> None:
        self.results.append(results)

    def add_user_text(self, text: str) -> None:
        self.user_texts.append(text)


class FakeEnv:
    def __init__(self) -> None:
        self.commands: list[str] = []
        self.uploads: dict[str, str] = {}

    async def exec(self, command: str, cwd: str | None = None, env: Any = None,
                   timeout_sec: int | None = None, user: Any = None) -> ExecResult:
        self.commands.append(command)
        return ExecResult(stdout="hi\n", stderr=None, return_code=0)

    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        self.uploads[target_path] = Path(source_path).read_text()


def make_agent(tmp_path: Path, adapter: FakeAdapter, **kwargs: Any) -> ArchbenchAgent:
    class Scripted(ArchbenchAgent):
        def _adapter(self, opts):  # type: ignore[override]
            return adapter
    return Scripted(logs_dir=tmp_path, model_name="anthropic/claude-opus-5-5", **kwargs)


def bash(i: int, cmd: str = "echo hi") -> ToolCall:
    return ToolCall(f"c{i}", "bash", {"command": cmd})


def run(agent: ArchbenchAgent, env: FakeEnv) -> AgentContext:
    ctx = AgentContext()
    asyncio.run(agent.run("Build the house.", env, ctx))  # type: ignore[arg-type]
    return ctx


def steps(tmp_path: Path) -> list[dict[str, Any]]:
    return json.loads((tmp_path / "trajectory.json").read_text())["steps"]


def test_refusal_stops_run_and_is_recorded(tmp_path: Path) -> None:
    adapter = FakeAdapter([Turn(stop="refusal", usage=Usage(input=100, output=5),
                                refusal={"category": "reasoning_extraction", "explanation": None})])
    ctx = AgentContext()
    with pytest.raises(ProviderRefusalError):
        asyncio.run(make_agent(tmp_path, adapter).run("Build the house.", FakeEnv(), ctx))  # type: ignore[arg-type]
    assert ctx.metadata["stop_reason"] == "provider_refusal"
    assert ctx.metadata["refusal"]["category"] == "reasoning_extraction"
    assert steps(tmp_path)[-1]["extra"]["refusal"]["category"] == "reasoning_extraction"


def test_tool_loop_then_confirmed_finish(tmp_path: Path) -> None:
    adapter = FakeAdapter([
        Turn(stop="tool_use", tool_calls=[bash(1)], usage=Usage(input=1000, cache_read=800, output=50)),
        Turn(stop="end", text="All files written."),
        Turn(stop="end", text="done"),
    ])
    env = FakeEnv()
    ctx = run(make_agent(tmp_path, adapter), env)
    assert ctx.metadata["stop_reason"] == "finished"
    assert adapter.user_texts == [CONFIRM]
    assert adapter.results[0][0].content.startswith("hi")
    assert "timeout -k 10 600 bash -c 'echo hi'" in env.commands
    sources = [s["source"] for s in steps(tmp_path)]
    assert sources == ["system", "user", "agent", "agent", "user", "agent"]
    assert ctx.n_input_tokens == 1000 and ctx.n_cache_tokens == 800


def test_working_after_confirm_asks_again(tmp_path: Path) -> None:
    adapter = FakeAdapter([
        Turn(stop="end", text="Finished."),
        Turn(stop="tool_use", tool_calls=[bash(1)]),
        Turn(stop="end", text="Now finished."),
        Turn(stop="end", text="done"),
    ])
    ctx = run(make_agent(tmp_path, adapter), FakeEnv())
    assert adapter.user_texts == [CONFIRM, CONFIRM]
    assert ctx.metadata["stop_reason"] == "finished"


def test_invalid_calls_trip_the_breaker(tmp_path: Path) -> None:
    bad = [Turn(stop="tool_use", tool_calls=[ToolCall(f"c{i}", "bash", None, "bad input")]) for i in range(10)]
    adapter = FakeAdapter(bad)
    ctx = run(make_agent(tmp_path, adapter), FakeEnv())
    assert ctx.metadata["stop_reason"] == "invalid_tool_calls"
    assert ctx.metadata["turns"] == 5


def test_cut_off_text_is_continued(tmp_path: Path) -> None:
    adapter = FakeAdapter([Turn(stop="max_tokens", text="partial"), Turn(stop="end"), Turn(stop="end")])
    run(make_agent(tmp_path, adapter), FakeEnv())
    assert adapter.user_texts == [CONTINUE, CONFIRM]


def test_max_turns_option(tmp_path: Path) -> None:
    adapter = FakeAdapter([Turn(stop="tool_use", tool_calls=[bash(i)]) for i in range(10)])
    ctx = run(make_agent(tmp_path, adapter, max_turns="3"), FakeEnv())
    assert ctx.metadata["stop_reason"] == "max_turns" and ctx.metadata["turns"] == 3


def test_write_file_uploads_under_app(tmp_path: Path) -> None:
    adapter = FakeAdapter([
        Turn(stop="tool_use", tool_calls=[ToolCall("w1", "write_file", {"path": "out/a.txt", "content": "x"})]),
        Turn(stop="end"), Turn(stop="end"),
    ])
    env = FakeEnv()
    run(make_agent(tmp_path, adapter), env)
    assert env.uploads == {"/app/out/a.txt": "x"}


def test_validate_rejects_bad_inputs() -> None:
    assert validate("bash", {"command": ""}) is not None
    assert validate("bash", {"command": "ls", "timeout_sec": True}) is not None
    assert validate("write_file", {"path": "a"}) is not None
    assert validate("rm", {}) is not None
    assert validate("bash", {"command": "ls"}) is None


def test_shorten_keeps_head_and_tail() -> None:
    text = "A" * 100 + "Z" * 100
    out = shorten(text, 60)
    assert out.startswith("A" * 20) and out.endswith("Z" * 40) and "cut" in out


def test_empty_cutoff_ends_the_run(tmp_path: Path) -> None:
    # Resending the same request after a reply spent the whole limit on hidden reasoning repeats
    # it (and its cost); the run ends and is graded on what it delivered.
    adapter = FakeAdapter([
        Turn(stop="tool_use", tool_calls=[bash(1)]),
        Turn(stop="empty_cutoff", usage=Usage(input=3000, output=64000)),
        Turn(stop="end"),
    ])
    ctx = run(make_agent(tmp_path, adapter), FakeEnv())
    assert ctx.metadata["stop_reason"] == "output_limit"
    assert ctx.metadata["empty_cutoffs"] == 1
    assert adapter.user_texts == []  # never asked to continue its reasoning
    assert ctx.n_output_tokens == 64000  # the dropped reply is still paid for and counted


def test_system_prompt_states_the_reply_limit(tmp_path: Path) -> None:
    adapter = FakeAdapter([Turn(stop="end"), Turn(stop="end")])
    run(make_agent(tmp_path, adapter), FakeEnv())
    assert "32,000 tokens" in adapter.system


class FakeApiError(Exception):
    def __init__(self, message: str, status_code: int):
        super().__init__(message)
        self.status_code = status_code


def test_context_overflow_ends_run_cleanly(tmp_path: Path) -> None:
    adapter = FakeAdapter([
        Turn(stop="tool_use", tool_calls=[bash(1)]),
        FakeApiError("Error code: 400 - {'error': {'code': 'context_length_exceeded', "
                     "'message': 'Your input exceeds the context window of this model.'}}", 400),
    ])
    ctx = run(make_agent(tmp_path, adapter), FakeEnv())
    assert ctx.metadata["stop_reason"] == "context_limit"
    assert ctx.metadata["turns"] == 1


def test_other_api_errors_still_raise(tmp_path: Path) -> None:
    adapter = FakeAdapter([FakeApiError("Error code: 500 - overloaded", 500)])
    with pytest.raises(FakeApiError):
        run(make_agent(tmp_path, adapter), FakeEnv())


def _wrapped(inner: Exception) -> Exception:
    """What the adapters raise: a HarnessConfigError whose cause is the SDK's 400 error."""
    try:
        raise HarnessConfigError(f"OpenAI rejected the request: {inner}") from inner
    except HarnessConfigError as exc:
        return exc


def test_wrapped_context_overflow_ends_run_cleanly(tmp_path: Path) -> None:
    inner = FakeApiError("Error code: 400 - prompt is too long: 1000500 tokens > 1000000 maximum", 400)
    adapter = FakeAdapter([_wrapped(inner)])
    ctx = run(make_agent(tmp_path, adapter), FakeEnv())
    assert ctx.metadata["stop_reason"] == "context_limit"


def test_blocked_request_counts_as_refusal(tmp_path: Path) -> None:
    adapter = FakeAdapter([Turn(stop="tool_use", tool_calls=[bash(1)]),
                           _wrapped(FakeApiError("Error code: 400 - Request blocked.", 400))])
    ctx = AgentContext()
    with pytest.raises(ProviderRefusalError):
        asyncio.run(make_agent(tmp_path, adapter).run("Build the house.", FakeEnv(), ctx))  # type: ignore[arg-type]
    assert ctx.metadata["stop_reason"] == "provider_refusal"
    assert ctx.metadata["refusal"]["category"] == "request_blocked"


def test_openai_reply_limit_follows_the_model() -> None:
    from archbench_agent.openai_adapter import OpenAIAdapter
    assert OpenAIAdapter("gpt-4o", "k", None, 128000, "c").max_output == 16384
    assert OpenAIAdapter("gpt-6.2-sol", "k", None, 128000, "c").max_output == 128000


def test_not_done_answer_keeps_the_run_going(tmp_path: Path) -> None:
    # Asked whether it is finished, the model says it is not but makes no tool call: the run goes on.
    adapter = FakeAdapter([
        Turn(stop="end", text="Next I will draw the plans."),
        Turn(stop="end", text="The task is not finished. I will continue with the plans."),
        Turn(stop="tool_use", tool_calls=[bash(1)]),
        Turn(stop="end", text="All files written."),
        Turn(stop="end", text="Done."),
    ])
    ctx = run(make_agent(tmp_path, adapter), FakeEnv())
    assert adapter.user_texts == [CONFIRM, KEEP_GOING, CONFIRM]
    assert ctx.metadata["stop_reason"] == "finished" and ctx.metadata["tool_calls"] == 1


def test_talking_without_acting_ends_as_stalled(tmp_path: Path) -> None:
    adapter = FakeAdapter([Turn(stop="end", text="I will now start.")] +
                          [Turn(stop="end", text="Not done yet, continuing.") for _ in range(10)])
    ctx = run(make_agent(tmp_path, adapter), FakeEnv())
    assert ctx.metadata["stop_reason"] == "stalled"
    assert adapter.user_texts.count(KEEP_GOING) == 3


def test_done_and_empty_answers_finish(tmp_path: Path) -> None:
    for i, answer in enumerate(("done", "Done — all files are in /app/output.", "Yes.", "")):
        logs = tmp_path / str(i)
        logs.mkdir()
        adapter = FakeAdapter([Turn(stop="end", text="Finished."), Turn(stop="end", text=answer)])
        ctx = run(make_agent(logs, adapter), FakeEnv())
        assert ctx.metadata["stop_reason"] == "finished", answer
