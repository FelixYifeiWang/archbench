"""Writes the run as an ATIF trajectory (Harbor's trajectory.json), after every turn.

Writing after every turn means a trial cut off by Harbor's timeout still leaves
a complete record up to the last finished turn.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from harbor.models.trajectories import (
    Agent,
    FinalMetrics,
    Metrics,
    Observation,
    ObservationResult,
    Step,
    ToolCall as AtifToolCall,
    Trajectory,
)
from harbor.utils.trajectory_utils import format_trajectory_json

from .common import Turn, Usage
from .tools import ToolResult


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Recorder:
    def __init__(self, path: Path, agent_name: str, version: str, model_name: str | None,
                 effort: str | None, settings: dict[str, Any], tool_definitions: list[dict[str, Any]]):
        self.path = path
        self.model_name = model_name
        self.effort = effort
        self.agent = Agent(name=agent_name, version=version, model_name=model_name,
                           tool_definitions=tool_definitions, extra={"settings": settings})
        self.steps: list[Step] = []

    def _add(self, **fields: Any) -> Step:
        step = Step(step_id=len(self.steps) + 1, timestamp=_now(), **fields)
        self.steps.append(step)
        return step

    def system(self, text: str) -> None:
        self._add(source="system", message=text)

    def user(self, text: str) -> None:
        self._add(source="user", message=text)

    def turn(self, turn: Turn, cost: float | None) -> Step:
        calls = [AtifToolCall(tool_call_id=c.id, function_name=c.name, arguments=c.args or {},
                              extra={"input_error": c.error} if c.error else None)
                 for c in turn.tool_calls] or None
        extra: dict[str, Any] = {"stop": turn.stop, "response_id": turn.response_id}
        if turn.refusal:
            extra["refusal"] = turn.refusal
        u = turn.usage
        return self._add(
            source="agent", model_name=self.model_name, reasoning_effort=self.effort,
            message=turn.text, tool_calls=calls, llm_call_count=1, extra=extra,
            metrics=Metrics(prompt_tokens=u.input, completion_tokens=u.output, cached_tokens=u.cache_read,
                            cost_usd=cost, extra={"cache_write_tokens": u.cache_write,
                                                  "reasoning_tokens": u.reasoning}),
        )

    def observe(self, step: Step, results: list[ToolResult]) -> None:
        step.observation = Observation(results=[
            ObservationResult(source_call_id=r.call_id, content=r.content,
                              extra={"is_error": True} if r.is_error else None)
            for r in results
        ])

    def dump(self, total: Usage, cost: float | None, extra: dict[str, Any]) -> None:
        traj = Trajectory(
            agent=self.agent,
            steps=self.steps,
            final_metrics=FinalMetrics(
                total_prompt_tokens=total.input, total_completion_tokens=total.output,
                total_cached_tokens=total.cache_read, total_cost_usd=cost,
                total_steps=len(self.steps), extra=extra,
            ),
        )
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(format_trajectory_json(traj.to_json_dict()))
        tmp.replace(self.path)
