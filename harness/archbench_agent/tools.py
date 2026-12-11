"""The two tools every model gets, defined once and run inside the task container.

Both providers see the same names, descriptions and JSON schemas. Inputs are
validated here before anything runs, because a streamed tool input can arrive
truncated or with the wrong types.
"""

from __future__ import annotations

import shlex
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

WORKDIR = "/app"
DEFAULT_TIMEOUT_SEC = 600
MAX_TIMEOUT_SEC = 1800

BASH = {
    "name": "bash",
    "description": (
        "Run a shell command with bash inside the Linux container and return its combined "
        "stdout and stderr and its exit code. Each call starts a fresh shell in /app, so "
        "`cd` and exported variables do not carry over between calls. Long output is "
        "shortened in the middle."
    ),
    "schema": {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "The command to run."},
            "timeout_sec": {
                "type": "integer",
                "description": f"Seconds before the command is killed (default {DEFAULT_TIMEOUT_SEC}, at most {MAX_TIMEOUT_SEC}).",
            },
        },
        "required": ["command"],
    },
}

WRITE_FILE = {
    "name": "write_file",
    "description": (
        "Create or overwrite a text file inside the container with exactly the given content. "
        "Parent folders are created. A relative path is taken from /app."
    ),
    "schema": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path, absolute or relative to /app."},
            "content": {"type": "string", "description": "The full text of the file."},
        },
        "required": ["path", "content"],
    },
}

TOOLS = [BASH, WRITE_FILE]


@dataclass
class ToolCall:
    """One tool call as the model made it. `error` is set when the input is unusable."""

    id: str
    name: str
    args: dict[str, Any] | None
    error: str | None = None


@dataclass
class ToolResult:
    call_id: str
    content: str
    is_error: bool


def validate(name: str, args: Any) -> str | None:
    """Return an error message for the model, or None if the input is usable."""
    if name not in ("bash", "write_file"):
        return f"Unknown tool '{name}'. The tools are: bash, write_file."
    if not isinstance(args, dict):
        return "The tool input must be a JSON object."
    if name == "bash":
        if not isinstance(args.get("command"), str) or not args["command"].strip():
            return "bash needs a non-empty string 'command'."
        t = args.get("timeout_sec")
        if t is not None and (not isinstance(t, int) or isinstance(t, bool) or t <= 0):
            return "'timeout_sec' must be a positive integer."
        return None
    if not isinstance(args.get("path"), str) or not args["path"].strip():
        return "write_file needs a non-empty string 'path'."
    if not isinstance(args.get("content"), str):
        return "write_file needs a string 'content'."
    return None


def shorten(text: str, limit: int) -> str:
    """Keep the head and the tail of long output: errors usually sit at the end."""
    if len(text) <= limit:
        return text
    head = limit // 3
    tail = limit - head
    cut = len(text) - head - tail
    return f"{text[:head]}\n\n[... {cut} characters cut ...]\n\n{text[-tail:]}"


async def run_tool(environment: Any, call: ToolCall, output_limit: int) -> ToolResult:
    """Run one validated call in the container. Container failures come back as tool errors."""
    if call.args is None:
        raise ValueError(f"tool call {call.id} has no validated input")
    if call.name == "bash":
        return await _run_bash(environment, call.id, call.args, output_limit)
    return await _write_file(environment, call.id, call.args)


async def _run_bash(environment: Any, call_id: str, args: dict[str, Any], output_limit: int) -> ToolResult:
    timeout = min(int(args.get("timeout_sec") or DEFAULT_TIMEOUT_SEC), MAX_TIMEOUT_SEC)
    # Kill the command inside the container; the outer timeout only guards the docker client.
    wrapped = f"timeout -k 10 {timeout} bash -c {shlex.quote(args['command'])}"
    try:
        res = await environment.exec(wrapped, cwd=WORKDIR, timeout_sec=timeout + 60)
    except RuntimeError as exc:  # raised by Harbor when the docker client itself times out
        return ToolResult(call_id, f"The command could not finish: {exc}", True)
    out = (res.stdout or "") + (res.stderr or "")
    code = res.return_code
    note = f"\n[killed after {timeout} s]" if code in (124, 137) else ""
    body = shorten(out, output_limit) if out else "(no output)"
    return ToolResult(call_id, f"{body}{note}\n[exit code {code}]", code != 0)


async def _write_file(environment: Any, call_id: str, args: dict[str, Any]) -> ToolResult:
    raw = args["path"].strip()
    path = PurePosixPath(raw) if raw.startswith("/") else PurePosixPath(WORKDIR) / raw
    content = args["content"]
    mk = await environment.exec(f"mkdir -p {shlex.quote(str(path.parent))}", cwd=WORKDIR, timeout_sec=60)
    if mk.return_code != 0:
        return ToolResult(call_id, f"Could not create {path.parent}: {(mk.stdout or '')[-500:]}", True)
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / "content"
        local.write_text(content, encoding="utf-8")
        try:
            await environment.upload_file(local, str(path))
        except Exception as exc:  # surface any copy failure to the model rather than crash the trial
            return ToolResult(call_id, f"Could not write {path}: {exc}", True)
    n = len(content.encode("utf-8"))
    return ToolResult(call_id, f"Wrote {n} bytes to {path}.", False)
