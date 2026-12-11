"""List the (task, model) pairs to re-run: every finished attempt so far was an infrastructure failure
(refusal, API error) and there have been fewer than MAX_ATTEMPTS attempts in all (the user's rule:
a refusal counts as infra, re-run at most twice). Prints "task model" lines.

    PYTHONPATH=~/archbench/src python3 rerun_pairs.py <jobs_dir> <job> [<job> ...]
"""
import json
import sys
import time
from pathlib import Path

from archbench.collect2 import _infra

MAX_ATTEMPTS = 3
PENDING_HOURS = 3  # an unfinished trial touched this recently is still running: wait for it

jobs_dir, jobs = Path(sys.argv[1]), sys.argv[2:]
seen: dict[tuple[str, str], list[bool]] = {}
pending: set[tuple[str, str]] = set()
for job in jobs:
    for d in (jobs_dir / job).iterdir():
        cfg_path, res_path = d / "config.json", d / "result.json"
        if not d.is_dir() or not cfg_path.exists():
            continue
        res = json.loads(res_path.read_text()) if res_path.exists() else {}
        if not res.get("finished_at"):
            if time.time() - d.stat().st_mtime < PENDING_HOURS * 3600 or any(
                    time.time() - p.stat().st_mtime < PENDING_HOURS * 3600 for p in d.rglob("*")):
                cfg = json.loads(cfg_path.read_text())
                model = (cfg.get("agent") or {}).get("model_name", "?")
                pending.add((d.name.split("__")[0], model))
            continue
        info = (res.get("agent_info") or {}).get("model_info") or {}
        model = f"{info.get('provider')}/{info.get('name')}"
        task = res["task_name"].split("/")[-1]
        exc = (res.get("exception_info") or {}).get("exception_type")
        exc_file = d / "exception.txt"
        text = exc_file.read_text(errors="replace")[-4000:] if exc and exc_file.exists() else ""
        stop = ((res.get("agent_result") or {}).get("metadata") or {}).get("stop_reason")
        seen.setdefault((task, model), []).append(_infra(exc, stop, text) is not None)
for (task, model), fails in sorted(seen.items()):
    if all(fails) and len(fails) < MAX_ATTEMPTS and (task, model) not in pending:
        print(task, model)
