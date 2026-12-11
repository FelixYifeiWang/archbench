"""Summarise a Harbor job's trials: model, task, reward, exception, stop reason, cost, duration.

    python3 jobsum.py ~/archbench/jobs/<job>
"""
import json
import sys
from datetime import datetime
from pathlib import Path


def secs(a, b):
    try:
        return (datetime.fromisoformat(b) - datetime.fromisoformat(a)).total_seconds()
    except Exception:
        return None


rows = []
for d in sorted(Path(sys.argv[1]).iterdir()):
    f = d / "result.json"
    if not f.is_file():
        continue
    r = json.loads(f.read_text())
    ai = r.get("agent_info") or {}
    mi = ai.get("model_info") or {}
    model = f"{mi.get('provider', '')}/{mi.get('name', '')}"
    ex = r.get("exception_info") or {}
    vr = ((r.get("verifier_result") or {}).get("rewards") or {}).get("reward")
    ctx = r.get("agent_result") or {}
    meta = ctx.get("metadata") or {}
    cost = ctx.get("cost_usd")
    dur = secs(r.get("started_at"), r.get("finished_at"))
    task = str(r.get("task_name", "")).split("/")[-1]
    rows.append((model, task, vr, ex.get("exception_type"), str(ex.get("exception_message", ""))[:100],
                 meta.get("stop_reason"), meta.get("turns"), cost, dur, r.get("finished_at") is not None))
for m, t, rw, et, em, sr, tu, c, du, fin in sorted(rows):
    c = f"${c:.3f}" if isinstance(c, (int, float)) else "-"
    du = f"{du/60:.1f}m" if du else "-"
    print(f"{m:42s} {t:16s} r={rw!s:6s} stop={sr!s:16s} turns={tu!s:4s} {c:9s} {du:7s} {'' if fin else 'RUNNING'} {et or ''} {em}")
print(len(rows), "trials")
