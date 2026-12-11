"""Show how each running or finished trial of a job is going: model, task, turns, cost, last tool calls.

    python3 peek.py <job_dir> [n_last_calls]
"""
import json
import subprocess
import sys
from pathlib import Path

job = Path(sys.argv[1])
n_last = int(sys.argv[2]) if len(sys.argv) > 2 else 1
for d in sorted(p for p in job.iterdir() if p.is_dir()):
    cfg = json.loads((d / "config.json").read_text()) if (d / "config.json").exists() else {}
    model = ((cfg.get("agent") or {}).get("model_name") or "?").split("/")[-1]
    task = d.name.split("__")[0]
    traj = d / "agent" / "trajectory.json"
    steps, cost = [], None
    if traj.exists():
        try:
            doc = json.loads(traj.read_text())
            steps = doc.get("steps", [])
            cost = (doc.get("final_metrics") or {}).get("total_cost_usd")
        except ValueError:
            pass
    calls = [tc for st in steps if st.get("source") == "agent" for tc in (st.get("tool_calls") or [])]
    res = json.loads((d / "result.json").read_text()) if (d / "result.json").exists() else {}
    done = "done" if res.get("finished_at") else "run "
    reward = ((res.get("verifier_result") or {}).get("rewards") or {}).get("reward")
    exc = (res.get("exception_info") or {}).get("exception_type")
    cname = f"{d.name.lower()}-main-1"
    files = ""
    if not res.get("finished_at"):
        out = subprocess.run(["docker", "ps", "--format", "{{.Names}}"], capture_output=True, text=True).stdout
        name = next((n for n in out.split() if n.startswith(d.name.lower()) and n.endswith("main-1")), None)
        if name:
            files = subprocess.run(["docker", "exec", name, "bash", "-c", "ls /app/output 2>/dev/null | tr '\\n' ' '"],
                                   capture_output=True, text=True).stdout.strip()
    print(f"{done} {model:<22} {task:<15} steps={len(steps):<4} calls={len(calls):<4} cost={cost} "
          f"reward={reward} exc={exc} out=[{files[:90]}]")
    for tc in calls[-n_last:]:
        args = tc.get("arguments") or {}
        txt = args.get("command") or args.get("path") or json.dumps(args)[:100]
        print("      ", tc.get("function_name"), str(txt).replace("\n", " ")[:150])
