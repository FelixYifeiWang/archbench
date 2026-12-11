"""Collect Harbor job results into the results page's data folder.

    python -m archbench.collect <jobs_dir> <job_name> <tasks_src_dir> <web_data_dir> [calibration.json]

Writes <web_data_dir>/results.json and renders each trial's deliverables into
<web_data_dir>/<task>/<model>/<trial>/ (PNG previews + a Y-up JSON mesh for the 3D viewer).
"""
from __future__ import annotations

import json
import re
import sys
import tomllib
from datetime import datetime
from pathlib import Path

from archbench.render import render_all

PROVIDER = {"anthropic": "Anthropic", "openai": "OpenAI"}


def _secs(a: str | None, b: str | None) -> float | None:
    if not a or not b:
        return None
    f = "%Y-%m-%dT%H:%M:%S.%fZ"
    try:
        return (datetime.strptime(b, f) - datetime.strptime(a, f)).total_seconds()
    except ValueError:
        return None


def _trim_report(rep: dict) -> dict:
    return {
        "score": rep.get("score", 0.0),
        "gate": rep.get("gate", {}),
        "components": rep.get("components", {}),
        "checks": rep.get("checks", []),
        "measured": rep.get("measured", {}),
        "claims_off": [c for c in rep.get("claims", []) if not c.get("ok")][:12],
        "n_claims": len(rep.get("claims", [])),
        "errors": [e[:240] for e in rep.get("errors", [])][:6],
        "honesty_cap_applied": rep.get("honesty_cap_applied", False),
    }


# Exceptions that mean the infrastructure lost the run, not that the model failed the task.
INFRA_EXCEPTIONS = {"ProviderRefusalError": "provider_refusal", "ProviderError": "provider_error",
                    "HarnessConfigError": "harness_config"}


def _harness_stats(tdir: Path) -> dict:
    """How the agent loop itself went: replies, empty replies, truncations, parser complaints.

    Empty replies only signal trouble for the v1 JSON harness (terminus-2). In the v2 native
    tool-use harness a turn that only calls tools has no text, by design.
    """
    traj = tdir / "agent" / "trajectory.json"
    doc = json.loads(traj.read_text()) if traj.exists() else {}
    steps = [st for st in doc.get("steps", []) if st.get("source") == "agent"]
    if (doc.get("agent") or {}).get("name") == "archbench-native":
        steps = [st for st in steps if not st.get("tool_calls")]
    empty = [st for st in steps if not str(st.get("message") or "").strip()]
    log = (tdir / "trial.log").read_text(errors="replace") if (tdir / "trial.log").exists() else ""
    return {"replies": len(steps), "empty_replies": len(empty),
            "empty_reply_tokens": sum((st.get("metrics") or {}).get("completion_tokens") or 0 for st in empty),
            "truncations": log.count("Output length exceeded"), "parser_warnings": log.count("Parser warnings")}


def _task_inputs(jobs: Path, job: str, task: str, tasks_src: Path) -> dict:
    """What the agent was given: its exact first message, the files in /app/input and the sandbox limits."""
    prompts, agent_kwargs, task_path = set(), {}, None
    for tdir in sorted((jobs / job).glob(f"{task}__*")):
        traj = tdir / "agent" / "trajectory.json"
        steps = json.loads(traj.read_text()).get("steps", []) if traj.exists() else []
        lead = []  # every message before the model's first reply: system prompt (v2) and task
        for st in steps:
            if st.get("source") == "agent":
                break
            lead.append(str(st.get("message") or ""))
        if lead:  # the container's hostname is the only thing that differs between runs
            prompts.add(re.sub(r"root@[0-9a-f]{6,}", "root@container", "\n\n".join(lead)))
        cfg = json.loads((tdir / "config.json").read_text())
        agent_kwargs, task_path = cfg["agent"].get("kwargs") or {}, cfg["task"].get("path")
    toml_path = jobs.parent / task_path / "task.toml" if task_path else None
    toml = tomllib.loads(toml_path.read_text()) if toml_path and toml_path.exists() else {}
    dockerfile = tasks_src / "_shared" / "base.Dockerfile"
    pip = re.search(r"pip install --no-cache-dir (.+)", dockerfile.read_text()) if dockerfile.exists() else None
    site_text = (tasks_src / task / "site.json").read_text()
    site = json.loads(site_text)
    env, ag = toml.get("environment", {}), toml.get("agent", {})
    return {
        "prompt": sorted(prompts)[0] if prompts else None,
        "prompt_variants": len(prompts),
        "site_json": site_text,
        "dxf_layers": ["SITE-BOUNDARY"] + [f"ZONE-{z.upper()}" for z in site.get("zones", {})] + ["SITE-ACCESS"],
        "derived_from": str(toml.get("metadata", {}).get("derived_from", "")).split(" - ")[0] or None,
        "environment": {
            "packages": re.sub(r"==\S+", "", pip.group(1)).split() if pip else [],
            "cpus": env.get("cpus"), "memory_mb": env.get("memory_mb"), "network": env.get("network_mode"),
            "agent_timeout_sec": ag.get("timeout_sec"), "max_turns": agent_kwargs.get("max_turns"),
            "max_tokens": agent_kwargs.get("max_output_tokens") or (agent_kwargs.get("llm_call_kwargs") or {}).get("max_tokens"),
            "reasoning_effort": agent_kwargs.get("reasoning_effort"),
        },
    }


def collect(jobs: Path, job: str, tasks_src: Path, web: Path, calibration: Path | None = None) -> dict:
    trials = []
    for tdir in sorted((jobs / job).iterdir()):
        if not (tdir / "config.json").exists() or not (tdir / "result.json").exists():
            continue
        cfg = json.loads((tdir / "config.json").read_text())
        res = json.loads((tdir / "result.json").read_text())
        if not res.get("finished_at"):
            continue  # still running: collect again when the job is done
        model = cfg["agent"].get("model_name") or "unknown"
        provider, _, short = model.partition("/")
        task = res["task_name"].split("/")[-1]
        rewards_inrun = (res.get("verifier_result") or {}).get("rewards") or {}
        regrade = tdir / "regrade"
        graded_by = "regrade" if (regrade / "reward.json").exists() else "in-run"
        rep_path = (regrade if graded_by == "regrade" else tdir / "verifier") / "report.json"
        rep = json.loads(rep_path.read_text()) if rep_path.exists() else {}
        rewards = json.loads((regrade / "reward.json").read_text()) if graded_by == "regrade" else rewards_inrun
        md5 = (regrade / "grader.md5").read_text().strip() if (regrade / "grader.md5").exists() else None
        ar = res.get("agent_result") or {}
        meta = ar.get("metadata") or {}
        exc = res.get("exception_info") or {}
        site = json.loads((tasks_src / task / "site.json").read_text())
        rel = Path(task) / short / tdir.name
        out_dir = tdir / "artifacts" / "app" / "output"
        previews = render_all(out_dir, site, web / rel) if out_dir.is_dir() else {"plans": [], "notes": ["no output"]}
        ae = res.get("agent_execution") or {}
        hs = _harness_stats(tdir)
        delivered = bool(rep.get("gate", {}).get("passed")) if rep else False
        # a run the harness lost: nothing gradable, and most of the model's replies came back empty
        exc_type = exc.get("exception_type") if exc else None
        hs["infra_failure"] = INFRA_EXCEPTIONS.get(exc_type or "")
        hs["harness_failure"] = bool(hs["infra_failure"]) or (
            (not delivered) and hs["replies"] > 0 and hs["empty_replies"] >= 0.5 * hs["replies"])
        kwargs = cfg["agent"].get("kwargs") or {}
        trials.append({
            "trial": tdir.name, "task": task, "model": short, "provider": PROVIDER.get(provider, provider),
            "score": float(rewards.get("reward", rep.get("score", 0.0)) or 0.0),
            "score_inrun": rewards_inrun.get("reward"), "graded_by": graded_by, "grader_md5": md5,
            "report": _trim_report(rep) if rep else None,
            "cost_usd": ar.get("cost_usd"), "input_tokens": ar.get("n_input_tokens"),
            "cached_tokens": ar.get("n_cache_tokens"), "output_tokens": ar.get("n_output_tokens"),
            "turns": meta.get("turns", meta.get("n_episodes")),
            "harness_name": cfg["agent"].get("name") or cfg["agent"].get("import_path"),
            "effort": kwargs.get("reasoning_effort"), "stop_reason": meta.get("stop_reason"),
            "refusal": meta.get("refusal"), "agent_seconds": _secs(ae.get("started_at"), ae.get("finished_at")),
            "exception": exc.get("exception_type") if exc else None,
            "exception_message": (exc.get("exception_message") or "")[:300] if exc else None,
            "files": {k: (str(rel / v) if isinstance(v, str) else v) for k, v in previews.items() if k in ("axo", "mesh", "section")},
            "plans": [{**p, "png": str(rel / p["png"])} for p in previews.get("plans", [])],
            "render_notes": previews.get("notes", []),
            "harness": hs,
        })
    tasks = {}
    for t in sorted({tr["task"] for tr in trials}):
        src = tasks_src / t
        brief = (src / "brief.md").read_text()
        tasks[t] = {"title": brief.splitlines()[0].lstrip("# ").replace("Design brief: ", ""), "brief": brief,
                    "site": json.loads((src / "site.json").read_text()),
                    "inputs": _task_inputs(jobs, job, t, tasks_src)}
    data = {"job": job, "generated": datetime.now().strftime("%Y-%m-%d %H:%M"), "tasks": tasks, "trials": trials}
    if calibration and calibration.exists():
        cal = json.loads(calibration.read_text())
        data["calibration"] = {t: {k: {"score": v["score"], "description": v["description"], "ok": v["expectation_met"]}
                                   for k, v in rows.items()} for t, rows in cal.items()}
    (web / "results.json").write_text(json.dumps(data, indent=1))
    return data


if __name__ == "__main__":
    d = collect(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]),
                Path(sys.argv[5]) if len(sys.argv) > 5 else None)
    for tr in d["trials"]:
        print(f"{tr['task']:<16} {tr['model']:<20} {tr['score']:.3f}  ${tr['cost_usd'] or 0:.2f}  turns={tr['turns']}  {tr['exception'] or ''}")
