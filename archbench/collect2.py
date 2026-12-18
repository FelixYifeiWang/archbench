"""Collect v2 Harbor jobs into the results page's data folder.

    python3 -m archbench.collect2 --jobs-dir ~/archbench/jobs --job eval-v2 [--job eval-v2-rerun1 ...] \
        --tasks-src ~/archbench/src/tasks-v2 --web web/data2 [--calibration calibration.json]

Reads every trial of the named jobs and writes <web>/results.json plus each trial's renders
(<web>/<task>/<model>/<trial>/view-*.png, plan-*.png, made by infra/style2.sh).

Scoring rules (decided with the user, 2026-12-11):
- the unit on the leaderboard is model x reasoning effort; v2 runs each model at its provider default;
- a provider refusal or any other infrastructure failure is not a zero: the trial is left out of the
  score, counted in the model's infra-failure rate, and rerun up to twice (a later job);
- the score of a trial is the offline regrade when there is one, else the in-run verifier's reward;
- a model's score is the mean over tasks of its per-task mean; it is "complete" only when every
  task has at least one valid trial.
"""
from __future__ import annotations

import argparse
import json
import shutil
import statistics
from datetime import datetime
from pathlib import Path

PROVIDER = {"anthropic": "Anthropic", "openai": "OpenAI"}

# Exceptions that mean the infrastructure lost the run. AgentTimeoutError is not one of them: running
# out of time is the model's own doing, and whatever it saved is graded.
MODEL_SIDE_EXCEPTIONS = {"AgentTimeoutError"}
NAMED_INFRA = {"ProviderRefusalError": "provider_refusal", "ProviderError": "provider_error",
               "HarnessConfigError": "harness_config"}
CHECK_DETAIL_CHARS = 300


def _secs(a: str | None, b: str | None) -> float | None:
    if not a or not b:
        return None
    try:
        return (datetime.fromisoformat(b.replace("Z", "+00:00"))
                - datetime.fromisoformat(a.replace("Z", "+00:00"))).total_seconds()
    except ValueError:
        return None


def _read(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _effort(settings: dict) -> str:
    raw = settings.get("effort", settings.get("reasoning_effort"))
    return "default" if raw in (None, "provider default") else str(raw)


CONTEXT_MARKERS = ("context_length_exceeded", "prompt is too long", "context window", "maximum context length")


def _infra(exc_type: str | None, stop_reason: str | None, exc_text: str = "") -> str | None:
    """Why the infrastructure lost this trial, or None when the model's own work is to be graded.

    Trials run before the harness learned these cases carry them only in exception.txt: a 400 "Request
    blocked" is the provider refusing (infra), a full context window is the model's own limit (graded).
    """
    text = exc_text.lower()
    if stop_reason == "provider_refusal" or "request blocked" in text:
        return "provider_refusal"
    if not exc_type or exc_type in MODEL_SIDE_EXCEPTIONS:
        return None
    if any(m in text for m in CONTEXT_MARKERS):
        return None
    if "credit balance is too low" in text:  # our API account ran dry: not the model's doing
        return "api_credit"
    return NAMED_INFRA.get(exc_type, f"error:{exc_type}")


ADMISSION_KEPT = ("told", "measured", "serious", "threshold", "reason", "not_verified", "incomplete", "gross_factor",
                  "source", "clause", "diagnostic", "needs_review")


def _trim_checks(report: dict) -> list[dict]:
    out = []
    for c in report.get("checks", []):
        adm = c.get("admission") or {}
        out.append({"name": c.get("name"), "group": c.get("group"), "score": c.get("score"),
                    "severity": c.get("severity"), "passed": c.get("passed"),
                    "detail": (c.get("detail") or "")[:CHECK_DETAIL_CHARS],
                    **({"value": c["value"]} if isinstance(c.get("value"), (int, float, str)) else {}),
                    # grader v5.0: outcome, the review decision and its three findings
                    **({"outcome": c["outcome"]} if c.get("outcome") else {}),
                    **({"disposition": c["disposition"]} if c.get("disposition") else {}),
                    **({"ratio": c["ratio"]} if isinstance(c.get("ratio"), (int, float)) else {}),
                    **({"admission": {k: str(adm[k])[:240] for k in ADMISSION_KEPT
                                      if adm.get(k) not in (None, "")}} if adm else {})})
    return out


def _trim_review(rv: dict | None) -> dict | None:
    """The plan-review verdict and its comments (grader v3), short enough for the page."""
    if not isinstance(rv, dict) or not rv.get("verdict"):
        return None
    keep = ("verdict", "passed", "blocking_failed", "conditions", "not_verified", "needs_review", "life_safety_failed",
            "code_failed", "life_safety_not_verified", "categories", "categories_ungated", "gated", "completeness",
            "quality", "regulations_passed", "brief", "drawings")
    out = {k: rv.get(k) for k in keep if k in rv}
    out["comments"] = [{k: (c.get(k) or "")[:CHECK_DETAIL_CHARS] if k == "text" else c.get(k)
                        for k in ("severity", "category", "group", "clause", "source", "text")}
                       for c in (rv.get("comments") or [])[:24]]
    return out


PAGE_VIEWS = ("view-2.png", "view-1.png")  # the page shows two of the four judge views, plus one plan


def _copy_renders(style_dir: Path, dest: Path) -> list[str]:
    if not style_dir.is_dir():
        return []
    picks = [style_dir / v for v in PAGE_VIEWS if (style_dir / v).exists()]
    picks += sorted(style_dir.glob("plan-*.png"))[:1]
    for png in picks:
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(png, dest / png.name)
    return [png.name for png in picks]


def trial_record(tdir: Path, job: str, web: Path) -> dict | None:
    res = _read(tdir / "result.json")
    if not res or not res.get("finished_at"):
        return None
    info = (res.get("agent_info") or {}).get("model_info") or {}
    provider, name = info.get("provider", "?"), info.get("name", "?")
    ar = res.get("agent_result") or {}
    meta = ar.get("metadata") or {}
    settings = meta.get("settings") or {}
    exc = (res.get("exception_info") or {}).get("exception_type")
    exc_file = tdir / "exception.txt"
    exc_text = exc_file.read_text(errors="replace")[-4000:] if exc and exc_file.exists() else ""
    infra = _infra(exc, meta.get("stop_reason"), exc_text)
    task = (res.get("task_name") or "?").split("/")[-1]

    regrade = _read(tdir / "regrade" / "reward.json")
    in_run = ((res.get("verifier_result") or {}).get("rewards") or {})
    reward_src = regrade or in_run
    report = _read(tdir / "regrade" / "report.json") or _read(tdir / "verifier" / "report.json") or {}
    style = _read(tdir / "style" / "style.json") or {}

    model = f"{provider}/{name}"
    renders = _copy_renders(tdir / "style", web / task / model.replace("/", "__") / tdir.name)
    return {
        "id": tdir.name, "job": job, "task": task,
        "model": model, "provider": PROVIDER.get(provider, provider), "name": name,
        "effort": _effort(settings), "thinking": (settings.get("thinking") or {}).get("type")
        if isinstance(settings.get("thinking"), dict) else settings.get("thinking"),
        "score": None if infra else float(reward_src.get("reward", 0.0)),
        "score_measured": None if infra else reward_src.get("measured"),
        "score_source": "regrade" if regrade else "in-run",
        "score_v2": None if infra else report.get("score_v2"),
        "score_banded": None if infra else report.get("score_banded"),
        "passed": None if infra else bool((report.get("review") or {}).get("passed", False)),
        "grader_version": report.get("grader_version"),
        "rules": report.get("rules"),
        "review": None if infra else _trim_review(report.get("review")),
        "safety": None if infra or not report.get("safety") else {
            k: report["safety"].get(k) for k in ("outcomes", "blocking_failures", "conditions", "not_verified", "incomplete",
                                                 "dropped", "verified_failures", "pass_withheld")
            if report["safety"].get(k) is not None},
        "components": report.get("components", {}),
        "core": report.get("core"), "honesty_cap": report.get("honesty_cap_applied", False),
        "gate": report.get("gate"), "counts": report.get("counts"),
        "checks": _trim_checks(report),
        "errors": [e[:240] for e in report.get("errors", [])][:6],
        "style": {"score": style.get("score"), "agreement": style.get("agreement"),
                  "per_judge": style.get("per_judge"),
                  "notes": {j: (r.get("notes") or r.get("comment") or "")[:400]
                            for j, r in (style.get("judges") or {}).items() if isinstance(r, dict)}}
        if style else None,
        "infra": infra, "exception": exc,
        "stop_reason": "context_limit" if exc and not infra and any(m in exc_text.lower() for m in CONTEXT_MARKERS)
        else meta.get("stop_reason"), "turns": meta.get("turns"),
        "tool_calls": meta.get("tool_calls"), "tool_errors": meta.get("tool_errors"),
        "refusal": meta.get("refusal"),
        "cost_usd": ar.get("cost_usd"),
        "tokens": {"input": ar.get("n_input_tokens"), "cached": ar.get("n_cache_tokens"),
                   "output": ar.get("n_output_tokens"), "reasoning": meta.get("reasoning_tokens")},
        "duration_s": _secs(res.get("started_at"), res.get("finished_at")),
        "renders": renders,
    }


def _mean(xs: list) -> float | None:
    xs = [x for x in xs if isinstance(x, (int, float))]
    return sum(xs) / len(xs) if xs else None


def leaderboard(trials: list[dict], tasks: list[str]) -> list[dict]:
    rows: dict[tuple[str, str], dict] = {}
    for t in trials:
        key = (t["model"], t["effort"])
        r = rows.setdefault(key, {"model": t["model"], "provider": t["provider"], "name": t["name"],
                                  "effort": t["effort"], "thinking": t["thinking"], "attempts": 0,
                                  "infra": 0, "refusals": 0, "by_task": {k: [] for k in tasks},
                                  "verdicts": [], "pass_by_task": {k: [] for k in tasks}, "cats": {},
                                  "costs": [], "durations": []})
        r["attempts"] += 1
        if t["cost_usd"] is not None:
            r["costs"].append(t["cost_usd"])
        if t["infra"]:
            r["infra"] += 1
            r["refusals"] += t["infra"] == "provider_refusal"
            continue
        r["by_task"].setdefault(t["task"], []).append(t["score"])
        r["pass_by_task"].setdefault(t["task"], []).append(1.0 if t.get("passed") else 0.0)
        for k, v in ((t.get("review") or {}).get("categories") or {}).items():
            r["cats"].setdefault(k, []).append(v)
        if t.get("review"):
            r["verdicts"].append(t["review"]["verdict"])
        if t["duration_s"]:
            r["durations"].append(t["duration_s"])
    out = []
    for r in rows.values():
        per_task = {k: _mean(v) for k, v in r["by_task"].items()}
        have = [v for v in per_task.values() if v is not None]
        pass_task = [_mean(v) for v in r["pass_by_task"].values() if v]
        # run-to-run spread, as Agents' Last Exam reports it: the SD of repeated runs of the same task,
        # averaged over the tasks that have at least two runs
        sds = [statistics.stdev(v) for v in r["by_task"].values() if len(v) > 1]
        valid = sum(len(v) for v in r["by_task"].values())
        spread = [x for v in r["by_task"].values() for x in v]
        minutes = _mean(r["durations"])
        out.append({
            "model": r["model"], "provider": r["provider"], "name": r["name"], "effort": r["effort"],
            "thinking": r["thinking"],
            "score": round(sum(have) / len(have), 4) if have else None,
            "pass_rate": round(sum(pass_task) / len(pass_task), 4) if pass_task else None,
            "n_passed": int(sum(sum(v) for v in r["pass_by_task"].values())),
            "sd": round(sum(sds) / len(sds), 4) if sds else None,
            "categories": {k: round(_mean(v), 4) for k, v in r["cats"].items() if _mean(v) is not None},
            "complete": all(v is not None for v in per_task.values()),
            "per_task": {k: (round(v, 4) if v is not None else None) for k, v in per_task.items()},
            "n_valid": valid, "attempts": r["attempts"], "infra": r["infra"], "refusals": r["refusals"],
            "infra_rate": round(r["infra"] / r["attempts"], 4) if r["attempts"] else 0.0,
            "stdev": round(statistics.pstdev(spread), 4) if len(spread) > 1 else None,
            "cost_per_trial": round(sum(r["costs"]) / len(r["costs"]), 4) if r["costs"] else None,
            "cost_total": round(sum(r["costs"]), 4) if r["costs"] else None,
            "minutes_per_trial": round(minutes / 60, 1) if minutes is not None else None,
            **({"approved": r["verdicts"].count("approved"), "conditions": r["verdicts"].count("conditions"),
                "not_verified": r["verdicts"].count("not verified"),
                "rejected": r["verdicts"].count("rejected")} if r["verdicts"] else {}),
        })
    # pass rate first (the permit), then the score, as Agents' Last Exam ranks pass rate before score
    out.sort(key=lambda x: (x["score"] is None, -(x["pass_rate"] or 0), -(x["score"] or 0)))
    for i, row in enumerate(out, 1):
        row["rank"] = i
    return out


def task_inputs(tasks_src: Path, task: str) -> dict:
    d = tasks_src / task
    read = lambda name: (d / name).read_text() if (d / name).exists() else ""  # noqa: E731
    brief = read("brief.md")
    title = next((ln.lstrip("# ").strip() for ln in brief.splitlines() if ln.startswith("#")), task)
    return {"id": task, "title": title, "brief": brief, "site_report": read("site_report.md"),
            "regulations": read("regulations.md")}


def _drop_judges(rec: dict, drop: set) -> dict:
    """An excluded provider is left out of the style judges' names too (its rating stays in the style score)."""
    st = rec.get("style")
    if drop and st:
        for k in ("per_judge", "notes"):
            if isinstance(st.get(k), dict):
                st[k] = {j: v for j, v in st[k].items() if j.split("/")[0].lower() not in drop}
    return rec


def collect(jobs_dir: Path, jobs: list[str], tasks_src: Path, web: Path,
            calibration: Path | None = None, notice: str | None = None, exclude_provider=()) -> dict:
    web.mkdir(parents=True, exist_ok=True)
    trials = []
    drop = {p.lower() for p in exclude_provider}
    for job in jobs:
        for tdir in sorted(p for p in (jobs_dir / job).iterdir() if p.is_dir()):
            rec = trial_record(tdir, job, web)
            if rec and rec["provider"].lower() not in drop and rec["model"].split("/")[0].lower() not in drop:
                trials.append(_drop_judges(rec, drop))
    tasks = sorted({t["task"] for t in trials} | {p.name for p in tasks_src.iterdir()
                                                    if (p / "brief.md").exists()})
    contract = tasks_src / "_shared" / "contract.md"
    data = {
        "version": 2, "jobs": jobs, "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "tasks": {k: task_inputs(tasks_src, k) for k in tasks},
        "contract": contract.read_text() if contract.exists() else "",
        "leaderboard": leaderboard(trials, tasks),
        "trials": trials,
        "calibration": _read(calibration) if calibration else None,
        "notice": notice,  # a line the page shows above the results, e.g. a re-run still pending
        "grader_versions": sorted({str(t.get("grader_version")) for t in trials if t.get("grader_version")}),
        "rules": sorted({t["rules"] for t in trials if t.get("rules")}),
    }
    (web / "results.json").write_text(json.dumps(data, indent=1))
    return data


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs-dir", required=True, type=Path)
    ap.add_argument("--job", action="append", required=True)
    ap.add_argument("--tasks-src", required=True, type=Path)
    ap.add_argument("--web", required=True, type=Path)
    ap.add_argument("--calibration", type=Path)
    ap.add_argument("--notice", help="one line shown at the top of the page")
    ap.add_argument("--exclude-provider", action="append", default=[],
                    help="leave a provider's trials out of the page (e.g. Anthropic while its re-run is pending)")
    a = ap.parse_args()
    data = collect(a.jobs_dir, a.job, a.tasks_src, a.web, a.calibration, a.notice, a.exclude_provider)
    for row in data["leaderboard"]:
        print(f"{row['rank']:>3} {row['model']:<40} {row['effort']:<8} pass={row['pass_rate']} "
              f"{row['score'] if row['score'] is not None else '-':<8} sd={row['sd']} valid={row['n_valid']} "
              f"infra={row['infra']}/{row['attempts']} cost/trial={row['cost_per_trial']}")


if __name__ == "__main__":
    main()
