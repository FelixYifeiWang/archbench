"""Life-safety admission, rule revision 2026-12-11 (web2/evaluation-rules.json).

    summary = safety.apply(checks, spec, base_severity, n_spaces)    # run.py, after every module has run

A life-safety requirement affects the result only once it is admitted for this project: its source, clause, units,
threshold, applicability and exceptions are recorded in the task's `spec/safety.yaml`, one entry per check, with a
disposition:

- keep: a sourced clause whose jurisdiction, scope and inputs match the project. It scores and can reject.
- exclude: an unsupported or unverified threshold or input. Left out of life-safety scoring, its diagnostic kept;
  outcome NOT_VERIFIED, so the overall safety pass is withheld, but it never rejects.
- project: a client-added constraint. Recorded apart as a project requirement: not law, never rejects, not scored
  (and not moved into the code or brief scores either).

A kept check may name `inputs_unverified` (e.g. snow): structure.py runs it again without those loads. A failure
without them is a verified failure; a pass is NOT_VERIFIED (the load left out may still govern).

Outcomes: PASS, FAIL, NOT_VERIFIED, NOT_APPLICABLE. NOT_APPLICABLE needs positive evidence (one level declared, no
spans measured, ...); a check that could not run, or found nothing to check because the submission lacks it, is
NOT_VERIFIED and scores 0 (a design never gains from its own missing evidence). A check with no entry in the table
is not admitted (excluded: no recorded source).
"""
from __future__ import annotations

from .model import Check, clamp01

RULES_ID = "updated-metrics-2026-12-11"

# Life-safety checks by module group and name prefix (lower case); run.py keeps the same table for v3.1 specs.
LIFE_SAFETY = {
    "walk": ("stairs", "guards at drops", "guard openings", "egress"),
    "light": ("escape windows", "low sill guards"),
    "structure": ("load path", "bending strength", "shear and punching", "columns and walls", "bearing pressure",
                  "cantilevers backed", "lateral system", "no soft storey", "floor diaphragms", "wind overturning",
                  "floors above the flood", "nothing heavy near the cliff"),
}
OUTCOMES = ("PASS", "FAIL", "NOT_VERIFIED", "NOT_APPLICABLE")
SEVERITIES = ("excluded", "project", "not-applicable")      # severities this module gives, besides life-safety

# A pass on absence that is not evidence: nothing found to check because the submission does not provide it.
NO_EVIDENCE = (("columns and walls", "no loaded columns or walls"),)


def by_name(c: Check) -> bool:
    n = c.name.lower()
    return any(n.startswith(k) for k in LIFE_SAFETY.get(c.group, ()))


def is_life_safety(c: Check, base: str) -> bool:
    """Life-safety by the v3.1 severity, or a life-safety requirement reported as not applicable (weight 0)."""
    if base == "life-safety":
        return True
    return base == "info" and by_name(c) and "(informative)" not in c.name


def find(table: list, name: str) -> dict | None:
    n = name.lower()
    hits = [r for r in table if n.startswith(str(r.get("check", "")).lower())]
    return max(hits, key=lambda r: len(str(r["check"]))) if hits else None


def raw_outcome(c: Check, n_spaces: int) -> str:
    """The module's own result read as an outcome."""
    n, d = c.name.lower(), (c.detail or "").lower()
    if n.endswith("check failed") or n.endswith("module failed to run") or d.startswith("structural model failed"):
        return "NOT_VERIFIED"
    if any(n.startswith(a) and d.startswith(b) for a, b in NO_EVIDENCE):
        return "NOT_VERIFIED"
    if n.startswith("escape windows") and d.startswith("no sleeping rooms"):
        return "NOT_APPLICABLE" if n_spaces > 0 else "NOT_VERIFIED"   # declared rooms, none of them sleeping
    if d.startswith("not applicable"):
        return "NOT_APPLICABLE"
    ok = bool(c.passed) if c.passed is not None else clamp01(c.score) >= 0.999
    return "PASS" if ok else "FAIL"


def _admission(rule: dict | None) -> dict:
    if rule is None:
        return {"reason": "not in this project's admission table: no recorded source, so not admitted"}
    keys = ("source", "clause", "units", "threshold", "applicability", "exceptions", "reason", "inputs_unverified")
    return {k: rule[k] for k in keys if rule.get(k) not in (None, "", [])}


def rules_id(spec: dict) -> str | None:
    """The id of the revised rules this spec follows, or None when it has no safety table (grader v3.1)."""
    sp = (spec or {}).get("safety") or {}
    return str(sp.get("id", RULES_ID)) if isinstance(sp.get("requirements"), list) else None


def apply(checks: list, spec: dict, base_severity, n_spaces: int) -> dict | None:
    """Admit, classify and mark every life-safety check in place. Returns the summary for the report, or None
    when the spec has no safety table (grader v3.1 behaviour)."""
    sp = (spec or {}).get("safety") or {}
    table = sp.get("requirements")
    if not isinstance(table, list):
        return None
    rows = []
    for c in checks:
        base = base_severity(c)
        if not is_life_safety(c, base):
            continue
        rule = find(table, c.name)
        raw = raw_outcome(c, n_spaces)
        if rule is None and raw == "NOT_APPLICABLE":   # the project's rules have no such requirement: nothing to admit
            c.outcome, c.severity, c.disposition = raw, "not-applicable", "keep"
            c.admission = {"reason": "no such requirement in this project's rules"}
            rows.append(c)
            continue
        disp = str(rule.get("disposition", "exclude")).lower() if rule else "exclude"
        c.disposition, c.admission = disp, _admission(rule)
        if disp == "project":
            c.outcome, c.severity = raw, "project"
        elif disp == "exclude":
            c.outcome, c.severity = "NOT_VERIFIED", "excluded"
            c.admission["diagnostic"] = raw          # what the measurement says, kept for the reviewer
        else:   # keep
            unv = list((rule or {}).get("inputs_unverified") or [])
            if raw == "NOT_APPLICABLE":
                c.outcome, c.severity = raw, "not-applicable"
            elif raw == "NOT_VERIFIED":
                c.outcome, c.severity, c.passed, c.score = raw, "life-safety", False, 0.0
            elif unv:
                v = c.verified or {}
                if v.get("passed") is False:          # fails even without the unverified loads: a verified failure
                    c.outcome, c.severity, c.passed = "FAIL", "life-safety", False
                    c.score = float(v.get("score", 0.0))
                    c.detail = (f"Fails without the unverified {', '.join(unv)} load: {v.get('detail', '')} "
                                f"| With all loads: {c.detail}")[:600]
                else:                                 # passes without them, or the re-run failed: not verified
                    c.outcome, c.severity = "NOT_VERIFIED", "excluded"
                    c.admission["diagnostic"] = raw
                    c.admission["reason"] = (f"passes only without the unverified {', '.join(unv)} input"
                                             if v.get("passed") else
                                             f"could not re-run without the unverified {', '.join(unv)} input")
            else:
                c.outcome, c.severity = raw, "life-safety"
                if raw == "FAIL":
                    c.passed = False
        rows.append(c)
    excluded = [c for c in rows if c.severity == "excluded"]
    kept_nv = [c for c in rows if c.severity == "life-safety" and c.outcome == "NOT_VERIFIED"]
    fails = [c for c in rows if c.severity == "life-safety" and c.outcome == "FAIL"]
    counts = {o: sum(1 for c in rows if c.severity != "project" and c.outcome == o) for o in OUTCOMES}
    return {
        "rules": str(sp.get("id", RULES_ID)),
        "basis": sp.get("basis", ""),
        "outcomes": counts,
        "verified_failures": [c.name for c in fails],
        "not_verified": [{"check": c.name, "reason": (c.admission or {}).get("reason", "")} for c in excluded + kept_nv],
        "project_requirements": [{"check": c.name, "outcome": c.outcome, "reason": (c.admission or {}).get("reason", "")}
                                 for c in rows if c.severity == "project"],
        "pass_withheld": bool(excluded or kept_nv),
    }
