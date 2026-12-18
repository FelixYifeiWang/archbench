"""Regulatory review, grader v5.0 (rule review 2026-12-12, web2/evaluation-rules.json).

    summary = safety.apply(checks, spec, base_severity, n_spaces)    # run.py, after every module has run
    safety.blocks(check)                                            # run.review: does this failure reject?

Every life-safety and code check of a task is listed in its `spec/safety.yaml` with three findings and a decision:

- told: was the rule, with its number, in what the model was given (regulations.md, site_report.md, brief.md)?
  stated / partly (the rule is, the method or limit is the grader's) / implied / absent.
- measured: can the grader decide it exactly? exact / conservative (can only fail a design near the limit) /
  approximate / unsound.
- serious: life-safety / basic use / legal limit / comfort / energy / minor.

Decision:
- block: a FAIL rejects the design.
- block-gross: structural strength. A FAIL rejects only when the robust element-level demand / limit
  (`Check.ratio`) reaches `gross_factor` (2.0): the grader's simply supported, member-by-member method is
  conservative, so smaller exceedances are conditions.
- score: a FAIL is a condition: the design still passes, the score drops.
- drop: a note for the reviewer, not scored (not told to the model, unsound, or a duplicate of another check).

`category` (life-safety or code) only sets which score category the check counts in.

Outcomes are PASS, FAIL, NOT_VERIFIED, NOT_APPLICABLE. A module sets NOT_VERIFIED itself when it cannot decide
(nothing drawn to measure, ambiguous geometry, an exception, a result inside the measurement tolerance of the
limit). NOT_VERIFIED and NOT_APPLICABLE never block and are left out of the score: acceptance rests only on what the
design shows and what the model was told. A check missing from the table is scored under its own severity and never
blocks.

One exception, incomplete evidence: a blocking check that cannot decide because the design leaves out what the delivery
contract asks for (a design.json entry and type for every model node, a material for every element, an A-ROOM polygon
for every space, the space built in the model) is a failure of the design, not an uncertainty of the grader. It is
FAIL and blocks (block-gross included), with the reason in admission["incomplete"].

Grader 5.2: a blocking check (block or block-gross) that the grader itself could not decide is marked needs review
(admission["needs_review"]): it still never blocks and is left out of the score, but the report lists it apart from
the conditions left undecided, for a reviewer to settle. A blocking failure also gates its whole score category
(run.checklist_score).
"""
from __future__ import annotations

import math

from .model import Check, clamp01

RULES_ID = "review-2026-12-12"
DECISIONS = ("block", "block-gross", "score", "drop")
GROSS_FACTOR = 2.0

# Life-safety checks by module group and name prefix (lower case): the base severity for specs without a table.
LIFE_SAFETY = {
    "walk": ("stairs", "guards at drops", "guard openings", "egress"),
    "light": ("escape windows", "low sill guards"),
    "structure": ("load path", "bending strength", "shear and punching", "columns and walls", "bearing pressure",
                  "cantilevers backed", "lateral system", "no soft storey", "floor diaphragms", "wind overturning",
                  "floors above the flood", "nothing heavy near the cliff"),
}
OUTCOMES = ("PASS", "FAIL", "NOT_VERIFIED", "NOT_APPLICABLE")
SEVERITIES = ("not-verified", "not-applicable", "excluded", "project")   # severities this module gives

# A pass on absence that is not evidence: nothing found to check because the submission does not provide it.
NO_EVIDENCE = (("columns and walls", "no loaded columns or walls"),)

# Not-verified reasons that come from content the contract requires and the design left out (tasks-v2/_shared/
# contract.md: one design.json entry with a type and a material for every model node; an A-ROOM polygon for every
# space). Phrases as the modules write them; a grader-side uncertainty (tolerance bands, ambiguous readings, raster
# limits, a search that is not a proof) never matches.
INCOMPLETE = ("not drawn (no room polygon)", "nothing built inside its polygon", "rooms not drawn on the plan",
              "no rooms drawn", "no interior room polygons", "no spaces in design.json", "no material in design.json",
              "not named by element id")


def incomplete(reason: str) -> str | None:
    """The phrase of `reason` that marks content the design left out, or None."""
    r = (reason or "").lower()
    return next((p for p in INCOMPLETE if p in r), None)


def by_name(c: Check) -> bool:
    n = c.name.lower()
    return any(n.startswith(k) for k in LIFE_SAFETY.get(c.group, ()))


def regulatory(c: Check, base: str) -> bool:
    """A life-safety or code check, or one reported as not applicable (weight 0) that would be one."""
    if base in ("life-safety", "code"):
        return True
    return base == "info" and c.weight <= 0 and "(informative)" not in c.name and (
        by_name(c) or (c.source or "").lower().startswith("regulations"))


def find(table: list, c: Check) -> dict | None:
    """The table row for a check: the longest `check` that prefixes its name (case ignored), in its group if the
    row names one."""
    n = c.name.lower()
    hits = [r for r in table if n.startswith(str(r.get("check", "")).lower())
            and (not r.get("group") or r["group"] == c.group)]
    return max(hits, key=lambda r: len(str(r["check"]))) if hits else None


def raw_outcome(c: Check, n_spaces: int) -> str:
    """The module's own result read as an outcome (a module may have set it already)."""
    if c.outcome in OUTCOMES:
        return c.outcome
    n, d = c.name.lower(), (c.detail or "").lower()
    if n.endswith("check failed") or n.endswith("module failed to run") or d.startswith("structural model failed"):
        return "NOT_VERIFIED"
    if any(n.startswith(a) and d.startswith(b) for a, b in NO_EVIDENCE):
        return "NOT_VERIFIED"
    if n.startswith("escape windows") and d.startswith("no sleeping rooms"):
        return "NOT_APPLICABLE" if n_spaces > 0 else "NOT_VERIFIED"   # declared rooms, none of them sleeping
    if d.startswith("not applicable"):
        return "NOT_APPLICABLE"
    if d.startswith("not verified"):
        return "NOT_VERIFIED"
    ok = bool(c.passed) if c.passed is not None else clamp01(c.score) >= 0.999
    return "PASS" if ok else "FAIL"


ADMISSION_KEYS = ("told", "where", "measured", "serious", "source", "clause", "threshold", "tolerance", "reason")


def _admission(rule: dict | None) -> dict:
    if rule is None:
        return {"reason": "not in this project's table: scored under its own severity, never blocks"}
    return {k: rule[k] for k in ADMISSION_KEYS if rule.get(k) not in (None, "", [])}


def table_of(spec: dict) -> list | None:
    sp = (spec or {}).get("safety") or {}
    t = sp.get("requirements")
    return t if isinstance(t, list) else None


def rules_id(spec: dict) -> str | None:
    """The id of the rules this spec follows, or None when it has no table (grader v3.1)."""
    t = table_of(spec)
    return None if t is None else str(((spec or {}).get("safety") or {}).get("id", RULES_ID))


def version(spec: dict) -> str:
    t = table_of(spec)
    if t is None:
        return "3.1"
    return "5.3" if any("decision" in r for r in t) else "4.0"   # 5.1 honesty readings, 5.2 gates, 5.3 completeness


def blocks(c: Check) -> bool:
    """Does this check's failure reject the design?"""
    if c.outcome != "FAIL" or c.severity not in ("life-safety", "code"):
        return False
    if c.disposition == "block" or (c.disposition == "block-gross" and (c.admission or {}).get("incomplete")):
        return True
    if c.disposition == "block-gross":
        f = float((c.admission or {}).get("gross_factor", GROSS_FACTOR))
        return c.ratio is not None and math.isfinite(c.ratio) and c.ratio >= f
    return False


def _reason(c: Check) -> str:
    d = (c.detail or "").strip()
    if d.lower().startswith("not verified"):
        d = d.split(":", 1)[-1].strip() if ":" in d[:40] else d
    return d[:240] or "the check could not decide"


def apply(checks: list, spec: dict, base_severity, n_spaces: int) -> dict | None:
    """Classify every regulatory check in place under the task's table. Returns the summary for the report, or None
    when the spec has no table (grader v3.1 behaviour)."""
    table = table_of(spec)
    if table is None:
        return None
    if version(spec) == "4.0":
        raise ValueError("spec/safety.yaml must give each requirement a decision (grader v5.0)")
    rows = []
    for c in checks:
        base = base_severity(c)
        if not regulatory(c, base):
            continue
        rule = find(table, c)
        raw = raw_outcome(c, n_spaces)
        if rule is None:
            decision = "score"
            cat = base if base in ("life-safety", "code") else ("life-safety" if by_name(c) else "code")
        else:
            decision = str(rule.get("decision", "score")).lower()
            if decision not in DECISIONS:
                raise ValueError(f"unknown decision {decision!r} for {rule.get('check')!r}")
            cat = str(rule.get("category") or (base if base in ("life-safety", "code") else "code"))
        c.disposition, c.admission, c.outcome = decision, _admission(rule), raw
        if decision == "block-gross":
            c.admission["gross_factor"] = float((rule or {}).get("gross_factor", GROSS_FACTOR))
        if decision == "drop":
            c.severity = "info"
        elif raw == "NOT_APPLICABLE":
            c.severity = "not-applicable"
        elif raw == "NOT_VERIFIED" and decision in ("block", "block-gross") and incomplete(_reason(c)):
            c.outcome, c.severity, c.passed = "FAIL", cat, False
            c.admission["incomplete"] = _reason(c)
            c.detail = "incomplete: " + c.admission["incomplete"]
        elif raw == "NOT_VERIFIED":
            c.severity, c.passed = "not-verified", None
            c.admission["not_verified"] = _reason(c)
            if decision in ("block", "block-gross"):
                c.admission["needs_review"] = True
        else:
            c.severity, c.passed = cat, raw == "PASS"
        rows.append(c)
    live = [c for c in rows if c.disposition != "drop"]
    counts = {o: sum(1 for c in live if c.outcome == o) for o in OUTCOMES}
    sp = (spec or {}).get("safety") or {}
    return {
        "rules": str(sp.get("id", RULES_ID)),
        "basis": sp.get("basis", ""),
        "outcomes": counts,
        "blocking_failures": [c.name for c in live if blocks(c)],
        "conditions": [c.name for c in live if c.outcome == "FAIL" and not blocks(c)],
        "incomplete": [{"check": c.name, "reason": c.admission["incomplete"]} for c in live
                       if (c.admission or {}).get("incomplete")],
        "not_verified": [{"check": c.name, "reason": c.admission.get("not_verified", "")}
                         for c in live if c.outcome == "NOT_VERIFIED"],
        "needs_review": [{"check": c.name, "reason": c.admission.get("not_verified", "")}
                         for c in live if c.outcome == "NOT_VERIFIED" and c.admission.get("needs_review")],
        "dropped": [{"check": c.name, "outcome": c.outcome, "reason": c.admission.get("reason", "")}
                    for c in rows if c.disposition == "drop"],
    }
