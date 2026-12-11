"""Life-safety admission (safety.py) and the verdict and score it drives in run.py: rule revision 2026-12-11."""
from pathlib import Path

import pytest
import yaml

from archbench.grader2 import run, safety
from archbench.grader2.model import Check

TASKS = Path(__file__).resolve().parents[3] / "tasks-v2"

TABLE = {"safety": {"id": "test-rules", "requirements": [
    {"check": "Load path to the ground", "disposition": "keep", "source": "code X", "clause": "1.1"},
    {"check": "Bending strength", "disposition": "keep", "inputs_unverified": ["snow"]},
    {"check": "Columns and walls", "disposition": "keep"},
    {"check": "Bearing pressure", "disposition": "exclude", "reason": "soil values are estimates"},
    {"check": "Cantilevers backed", "disposition": "project", "reason": "client constraint"},
    {"check": "escape windows", "disposition": "keep"},
    {"check": "Lateral system", "disposition": "keep"},
]}}


def ls(name, group="structure", score=1.0, passed=None, detail="", weight=1.0, **kw):
    return Check(name, group, score, detail, weight=weight, source="regulations A", passed=passed, **kw)


def code(score=1.0):
    return Check("Footprint", "rules", score, "", source="regulations A")


def brief(score=0.8):
    return Check("Bedrooms", "program", score, "", source="brief")


def graded(checks, spec=TABLE, n_spaces=3):
    summary = safety.apply(checks, spec, run.severity, n_spaces)
    rv = run.review(checks)
    score, cats, _ = run.checklist_score(checks)
    return summary, rv, score, cats


def test_kept_failure_rejects_and_scores_zero():
    cs = [ls("Load path to the ground", score=0.6), code(), brief()]
    s, rv, _, cats = graded(cs)
    assert cs[0].outcome == "FAIL" and cs[0].admission["clause"] == "1.1"
    assert rv["verdict"] == "rejected" and cats["life-safety"] == 0.0
    assert s["verified_failures"] == ["Load path to the ground"]


def test_excluded_failure_withholds_the_pass_but_never_rejects_or_scores():
    cs = [ls("Load path to the ground"), ls("Bearing pressure on the ground", score=0.2), code(), brief()]
    s, rv, _, cats = graded(cs)
    bear = cs[1]
    assert bear.outcome == "NOT_VERIFIED" and bear.severity == "excluded" and bear.admission["diagnostic"] == "FAIL"
    assert rv["verdict"] == "not verified" and rv["passed"] is False
    assert cats["life-safety"] == 1.0                     # only the kept load path counts
    assert s["pass_withheld"] and s["not_verified"][0]["reason"] == "soil values are estimates"


def test_project_requirement_is_listed_apart_and_never_rejects():
    cs = [ls("Load path to the ground"), ls("Cantilevers backed by the floor behind them", score=0.1), code(), brief()]
    s, rv, _, cats = graded(cs)
    assert cs[1].severity == "project" and cs[1].outcome == "FAIL"
    assert rv["verdict"] == "approved" and cats["life-safety"] == 1.0
    assert s["project_requirements"] == [{"check": cs[1].name, "outcome": "FAIL", "reason": "client constraint"}]
    assert any(c["severity"] == "project" for c in rv["comments"])


def test_unlisted_requirement_is_not_admitted():
    cs = [ls("Load path to the ground"), ls("Wind overturning and sliding", score=0.0), code(), brief()]
    _, rv, _, _ = graded(cs)
    assert cs[1].severity == "excluded" and "no recorded source" in cs[1].admission["reason"]
    assert rv["verdict"] == "not verified"


def test_a_failure_without_the_unverified_load_is_verified():
    c = ls("Bending strength of floors and roofs", score=0.3, passed=False)
    c.verified = {"loads_excluded": ["snow"], "passed": False, "score": 0.5, "detail": "worst 1.4"}
    _, rv, _, _ = graded([ls("Load path to the ground"), c, code(), brief()])
    assert c.outcome == "FAIL" and c.score == 0.5 and "without the unverified snow" in c.detail
    assert rv["verdict"] == "rejected"


@pytest.mark.parametrize("full_pass", [True, False])
def test_a_pass_without_the_unverified_load_is_not_verified(full_pass):
    c = ls("Bending strength of floors and roofs", score=1.0 if full_pass else 0.4, passed=full_pass)
    c.verified = {"loads_excluded": ["snow"], "passed": True, "score": 1.0, "detail": "worst 0.8"}
    _, rv, _, cats = graded([ls("Load path to the ground"), c, code(), brief()])
    assert c.outcome == "NOT_VERIFIED" and c.severity == "excluded"
    assert "passes only without the unverified snow" in c.admission["reason"]
    assert rv["verdict"] == "not verified" and cats["life-safety"] == 1.0


def test_missing_evidence_is_not_an_exemption_and_scores_zero():
    cs = [ls("Load path to the ground"), ls("Columns and walls in compression", detail="no loaded columns or walls"),
          code(), brief()]
    _, rv, _, cats = graded(cs)
    assert cs[1].outcome == "NOT_VERIFIED" and cs[1].severity == "life-safety"
    assert cats["life-safety"] == 0.5 and rv["verdict"] == "not verified"


def test_a_check_that_could_not_run_is_not_verified_not_failed():
    cs = [ls("Load path to the ground", score=0.0, detail="structural model failed: ValueError"), code(), brief()]
    _, rv, _, cats = graded(cs)
    assert cs[0].outcome == "NOT_VERIFIED" and rv["verdict"] == "not verified" and cats["life-safety"] == 0.0


def test_not_applicable_needs_positive_evidence():
    na = ls("Lateral system in both directions", detail="not applicable: no seismic design", weight=0.0)
    none = ls("escape windows", group="light", detail="no sleeping rooms")
    graded([ls("Load path to the ground"), na, none, code(), brief()], n_spaces=4)
    assert na.outcome == "NOT_APPLICABLE" and na.severity == "not-applicable"
    assert none.outcome == "NOT_APPLICABLE"               # rooms are declared, none of them for sleeping
    empty = ls("escape windows", group="light", detail="no sleeping rooms")
    graded([empty], n_spaces=0)
    assert empty.outcome == "NOT_VERIFIED"                # nothing declared at all: no evidence


def test_everything_verified_and_passing_is_approved():
    cs = [ls("Load path to the ground"), code(), brief()]
    s, rv, _, _ = graded(cs)
    assert rv["verdict"] == "approved" and not s["pass_withheld"] and s["outcomes"]["PASS"] == 1


def test_without_a_safety_table_v3_1_is_unchanged():
    cs = [ls("Bearing pressure on the ground", score=0.2), code(), brief()]
    assert safety.apply(cs, {}, run.severity, 3) is None
    assert run.review(cs)["verdict"] == "rejected" and not cs[0].outcome


def test_code_failure_of_a_columns_check_stays_code():
    """Slenderness alone is a code matter (structure.py marks it); the admission leaves it alone."""
    c = ls("Columns and walls in compression", score=0.7, passed=False, severity="code")
    graded([ls("Load path to the ground"), c, code(), brief()])
    assert c.severity == "code" and not c.outcome


@pytest.mark.parametrize("task", ["city-lot-house", "meadow-villa", "stream-retreat"])
def test_task_tables_cover_every_life_safety_check_and_cite_kept_ones(task):
    t = yaml.safe_load((TASKS / task / "spec" / "safety.yaml").read_text())["safety"]
    assert t["id"] == "updated-metrics-2026-12-11"
    for r in t["requirements"]:
        assert r["disposition"] in ("keep", "exclude", "project"), r
        if r["disposition"] == "keep":
            assert all(r.get(k) for k in ("source", "clause", "units", "threshold", "applicability")), r
        else:
            assert r.get("reason"), r
    names = {r["check"].lower() for r in t["requirements"]}
    for group in ("structure",):
        for prefix in safety.LIFE_SAFETY[group]:
            if prefix in ("cantilevers backed", "nothing heavy near the cliff") and task != "stream-retreat":
                continue
            assert any(n.startswith(prefix) or prefix.startswith(n) for n in names), (task, prefix)


def test_teammate_lists_are_followed():
    """The dispositions the rule revision names for each project (web2/evaluation-rules.json)."""
    def disp(task):
        t = yaml.safe_load((TASKS / task / "spec" / "safety.yaml").read_text())["safety"]["requirements"]
        return {r["check"]: r["disposition"] for r in t}
    city, meadow, stream = disp("city-lot-house"), disp("meadow-villa"), disp("stream-retreat")
    assert city["Bearing pressure on the ground"] == meadow["Bearing pressure on the ground"] == "exclude"
    assert stream["Bearing pressure on the ground"] == "exclude"
    assert city["Floors above the flood"] == stream["Floors above the flood"] == "exclude"
    assert city["Stairs"] == city["Guards at drops"] == meadow["Stairs"] == "project"
    assert city["Lateral system in both directions"] == city["No soft storey"] == city["Floor diaphragms"] == "exclude"
    assert meadow["Guard openings"] == "exclude" and meadow["Guards at drops"] == "keep"
    assert meadow["Wind overturning and sliding"] == stream["Wind overturning and sliding"] == "exclude"
    assert stream["Cantilevers backed"] == "project" and stream["Nothing heavy near the cliff"] == "exclude"
    assert stream["Stairs"] == stream["Guards at drops"] == stream["Egress"] == stream["escape windows"] == "keep"


def test_a_requirement_the_project_does_not_have_is_not_applicable_and_blocks_nothing():
    na = ls("Cantilevers backed by the floor behind them", weight=0.0,
            detail="not applicable: no backspan rule in this task's regulations")
    table = {"safety": {"requirements": [{"check": "Load path to the ground", "disposition": "keep"}]}}
    _, rv, _, _ = graded([ls("Load path to the ground"), na, code(), brief()], spec=table)
    assert na.outcome == "NOT_APPLICABLE" and na.severity == "not-applicable"
    assert rv["verdict"] == "approved"


def test_missing_deliverables_are_graded_under_the_same_rules(tmp_path):
    from archbench.grader2.site import Site
    site = Site.load(TASKS / "meadow-villa" / "site.json")
    report = run.grade(TABLE, site, tmp_path)
    assert (report["gate"]["passed"], report["score"]) == (False, 0.0)
    assert (report["grader_version"], report["rules"]) == ("4.0", "test-rules")
