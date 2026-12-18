"""The regulatory review (safety.py) and the verdict and score it drives in run.py: grader v5.0, rule review
2026-12-12."""
from pathlib import Path

import pytest
import yaml

from archbench.grader2 import run, safety
from archbench.grader2.model import Check

TASKS = Path(__file__).resolve().parents[3] / "tasks-v2"

TABLE = {"safety": {"id": "test-rules", "requirements": [
    {"check": "Load path to the ground", "decision": "block", "category": "life-safety", "told": "implied",
     "reason": "a building must stand"},
    {"check": "Bending strength", "decision": "block-gross", "category": "life-safety", "gross_factor": 2.0},
    {"check": "Guards at drops", "group": "walk", "decision": "block", "category": "life-safety"},
    {"check": "Footprint", "decision": "block", "category": "code"},
    {"check": "Stairs", "decision": "score", "category": "code"},
    {"check": "glazing ratio", "decision": "score", "category": "code"},
    {"check": "Levels connected", "decision": "drop", "category": "code", "reason": "duplicate of reach"},
    {"check": "Ground floor level", "group": "structure", "decision": "drop", "category": "code"},
    {"check": "ground floor level", "group": "rules", "decision": "score", "category": "code"},
    {"check": "escape windows", "decision": "block", "category": "life-safety"},
    {"check": "Columns and walls", "decision": "block-gross", "category": "life-safety"},
    {"check": "Floors above the flood", "decision": "block", "category": "life-safety"},
]}}


def ls(name, group="structure", score=1.0, passed=None, detail="", weight=1.0, **kw):
    return Check(name, group, score, detail, weight=weight, source="regulations A", passed=passed, **kw)


def code(name="Footprint", group="rules", score=1.0, **kw):
    return Check(name, group, score, "", source="regulations A", **kw)


def brief(score=0.8):
    return Check("Bedrooms", "program", score, "", source="brief")


def graded(checks, spec=TABLE, n_spaces=3):
    summary = safety.apply(checks, spec, run.severity, n_spaces)
    rv = run.review_v5(checks)
    score, cats, _ = run.checklist_score(checks)
    return summary, rv, score, cats


def test_a_blocking_failure_rejects_and_scores_zero():
    cs = [ls("Load path to the ground", score=0.6), code(), brief()]
    s, rv, _, cats = graded(cs)
    assert cs[0].outcome == "FAIL" and cs[0].disposition == "block" and cs[0].admission["told"] == "implied"
    assert rv["verdict"] == "rejected" and not rv["passed"] and rv["blocking_failed"] == 1
    assert cats["life-safety"] == 0.0 and s["blocking_failures"] == ["Load path to the ground"]


@pytest.mark.parametrize("ratio,verdict", [(2.4, "rejected"), (2.0, "rejected"), (1.9, "conditions"),
                                           (None, "conditions"), (float("inf"), "conditions")])
def test_strength_rejects_only_at_twice_the_limit(ratio, verdict):
    bend = ls("Bending strength of floors and roofs", score=0.9, passed=False, ratio=ratio)
    s, rv, _, cats = graded([ls("Load path to the ground"), bend, code(), brief()])
    assert rv["verdict"] == verdict and rv["passed"] == (verdict != "rejected")
    # grader 5.2: at the gross factor the failure blocks and gates the whole category; below it, a condition
    assert cats["life-safety"] == (0.0 if verdict == "rejected" else 0.5)
    assert (s["blocking_failures"] == [bend.name]) == (verdict == "rejected")
    if ratio is not None:
        text = next(c["text"] for c in rv["comments"] if c["clause"] == bend.name)
        assert text.startswith("worst element at")


def test_score_failures_are_conditions_with_no_cap():
    cs = [ls("Load path to the ground"), brief()] + [code(f"glazing ratio {i}", "light", score=0.5) for i in range(9)]
    _, rv, _, cats = graded(cs)
    assert rv["verdict"] == "conditions" and rv["passed"] and rv["conditions"] == 9 and rv["blocking_failed"] == 0
    assert cats["code"] == 0.0


def test_a_check_the_module_could_not_decide_never_blocks_and_is_not_scored():
    nv = ls("Guards at drops", group="walk", score=0.0, outcome="NOT_VERIFIED",
            detail="not verified: the edge runs along a joint the raster cannot resolve")
    cs = [ls("Load path to the ground"), nv, code(), brief()]
    s, rv, _, cats = graded(cs)
    assert nv.severity == "not-verified" and nv.passed is None
    assert rv["verdict"] == "approved" and rv["not_verified"] == 1 and cats["life-safety"] == 1.0
    assert s["not_verified"] == [{"check": nv.name, "reason": "the edge runs along a joint the raster cannot resolve"}]


@pytest.mark.parametrize("name,group,detail", [
    ("Load path to the ground", "structure", "not verified: E01 (no structural material: no material in design.json)"),
    ("Guards at drops", "walk", "not verified: no rooms drawn on the plan"),
    ("escape windows", "light", "not verified: BED1 not drawn (no room polygon)"),
])
def test_a_blocking_check_the_design_left_no_evidence_for_rejects(name, group, detail):
    nv = ls(name, group=group, score=0.0, detail=detail)
    s, rv, _, _ = graded([nv, code(), brief()])
    assert nv.outcome == "FAIL" and nv.passed is False and nv.admission["incomplete"] == detail.split(": ", 1)[1]
    assert rv["verdict"] == "rejected" and s["blocking_failures"] == [name] and s["not_verified"] == []
    assert nv.detail.startswith("incomplete: ")
    text = next(c["text"] for c in rv["comments"] if c["clause"] == name)
    assert text.startswith("incomplete: the design does not give what the delivery contract asks for")


def test_a_gross_only_check_the_design_left_no_evidence_for_rejects_without_a_ratio():
    why = "would govern but cannot be checked: R01 (no structural material: no material in design.json)."
    nv = ls("Bending strength of floors and roofs", score=0.0, detail="not verified: " + why)
    s, rv, _, _ = graded([ls("Load path to the ground"), nv, code(), brief()])
    assert nv.outcome == "FAIL" and nv.ratio is None and rv["verdict"] == "rejected"
    assert s["incomplete"] == [{"check": nv.name, "reason": why}]


@pytest.mark.parametrize("decision_check,detail", [
    ("glazing ratio", "not verified: no room polygons to measure"),                       # score, not blocking
    ("Guards at drops", "not verified: the edge lies within the 0.15 m tolerance band"),  # grader-side doubt
    ("Load path to the ground", "structural model failed: ValueError"),                    # grader error
    ("Load path to the ground", "not verified: W01 (typed other)"),                        # 'other' is a contract type
    ("Load path to the ground", "not verified: R01 (no structural material: 'render' is not structural)"),
    ("Columns and walls in compression", "not verified: no columns or walls in the model"),  # may all be 'other'
    ("Floors above the flood", "not verified: S07 not measured (part of it has no floor drawn)"),
])
def test_an_undecided_check_rejects_only_when_blocking_and_the_design_left_the_evidence_out(decision_check, detail):
    group = {"Guards at drops": "walk", "glazing ratio": "light"}.get(decision_check, "structure")
    nv = ls(decision_check, group=group, score=0.0, detail=detail)
    _, rv, _, _ = graded([nv, code(), brief()])
    assert nv.outcome == "NOT_VERIFIED" and rv["verdict"] == "approved" and "incomplete" not in nv.admission


def test_a_detail_starting_not_verified_is_read_as_not_verified():
    c = code("glazing ratio", "light", score=0.0)
    c.detail = "not verified: no room polygons to measure"
    graded([c])
    assert c.outcome == "NOT_VERIFIED"


def test_a_dropped_check_is_a_note_and_not_scored():
    lv = code("Levels connected", "walk", score=0.0)
    cs = [ls("Load path to the ground"), lv, code(), brief()]
    s, rv, _, cats = graded(cs)
    assert lv.severity == "info" and lv.outcome == "FAIL" and rv["verdict"] == "approved" and cats["code"] == 1.0
    assert s["dropped"][0]["reason"] == "duplicate of reach"
    assert any(c["severity"] == "note" and c["clause"] == "Levels connected" for c in rv["comments"])


def test_the_group_tells_two_checks_with_the_same_name_apart():
    st = code("Ground floor level", "structure", score=0.0)
    ru = code("ground floor level (Perda 14/2018 art. 54)", "rules", score=0.0)
    graded([st, ru])
    assert st.disposition == "drop" and ru.disposition == "score"


def test_a_check_missing_from_the_table_is_scored_and_never_blocks():
    w = ls("Wind overturning and sliding", score=0.0)
    cs = [ls("Load path to the ground"), w, code(), brief()]
    _, rv, _, cats = graded(cs)
    assert w.disposition == "score" and w.severity == "life-safety" and "never blocks" in w.admission["reason"]
    assert rv["verdict"] == "conditions" and cats["life-safety"] == 0.5


def test_a_check_that_could_not_run_is_not_verified_not_failed():
    cs = [ls("Load path to the ground", score=0.0, detail="structural model failed: ValueError"), code(), brief()]
    _, rv, _, cats = graded(cs)
    assert cs[0].outcome == "NOT_VERIFIED" and rv["verdict"] == "approved" and cats["life-safety"] is None


def test_no_loaded_columns_is_not_evidence_of_a_pass():
    c = ls("Columns and walls in compression", detail="no loaded columns or walls")
    graded([ls("Load path to the ground"), c, code(), brief()])
    assert c.outcome == "NOT_VERIFIED" and c.severity == "not-verified"


def test_not_applicable_needs_positive_evidence():
    na = ls("Lateral system in both directions", detail="not applicable: no seismic design", weight=0.0)
    none = ls("escape windows", group="light", detail="no sleeping rooms")
    graded([ls("Load path to the ground"), na, none, code(), brief()], n_spaces=4)
    assert na.outcome == "NOT_APPLICABLE" and na.severity == "not-applicable"
    assert none.outcome == "NOT_APPLICABLE"               # rooms are declared, none of them for sleeping
    empty = ls("escape windows", group="light", detail="no sleeping rooms")
    graded([empty], n_spaces=0)
    assert empty.outcome == "NOT_VERIFIED"                # nothing declared at all: no evidence


def test_everything_passing_is_approved():
    cs = [ls("Load path to the ground"), code(), brief()]
    s, rv, _, _ = graded(cs)
    assert rv["verdict"] == "approved" and s["outcomes"]["PASS"] == 2 and not s["not_verified"]


def test_without_a_table_v3_1_is_unchanged():
    cs = [ls("Bearing pressure on the ground", score=0.2), code(), brief()]
    assert safety.apply(cs, {}, run.severity, 3) is None
    assert run.review(cs)["verdict"] == "rejected" and not cs[0].outcome


def test_a_table_without_decisions_is_refused():
    old = {"safety": {"requirements": [{"check": "Load path to the ground", "disposition": "keep"}]}}
    with pytest.raises(ValueError):
        safety.apply([ls("Load path to the ground")], old, run.severity, 3)


EXPECTED = {   # the audit's decisions (web2/evaluation-rules.json), spot checks per task
    "city-lot-house": {"Guards at drops": "block", "Stairs": "score", "KDB building coverage": "block",
                       "Reach on foot": "block", "Levels connected": "drop", "Wall slenderness": "drop",
                       "Bearing pressure on the ground": "block-gross", "Floors above the flood": "block",
                       "Differential settlement": "drop", "2,000 l water tank up high": "score",
                       "cars reach every parking space and leave": "score", "privacy": "score"},
    "meadow-villa": {"Guards at drops": "block", "Guard openings": "block", "low sill guards": "block",
                     "within the survey area": "block", "envelope U: walls": "score",
                     "Wind overturning and sliding": "drop", "drop-off at the entrance": "score"},
    "stream-retreat": {"Egress": "block", "escape windows": "block", "within the survey area": "drop",
                       "Floodway kept clear": "block", "hemlocks kept clear": "block",
                       "Cantilevers backed by the floor behind them": "score", "envelope U: roofs": "score"},
}


def _table(task):
    return yaml.safe_load((TASKS / task / "spec" / "safety.yaml").read_text())["safety"]


@pytest.mark.parametrize("task", sorted(EXPECTED))
def test_task_tables_give_every_check_its_three_findings_and_a_decision(task):
    t = _table(task)
    assert t["id"] == safety.RULES_ID
    for r in t["requirements"]:
        assert r["decision"] in safety.DECISIONS and r["category"] in ("life-safety", "code"), r
        assert all(r.get(k) for k in ("check", "group", "told", "measured", "serious", "reason")), r
        if r["decision"] == "block-gross":
            assert r["gross_factor"] == 2.0
    got = {r["check"]: r["decision"] for r in t["requirements"]}
    for name, decision in EXPECTED[task].items():
        assert got[name] == decision, (task, name)


# Every regulatory check name the modules reported in the v4.0 regrade (results of 11 Dec 2026), plus the checks
# v5.0 splits out: each must find its row.
NAMES = {
    "*": [("structure", "Load path to the ground"), ("structure", "Bending strength of floors and roofs"),
          ("structure", "Shear and punching of floors and roofs"), ("structure", "Columns and walls in compression"),
          ("structure", "Wall slenderness"), ("structure", "Deflection of floors and roofs"),
          ("structure", "Footing depth"), ("structure", "Bearing pressure on the ground"),
          ("structure", "Floors above the flood"), ("structure", "Lateral system in both directions"),
          ("structure", "Lateral wall area"), ("structure", "No soft storey"), ("structure", "Floor diaphragms"),
          ("structure", "Wind overturning and sliding"), ("structure", "Cantilevers backed by the floor behind them"),
          ("walk", "Reach on foot: spaces reachable from the site access"), ("walk", "Levels connected"),
          ("walk", "Door clear width"), ("walk", "Door clear height"), ("walk", "Stairs"),
          ("walk", "Guards at drops"), ("walk", "Ramps"), ("vehicle", "cars reach every parking space and leave"),
          ("light", "ceiling height"), ("light", "glazing ratio"),
          ("rules", "roof falls and no ponding (B)")],
    "city-lot-house": [
        ("structure", "Differential settlement"), ("structure", "Ground floor level"), ("light", "openable ratio"),
        ("light", "cross ventilation"), ("light", "privacy"), ("light", "rain shelter"),
        ("program", "9 m2 of floor per person sleeping (Kepmen 403/2002)"),
        ("rules", "2,000 l water tank up high (B)"), ("rules", "KDB building coverage (RDTR)"),
        ("rules", "KDH green area (RDTR)"), ("rules", "KLB floor area ratio (RDTR)"),
        ("rules", "boundary walls at most 7 m (Perda 6/2023)"),
        ("rules", "boundary walls without openings (Perda 6/2023)"),
        ("rules", "front building line GSB 3.0 m (RDTR)"), ("rules", "ground floor level (Perda 14/2018 art. 54)"),
        ("rules", "infiltration wells (art. 62, 75; SNI 03-2453-2002)"),
        ("rules", "open courts for light and air (Perda 6/2023)"), ("rules", "rear clearance 1.5 m (Perda 6/2023)"),
        ("rules", "storeys (Perda 5/2022 art. 102)"), ("rules", "street fence (Perda 6/2023)"),
        ("rules", "within the lot")],
    "meadow-villa": [
        ("light", "daylight"), ("light", "fresh air"), ("light", "low sill guards"), ("light", "sun living"),
        ("program", "space per person (CCH R.156-1)"), ("rules", "emprise au sol (PLUi UX 2.2)"),
        ("rules", "envelope U: roofs (B)"), ("rules", "envelope U: walls (B)"), ("rules", "envelope U: windows (B)"),
        ("rules", "fences at most 2 m (PLUi)"), ("rules", "height above natural ground (PLUi UX 2.5.1)"),
        ("rules", "parking spaces (general rules 5.2)"), ("rules", "pleine terre (PLUi UX 3)"),
        ("rules", "within the survey area"), ("vehicle", "drop-off at the entrance under cover, then on to the garage"),
        ("walk", "Guard openings (gaps)")],
    "stream-retreat": [
        ("light", "escape windows"), ("light", "openable ratio"), ("structure", "Floodway kept clear"),
        ("structure", "Nothing heavy near the cliff edge"), ("rules", "earth disturbance under 1 acre (Ch. 102)"),
        ("rules", "envelope U: roofs (IECC)"), ("rules", "envelope U: walls (IECC)"),
        ("rules", "envelope U: windows (IECC)"), ("rules", "height above mean perimeter ground (zoning)"),
        ("rules", "hemlocks kept clear (B)"), ("rules", "no fill or paving within 2 m of the water (B)"),
        ("rules", "within the survey area"), ("walk", "Egress"), ("walk", "Hallway width")],
}


@pytest.mark.parametrize("task", sorted(EXPECTED))
def test_every_reported_check_finds_its_row(task):
    table = _table(task)["requirements"]
    for group, name in NAMES["*"] + NAMES[task]:
        assert safety.find(table, Check(name, group, 1.0)) is not None, (task, name)


def test_missing_deliverables_are_graded_under_the_same_rules(tmp_path):
    from archbench.grader2.site import Site
    site = Site.load(TASKS / "meadow-villa" / "site.json")
    report = run.grade(TABLE, site, tmp_path)
    assert (report["gate"]["passed"], report["score"]) == (False, 0.0)
    assert (report["grader_version"], report["rules"]) == ("5.3", "test-rules")


# ---- grader 5.2: category gates (WatchYourSTEP's category-level gating, ALE's gate-and-score)

def test_a_blocking_life_safety_failure_zeroes_life_safety_and_nothing_else():
    cs = [ls("Load path to the ground"), ls("Guards at drops", group="walk", score=0.0),
          ls("Columns and walls in compression"), ls("Floors above the flood"),
          code(), code("Stairs", "walk", score=0.0), brief(0.8)]
    _, rv, score, cats = graded(cs)
    assert rv["verdict"] == "rejected"
    assert cats == {"life-safety": 0.0, "code": 0.5, "brief": 0.8, "drawings": None}
    assert score == pytest.approx((0.4 * 0 + 0.2 * 0.5 + 0.3 * 0.8) / 0.9)


def test_a_blocking_code_failure_zeroes_code_and_nothing_else():
    cs = [ls("Load path to the ground"), code(score=0.0), code("Stairs", "walk"), brief(0.8)]
    _, rv, _, cats = graded(cs)
    assert rv["verdict"] == "rejected" and cats["code"] == 0.0 and cats["life-safety"] == 1.0


def test_a_condition_keeps_its_category_s_partial_credit():
    cs = [ls("Load path to the ground"), ls("Bending strength of floors and roofs", score=0.9, passed=False, ratio=1.5),
          code(), code("Stairs", "walk", score=0.0), brief(0.8)]
    _, rv, _, cats = graded(cs)
    assert rv["verdict"] == "conditions" and cats["life-safety"] == 0.5 and cats["code"] == 0.5


def test_a_check_failed_as_incomplete_gates_its_category():
    nv = ls("escape windows", group="light", score=0.0, detail="not verified: BED1 not drawn (no room polygon)")
    _, rv, _, cats = graded([ls("Load path to the ground"), nv, code(), brief()])
    assert rv["verdict"] == "rejected" and cats["life-safety"] == 0.0


def test_brief_and_drawings_keep_partial_credit_when_a_category_is_gated():
    draw = Check("Plan geometry", "drawings", 0.6, "", source="contract", severity="drawings")
    cs = [ls("Load path to the ground", score=0.0), code(score=0.0), brief(0.7), draw]
    _, _, score, cats = graded(cs)
    assert cats == {"life-safety": 0.0, "code": 0.0, "brief": 0.7, "drawings": 0.6}
    assert score == pytest.approx(0.3 * 0.7 + 0.1 * 0.6)


def test_a_gated_category_is_not_charged_twice():
    one = [ls("Load path to the ground", score=0.0), ls("Floors above the flood"), code(), brief()]
    many = [ls("Load path to the ground", score=0.0), ls("Floors above the flood", score=0.0),
            ls("Guards at drops", group="walk", score=0.0), ls("Wind overturning and sliding", score=0.0), code(),
            brief()]
    s1, s2 = graded(one)[2], graded(many)[2]
    assert s1 == s2                                       # the gate replaces the per-check deductions in its category
    assert run.category_gates(many) == {"life-safety": ["Load path to the ground", "Floors above the flood",
                                                        "Guards at drops"], "code": []}


def test_the_ungated_share_is_kept_for_the_report():
    cs = [ls("Load path to the ground", score=0.0), ls("Floors above the flood"), ls("Guards at drops", group="walk"),
          ls("Columns and walls in compression"), code(), brief()]
    graded(cs)
    _, cats, _ = run.checklist_score(cs, gate=False)
    assert cats["life-safety"] == 0.75 and run.checklist_score(cs)[1]["life-safety"] == 0.0


def test_a_blocking_check_the_grader_could_not_decide_needs_review():
    nv = ls("Guards at drops", group="walk", score=0.0, outcome="NOT_VERIFIED",
            detail="not verified: the edge lies within the 0.15 m tolerance band")
    sc = ls("glazing ratio", group="light", score=0.0, detail="not verified: no room polygons to measure")
    cs = [ls("Load path to the ground"), nv, code(), sc, brief()]
    s, rv, _, cats = graded(cs)
    assert nv.outcome == "NOT_VERIFIED" and nv.admission.get("needs_review") is True
    assert "needs_review" not in sc.admission                      # a condition left undecided is only not verified
    assert rv["verdict"] == "approved" and rv["passed"]            # never blocks, never gates
    assert rv["needs_review"] == 1 and rv["not_verified"] == 2 and cats["life-safety"] == 1.0
    assert s["needs_review"] == [{"check": nv.name, "reason": "the edge lies within the 0.15 m tolerance band"}]
    kinds = {c["clause"]: c["severity"] for c in rv["comments"]}
    assert kinds[nv.name] == "needs review" and kinds[sc.name] == "not verified"


def test_a_blocking_check_failed_as_incomplete_does_not_need_review():
    nv = ls("escape windows", group="light", score=0.0, detail="not verified: BED1 not drawn (no room polygon)")
    s, rv, _, _ = graded([nv, code(), brief()])
    assert rv["needs_review"] == 0 and s["needs_review"] == [] and "needs_review" not in nv.admission


# ---- grader 5.3: completeness (a design cannot keep its life-safety and code credit by building less)

def _sub(required, built):
    from types import SimpleNamespace
    return SimpleNamespace(program_required=required, space_built=built)


def _req(key, count=1, spaces=(), kind="space", count_by="rooms", occupants=None, fixtures=0):
    r = {"key": key, "label": key, "count": count, "kind": kind, "count_by": count_by}
    if kind == "fixture":
        r["fixtures"] = fixtures
    else:
        r["spaces"] = list(spaces)
        r["occupants"] = occupants or {s: 1.0 for s in spaces}
    return r


def test_completeness_counts_only_required_spaces_that_are_built():
    req = [_req("bed", 3, ["B1", "B2", "B3"]), _req("bath", 2, ["T1"]), _req("kitchen", 1, ["K1"])]
    built = {"B1": "built", "B2": "not drawn (no room polygon)", "B3": "nothing built inside its polygon",
             "T1": "built", "K1": "built"}
    share, detail = run.completeness(_sub(req, built))
    assert share == pytest.approx(3 / 6)                   # B1, T1, K1 of 3 + 2 + 1
    assert "3/6" in detail and "bed 1/3" in detail and "bath 1/2" in detail


def test_completeness_counts_fixtures_and_occupants_and_caps_each_requirement():
    req = [_req("tank", 1, kind="fixture", fixtures=2),
           _req("sleep", 4, ["B1", "B2"], count_by="occupants", occupants={"B1": 2.0, "B2": 3.0}),
           _req("bed", 1, ["B1", "B3"])]
    built = {"B1": "built", "B2": "built", "B3": "built"}
    assert run.completeness(_sub(req, built))[0] == pytest.approx(1.0)
    built["B2"] = "nothing built inside its polygon"
    assert run.completeness(_sub(req, built))[0] == pytest.approx((1 + 2 + 1) / 6)


@pytest.mark.parametrize("required,built", [(None, {"B1": "built"}), ([_req("bed", 1, ["B1"])], None), ([], {})])
def test_completeness_is_unknown_without_both_records(required, built):
    assert run.completeness(_sub(required, built))[0] is None


def test_completeness_scales_life_safety_and_code_only():
    draw = Check("Plan geometry", "drawings", 0.6, "", source="contract", severity="drawings")
    cs = [ls("Load path to the ground"), ls("Floors above the flood"), code(), code("Stairs", "walk", score=0.0),
          brief(0.7), draw]
    graded(cs)
    score, cats, _ = run.checklist_score(cs, completeness=0.25)
    assert cats == {"life-safety": 0.25, "code": 0.125, "brief": 0.7, "drawings": 0.6}
    assert score == pytest.approx(0.4 * 0.25 + 0.2 * 0.125 + 0.3 * 0.7 + 0.1 * 0.6)
    assert run.checklist_score(cs, completeness=None)[1]["life-safety"] == 1.0


def test_completeness_leaves_a_gated_category_at_zero():
    cs = [ls("Load path to the ground", score=0.0), ls("Floors above the flood"), code(), brief()]
    graded(cs)
    cats = run.checklist_score(cs, completeness=0.5)[1]
    assert cats["life-safety"] == 0.0 and cats["code"] == 0.5
    assert run.checklist_score(cs, gate=False, completeness=0.5)[1]["life-safety"] == 0.25
