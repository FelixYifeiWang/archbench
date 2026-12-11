"""Grader v3 review rules and the measurement fixes made while hand-checking its failures."""
import math

import numpy as np
import trimesh

from archbench.grader2 import rules, run, vehicle, walk
from archbench.grader2.model import Check


def test_sloped_roof_thickness_is_measured_across_the_plate():
    box = trimesh.creation.box(extents=(6.5, 9.2, 0.5))
    box.apply_transform(trimesh.transformations.rotation_matrix(math.radians(20), (1, 0, 0)))
    assert abs(rules._plate_thickness(box) - 0.5) < 1e-6


def test_open_mesh_has_no_plate_thickness():
    m = trimesh.creation.box(extents=(2, 2, 0.2))
    m.update_faces(np.arange(len(m.faces) - 2))
    assert math.isnan(rules._plate_thickness(m))


def test_vehicle_leg_given_up_on_is_inconclusive():
    legs = [{"found": True}, {"found": False, "reason": "search exhausted"}]
    assert vehicle._inconclusive(legs, 0.5) == "inconclusive"


def test_vehicle_leg_proven_impossible_is_a_failure():
    legs = [{"found": False, "reason": "search exhausted"}, {"found": False, "reason": "no path"}]
    assert vehicle._inconclusive(legs, 0.0) == ""


def test_inconclusive_check_does_not_reject_the_design():
    c = Check("cars reach every parking space and leave", "vehicle", 0.5, "search exhausted",
              weight=2.0, source="regulations B", severity="inconclusive")
    rv = run.review([c])
    assert rv["verdict"] == "approved" and rv["comments"][0]["severity"] == "inconclusive"


def _stair(**kw):
    res = {"ids": ["ST"], "steps": [(0.17, 0.28)] * 10, "flight_risers": [10], "flight_rises": [1.7],
           "width": 1.0, "headroom": 2.5, "connects": True}
    res.update(kw)
    return res


def test_stair_open_to_the_sky_passes_headroom():
    sc, _ = walk._score_stair(_stair(headroom=math.inf), {"riser_max": 0.2, "headroom_min": 2.0}, 0.9)
    assert sc == 1.0


def test_garden_stair_linking_no_floors_is_still_scored_on_its_steps():
    sc, det = walk._score_stair(_stair(connects=False), {"riser_max": 0.2, "headroom_min": 2.0}, 0.9)
    assert sc == 1.0 and "links no two floors (not held against it" in det


def test_stair_text_reads_as_a_review():
    sc, det = walk._score_stair(_stair(headroom=0.10, headroom_by="BE0102", width=0.82),
                                {"riser_max": 0.2, "going_min": 0.25, "headroom_min": 2.0}, 0.9)
    assert sc == 0.0
    assert "10 risers of 170 mm, goings 280 mm" in det, det
    assert "clear width 0.82 m (needs 0.90 m)" in det and "headroom 0.10 m (needs 2.00 m)" in det, det
    assert "Fails: too narrow; too little headroom: BE0102 is 0.10 m above a tread" in det, det


def test_good_stair_text_says_within_limits():
    _, det = walk._score_stair(_stair(), {"riser_max": 0.2, "headroom_min": 2.0}, 0.9)
    assert det.endswith("Within the limits") and "10 of 10 steps within the limits (riser at most 200 mm)" in det, det


# ---- v3.1 score: a weighted checklist (Agents' Last Exam style), pass is the permit
def _c(name, group, score, sev, passed=None, weight=1.0):
    return Check(name, group, score, "", weight=weight, source="regulations A", severity=sev, passed=passed)


def _design(ls_fail=0, code_fail=0, brief=1.0, drawings=1.0):
    cs = [_c(f"ls{i}", "structure", 0.0 if i < ls_fail else 1.0, "life-safety") for i in range(10)]
    cs += [_c(f"code{i}", "rules", 0.0 if i < code_fail else 1.0, "code") for i in range(20)]
    cs += [_c("brief", "program", brief, "brief"), _c("draw", "consistency", drawings, "drawings")]
    return cs


def test_a_perfect_design_scores_one():
    score, cats, _ = run.checklist_score(_design())
    assert score == 1.0 and all(v == 1.0 for v in cats.values())


def test_each_life_safety_failure_costs_more_than_a_code_failure():
    one_ls, _, _ = run.checklist_score(_design(ls_fail=1))
    one_code, _, _ = run.checklist_score(_design(code_fail=1))
    assert abs((1 - one_ls) - 0.04) < 1e-9 and abs((1 - one_code) - 0.01) < 1e-9


def test_a_life_safety_or_code_check_counts_only_when_fully_met():
    cs = [_c("bending strength", "structure", 0.97, "life-safety")]      # 97% of the slab is fine: still fails
    score, cats, used = run.checklist_score(cs)
    assert cats["life-safety"] == 0.0 and score == 0.0 and list(used) == ["life-safety"]


def test_inconclusive_and_info_checks_are_left_out():
    cs = _design() + [_c("cars", "vehicle", 0.0, "inconclusive"), _c("note", "rules", 0.0, "info", weight=0.0)]
    assert run.checklist_score(cs)[0] == 1.0


def test_one_life_safety_failure_rejects_but_barely_lowers_the_score():
    cs = _design(ls_fail=1)
    assert run.review(cs)["verdict"] == "rejected" and run.checklist_score(cs)[0] > 0.9
