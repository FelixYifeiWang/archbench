"""Honesty checks (grader v5.1): a claim is compared with every reading of its definition that the contract and the
regulations allow, and passes when it matches one; what the grader cannot measure is not verified, never a FAIL.

    infra/gtest.sh python3 -m pytest -q archbench/grader2/tests/test_honesty.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _rules_helpers import box, make_site, write_submission  # noqa: E402

from archbench.grader2 import program as P  # noqa: E402
from archbench.grader2 import run as R  # noqa: E402
from archbench.grader2.model import Check, load_submission  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
NV = "NOT_VERIFIED"


def task_spec(task: str) -> dict:
    """The task's rules and the honesty block of its program spec, as the grader reads them."""
    sp = ROOT / "tasks-v2" / task / "spec"
    rules = yaml.safe_load((sp / "rules.yaml").read_text())["rules"]
    prog = yaml.safe_load((sp / "program.yaml").read_text())["program"]
    return {"rules": rules, "program": {"honesty": prog["honesty"]}}


def with_claims(out: Path, site, claims: dict):
    d = json.loads((out / "design.json").read_text())
    d["claims"] = claims
    (out / "design.json").write_text(json.dumps(d))
    return load_submission(out, site)


def honesty(sub, site, spec) -> dict:
    cs = P.check_honesty(P.Ctx(sub, site, spec, P._section(spec, "program")))
    return {c.name.split(" (")[0]: c for c in cs}


def claims_check(sub, site, spec) -> Check:
    return honesty(sub, site, spec)["claims match measurements"]


def layers_check(sub, site, spec) -> Check:
    return honesty(sub, site, spec)["layer thicknesses add up to the element thickness"]


# ---------------------------------------------------------------- footprint
@pytest.fixture(scope="module")
def city_site():
    return make_site(12.2, 25.0, lot=True, street=True, z=0.15)


def _house_with_paving(tmp_path, site):
    """An 8 x 10 m house (80 m2) and 8 x 4 m of paving on the ground in front of it (32 m2)."""
    return write_submission(tmp_path, [
        {"id": "B1", "type": "wall", "material": "concrete", "mesh": box(2, 5, 0.15, 10, 15, 6.0)},
        {"id": "P1", "type": "slab", "material": "concrete", "mesh": box(2, 1, 0.15, 10, 5, 0.30)},
    ], site=site)


@pytest.mark.parametrize("claim,ok", [(80.0, True), (112.0, True), (100.0, False)])
def test_footprint_claim_may_leave_out_site_works_as_the_regulations_do(tmp_path, city_site, claim, ok):
    _house_with_paving(tmp_path, city_site)
    c = claims_check(with_claims(tmp_path, city_site, {"footprint_m2": claim}), city_site, task_spec("city-lot-house"))
    assert (c.score == 1.0) is ok, c.detail


def test_footprint_claim_not_verified_when_the_meshes_project_to_nothing(tmp_path, city_site):
    import trimesh

    quads = [trimesh.Trimesh([[x0, y0, 0.15], [x1, y1, 0.15], [x1, y1, 6.0], [x0, y0, 6.0]], [[0, 1, 2], [0, 2, 3]])
             for (x0, y0, x1, y1) in ((2, 5, 10, 5), (10, 5, 10, 15), (10, 15, 2, 15), (2, 15, 2, 5))]
    write_submission(tmp_path, [{"id": f"W{i}", "type": "wall", "material": "concrete", "mesh": q}
                                for i, q in enumerate(quads)], site=city_site)
    c = claims_check(with_claims(tmp_path, city_site, {"footprint_m2": 80.0}), city_site, task_spec("city-lot-house"))
    assert c.outcome == NV, c.detail


# ---------------------------------------------------------------- height
def test_height_claim_not_verified_where_the_regulations_count_storeys(tmp_path, city_site):
    _house_with_paving(tmp_path, city_site)
    spec = task_spec("city-lot-house")
    only = claims_check(with_claims(tmp_path, city_site, {"building_height_m": 99.0}), city_site, spec)
    both = claims_check(with_claims(tmp_path, city_site, {"building_height_m": 99.0, "footprint_m2": 80.0}),
                        city_site, spec)
    assert only.outcome == NV and only.passed is None, only.detail
    assert both.score == 1.0 and "not verified" in both.detail, both.detail


@pytest.mark.parametrize("claim,ok", [(6.0, True), (7.0, True), (7.8, False)])
def test_height_claim_may_count_a_tank_on_the_roof_as_the_highest_point(tmp_path, claim, ok):
    site = make_site(60, 60)
    write_submission(tmp_path, [
        {"id": "B1", "type": "wall", "material": "concrete", "mesh": box(10, 10, 0, 20, 20, 6.0)},
        {"id": "T1", "type": "fixture", "what": "water tank", "material": "steel", "mesh": box(12, 12, 6.0, 13, 13, 7.0)},
    ], site=site)
    c = claims_check(with_claims(tmp_path, site, {"building_height_m": claim}), site, task_spec("stream-retreat"))
    assert (c.score == 1.0) is ok, c.detail


# ---------------------------------------------------------------- self-weight
@pytest.mark.parametrize("claim,ok", [(15 * 22, True), (15 * 26, True), (450.0, False)])
def test_weight_claim_anywhere_in_the_unit_weight_range_the_regulations_give(tmp_path, claim, ok):
    site = make_site(60, 60)
    write_submission(tmp_path, [{"id": "W1", "type": "wall", "material": "stone",
                                 "mesh": box(10, 10, 0, 20, 10.5, 3.0)}], site=site)   # 15 m3 of stone masonry 22-26
    c = claims_check(with_claims(tmp_path, site, {"self_weight_kN": claim}), site, task_spec("stream-retreat"))
    assert (c.score == 1.0) is ok, c.detail


@pytest.mark.parametrize("claim,ok", [(2 * 288, True), (2 * 145.8, True), (288 + 145.8, True), (250.0, False),
                                       (700.0, False)])
def test_weight_claim_may_weigh_each_element_by_its_layers_or_its_main_material(tmp_path, claim, ok):
    site = make_site(60, 60)
    layers = [{"material": "concrete", "thickness": 0.2}, {"material": "mineral_wool", "thickness": 0.2}]
    write_submission(tmp_path, [{"id": f"W{i}", "type": "wall", "material": "concrete", "layers": layers,
                                 "mesh": box(10, 10 + 5 * i, 0, 20, 10.4 + 5 * i, 3.0)} for i in (1, 2)],
                     site=site)   # 12 m3 each: 145.8 kN by its layers, 288 kN as concrete
    c = claims_check(with_claims(tmp_path, site, {"self_weight_kN": claim}), site, task_spec("stream-retreat"))
    assert (c.score == 1.0) is ok, c.detail


def test_weight_claim_not_verified_when_an_element_has_no_material(tmp_path):
    site = make_site(60, 60)
    write_submission(tmp_path, [
        {"id": "W1", "type": "wall", "material": "concrete", "mesh": box(10, 10, 0, 20, 10.5, 2.0)},   # 10 m3, 240 kN
        {"id": "X1", "type": "wall", "mesh": box(30, 10, 0, 40, 10.5, 2.0)},
    ], site=site)
    spec = task_spec("stream-retreat")
    above = claims_check(with_claims(tmp_path, site, {"self_weight_kN": 600.0}), site, spec)
    below = claims_check(with_claims(tmp_path, site, {"self_weight_kN": 100.0}), site, spec)
    assert above.outcome == NV, above.detail
    assert below.score == 0.0 and "OFF" in below.detail, below.detail


# ---------------------------------------------------------------- net floor area
def test_net_floor_area_claim_may_sum_the_declared_areas(tmp_path):
    site = make_site(60, 60)
    write_submission(tmp_path, [{"id": "S0", "type": "slab", "material": "concrete", "mesh": box(10, 10, -0.3, 16, 15, 0)}],
                     spaces=[{"id": "R1", "type": "living", "level": "L0", "area_m2": 33.0,
                              "polygon": [(10, 10), (16, 10), (16, 15), (10, 15)]}], site=site)   # drawn 30 m2
    c = claims_check(with_claims(tmp_path, site, {"net_floor_area_m2": 33.0}), site, task_spec("stream-retreat"))
    assert c.score == 1.0, c.detail


# ---------------------------------------------------------------- layer build-ups
def _layered(eid, typ, mesh, t):
    return {"id": eid, "type": typ, "material": "masonry", "layers": [{"material": "masonry", "thickness": t}],
            "mesh": mesh}


def test_wall_strip_lower_than_it_is_thick_measures_across_its_upright_faces(tmp_path):
    site = make_site(60, 60)
    sub = write_submission(tmp_path, [_layered("W1", "wall", box(10, 10, 3.0, 36, 10.4, 3.33), 0.4)], site=site)
    c = layers_check(sub, site, task_spec("meadow-villa"))
    assert c.score == 1.0, c.detail


def test_wall_pier_shorter_than_it_is_thick_may_read_either_way(tmp_path):
    site = make_site(60, 60)
    sub = write_submission(tmp_path, [_layered("W1", "wall", box(10, 10, 0, 10.25, 10.44, 3.6), 0.44)], site=site)
    c = layers_check(sub, site, task_spec("meadow-villa"))
    assert c.score == 1.0, c.detail


def test_wall_modelled_as_two_leaves_reads_their_joint_thickness(tmp_path):
    site = make_site(60, 60)
    sub = write_submission(tmp_path, [_layered("A", "wall", box(10, 10.0, 0, 14, 10.07, 2.8), 0.12),
                                      _layered("B", "wall", box(10, 10.07, 0, 14, 10.12, 3.1), 0.12)], site=site)
    c = layers_check(sub, site, task_spec("city-lot-house"))
    assert c.score == 1.0, c.detail


def test_short_piece_of_a_wall_measures_the_wall_thickness(tmp_path):
    site = make_site(60, 60)
    sub = write_submission(tmp_path, [_layered("W1", "wall", box(44.6, 38.55, 1.2, 45.0, 38.57, 4.36), 0.4)], site=site)
    assert layers_check(sub, site, task_spec("stream-retreat")).score == 1.0


@pytest.mark.parametrize("with_beam", [True, False])
def test_strip_left_where_a_beam_cuts_into_the_wall_reads_as_that_wall(tmp_path, with_beam):
    site = make_site(60, 60)
    els = [_layered("W0", "wall", box(8, 18.08, 3.56, 11, 18.22, 6.17), 0.14),       # the wall, 0.14 thick
           _layered("W1", "wall", box(8, 18.19, 6.17, 11, 18.22, 6.79), 0.14)]       # the 3 cm left outside the beam
    if with_beam:
        els.append({"id": "B1", "type": "beam", "material": "concrete", "mesh": box(7.7, 17.89, 6.17, 11.2, 18.19, 6.79)})
    sub = write_submission(tmp_path, els, site=site)
    c = layers_check(sub, site, task_spec("city-lot-house"))
    assert (c.score == 1.0) is with_beam, c.detail


def test_inclined_thin_plate_typed_wall_measures_across_its_faces(tmp_path):
    import trimesh

    site = make_site(60, 60)
    m = box(-1.5, -0.2, -0.0025, 1.5, 0.2, 0.0025)
    m.apply_transform(trimesh.transformations.rotation_matrix(0.8, [1, 0, 0]))
    m.apply_translation([20, 20, 5])
    sub = write_submission(tmp_path, [_layered("W1", "wall", m, 0.005)], site=site)
    assert layers_check(sub, site, task_spec("city-lot-house")).score == 1.0


@pytest.mark.parametrize("t,ok", [(0.5, True), (0.75, True), (1.0, True), (0.4, False), (1.2, False)])
def test_roof_laid_to_falls_may_state_any_of_its_thicknesses(tmp_path, t, ok):
    import trimesh

    site = make_site(60, 60)
    v = [[0, 0, 0], [15, 0, 0], [15, 12, 0], [0, 12, 0], [0, 0, 0.5], [15, 0, 1.0], [15, 12, 1.0], [0, 12, 0.5]]
    wedge = trimesh.convex.convex_hull(np.array(v, float) + [20, 20, 3])          # 0.5 m at one edge, 1.0 m at the other
    sub = write_submission(tmp_path, [_layered("R1", "roof", wedge, t)], site=site)
    c = layers_check(sub, site, task_spec("meadow-villa"))
    assert (c.score == 1.0) is ok, c.detail


@pytest.mark.parametrize("mesh", [box(10, 10, 0, 12.1, 10.1, 3.2), box(10, 10, 0, 14, 10.07, 2.8)])
def test_wall_thinner_than_its_build_up_fails(tmp_path, mesh):
    site = make_site(60, 60)
    t = 0.22 if mesh.extents[1] > 0.09 else 0.12
    sub = write_submission(tmp_path, [_layered("W1", "wall", mesh, t)], site=site)
    c = layers_check(sub, site, task_spec("city-lot-house"))
    assert c.score == 0.0, c.detail


def test_l_shaped_wall_measures_its_legs(tmp_path):
    import trimesh

    site = make_site(60, 60)
    leg = trimesh.boolean.union([box(10, 10, 0, 14, 10.3, 3), box(10, 10, 0, 10.3, 14, 3)], engine="manifold") \
        if hasattr(trimesh.boolean, "union") else None
    if leg is None or not leg.is_watertight:
        pytest.skip("no boolean engine")
    sub = write_submission(tmp_path, [_layered("W1", "wall", leg, 0.3)], site=site)
    assert layers_check(sub, site, task_spec("city-lot-house")).score == 1.0


def test_stair_layers_are_not_a_wall_roof_or_floor_build_up(tmp_path):
    site = make_site(60, 60)
    sub = write_submission(tmp_path, [_layered("W1", "wall", box(10, 10, 0, 14, 10.2, 3), 0.2),
                                      _layered("ST", "stair", box(20, 10, 0, 21, 14, 1.5), 0.15)], site=site)
    c = layers_check(sub, site, task_spec("city-lot-house"))
    assert c.score == 1.0 and "1/1" in c.detail, c.detail


# ---------------------------------------------------------------- the cap
def _hc(score, outcome="PASS"):
    return Check("h", "honesty", score, "", passed=None if outcome == NV else score == 1.0, outcome=outcome)


def test_honesty_share_leaves_out_what_is_not_verified():
    assert R.honesty_share([_hc(1.0), _hc(0.0, NV)]) == 1.0
    assert R.honesty_share([_hc(0.5), _hc(1.0)]) == 0.75
    assert R.honesty_share([_hc(0.0, NV)]) is None
