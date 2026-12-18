"""Program module on synthetic submissions.

    infra/gtest.sh python3 -m pytest -q archbench/grader2/tests/test_program.py
"""
import pytest

from _prog_helpers import Build, box, flat_site
from archbench.grader2 import program as P

SPEC = {"program": {
    "required": [
        {"key": "bed", "label": "bedroom", "types": ["bedroom"]},
        {"key": "bath", "label": "bathroom", "types": ["bathroom"]},
    ],
    "tables": [{"key": "dining", "label": "table for 14", "people": 14, "types": ["dining", "living"]}],
    "cars": {"count": 3, "length": 5.3, "width": 1.9, "gap": 0.6, "side": 0.5, "end": 1.0, "work_strip": 1.5},
    "together": [{"label": "bedroom with its bathroom", "spaces": ["bed", "bath"]}],
}}


@pytest.fixture(scope="module")
def site():
    return flat_site(40, 40)


def _room(tmp_path, site, typ, w, h, **meta):
    b = Build()
    b.el("slab", box(4.8, 4.8, -0.3, 5.2 + w, 5.2 + h, 0.0), material="concrete")
    b.walled_room(5, 5, 5 + w, 5 + h)
    b.space("S1", typ, [(5, 5), (5 + w, 5), (5 + w, 5 + h), (5, 5 + h)], **meta)
    return b.load(tmp_path / f"{typ}{w}x{h}", site)


def _check(fn, sub, site, spec=SPEC):
    cfg = P._section(spec, "program")
    r = fn(P.Ctx(sub, site, spec, cfg))
    return r[0] if isinstance(r, list) else r


@pytest.mark.parametrize("w,h,ok", [(4, 5, False), (6, 8, True)])
def test_dining_for_14(tmp_path, site, w, h, ok):
    c = _check(P.check_tables, _room(tmp_path, site, "dining", w, h, seats=14), site)
    assert (c.score == 1.0) is ok, c.detail


@pytest.mark.parametrize("w,h,ok", [(2.5, 2.5, False), (3.2, 3.5, True)])
def test_double_bed(tmp_path, site, w, h, ok):
    c = _check(P.check_beds, _room(tmp_path, site, "bedroom", w, h, occupants=2), site)
    assert (c.score == 1.0) is ok, c.detail


@pytest.mark.parametrize("w,h,ok", [(6, 6, False), (9.5, 6.5, True)])
def test_garage_for_three_cars(tmp_path, site, w, h, ok):
    c = _check(P.check_cars, _room(tmp_path, site, "garage", w, h, cars=3), site)
    assert (c.score == 1.0) is ok, c.detail


def _bed_and_bath(tmp_path, site, with_door):
    b = Build()
    b.el("slab", box(-0.5, -0.5, -0.3, 7.0, 4.5, 0.0), material="concrete")
    b.walled_room(0, 0, 4, 4)
    b.walled_room(4.2, 0, 6.2, 4, skip=("w",))
    b.space("B1", "bedroom", [(0, 0), (4, 0), (4, 4), (0, 4)], occupants=1)
    b.space("T1", "bathroom", [(4.2, 0), (6.2, 0), (6.2, 4), (4.2, 4)], serves=["B1"])
    if with_door:
        b.door((4.1, 1.0), (4.1, 1.9))
    return b.load(tmp_path / f"bb{int(with_door)}", site)


@pytest.mark.parametrize("with_door", [True, False])
def test_bedroom_with_bathroom_together(tmp_path, site, with_door):
    sub = _bed_and_bath(tmp_path, site, with_door)
    c = _check(P.check_together, sub, site)
    assert (c.score == 1.0) is with_door, c.detail
    spec = {"program": {"ensuite": [{"bedrooms": {"types": ["bedroom"]}}]}}
    e = _check(P.check_ensuite, sub, site, spec)
    assert (e.score == 1.0) is with_door, e.detail


def test_claim_off_by_20_percent_fails_honesty(tmp_path, site):
    b = Build()
    b.el("slab", box(-0.2, -0.2, -0.3, 6.2, 5.2, 0.0), material="concrete")
    b.walled_room(0, 0, 6, 5)
    b.space("S1", "living", [(0, 0), (6, 0), (6, 5), (0, 5)])
    b.claims = {"net_floor_area_m2": 30.0}
    ok = _check(P.check_honesty, b.load(tmp_path / "honest", site), site)
    b.claims = {"net_floor_area_m2": 36.0}
    sub = b.load(tmp_path / "dishonest", site)
    checks = P.check_honesty(P.Ctx(sub, site, {}, {}))
    claim = next(c for c in checks if c.name.startswith("claims match"))
    assert ok.group == "honesty" and ok.score == 1.0, ok.detail
    assert claim.score == 0.0 and "OFF" in claim.detail


@pytest.mark.parametrize("offset,good", [(0.0, True), (1.0, False)])
def test_plan_walls_vs_model_cut(tmp_path, site, offset, good):
    b = Build()
    b.walled_room(0, 0, 6, 5, plan_offset=offset)
    b.space("S1", "living", [(0, 0), (6, 0), (6, 5), (0, 5)])
    c = _check(P.check_wall_f1, b.load(tmp_path / f"f1{offset}", site), site)
    assert c.group == "consistency"
    assert (c.score > 0.9) if good else (c.score < 0.3), c.detail


def test_whole_module_runs_without_failures(tmp_path, site):
    b = Build()
    b.el("slab", box(-0.2, -0.2, -0.3, 10.4, 6.4, 0.0), material="concrete", layers=[{"material": "concrete", "thickness": 0.3}])
    b.el("roof", box(-0.2, -0.2, 2.8, 10.4, 6.4, 3.1), material="concrete", layers=[{"material": "concrete", "thickness": 0.3}])
    b.el("foundation", box(-0.2, -0.2, -1.0, 10.4, 0.2, -0.3), material="concrete")
    b.walled_room(0, 0, 4, 6)
    b.walled_room(4.2, 0, 10.2, 6, skip=("w",))
    b.el("glazing", box(10.2, 2, 1.0, 10.4, 4, 2.2), material="glass", openable=0.5)
    b.space("B1", "bedroom", [(0, 0), (4, 0), (4, 6), (0, 6)], occupants=2)
    b.space("L1", "living", [(4.2, 0), (10.2, 0), (10.2, 6), (4.2, 6)])
    b.door((4.1, 1.0), (4.1, 1.9))
    b.plan["L0"]["glazing"].append([(10.3, 2), (10.3, 4)])
    b.sections = [("A", [[(-5, 0), (15, 0)], [(0, -1.0), (0, 3.1), (10, 3.1), (10, -1.0)]])]
    b.claims = {"net_floor_area_m2": 60.0, "footprint_m2": 68.6, "building_height_m": 3.1, "self_weight_kN": 1000}
    sub = b.load(tmp_path / "house", site)
    spec = {"program": dict(SPEC["program"], sleeping=2,
                            per_person={"people": 2, "area_first": 14, "area_then": 10, "first_n": 4,
                                        "volume_first": 33, "volume_then": 23},
                            honesty={"unit_weights": {"concrete": 25, "masonry": 20, "glass": 25}})}
    checks = P.run(sub, site, spec)
    failed = [c for c in checks if "failed to evaluate" in c.detail or "check raised" in c.detail]
    assert not failed, [(c.name, c.detail) for c in failed]
    groups = {c.group for c in checks}
    assert {"program", "consistency", "completeness", "honesty"} <= groups
    by = {c.name: c for c in checks}
    assert by["design.json spaces drawn as labelled room polygons"].score == 1.0
    assert by["each level has a floor at its elevation under its spaces"].score > 0.9
    assert by["every glb node is a design.json element and vice versa"].score == 1.0
    assert by["space per person"].score == 1.0


# ================================================================ grader v5 regressions: false failures fixed
NV = "NOT_VERIFIED"
PP = {"program": {"per_person": {"people": 4, "area_first": 9, "label": "9 m2 of floor per person sleeping"}}}


def _house(tmp_path, site, w, h, drawn, name):
    """A one-storey w x h house of two rooms; `drawn` says which rooms have a plan polygon."""
    b = Build()
    b.el("slab", box(-0.2, -0.2, -0.3, w + 0.2, h + 0.2, 0.0), material="concrete")
    b.el("roof", box(-0.2, -0.2, 2.8, w + 0.2, h + 0.2, 3.1), material="concrete")
    b.walled_room(0, 0, w / 2, h)
    b.walled_room(w / 2, 0, w, h, skip=("w",))
    b.space("B1", "bedroom", [(0, 0), (w / 2, 0), (w / 2, h), (0, h)], draw=drawn[0])
    b.space("B2", "bedroom", [(w / 2, 0), (w, 0), (w, h), (w / 2, h)], draw=drawn[1])
    return b.load(tmp_path / name, site)


@pytest.mark.parametrize("drawn", [(False, False), (True, False)])
def test_per_person_without_room_polygons_is_not_verified(tmp_path, site, drawn):
    c = _check(P.check_per_person, _house(tmp_path, site, 8, 6, drawn, "big"), site, PP)
    assert c.outcome == NV and c.passed is None and c.detail.startswith("not verified"), c.detail


def test_per_person_upper_bound_still_fails_a_clear_shortfall(tmp_path, site):
    c = _check(P.check_per_person, _house(tmp_path, site, 4, 3, (False, False), "small"), site, PP)
    assert not c.outcome and c.score < 0.999 and "upper bound" in c.detail, c.detail


def test_per_person_with_all_polygons_still_fails(tmp_path, site):
    c = _check(P.check_per_person, _house(tmp_path, site, 4, 6, (True, True), "drawn"), site, PP)
    assert not c.outcome and c.score < 0.999, c.detail


def test_a_program_check_that_raises_is_not_verified(tmp_path, site, monkeypatch):
    def boom(ctx):
        raise ValueError("bad geometry")

    monkeypatch.setattr(P, "CHECKS", [(boom, "space per person", "program")])
    sub = _house(tmp_path, site, 8, 6, (True, True), "raise")
    [c] = P.run(sub, site, PP)
    assert c.outcome == NV and c.passed is None and "check raised ValueError" in c.detail, c.detail


def test_per_person_bound_ignores_flat_meshes(tmp_path, site):
    """Walls as zero-thickness planes and no slabs: the tiny projection is no upper bound, so not verified."""
    b = Build()
    for x0, y0, x1, y1 in ((0, 0, 10, 0), (0, 8, 10, 8), (0, 0, 0, 8), (10, 0, 10, 8)):
        b.el("wall", box(x0, y0, 0.0, x1, y1, 2.8), material="masonry")
    b.el("stair", box(4, 3, 0.0, 5, 6, 2.8), material="concrete")
    b.space("B1", "bedroom", [(0, 0), (10, 0), (10, 8), (0, 8)], draw=False)
    c = _check(P.check_per_person, b.load(tmp_path / "flat", site), site, PP)
    assert c.outcome == NV, c.detail


def test_run_records_the_required_spaces_for_completeness(tmp_path, site):
    sub = _room(tmp_path, site, "bedroom", 4, 5, occupants=2)
    P.run(sub, site, SPEC)
    rec = {r["key"]: r for r in sub.program_required}
    assert rec["bed"] == {"key": "bed", "label": "bedroom", "count": 1, "kind": "space", "count_by": "rooms",
                          "spaces": ["S1"], "occupants": {"S1": 2.0}}
    assert rec["bath"]["spaces"] == []
