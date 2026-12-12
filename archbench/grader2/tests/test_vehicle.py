"""Vehicle module on synthetic sites (flat 30 x 30 m, gate on the south edge at (15, 0)).

    infra/gtest.sh python3 -m pytest -q archbench/grader2/tests/test_vehicle.py
"""
import pytest

from _prog_helpers import Build, box, flat_site
from archbench.grader2 import vehicle as V

CAR = {"length": 5.3, "width": 1.9, "turning_circle": 12.0}     # the meadow design car


def _spec(reverse):
    return {"vehicle": {"car": CAR, "reverse": reverse, "access": ["gate"], "cars": 1,
                        "time_budget_s": 60, "search_cap_s": 20}}


def _parking(checks):
    return next(c for c in checks if c.name.startswith("cars reach"))


def _carport(b, x0=12.0, y0=18.0, x1=18.0, y1=25.0):
    b.el("slab", box(x0, y0, 0.0, x1, y1, 0.1), material="concrete")
    b.space("G1", "carport", [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], cars=1)


def test_open_site_gate_to_carport_forward_only(tmp_path):
    site = flat_site(30, 30)
    b = Build()
    _carport(b)
    c = _parking(V.run(b.load(tmp_path / "open", site), site, _spec(False)))
    assert c.score == 1.0, c.detail


def _dead_end_garage(tmp_path, site):
    """A walled garage open only to the south: a car can drive in forward but must reverse to leave."""
    b = Build()
    b.el("slab", box(12.2, 20.0, 0.0, 17.8, 27.0, 0.1), material="concrete")
    for x0, y0, x1, y1 in ((12.0, 20.0, 12.2, 27.2), (17.8, 20.0, 18.0, 27.2), (12.0, 27.0, 18.0, 27.2)):
        b.el("wall", box(x0, y0, 0.0, x1, y1, 2.8), material="masonry")
    b.el("roof", box(12.0, 20.0, 2.8, 18.0, 27.2, 3.0), material="concrete")
    b.space("G1", "garage", [(12.2, 20.0), (17.8, 20.0), (17.8, 27.0), (12.2, 27.0)], cars=1)
    return b.load(tmp_path / "deadend", site)


@pytest.mark.parametrize("reverse,ok", [(False, False), (True, True)])
def test_dead_end_garage_needs_reversing(tmp_path, reverse, ok):
    site = flat_site(30, 30)
    c = _parking(V.run(_dead_end_garage(tmp_path, site), site, _spec(reverse)))
    assert (c.score == 1.0) is ok, c.detail
    if not ok:
        assert "in " in c.detail and c.score == 0.5, c.detail      # gets in, cannot get out forwards
        # a planner that finds no way out proves nothing: not verified, never a failure
        assert c.outcome == "NOT_VERIFIED" and c.passed is None, c.detail
        assert c.detail.startswith("not verified") and "not a proof" in c.detail, c.detail


@pytest.mark.parametrize("tree,ok", [(False, True), (True, False)])
def test_tree_in_a_narrow_gap_blocks(tmp_path, tree, ok):
    site = flat_site(30, 30, trees=[(15.0, 12.1, 0.5)] if tree else [])
    b = Build()
    b.el("wall", box(0.0, 12.0, 0.0, 13.25, 12.2, 2.0), material="masonry")
    b.el("wall", box(16.75, 12.0, 0.0, 30.0, 12.2, 2.0), material="masonry")
    _carport(b, 12.0, 19.0, 18.0, 26.0)
    c = _parking(V.run(b.load(tmp_path / f"gap{int(tree)}", site), site, _spec(True)))
    assert (c.score == 1.0) is ok, c.detail
    if not ok:      # 1.5 m between the wall and the trunk for a 1.9 m car: proven, the trunk is exact
        assert c.outcome != "NOT_VERIFIED" and c.passed is False, c.detail


# ---- built ground: decks over a falling slope, dug-out pads, raised floors
def _hill_site(drop_from=15.0, fall=0.5):
    """30 x 30 m, flat at z 0 up to y = drop_from, then falling away northwards (fall m per m)."""
    import numpy as np

    from archbench.grader2.site import Site

    nx, ny = 71, 71
    ys = -20 + np.arange(ny, dtype=float)
    z = np.repeat(np.where(ys > drop_from, -(ys - drop_from) * fall, 0.0)[:, None], nx, axis=1)
    return Site({"survey_area": [[0, 0], [30, 0], [30, 30], [0, 30]],
                 "terrain": {"origin": [-20, -20], "spacing": 1.0, "nx": nx, "ny": ny, "z": z.tolist()},
                 "ground": [], "trees": [],
                 "access": [{"id": "gate", "kind": "gate", "point": [15.0, 0.0], "z": 0.0, "width": 4.0}]})


def test_carport_on_a_deck_over_the_falling_slope_is_reached(tmp_path):
    """The deck's far end stands 4.5 m above the slope: its top is the drive, not the ground under it."""
    site = _hill_site()
    b = Build()
    b.el("slab", box(11.0, 14.0, -0.3, 19.0, 24.0, 0.0), material="concrete")
    for x in (11.2, 18.8):
        b.el("column", box(x - 0.15, 23.0, -5.0, x + 0.15, 23.3, -0.3), material="concrete")
    b.space("G1", "carport", [(11.0, 16.0), (19.0, 16.0), (19.0, 24.0), (11.0, 24.0)], cars=1)
    c = _parking(V.run(b.load(tmp_path / "deck", site), site, _spec(True)))
    assert c.score == 1.0, c.detail


@pytest.mark.parametrize("ramp,ok", [(True, True), (False, False)])
def test_sunken_pad_needs_its_ramp(tmp_path, ramp, ok):
    """A pad dug 1 m into flat ground: reached down a 10% ramp; without the ramp it is a 1 m drop."""
    site = flat_site(30, 30)
    b = Build()
    if ramp:
        for k in range(10):
            top = -0.1 * (k + 1)
            b.el("site", box(11.0, 6.0 + k, top - 0.1, 19.0, 7.0 + k, top), material="concrete")
    b.el("site", box(11.0, 16.0, -1.1, 19.0, 25.0, -1.0), material="concrete")
    b.space("G1", "carport", [(11.0, 16.0), (19.0, 16.0), (19.0, 25.0), (11.0, 25.0)], cars=1)
    c = _parking(V.run(b.load(tmp_path / f"cut{int(ramp)}", site), site, _spec(True)))
    assert (c.score == 1.0) is ok, c.detail
    if not ok:
        assert "below the ground" in c.detail and c.passed is False and not c.outcome, c.detail


def test_raised_garage_floor_without_a_ramp_is_reported(tmp_path):
    site = flat_site(30, 30)
    b = Build()
    b.el("slab", box(12.0, 18.0, 0.0, 18.0, 25.0, 0.4), material="concrete")
    b.space("G1", "carport", [(12.0, 18.0), (18.0, 18.0), (18.0, 25.0), (12.0, 25.0)], cars=1)
    c = _parking(V.run(b.load(tmp_path / "raised", site), site, _spec(True)))
    assert c.score == 0.0 and "0.40 m above the ground" in c.detail, c.detail
    assert c.passed is False and not c.outcome, c.detail          # proven: a relaxed car cannot mount 0.40 m


def test_raised_floor_within_the_relaxed_step_is_not_verified(tmp_path):
    """0.18 m: over the grader's 0.15 m norm, within the relaxed 0.20 m: not verified, not a failure."""
    site = flat_site(30, 30)
    b = Build()
    b.el("slab", box(12.0, 18.0, 0.0, 18.0, 25.0, 0.18), material="concrete")
    b.space("G1", "carport", [(12.0, 18.0), (18.0, 18.0), (18.0, 25.0), (12.0, 25.0)], cars=1)
    c = _parking(V.run(b.load(tmp_path / "kerb", site), site, _spec(True)))
    assert c.outcome == "NOT_VERIFIED" and c.passed is None, c.detail
    assert "grader's norms" in c.detail, c.detail


def test_columns_off_the_grader_bay_grid_still_park(tmp_path):
    """A 6 x 10 m carport with a column in each corner stall the grader would try: the car parks in the middle."""
    site = flat_site(30, 30)
    b = Build()
    b.el("slab", box(12.0, 12.0, 0.0, 18.0, 22.0, 0.1), material="concrete")
    for x in (13.45, 16.55):
        for y in (15.15, 18.85):
            b.el("column", box(x - 0.15, y - 0.15, 0.1, x + 0.15, y + 0.15, 2.8), material="concrete")
    b.space("G1", "carport", [(12.0, 12.0), (18.0, 12.0), (18.0, 22.0), (12.0, 22.0)], cars=1)
    c = _parking(V.run(b.load(tmp_path / "col", site), site, _spec(True)))
    assert c.score == 1.0 and "off the bay grid" in c.detail, c.detail


def test_carport_entered_lengthwise_cannot_be_parked_in(tmp_path):
    """Three bays side by side, but the only way in is through the carport's short west end: a car drives in
    lengthwise and cannot turn into a bay in 6.5 m. The review says so rather than just 'no path'."""
    site = flat_site(30, 30)
    b = Build()
    b.el("slab", box(14.0, 18.0, 0.0, 26.0, 24.5, 0.1), material="concrete")
    for x0, y0, x1, y1 in ((14.0, 17.8, 26.2, 18.0), (14.0, 24.5, 26.2, 24.7), (26.0, 17.8, 26.2, 24.7)):
        b.el("wall", box(x0, y0, 0.0, x1, y1, 2.8), material="masonry")
    b.space("G1", "carport", [(14.0, 18.0), (26.0, 18.0), (26.0, 24.5), (14.0, 24.5)], cars=3)
    c = _parking(V.run(b.load(tmp_path / "side", site), site, _spec(False)))
    assert c.score == 0.0, c.detail
    assert "gets into G1 but cannot turn into this bay" in c.detail, c.detail
    # the planner's failure to turn is not a proof that no car can: not verified
    assert c.outcome == "NOT_VERIFIED" and c.passed is None, c.detail


class _StubPlanner:
    def __init__(self, found):
        self.found = found

    def search(self, starts, goal, cs, time_cap=None, max_nodes=None):
        if self.found:
            return {"found": True, "reason": "", "length": 30.0, "reversals": 2, "final": None, "poses": []}
        return {"found": False, "reason": "no path", "length": float("nan"), "reversals": 0, "final": None, "poses": []}


@pytest.mark.parametrize("exit_reachable", [True, False])
def test_a_parked_car_backs_out_the_way_it_came(exit_reachable):
    """With reversing allowed every move can be undone: a car that drove in can leave whenever the exit can be
    reached from where it came in, even if the search from its parked pose found nothing."""
    r_in = {"found": True, "length": 20.0, "reversals": 1}
    miss = {"found": False, "reason": "no path", "length": float("nan"), "reversals": 0}
    state = {"t0": __import__("time").time(), "budget": 60.0, "routes": []}
    r = V._back_out(_StubPlanner(exit_reachable), r_in, miss, [(1.0, 2.0, 0)], None, object(), state, {}, 1)
    if exit_reachable:
        assert r["found"] and r["length"] == 50.0 and "back along its way in" in V._fmt_res(r)
    else:
        assert not r["found"] and "no room to turn round" in r["reason"]


def test_other_car_obstacle_is_keyed_by_where_it_stands(tmp_path):
    """Two bays side by side along y share a centroid x. Each bay's search must see the other bay's car,
    not a cached grid holding a car in its own bay (that let a car 'park' in the neighbour's empty bay)."""
    site = flat_site(30, 30)
    b = Build()
    _carport(b, 12.0, 14.0, 18.0, 26.0)
    sub = b.load(tmp_path / "pair", site)
    spec = _spec(True)
    w = V.World(sub, site, V._section(spec, "vehicle"))
    car_a = w.car.polygon(15.0, 16.0, 0)
    car_b = w.car.polygon(15.0, 22.0, 0)
    w.cspace([car_a])
    w.cspace([car_b])
    assert w.occ_cur[w.rasterize(car_b)].all()
    assert not w.occ_cur[w.rasterize(car_a)].any()


# ---- grader v5.0: turning radius, proofs, counting, open gates, drop-off, not-verified paths
def test_rear_axle_radius_from_turning_circle_and_wheelbase():
    """R = sqrt((TC/2)^2 - wheelbase^2) - width/2 (the outer front wheel runs on the turning circle)."""
    assert V.rear_axle_radius(12.0, 3.18, 1.9) == pytest.approx(4.138, abs=1e-3)      # meadow
    assert V.rear_axle_radius(11.0, 2.82, 1.8) == pytest.approx(3.822, abs=1e-3)      # city
    assert V.rear_axle_radius(13.0, 3.30, 2.0) == pytest.approx(4.600, abs=1e-3)      # stream
    car = V.Car(CAR)                                    # no wheelbase given: 0.6 x length
    assert car.wheelbase == pytest.approx(3.18) and car.R == pytest.approx(4.138, abs=1e-3)
    assert car.margin == 0.0
    with pytest.raises(ValueError):
        V.rear_axle_radius(5.0, 3.0, 1.9)


def test_rect_fits_and_fit_bound():
    """Necessary conditions only: a 4.7 x 1.8 m car fits no 3.8 x 3.8 m square at any angle (Carver)."""
    from shapely.geometry import box as sbox

    assert not V._rect_fits(4.7, 1.8, 3.8, 3.8)
    assert V._rect_fits(4.7, 1.8, 5.0, 2.0)
    assert V._rect_fits(4.0, 0.01, 2.9, 2.9)            # a needle fits along the diagonal
    car = V.Car({"length": 4.7, "width": 1.8, "turning_circle": 11.0})
    assert V.fit_bound(sbox(0, 0, 3.8, 3.8), car) == 0
    assert V.fit_bound(sbox(0, 0, 1.0, 6.0), car) == 0
    assert V.fit_bound(sbox(0, 0, 5.07, 7.15), car) == 4  # area bound; the planner decides the rest


def test_slit_in_a_space_outline_is_cleaned():
    """A column notch drawn as a zero-width slit across the carport must not stop the packer."""
    from shapely.geometry import Polygon

    p = Polygon([(0, 0), (8, 0), (8, 6), (0, 6), (0, 3.0001), (4, 3.0001), (4, 3), (0, 3)])
    assert p.is_valid and p.buffer(-2.0).area < 1.0    # the slit eats the core
    c = V._clean(p)
    assert c.area == pytest.approx(48.0, abs=0.1)
    assert c.buffer(-2.0).area > 7.0                   # the 4 x 2 m core survives: no slit left


def test_a_space_too_small_for_any_car_fails(tmp_path):
    site = flat_site(30, 30)
    b = Build()
    b.el("slab", box(13.0, 18.0, 0.0, 16.8, 21.8, 0.05), material="concrete")
    b.space("G1", "garage", [(13.0, 18.0), (16.8, 18.0), (16.8, 21.8), (13.0, 21.8)], cars=2)
    spec = _spec(True)
    spec["vehicle"]["car"] = {"length": 4.7, "width": 1.8, "turning_circle": 11.0}
    spec["vehicle"]["cars"] = 2
    c = _parking(V.run(b.load(tmp_path / "small", site), site, spec))
    assert c.passed is False and not c.outcome, c.detail
    assert "holds at most 0 of its 2 cars" in c.detail, c.detail


def test_a_carport_cut_off_by_a_wall_is_proven_unreachable(tmp_path):
    """A wall across the whole site between the gate and the carport: no relaxed car gets through."""
    site = flat_site(30, 30)
    b = Build()
    b.el("wall", box(0.0, 12.0, 0.0, 30.0, 12.3, 2.0), material="masonry")
    _carport(b, 12.0, 19.0, 18.0, 26.0)
    c = _parking(V.run(b.load(tmp_path / "cut", site), site, _spec(True)))
    assert c.passed is False and c.outcome == "" and c.score == 0.0, c.detail
    assert "at most 0 can be" in c.detail, c.detail


def test_a_site_slab_with_flipped_top_faces_is_still_a_surface(tmp_path):
    """Site works over the whole lot whose top faces point down (XDwbXPS): the ground under them is not taken
    for the inside of a solid; the slab's top is the drive."""
    import trimesh

    site = flat_site(30, 30)
    b = Build()
    eid = b.el("site", box(0.0, 0.0, 0.0, 30.0, 30.0, 0.1), material="gravel")
    b.space("G1", "carport", [(12.0, 18.0), (18.0, 18.0), (18.0, 25.0), (12.0, 25.0)], cars=1)
    sub = b.load(tmp_path / "flip", site)
    assert sub.elements[eid].mesh.bounds[1][2] > 0.05          # read as written (Z-up)
    m = sub.elements[eid].mesh
    f = m.faces.copy()
    top = m.face_normals[:, 2] > 0.5
    f[top] = f[top][:, ::-1]
    sub.elements[eid].mesh = trimesh.Trimesh(m.vertices.copy(), f, process=False)   # normals from the winding
    assert not sub.elements[eid].mesh.is_winding_consistent
    c = _parking(V.run(sub, site, _spec(False)))
    assert c.passed is True, c.detail


@pytest.mark.parametrize("bridge", [False, True])
def test_a_stream_is_crossed_only_on_a_deck_over_it(tmp_path, bridge):
    """A stream across the site between the gate and the carport (7YPTma2 parks over one): without a deck it
    is a proven failure; with a slab drawn over it the relaxed car crosses, so it is not a proof."""
    site = flat_site(30, 30)
    site.water = [{"id": "ST", "polygon": [[0.0, 12.0], [30.0, 12.0], [30.0, 15.0], [0.0, 15.0]]}]
    b = Build()
    _carport(b)
    if bridge:
        b.el("slab", box(11.0, 11.0, 0.0, 19.0, 16.0, 0.1), material="concrete")
    c = _parking(V.run(b.load(tmp_path / f"stream{int(bridge)}", site), site, _spec(True)))
    if bridge:
        assert c.passed is not False, c.detail
    else:
        assert c.passed is False and c.outcome == "", c.detail


@pytest.mark.parametrize("typ, top, nv",[("other", 3.0, True), ("slab", 3.0, False), ("other", 1.8, False)])
def test_a_garage_inside_a_massing_box_is_not_verified(tmp_path, typ, top, nv):
    """The house drawn as one closed box over the garage (q6rZfvr): the model does not hollow the garage out,
    so it proves nothing about the cars. A slab is a floor, and a block lower than the clear height a plinth
    (NQq2rzr): the cars must climb on to it, which they cannot."""
    site = flat_site(30, 30)
    b = Build()
    _carport(b)
    b.el(typ, box(10.0, 16.0, 0.1, 20.0, 27.0, top), id="MASS")
    c = _parking(V.run(b.load(tmp_path / "mass", site), site, _spec(True)))
    if nv:
        assert c.outcome == "NOT_VERIFIED" and "inside the closed solid MASS" in c.detail, c.detail
    else:
        assert c.passed is False and c.outcome == "", c.detail


def test_cars_are_counted_over_all_spaces(tmp_path):
    """Two cars needed: a carport declaring two and a drop-off porch declaring none. The porch is not asked for
    cars of its own (aTBcqnd, qYWbTHu asked a second shelter for the whole number)."""
    site = flat_site(40, 40, gate=(20.0, 0.0))
    b = Build()
    b.el("slab", box(10.0, 20.0, 0.0, 17.0, 27.0, 0.05), material="concrete")
    b.space("G1", "carport", [(10.0, 20.0), (17.0, 20.0), (17.0, 27.0), (10.0, 27.0)], cars=2)
    b.el("slab", box(24.0, 20.0, 0.0, 29.0, 27.0, 0.05), material="concrete")
    b.space("P1", "carport", [(24.0, 20.0), (29.0, 20.0), (29.0, 27.0), (24.0, 27.0)], cars=0)
    spec = _spec(True)
    spec["vehicle"]["cars"] = 2
    sub = b.load(tmp_path / "count", site)
    w = V.World(sub, site, V._section(spec, "vehicle"))
    spaces, need = V._spaces(w, V._section(spec, "vehicle"))
    assert need == 2
    assert {s["id"]: len(s["bays"]) for s in spaces} == {"G1": 2, "P1": 0}
    c = _parking(V.run(sub, site, spec))
    assert c.passed is True and "2 car(s) needed" in c.detail and "P1 declares no cars" in c.detail, c.detail


def test_two_carports_share_the_cars(tmp_path):
    """One car each in two carports, two needed: both are reached, the check passes (not two per space)."""
    site = flat_site(40, 40, gate=(20.0, 0.0))
    b = Build()
    for x0, sid in ((8.0, "C1"), (26.0, "C2")):
        b.el("slab", box(x0, 20.0, 0.0, x0 + 4.0, 27.0, 0.05), material="concrete")
        b.space(sid, "carport", [(x0, 20.0), (x0 + 4.0, 20.0), (x0 + 4.0, 27.0), (x0, 27.0)])
    spec = _spec(True)
    spec["vehicle"]["cars"] = 2
    c = _parking(V.run(b.load(tmp_path / "two", site), site, spec))
    assert c.passed is True and "2 car(s) needed" in c.detail and "2 reached" in c.detail, c.detail


@pytest.mark.parametrize("name,ok", [("FENCE-GATE-STEEL", True), ("FENCE-STEEL", False)])
def test_a_gate_drawn_as_site_works_is_open(tmp_path, name, ok):
    """A steel fence across the whole frontage: open for cars when it is named a gate (Kd5CUP7)."""
    site = flat_site(30, 30)
    b = Build()
    b.el("site", box(0.0, 3.0, 0.0, 30.0, 3.2, 2.0), material="steel", id=name)
    _carport(b)
    c = _parking(V.run(b.load(tmp_path / name, site), site, _spec(True)))
    assert c.passed is ok, c.detail
    if ok:
        assert "taken open for cars: FENCE-GATE-STEEL" in c.detail, c.detail


def test_open_for_cars_needs_a_thin_leaf_named_door_or_gate(tmp_path):
    site = flat_site(30, 30)
    b = Build()
    b.el("site", box(0.0, 3.0, 0.0, 10.0, 3.05, 1.5), material="steel", id="GATE-1")
    b.el("site", box(0.0, 5.0, 0.0, 1.4, 6.2, 0.15), material="stone", id="Studio-doorstep")
    b.el("wall", box(0.0, 8.0, 0.0, 9.0, 8.2, 2.8), material="masonry", name="wall with the service door")
    b.el("fixture", box(0.0, 10.0, 0.0, 2.0, 10.1, 1.0), material="steel", name="outdoor shower screen")
    b.el("door", box(0.0, 12.0, 0.0, 0.9, 12.05, 2.1), material="timber")
    sub = b.load(tmp_path / "leaves", site)
    got = {e.id: V.open_for_cars(e) for e in sub.elements.values()}
    assert got["GATE-1"] == "named gate"
    assert got["Studio-doorstep"] == ""                 # 1.2 m deep: not a leaf
    assert not any(v for k, v in got.items() if k.startswith("WA"))     # 9 m wall with a door in it
    assert not any(v for k, v in got.items() if k.startswith("FI"))     # "outdoor" is not a door
    assert any(v == "door" for k, v in got.items() if k.startswith("DO"))


def test_garage_walled_shut_where_the_plan_draws_its_door_is_not_verified(tmp_path):
    """The 3D walls run solid across the garage door the plan draws (XDwbXPS): the planner finds no way in, a
    relaxed car does through the plan's door, so the check is not verified rather than failed."""
    site = flat_site(30, 30)
    b = Build()
    b.el("slab", box(12.2, 20.0, 0.0, 17.8, 27.0, 0.1), material="concrete")
    for x0, y0, x1, y1 in ((12.0, 19.8, 18.0, 20.0), (12.0, 20.0, 12.2, 27.2), (17.8, 20.0, 18.0, 27.2),
                           (12.0, 27.0, 18.0, 27.2)):
        b.el("wall", box(x0, y0, 0.0, x1, y1, 2.8), material="masonry")
    b.el("roof", box(12.0, 19.8, 2.8, 18.0, 27.2, 3.0), material="concrete")
    b.space("G1", "garage", [(12.2, 20.0), (17.8, 20.0), (17.8, 27.0), (12.2, 27.0)], cars=1)
    b.door((12.6, 19.9), (17.4, 19.9))
    c = _parking(V.run(b.load(tmp_path / "shut", site), site, _spec(True)))
    assert c.outcome == "NOT_VERIFIED" and c.passed is None, c.detail
    assert "doors the plans draw" in c.detail, c.detail


def test_no_garage_drawn_is_not_verified(tmp_path):
    site = flat_site(30, 30)
    b = Build()
    b.el("slab", box(12.0, 18.0, 0.0, 18.0, 25.0, 0.1), material="concrete")
    b.space("G1", "garage", [(12.0, 18.0), (18.0, 18.0), (18.0, 25.0), (12.0, 25.0)], draw=False, cars=1)
    c = _parking(V.run(b.load(tmp_path / "nogar", site), site, _spec(True)))
    assert c.outcome == "NOT_VERIFIED" and c.passed is None, c.detail
    assert c.detail.startswith("not verified: no garage or carport drawn"), c.detail


def test_an_exception_is_not_verified(tmp_path, monkeypatch):
    site = flat_site(30, 30)
    b = Build()
    _carport(b)
    sub = b.load(tmp_path / "boom", site)
    spec = _spec(True)
    spec["vehicle"]["arrival"] = {"source": "brief", "types": ["entrance", "hall"], "within_m": 3.0}

    def boom(*a, **k):
        raise RuntimeError("synthetic")

    monkeypatch.setattr(V, "check_parking", boom)
    checks = V.run(sub, site, spec)
    c = _parking(checks)
    assert c.outcome == "NOT_VERIFIED" and c.passed is None and "check raised RuntimeError" in c.detail, c.detail
    monkeypatch.setattr(V, "World", boom)
    checks = V.run(sub, site, spec)
    assert len(checks) == 2 and all(c.outcome == "NOT_VERIFIED" and "check raised RuntimeError" in c.detail
                                    for c in checks), [c.detail for c in checks]


def _arrival_spec():
    spec = _spec(False)
    spec["vehicle"]["arrival"] = {"source": "brief", "types": ["entrance", "hall"], "within_m": 3.0}
    return spec


def _arrival(checks):
    return next(c for c in checks if c.name.startswith("drop-off"))


def test_drop_off_at_an_entrance_that_opens_onto_a_porch(tmp_path):
    """The entrance is boxed in by rooms and opens onto a covered porch: the porch's exterior edges are the
    drop-off (7VfP2zy, XDwbXPS scored 0 with an empty detail)."""
    site = flat_site(40, 40, gate=(20.0, 0.0))
    b = Build()
    b.el("slab", box(8.0, 22.0, 0.0, 32.0, 32.0, 0.1), material="concrete")          # house
    b.el("roof", box(8.0, 18.0, 3.0, 32.0, 32.0, 3.2), material="concrete")          # over the porch too
    b.el("column", box(8.0, 18.0, 0.0, 8.3, 18.3, 3.0), material="concrete")
    b.space("E1", "entrance", [(16.0, 22.0), (24.0, 22.0), (24.0, 27.0), (16.0, 27.0)])
    b.space("R1", "living", [(8.0, 22.0), (16.0, 22.0), (16.0, 32.0), (8.0, 32.0)])
    b.space("R2", "dining", [(24.0, 22.0), (32.0, 22.0), (32.0, 32.0), (24.0, 32.0)])
    b.space("R3", "kitchen", [(16.0, 27.0), (24.0, 27.0), (24.0, 32.0), (16.0, 32.0)])
    b.space("P1", "terrace", [(14.0, 20.0), (26.0, 20.0), (26.0, 22.0), (14.0, 22.0)], name="Entrance porch")
    _carport(b, 30.0, 6.0, 36.0, 13.0)
    checks = V.run(b.load(tmp_path / "porch", site), site, _arrival_spec())
    c = _arrival(checks)
    assert c.detail and "opens onto P1 terrace" in c.detail, c.detail
    assert c.passed is True or c.outcome == "NOT_VERIFIED", c.detail


def test_no_entrance_drawn_is_not_verified(tmp_path):
    site = flat_site(30, 30)
    b = Build()
    _carport(b)
    c = _arrival(V.run(b.load(tmp_path / "noent", site), site, _arrival_spec()))
    assert c.outcome == "NOT_VERIFIED" and c.detail == "not verified: no entrance space drawn", c.detail


def test_boxed_in_entrance_without_a_porch_says_why(tmp_path):
    site = flat_site(30, 30)
    b = Build()
    b.space("E1", "entrance", [(12.0, 22.0), (16.0, 22.0), (16.0, 26.0), (12.0, 26.0)])
    b.space("R1", "living", [(8.0, 18.0), (20.0, 18.0), (20.0, 22.0), (8.0, 22.0)])
    b.space("R2", "living", [(8.0, 26.0), (20.0, 26.0), (20.0, 30.0), (8.0, 30.0)])
    b.space("R3", "study", [(8.0, 22.0), (12.0, 22.0), (12.0, 26.0), (8.0, 26.0)])
    b.space("R4", "study", [(16.0, 22.0), (20.0, 22.0), (20.0, 26.0), (16.0, 26.0)])
    _carport(b, 22.0, 6.0, 28.0, 13.0)
    c = _arrival(V.run(b.load(tmp_path / "boxed", site), site, _arrival_spec()))
    assert c.outcome == "NOT_VERIFIED", c.detail
    assert "E1: no exterior edge and no porch, terrace or carport drawn beside it" in c.detail, c.detail
