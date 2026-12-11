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


@pytest.mark.parametrize("tree,ok", [(False, True), (True, False)])
def test_tree_in_a_narrow_gap_blocks(tmp_path, tree, ok):
    site = flat_site(30, 30, trees=[(15.0, 12.1, 0.5)] if tree else [])
    b = Build()
    b.el("wall", box(0.0, 12.0, 0.0, 13.25, 12.2, 2.0), material="masonry")
    b.el("wall", box(16.75, 12.0, 0.0, 30.0, 12.2, 2.0), material="masonry")
    _carport(b, 12.0, 19.0, 18.0, 26.0)
    c = _parking(V.run(b.load(tmp_path / f"gap{int(tree)}", site), site, _spec(True)))
    assert (c.score == 1.0) is ok, c.detail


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
        assert "below the ground" in c.detail, c.detail


def test_raised_garage_floor_without_a_ramp_is_reported(tmp_path):
    site = flat_site(30, 30)
    b = Build()
    b.el("slab", box(12.0, 18.0, 0.0, 18.0, 25.0, 0.4), material="concrete")
    b.space("G1", "carport", [(12.0, 18.0), (18.0, 18.0), (18.0, 25.0), (12.0, 25.0)], cars=1)
    c = _parking(V.run(b.load(tmp_path / "raised", site), site, _spec(True)))
    assert c.score == 0.0 and "0.40 m above the ground" in c.detail, c.detail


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
