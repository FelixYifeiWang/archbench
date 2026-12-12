"""walk.py on small synthetic houses (run on the host: embree is needed).

    infra/gtest.sh python3 -m pytest -q archbench/grader2/tests/test_walk.py
"""
import math
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

from _walk_fixtures import House, big_house, box, flat_site, three_rooms, two_levels, two_rooms
from _walk_fixtures import wall as walk_wall
from archbench.grader2 import walk
from archbench.grader2.site import Site

TASKS = Path(__file__).resolve().parents[3] / "tasks-v2"

SPEC = {"walk": {
    "reach": {"source": "regulations B"},
    "doors": {"source": "regulations B", "width": 0.80, "width_main_entrance": 0.90, "height": 2.04},
    "hallways": {"source": "regulations A", "min_width": 0.91, "types": ["hall", "circulation"]},
    "stairs": {"source": "regulations B", "riser_max": 0.18, "going_min": 0.24, "blondel": [0.60, 0.64],
               "width_min": 0.90, "headroom_min": 2.00, "risers_per_flight_max": 18},
    "ramps": {"source": "regulations B", "slope_max": 0.125, "width_min": 1.00},
    "guards": {"source": "regulations A", "trigger": 1.00, "probe": 0.5, "height": 1.00, "height_thick": 0.80,
               "thick_min": 0.50, "gaps": [[0.80, 0.11], [99, 0.18]]},
    "routes": [{"name": "staff to the kitchen", "from": "access", "to": [{"types": ["kitchen"]}],
                "avoid": [{"types": ["living", "dining"]}]}],
}}


def checks(sub, site, spec=SPEC):
    return {c.name.split(":")[0]: c for c in walk.run(sub, site, spec)}


@pytest.fixture(scope="module")
def site():
    return flat_site()


def test_two_rooms_reachable(tmp_path, site):
    sub = two_rooms().load(tmp_path, site)
    c = checks(sub, site)
    assert c["Reach on foot"].score == pytest.approx(1.0), c["Reach on foot"].detail
    nav = walk.build_navgraph(sub, site, SPEC)
    assert sub._nav is nav
    assert set(nav.reachable_spaces()) == {"S01", "S02"}
    d, p = nav.path(nav.space_nodes("S01"), nav.space_nodes("S02"))
    assert np.isfinite(d) and len(p) > 1
    widths = sorted(round(dr["width"], 2) for dr in nav.doors)
    assert widths == pytest.approx([0.9, 1.0], abs=0.03), widths
    assert c["Door clear width"].score == pytest.approx(1.0), c["Door clear width"].detail
    assert c["Door clear height"].score == pytest.approx(1.0), c["Door clear height"].detail


def test_two_rooms_without_opening(tmp_path, site):
    sub = two_rooms(opening=False).load(tmp_path, site)
    c = checks(sub, site)
    assert c["Reach on foot"].score == pytest.approx(0.5), c["Reach on foot"].detail
    assert "S02" in c["Reach on foot"].detail


def test_narrow_door_fails_width(tmp_path, site):
    sub = two_rooms(door_width=0.6).load(tmp_path, site)
    c = checks(sub, site)
    nav = sub._nav
    narrow = min(d["width"] for d in nav.doors)
    assert narrow == pytest.approx(0.6, abs=0.03)
    assert c["Door clear width"].score < 0.6, c["Door clear width"].detail


def test_real_stair_passes(tmp_path, site):
    sub = two_levels(riser=0.175, n_risers=17, going=0.27).load(tmp_path, site)
    c = checks(sub, site)
    assert c["Stairs"].score > 0.95, c["Stairs"].detail
    assert "17 risers of 175 mm" in c["Stairs"].detail
    assert c["Levels connected"].score == pytest.approx(1.0)
    assert c["Reach on foot"].score == pytest.approx(1.0), c["Reach on foot"].detail


def test_beam_low_over_the_stair_is_named(tmp_path, site):
    h = two_levels(riser=0.175, n_risers=17, going=0.27)
    h.add("BM1", "beam", box(7.85, 4.6, 3.09, 8.15, 6.0, 3.3))   # 1.5 m over the 8th tread (z 1.55)
    d = checks(h.load(tmp_path, site), site)["Stairs"].detail
    assert "17 risers of 175 mm" in d and "too little headroom: BM1 is 1.52 m above a tread" in d, d


def test_headroom_passes_through_an_overlapping_solid(tmp_path, site):
    """A point inside a closed solid (two elements overlapping) meets that solid's top first: no ceiling."""
    from types import SimpleNamespace

    from archbench.grader2.model import RayScene
    h = House(dy=0.0)
    h.level("L0", 0.0)
    h.add("BLOCK", "slab", box(0, 0, 0, 1, 1, 1))
    h.add("OVER", "slab", box(0, 0, 2.0, 1, 1, 2.2))
    sub = h.load(tmp_path, site)
    nav = SimpleNamespace(scene=RayScene(sub, with_terrain=False), sub=sub)
    d, by = walk._headroom(nav, np.array([[0.5, 0.5, 0.5], [0.5, 0.5, 1.2]]))
    assert d == pytest.approx([1.5, 0.8]) and by == ["OVER", "OVER"]


def test_nothing_over_the_stair_reads_open_above():
    """A ray that meets nothing is no 10 m ceiling: the stair is open above (an outdoor stair)."""
    assert walk._lowest_headroom(np.array([np.inf, np.inf]), [None, None]) == (math.inf, None)
    assert walk._lowest_headroom(np.array([np.inf, 1.2, 3.0]), [None, "BM1", "R1"]) == (1.2, "BM1")


def test_steep_stair_fails_and_blocks(tmp_path, site):
    sub = two_levels(riser=0.30, n_risers=10, going=0.27).load(tmp_path, site)
    c = checks(sub, site)
    assert c["Stairs"].score < 0.2, c["Stairs"].detail
    assert c["Levels connected"].score == pytest.approx(0.0)
    assert "S02" not in sub._nav.reachable_spaces()


def test_terrace_without_guard_fails(tmp_path, site):
    sub = two_levels(terrace=True).load(tmp_path, site)
    c = checks(sub, site)
    assert "S04" in sub._nav.reachable_spaces()
    g = c["Guards at drops"]          # the terrace's 18 m of open edge fail; the stair void's guards pass
    assert g.score < 0.3 and g.value >= 17.0, g.detail


def test_terrace_with_guard_passes(tmp_path, site):
    sub = two_levels(terrace=True, terrace_guard=1.0).load(tmp_path, site)
    c = checks(sub, site)
    g = c["Guards at drops"]
    assert g.score > 0.95 and g.value < 0.5, g.detail


def test_terrace_low_guard_fails(tmp_path, site):
    sub = two_levels(terrace=True, terrace_guard=0.7).load(tmp_path, site)
    g = checks(sub, site)["Guards at drops"]
    assert g.score < 0.3 and g.value >= 17.0, g.detail


def test_staff_route_through_living_fails(tmp_path, site):
    sub = three_rooms().load(tmp_path / "a", site)
    c = checks(sub, site)
    assert c["Reach on foot"].score == pytest.approx(1.0)
    r = c["Route"]
    assert r.score == pytest.approx(0.0), r.detail
    assert "only through avoided spaces" in r.detail
    sub2 = three_rooms(kitchen_door=True).load(tmp_path / "b", site)
    assert checks(sub2, site)["Route"].score == pytest.approx(1.0)


def test_selectors(tmp_path, site):
    sub = three_rooms().load(tmp_path, site)
    assert walk.select_spaces(sub, {"types": ["kitchen"], "users": ["staff"]}) == ["S03"]
    assert walk.select_spaces(sub, {"all": True, "not": [{"types": ["living"]}]}) == ["S01", "S03"]
    assert walk.select_spaces(sub, [{"name": "entr"}, "S02"]) == ["S01", "S02"]


def test_big_house_runtime(tmp_path):
    site = flat_site(0, 0, 120, 120, access=(70.0, 5.0))
    sub = big_house(levels=3).load(tmp_path, site)
    t = time.time()
    out = walk.run(sub, site, SPEC)
    dt = time.time() - t
    c = {x.name.split(":")[0]: x for x in out}
    nav = sub._nav
    print(f"\nbig house: {nav.N} nodes, {len(nav.eu)} edges, grid {nav.nx}x{nav.ny} at {nav.h:.2f} m, "
          f"run() {dt:.1f} s")
    for x in out:
        print(f"  {x.name}: {x.score:.2f} | {x.detail[:300]}")
    assert c["Reach on foot"].score == pytest.approx(1.0), c["Reach on foot"].detail
    assert c["Levels connected"].score == pytest.approx(1.0)
    assert dt < 180


@pytest.mark.parametrize("task,at", [("meadow-villa", (70.0, 85.0, 0.0)), ("stream-retreat", (28.0, 43.0, 0.0)),
                                     ("city-lot-house", (0.1, 8.0, 0.2))])
def test_task_specs_run(tmp_path, task, at):
    """Each task's spec/walk.yaml runs on its real site.json without errors."""
    spec = yaml.safe_load((TASKS / task / "spec" / "walk.yaml").read_text())
    site = Site.load(TASKS / task / "site.json")
    h = two_levels(terrace=True, terrace_guard=1.0)
    h.dx, h.dy, h.dz = at[0], at[1] + 3.0, at[2]
    sub = h.load(tmp_path, site)
    t = time.time()
    out = walk.run(sub, site, spec)
    print(f"\n{task}: {time.time() - t:.1f} s, grid {sub._nav.nx}x{sub._nav.ny}")
    for c in out:
        print(f"  {c.name}: {c.score:.2f} | {c.detail[:240]}")
        assert "error" not in c.detail.lower(), c.detail
    assert out[0].name.startswith("Reach on foot")


def test_guard_height_and_gaps_apart_when_their_sources_differ(tmp_path, site):
    """meadow-villa: the height (CCH R.134-59) and the gaps (NF P01-012) are admitted apart (split_gaps)."""
    spec = {"walk": dict(SPEC["walk"], guards=dict(SPEC["walk"]["guards"], split_gaps=True))}
    sub = two_levels(terrace=True, terrace_guard=1.0).load(tmp_path / "a", site)
    c = {x.name: x for x in walk.run(sub, site, spec)}
    assert c["Guards at drops"].score > 0.95, c["Guards at drops"].detail
    assert "without gaps" not in c["Guards at drops"].detail
    gap = c["Guard openings (gaps)"]
    assert gap.score == pytest.approx(1.0) and "lets a sphere through" in gap.detail
    low = two_levels(terrace=True, terrace_guard=0.7).load(tmp_path / "b", site)
    c = {x.name: x for x in walk.run(low, site, spec)}
    assert c["Guards at drops"].score < 0.3, c["Guards at drops"].detail
    joint = {x.name: x for x in walk.run(low, site, SPEC)}      # without the split: one check, as before
    assert "Guard openings (gaps)" not in joint and joint["Guards at drops"].score < 0.3


# ---------------------------------------------------------------- guards: the verifier's mechanisms and the policy
Z1 = 0.15 + 17 * 0.175          # two_levels' upper floor and terrace (12 x 3 m, open edge at y = -3)


def _terrace(*south):
    """two_levels' terrace with full side guards and the given south guard meshes (y -2.98 to -2.93)."""
    h = two_levels(terrace=True)
    h.add("G_W", "guard", box(0.02, -2.98, Z1, 0.07, 0.0, Z1 + 1.1))
    h.add("G_E", "guard", box(11.93, -2.98, Z1, 11.98, 0.0, Z1 + 1.1))
    if south:
        h.add("G_S", "guard", *south)
    return h


def _balusters(clear, rail=(1.05, 1.10), w=0.02):
    xs = np.arange(0.07, 11.93 - w, clear + w)
    return [box(x, -2.98, Z1, x + w, -2.93, Z1 + rail[0]) for x in xs] + \
        [box(0.02, -2.98, Z1 + rail[0], 11.98, -2.93, Z1 + rail[1])]


def _deck(z, *extra):
    """A 4 x 4 m deck with its top at z, walled on three sides and open to +x; extra: (id, type, mesh)."""
    h = House()
    h.level("L0", z)
    h.add("DK", "slab", box(0, 0, z - 0.2, 4, 4, z))
    h.add("W_S", "wall", box(0, 0, z, 4, 0.2, z + 2.5))
    h.add("W_N", "wall", box(0, 3.8, z, 4, 4, z + 2.5))
    h.add("W_W", "wall", box(0, 0.2, z, 0.2, 3.8, z + 2.5))
    for eid, t, m in extra:
        h.add(eid, t, m)
    h.space("S1", "terrace", "L0", (0.2, 0.2, 4.0, 3.8))
    return h


def _guard(sub, site, spec=SPEC):
    return checks(sub, site, spec)["Guards at drops"]


def test_guard_rail_above_the_height_counts(tmp_path, site):
    """M1: the guard top is its highest point within the cell: balusters under a rail set above the height pass."""
    g = _guard(_terrace(*_balusters(0.09)).load(tmp_path / "a", site), site)
    assert g.passed is True and not g.outcome, g.detail
    g = _guard(_terrace(*_balusters(0.09, rail=(0.70, 0.75))).load(tmp_path / "b", site), site)
    assert g.passed is False and "too low" in g.detail, g.detail


def test_guard_panel_joints_pass_and_a_slot_fails(tmp_path, site):
    """M3: the height is read over +-0.10 m along the edge; 0.05 m joints between glass panels are no opening."""
    panels = [box(0.02 + k, -2.98, Z1, 0.97 + k, -2.93, Z1 + 1.05) for k in range(12)]
    g = _guard(_terrace(*panels).load(tmp_path / "a", site), site)
    assert g.passed is True, g.detail
    panels[5] = box(5.02, -2.98, Z1, 5.67, -2.93, Z1 + 1.05)      # a 0.35 m slot
    g = _guard(_terrace(*panels).load(tmp_path / "b", site), site)
    assert g.passed is False and 0.2 <= g.value <= 0.6, g.detail


def test_guard_opening_within_the_tolerance_is_not_verified(tmp_path, site):
    """Policy: an opening within limit + 0.015 m is not verified; one clearly over the limit fails."""
    g = _guard(_terrace(*_balusters(0.135)).load(tmp_path / "a", site), site)
    assert g.outcome == "NOT_VERIFIED" and g.passed is None and g.detail.startswith("not verified"), g.detail
    g = _guard(_terrace(*_balusters(0.20)).load(tmp_path / "b", site), site)
    assert g.passed is False and "opening" in g.detail, g.detail


def test_guard_fixture_set_into_the_floor_is_not_a_drop(tmp_path, site):
    """M2: one ray down from a step above the edge; a closed solid filling the column at the edge's level (a bath
    set into the floor) leaves nothing to fall into. The same hole left open fails."""
    def house(bath):
        h = House()
        h.level("L0", 0.15)
        h.level("L1", 3.0)
        h.add("SL0", "slab", box(0, 0, -0.15, 6, 6, 0.15))
        h.add("SL1", "slab", box(0, 0, 2.8, 6, 2.0, 3.0), box(0, 2.8, 2.8, 6, 6, 3.0), box(0, 2.0, 2.8, 2.0, 2.8, 3.0),
              box(3.6, 2.0, 2.8, 6, 2.8, 3.0))
        h.add("W1", "wall", box(0, 0, 3.0, 6, 0.2, 5.8), box(0, 5.8, 3.0, 6, 6, 5.8), box(0, 0.2, 3.0, 0.2, 5.8, 5.8),
              box(5.8, 0.2, 3.0, 6, 5.8, 5.8))
        h.add("RF", "roof", box(-0.3, -0.3, 5.8, 6.3, 6.3, 6.0))
        if bath:
            h.add("BATH", "fixture", box(2.0, 2.0, 2.62, 3.6, 2.8, 3.55))
        h.space("S0", "living", "L0", (0, 0, 6, 6))
        h.space("S1", "bedroom", "L1", (0.2, 0.2, 5.8, 5.8))
        return h
    g = _guard(house(True).load(tmp_path / "a", site), site)
    assert g.passed is True, g.detail
    g = _guard(house(False).load(tmp_path / "b", site), site)
    assert g.passed is False and g.value >= 4.0, g.detail


def test_guard_site_feature_breaks_the_fall(tmp_path, site):
    """M7: a site feature standing above the terrain grid (the stream boulder) is a surface for the drop search."""
    rock = Site(dict(site.raw, features=[{"id": "boulder", "kind": "boulder", "top_z": 1.2,
                                          "polygon": [[4, 20], [6, 20], [6, 24], [4, 24]]}]))
    g = _guard(_deck(1.5).load(tmp_path / "a", rock), rock)
    assert g.passed is True, g.detail
    g = _guard(_deck(1.5).load(tmp_path / "b", site), site)
    assert g.passed is False, g.detail


def test_guard_floor_beyond_an_upstand_is_closed(tmp_path, site):
    """M5: a free ray over a surface no more than the trigger below the edge is closed: a kick plate and a raised
    floor beyond it leave nothing to fall down; the kick plate alone fails."""
    kick = ("KP", "guard", box(4.0, 0.2, 1.30, 4.04, 3.8, 1.78))
    up = ("SL_UP", "slab", box(4.04, 0.2, 1.74, 5.5, 3.8, 1.88))
    g = _guard(_deck(1.5, kick, up).load(tmp_path / "a", site), site)
    assert g.passed is True, g.detail
    g = _guard(_deck(1.5, kick).load(tmp_path / "b", site), site)
    assert g.passed is False, g.detail


def test_guard_buried_surfaces_are_no_edges(tmp_path, site):
    """M6: surfaces under the terrain (a pipe beside a deeper tank) are not walked on, so they have no edges."""
    h = House()
    h.level("L0", 0.15)
    h.add("PIPE", "site", box(1, 1, -0.9, 4, 1.3, -0.5))
    h.add("TANK", "site", box(1, 1.3, -2.5, 4, 3, -2.0))
    h.add("PAD", "site", box(6, 1, -0.1, 8, 3, 0.15))
    h.space("S1", "terrace", "L0", (0, 0, 9, 4))
    g = _guard(h.load(tmp_path, site), site)
    assert g.passed is True, g.detail


def test_guard_drop_just_over_the_trigger_is_not_verified(tmp_path, site):
    """Policy: a drop over the trigger by less than 0.25 m to the terrain is not verified; a clear drop fails."""
    g = _guard(_deck(1.05).load(tmp_path / "a", site), site)
    assert g.outcome == "NOT_VERIFIED", g.detail
    g = _guard(_deck(1.40).load(tmp_path / "b", site), site)
    assert g.passed is False, g.detail


def _stream_site(water: bool) -> Site:
    nx, ny = 46, 46
    z = np.zeros((ny, nx))
    z[:, np.arange(nx) - 15 >= 4] = -1.5
    raw = dict(flat_site().raw, terrain={"origin": [-15.0, 0.0], "spacing": 1.0, "nx": nx, "ny": ny, "z": z.tolist()})
    if water:
        raw["water"] = [{"id": "stream", "polygon": [[4, 2], [28, 2], [28, 43], [4, 43]], "normal_z": 0.0}]
    return Site(raw)


def test_guard_at_the_water_is_not_verified(tmp_path):
    """Policy: the rules given do not address water access: an edge at the water's level is not verified."""
    wet = _stream_site(True)
    g = _guard(_deck(0.3).load(tmp_path / "a", wet), wet)
    assert g.outcome == "NOT_VERIFIED" and "water" in g.detail, g.detail
    dry = _stream_site(False)
    g = _guard(_deck(0.3).load(tmp_path / "b", dry), dry)
    assert g.passed is False, g.detail
    g = _guard(_deck(2.0).load(tmp_path / "c", wet), wet)      # a stage over the stream: the drop lands in the water
    assert g.outcome == "NOT_VERIFIED" and "water" in g.detail, g.detail
    g = _guard(_deck(4.5).load(tmp_path / "d", wet), wet)      # higher than water_access_height (3.5 m): judged
    assert g.passed is False, g.detail


def test_guard_short_run_at_the_end_of_an_edge_is_not_verified():
    """Policy: a failing run of 0.10 m or less at a corner or the end of an edge is not verified."""
    ch = [[0, 1, 2, 3, 4]]
    none = np.zeros(5, dtype=bool)
    runs, nv = walk._classify_runs(ch, [0, 0, 0, 0, 1], none, 0.1)
    assert runs == [] and nv.tolist() == [0, 0, 0, 0, 1]
    runs, nv = walk._classify_runs(ch, [0, 0, 1, 0, 0], none, 0.1)
    assert runs == [[2]] and not nv.any()
    runs, nv = walk._classify_runs(ch, [0, 0, 0, 1, 1], none, 0.1)
    assert runs == [[3, 4]]
    runs, nv = walk._classify_runs(ch, [1, 1, 1, 0, 0], [1, 1, 1, 0, 0], 0.1)
    assert runs == [] and nv.tolist() == [1, 1, 1, 0, 0]


def test_window_glass_named_door_is_not_a_leaf():
    """M4: glazing is a door leaf when marked door, or called a door with its bottom within 0.3 m of the floor."""
    from types import SimpleNamespace as NS
    floor = NS(type="slab", id="SL", meta={}, mesh=box(0, 0, -0.2, 6, 6, 0.0))
    glass = lambda z0, **meta: NS(type="glazing", id="G1", meta=meta, mesh=box(1, 0, z0, 2, 0.02, 2.1))
    assert walk._leaf_reason(glass(0.9, name="Door side window"), [0.0], 0.22, [floor]) == ""
    assert walk._leaf_reason(glass(0.05, name="Garden door glass"), [0.0], 0.22, [floor]) == "named door"
    assert walk._leaf_reason(glass(0.9, name="Pane", door=True), [0.0], 0.22, [floor]) == "marked door"
    assert walk._leaf_reason(glass(0.0, name="Outdoor pane"), [0.0], 0.22, [floor]) == ""


def test_stair_side_is_one_edge_and_its_guard_is_read_from_each_tread():
    """A stair's side is one run of edge (not cut every 0.25 m of rise); stacked edges are others. The closing of
    slots runs on absolute heights, so a guard tall over the lower tread is not tall over the next one up, and a
    sloped rail is read at its own height."""
    from types import SimpleNamespace as NS
    ix = np.r_[np.arange(6), np.arange(6)]
    z = np.r_[np.repeat([0.0, 0.17, 0.34], 2), np.full(6, 3.0)]
    nav = NS(ix=ix, iy=np.full(12, 5), z=z, cfg={"max_step": 0.22})
    DX = np.tile([0.0, -1.0, 0.0], (12, 1))
    chains = walk._edge_chains(nav, np.arange(12), DX)
    assert sorted(chains) == [list(range(6)), list(range(6, 12))]
    hz = np.arange(0.05, 1.301, 0.025)
    B = np.zeros((2, 10, len(hz)), dtype=bool)
    B[0, :, hz <= 1.0 + 1e-9] = True          # over the lower tread: top 1.00
    B[1, :, hz <= 0.85 + 1e-9] = True         # one riser up: top 0.85 (1.03 absolute)
    tall, gfail, gnv, _ = walk._guard_eval(None, B, hz, np.array([1.0, 1.0]), [[0, 1]], np.array([False, False]),
                                           [(99.0, 0.10)], 0.1, np.array([0.0, 0.18]))
    assert tall.tolist() == [True, False]
    slope = np.linspace(1.00, 0.88, 20)       # a rail sloping 0.12 m over two cells of one tread: 0.88-1.00 m up
    B = (hz[None, None, :] <= slope.reshape(2, 10)[:, :, None] + 1e-9)
    tall, _, _, _ = walk._guard_eval(None, B, hz, np.array([1.0, 1.0]), [[0, 1]], np.array([False, False]),
                                     [(99.0, 0.10)], 0.1, np.array([0.0, 0.0]))
    assert not tall.any()                     # the window closes slots; it does not lift a sloped rail


# ---- reach, egress, doors, halls, stairs and routes: false-fail fixes (each NOT_VERIFIED path has a test)
EGRESS = {"walk": {"reach": {"source": "regulations B"},
                   "egress": {"source": "regulations A", "width": 0.81, "height": 1.98}}}


def _reach(sub, site):
    return checks(sub, site)["Reach on foot"]


@pytest.mark.parametrize("eid,etype,meta,opens", [
    ("GZ1", "glazing", {"openable": 1.0}, True),          # a glazed door: openable from the floor
    ("GZ1", "glazing", {}, False),                        # fixed glass blocks
    ("Garden_gate_1", "site", {}, True),                  # a thin site element named gate swings open
    ("Garden_panel_1", "site", {}, False),
])
def test_reach_doors_and_gates_open(tmp_path, site, eid, etype, meta, opens):
    h = two_rooms()
    h.add(eid, etype, box(4.95, 2.0, 0.15, 5.05, 2.9, 2.3), **meta)   # fills the door between S01 and S02
    r = _reach(h.load(tmp_path, site), site)
    assert (r.passed is True) == opens and (r.passed is False) == (not opens), r.detail


@pytest.mark.parametrize("dz,outcome", [(0.25, "NOT_VERIFIED"), (0.45, "FAIL")])
def test_reach_step_a_little_over_max_step_is_not_verified(tmp_path, site, dz, outcome):
    """A step up to max_step + lenient_step (0.22 + 0.05 m) is climbed by the lenient body: not verified."""
    h = two_rooms()
    h.add("SL2", "slab", box(5.1, 0.2, 0.15, 9.8, 4.8, 0.15 + dz))
    r = _reach(h.load(tmp_path, site), site)
    assert (r.outcome == "NOT_VERIFIED") if outcome == "NOT_VERIFIED" else (r.passed is False), r.detail
    assert "S02" in r.detail


def test_reach_by_sidling_only_is_not_verified(tmp_path, site):
    """A 0.5 m gap through a 1.2 m thick wall: too narrow for the 0.6 m body, wide enough to sidle through."""
    h = two_rooms()
    h.add("W_I", "wall", walk_wall(4.4, 0.2, 5.6, 4.8, 0.15, 3.0, [(2.0, 2.5, 2.3)]))
    h.spaces[0]["rect"], h.spaces[1]["rect"] = (0.2, 0.2, 4.4, 4.8), (5.6, 0.2, 9.8, 4.8)
    r = _reach(h.load(tmp_path, site), site)
    assert r.outcome == "NOT_VERIFIED" and "sidling" in r.detail, r.detail


def test_egress_door_to_the_ground_passes(tmp_path, site):
    e = checks(two_rooms().load(tmp_path, site), site, EGRESS)["Egress"]
    assert e.passed is True and "S01/outside 1.00 x" in e.detail, e.detail


def test_egress_full_height_opening_counts(tmp_path, site):
    """A gap in the wall up to the roof has no head: it is still a way out (a full-height opening)."""
    h = two_rooms()
    h.add("W_S", "wall", walk_wall(0, 0, 10, 0.2, 0.15, 3.0, [(2.0, 3.0, 3.0)]))
    e = checks(h.load(tmp_path, site), site, EGRESS)["Egress"]
    assert e.passed is True and "(no head)" in e.detail, e.detail


def test_egress_door_high_over_the_ground_fails(tmp_path, site):
    """The house raised 1.2 m with no steps: its door leads nowhere on foot (a verified FAIL, with the reason)."""
    h = two_rooms()
    h.dz = 1.2
    e = checks(h.load(tmp_path, site), site, EGRESS)["Egress"]
    assert e.passed is False and "no floor of any room joins the ground on foot" in e.detail, e.detail


def test_door_within_5_mm_of_the_width_passes(tmp_path, site):
    c = checks(two_rooms(door_width=0.797).load(tmp_path, site), site)
    assert c["Door clear width"].score == pytest.approx(1.0), c["Door clear width"].detail


def test_hall_with_no_floor_is_not_verified(tmp_path, site):
    h = two_rooms()
    h.level("L1", 6.0)
    h.space("H1", "hall", "L1", (0.2, 0.2, 4.9, 4.8))
    c = checks(h.load(tmp_path, site), site)["Hallway width"]
    assert c.outcome == "NOT_VERIFIED" and "H1 (no floor)" in c.detail, c.detail


def test_riser_spread_is_reported_not_judged():
    res = {"ids": ["ST"], "steps": [(0.15, 0.28)] * 5 + [(0.18, 0.28)] * 5, "flight_risers": [10],
           "flight_rises": [1.65], "width": 1.0, "headroom": 2.5, "connects": True}
    sc, det = walk._score_stair(res, {"riser_max": 0.2, "headroom_min": 2.0}, 0.9)
    assert sc == 1.0 and "differ by 30 mm; reported, not judged" in det, det


def test_garden_steps_linking_no_floor_are_not_applicable(tmp_path, site):
    h = two_rooms()
    h.add("GST", "stair", box(15, 0, 0, 16, 0.3, 0.15), box(15, 0.3, 0, 16, 0.6, 0.30), box(15, 0.6, 0, 16, 0.9, 0.45))
    c = checks(h.load(tmp_path, site), site)["Stairs"]
    assert c.detail.startswith("not applicable") and "garden steps" in c.detail, c.detail


def test_route_to_a_space_not_drawn_is_not_verified(tmp_path, site):
    r = checks(two_rooms().load(tmp_path, site), site)["Route"]       # no kitchen in two_rooms
    assert r.outcome == "NOT_VERIFIED" and "no space matching" in r.detail, r.detail


@pytest.mark.parametrize("z,ok", [(0.3, True), (2.0, False)])
def test_water_route_by_position_not_name(tmp_path, z, ok):
    """LFBKmxh: a space named "bathing" high over the stream is no way into the water; a deck just over it is."""
    spec = yaml.safe_load((TASKS / "stream-retreat" / "spec" / "walk.yaml").read_text())
    route = [r for r in spec["walk"]["routes"] if "water" in r["name"]]
    wet = _stream_site(True)
    h = House()
    h.level("L0", z)
    h.add("DK", "slab", box(0, 0, z - 0.2, 6, 4, z))
    h.add("W_W", "wall", box(0, 0, z, 0.2, 4, z + 2.5))
    h.space("S1", "living", "L0", (0.2, 0.2, 6.0, 4.0), name="Bathing landing and living")
    r = checks(h.load(tmp_path, wet), wet, {"walk": {"reach": {}, "routes": route}})["Route"]
    assert (r.score == pytest.approx(1.0)) == ok and r.outcome != "NOT_VERIFIED", r.detail


def test_reach_across_a_slot_in_the_floor_is_lenient_only(tmp_path, site):
    """krZgwzP: two slabs 0.15 m apart under a doorway, 1 m over the ground: the lenient body steps over the slot,
    the strict one does not (a space reached only so is not verified)."""
    from scipy.sparse.csgraph import connected_components

    h = two_rooms()
    h.dz = 1.0
    h.add("SL0", "slab", box(0, 0, -0.15, 4.93, 5, 0.15), box(5.08, 0, -0.15, 10, 5, 0.15))
    sub = h.load(tmp_path, site)
    nav = walk.build_navgraph(sub, site, SPEC)
    a, b = nav.space_nodes("S01")[0], nav.space_nodes("S02")[0]
    _, c = connected_components(nav.A_nav, directed=False)
    _, cr = connected_components(nav.A_nav_r, directed=False)
    assert c[a] != c[b] and cr[a] == cr[b]


def test_ramp_split_into_many_faces_is_measured(tmp_path, site):
    """A ramp whose sloped surface is meshed as many equal triangles (none over 10% of the total) is measured,
    not raised (meadow oaGF4RU)."""
    import trimesh
    h = two_rooms()
    r = box(-4.0, 1.0, 0.0, 0.0, 2.2, 0.1)
    v = r.vertices.copy()
    v[:, 2] += (v[:, 0] + 4.0) * 0.08                # 1:12.5, rising to the entrance side
    r = trimesh.Trimesh(v, r.faces).subdivide().subdivide()
    assert (r.face_normals[:, 2] > 0.9).sum() > 10
    h.add("RP1", "ramp", r)
    c = checks(h.load(tmp_path, site), site)
    assert "check raised" not in c["Ramps"].detail, c["Ramps"].detail
    assert "RP1: slope 1:12.5" in c["Ramps"].detail, c["Ramps"].detail
