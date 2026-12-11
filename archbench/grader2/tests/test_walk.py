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
