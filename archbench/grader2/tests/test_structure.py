"""structure.py on synthetic submissions (real Site objects from small site dicts).

    infra/gtest.sh python3 -m pytest -q archbench/grader2/tests/test_structure.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _struct_helpers import box, el, make_site, rect, spec_for, walls_on_footings, write_submission  # noqa: E402

from archbench.grader2 import structure  # noqa: E402

L01 = [{"id": "L0", "elevation": 0.0, "floor_to_floor": 3.0}, {"id": "L1", "elevation": 3.0, "floor_to_floor": 3.0}]


def checks(sub, site, spec) -> dict:
    return {c.name: c for c in structure.run(sub, site, spec)}


def find(cs: dict, prefix: str):
    return next(c for n, c in cs.items() if n.startswith(prefix))


def slab_house(tmp_path, z_found, site_kind="meadow"):
    site = make_site(site_kind)
    els = walls_on_footings(20, 20, 26, 26, z_found, 2.8)
    els.append(el("SL1", "slab", "concrete", box(20, 20, 2.8, 26, 26, 3.0)))
    return write_submission(tmp_path, els, site, levels=L01), site


# ---------------------------------------------------------------- the reference case
def test_slab_on_walls_on_deep_strip_footings_passes(tmp_path):
    sub, site = slab_house(tmp_path, -0.9)
    cs = checks(sub, site, spec_for("meadow-villa"))
    for name in ("Load path", "Deflection", "Bending", "Bearing", "Footing depth", "Columns and walls", "Wind"):
        assert find(cs, name).score == pytest.approx(1.0), find(cs, name).detail


def test_load_path_check_name_and_core_value(tmp_path):
    sub, site = slab_house(tmp_path, -0.9)
    lp = [c for c in structure.run(sub, site, spec_for("meadow-villa")) if c.name.lower().startswith("load path")]
    assert len(lp) == 1 and lp[0].value == pytest.approx(1.0)


def test_weighing_and_load_conservation(tmp_path):
    sub, site = slab_house(tmp_path, -0.9)
    td = structure.load_takedown(sub, site, spec_for("meadow-villa"))
    vol = sum(e.volume for e in sub.elements.values())
    assert td.totals["dead_kN"] == pytest.approx(25.0 * vol, rel=1e-6)        # concrete 25 kN/m3 (meadow)
    # no spaces on L1: a roof. Roof load 0.4 or snow 0.8 x 0.45 + 0.2 (flatter than 3%) = 0.56, whichever is larger,
    # never both: 0.56 in the snow component, no imposed load
    assert td.totals["live_kN"] == pytest.approx(0.0, abs=1e-6)
    assert td.totals["snow_kN"] == pytest.approx(0.56 * 36.0, rel=0.02)
    applied = td.totals["dead_kN"] + td.totals["live_kN"] + td.totals["snow_kN"]
    assert td.totals["ground_kN"] == pytest.approx(applied, rel=1e-6)
    assert td.elements["SL1"]["supports"].keys() == {"WS", "WN", "WW", "WE"}
    f = td.foundations["FS"]
    assert f["layer"].startswith("sand and gravel") and f["allowable_kPa"] == 200.0
    assert 30 < f["mean_kPa"] < 120
    assert structure.load_takedown(sub, site, spec_for("meadow-villa")) is td  # cached on sub


def test_layers_weigh_by_thickness_fraction(tmp_path):
    site = make_site("meadow")
    layers = [{"material": "concrete", "thickness": 0.2}, {"material": "mineral_wool", "thickness": 0.2}]
    els = [el("SL", "slab", "concrete", box(20, 20, -0.4, 24, 24, 0.0), layers=layers)]
    sub = write_submission(tmp_path, els, site)
    td = structure.load_takedown(sub, site, spec_for("meadow-villa"))
    assert td.elements["SL"]["weight_kN"] == pytest.approx(16 * 0.4 * (25.0 * 0.5 + 0.3 * 0.5), rel=1e-6)


def test_open_mesh_is_estimated_and_flagged(tmp_path):
    site = make_site("meadow")
    m = box(20, 20, 0.0, 24, 24, 0.2)
    m.update_faces(np.arange(len(m.faces)) != 0)   # drop one triangle: no longer closed
    sub = write_submission(tmp_path, [el("SL", "slab", "concrete", m)], site)
    td = structure.load_takedown(sub, site, spec_for("meadow-villa"))
    assert not td.elements["SL"]["solid"]
    assert td.elements["SL"]["weight_kN"] == pytest.approx(m.area / 2 * 0.15 * 25.0, rel=1e-6)
    assert "Open meshes" in find(checks(sub, site, spec_for("meadow-villa")), "Weight").detail


# ---------------------------------------------------------------- foundations
def test_shallow_footings_fail_depth_and_bear_on_topsoil(tmp_path):
    # grader v5.0: a footing in the topsoil fails the depth rule; its pressure is taken on the gravel below (the site
    # report has the topsoil removed under any foundation, which the model cannot show), not scored 0
    sub, site = slab_house(tmp_path, -0.3)
    cs = checks(sub, site, spec_for("meadow-villa"))
    assert find(cs, "Footing depth").score < 0.05 and find(cs, "Footing depth").passed is False
    b = find(cs, "Bearing")
    assert b.passed is True and "topsoil" in b.detail and b.ratio < 1.0
    td = structure.load_takedown(sub, site, spec_for("meadow-villa"))
    f = td.foundations["FS"]
    assert f["layer"].startswith("topsoil removed") and f["allowable_kPa"] == 200.0 and f["replaced"]


def test_heavy_concrete_house_on_small_pads_in_soft_clay_fails_bearing(tmp_path):
    site = make_site("city")
    els = [el("SL", "slab", "concrete", box(20, 20, 3.0, 26, 26, 3.3))]
    for n, (x, y) in enumerate([(20, 20), (25.7, 20), (20, 25.7), (25.7, 25.7)]):
        els.append(el(f"C{n}", "column", "concrete", box(x, y, -3.5, x + 0.3, y + 0.3, 3.0)))
        els.append(el(f"P{n}", "foundation", "concrete", box(x - 0.15, y - 0.15, -4.0, x + 0.45, y + 0.45, -3.5)))
    sub = write_submission(tmp_path, els, site, levels=L01)
    cs = checks(sub, site, spec_for("city-lot-house"))
    assert find(cs, "Load path").score == pytest.approx(1.0)
    assert find(cs, "Bearing").score < 0.05
    td = structure.load_takedown(sub, site, spec_for("city-lot-house"))
    p = td.foundations["P0"]
    assert p["allowable_kPa"] == 50.0 and p["mean_kPa"] > 100.0


def test_piles_mixed_with_footings_on_soft_clay_score_lower(tmp_path):
    site = make_site("city")
    els = [el("SL", "slab", "concrete", box(20, 20, 3.0, 26, 26, 3.3)),
           el("C0", "column", "concrete", box(20, 20, -0.5, 20.4, 20.4, 3.0)),
           el("PILE0", "foundation", "concrete", box(20, 20, -9.5, 20.4, 20.4, -0.5)),
           el("W1", "wall", "concrete", box(25.6, 20, -3.5, 26, 26, 3.0)),
           el("F1", "foundation", "concrete", box(25.2, 20, -4.0, 26.4, 26, -3.5))]
    sub = write_submission(tmp_path, els, site, levels=L01)
    c = find(checks(sub, site, spec_for("city-lot-house")), "Differential settlement")
    assert c.weight > 0 and c.score < 0.6, c.detail


# ---------------------------------------------------------------- spans
def test_twelve_metre_clear_span_of_thin_slab_fails_deflection(tmp_path):
    site = make_site("meadow")
    els = [el("WA", "wall", "concrete", box(20, 20, 0.0, 20.2, 24, 3.0)),
           el("WB", "wall", "concrete", box(32.2, 20, 0.0, 32.4, 24, 3.0)),
           el("SL", "slab", "concrete", box(20, 20, 3.0, 32.4, 24, 3.15))]
    sub = write_submission(tmp_path, els, site, levels=L01)
    cs = checks(sub, site, spec_for("meadow-villa"))
    assert find(cs, "Load path").score == pytest.approx(1.0)
    assert find(cs, "Deflection").score < 0.1, find(cs, "Deflection").detail


def test_four_metre_span_of_same_slab_passes(tmp_path):
    site = make_site("meadow")
    els = [el("WA", "wall", "concrete", box(20, 20, 0.0, 20.2, 24, 3.0)),
           el("WB", "wall", "concrete", box(24.2, 20, 0.0, 24.4, 24, 3.0)),
           el("SL", "slab", "concrete", box(20, 20, 3.0, 24.4, 24, 3.15))]
    sub = write_submission(tmp_path, els, site, levels=L01)
    assert find(checks(sub, site, spec_for("meadow-villa")), "Deflection").score == pytest.approx(1.0)


def cantilever(tmp_path, c, thick=0.25, back=4.0):
    """A slab spanning `back` m between two walls, then cantilevering c m past the second wall (stream rock)."""
    site = make_site("stream")
    x1 = 20 + back
    els = [el("WA", "wall", "concrete", box(20, 30, 0.0, 20.2, 34, 3.0)),
           el("WB", "wall", "concrete", box(x1, 30, 0.0, x1 + 0.2, 34, 3.0)),
           el("SL", "slab", "concrete", box(20, 30, 3.0, x1 + 0.2 + c, 34, 3.0 + thick))]
    lv = [{"id": "L0", "elevation": 0.0, "floor_to_floor": 3.0}, {"id": "L1", "elevation": 3.0 + thick}]
    return write_submission(tmp_path, els, site, levels=lv), site


def test_four_metre_cantilever_of_quarter_metre_slab_fails(tmp_path):
    sub, site = cantilever(tmp_path, 4.0)
    cs = checks(sub, site, spec_for("stream-retreat"))
    back = find(cs, "Cantilevers backed")
    assert back.score < 0.5, back.detail                 # 4 m back < 1.5 x 4 m: Part B fails
    # under E_eff = 0.5 E the tip deflection wc^4/8EI is about 13 mm against 2c/240 = 33 mm: it passes
    assert find(cs, "Deflection").score == pytest.approx(1.0)
    td = structure.load_takedown(sub, site, spec_for("stream-retreat"))
    assert td.elements["SL"]["supports"].keys() == {"WA", "WB"}


def test_one_and_a_half_metre_cantilever_passes(tmp_path):
    sub, site = cantilever(tmp_path, 1.5)
    cs = checks(sub, site, spec_for("stream-retreat"))
    assert find(cs, "Cantilevers backed").score == pytest.approx(1.0)
    assert find(cs, "Deflection").score == pytest.approx(1.0), find(cs, "Deflection").detail
    assert find(cs, "Bending").score == pytest.approx(1.0)


def test_thin_four_metre_cantilever_fails_deflection(tmp_path):
    sub, site = cantilever(tmp_path, 4.0, thick=0.12, back=7.0)
    cs = checks(sub, site, spec_for("stream-retreat"))
    assert find(cs, "Deflection").score < 0.7, find(cs, "Deflection").detail
    assert find(cs, "Cantilevers backed").score == pytest.approx(1.0)   # 7 m behind a 4 m cantilever


def column_frame(beams: bool):
    els = []
    for n, (x, y) in enumerate([(20, 20), (25.7, 20), (20, 25.7), (25.7, 25.7)]):
        els.append(el(f"C{n}", "column", "concrete", box(x, y, -0.6, x + 0.3, y + 0.3, 2.9 if beams else 3.4)))
        els.append(el(f"P{n}", "foundation", "concrete", box(x - 0.6, y - 0.6, -1.2, x + 0.9, y + 0.9, -0.6)))
    if beams:
        els += [el("BS", "beam", "concrete", box(20, 20, 2.9, 26, 20.3, 3.4)),
                el("BN", "beam", "concrete", box(20, 25.7, 2.9, 26, 26, 3.4)),
                el("BW", "beam", "concrete", box(20, 20.3, 2.9, 20.3, 25.7, 3.4)),
                el("BE", "beam", "concrete", box(25.7, 20.3, 2.9, 26, 25.7, 3.4))]
    els.append(el("SL", "slab", "concrete", box(20, 20, 3.4, 26, 26, 3.6)))
    return els


def test_slab_on_beams_on_columns_carries_through_the_frame(tmp_path):
    site = make_site("city")
    sub = write_submission(tmp_path, column_frame(True), site, levels=L01)
    cs = checks(sub, site, spec_for("city-lot-house"))
    td = structure.load_takedown(sub, site, spec_for("city-lot-house"))
    assert set(td.elements["SL"]["supports"]) == {"BS", "BN", "BW", "BE"}
    assert set(td.elements["BS"]["supports"]) == {"C0", "C1"}
    assert find(cs, "Load path").score == pytest.approx(1.0)
    assert find(cs, "Deflection").score == pytest.approx(1.0)
    lat = find(cs, "Lateral system")
    assert lat.passed is True and "frame" in lat.detail
    assert "frames 2/2" in find(cs, "Lateral wall area").detail


def test_flat_slab_on_corner_columns_uses_crossing_strips(tmp_path):
    site = make_site("city")
    sub = write_submission(tmp_path, column_frame(False), site, levels=L01)
    cs = checks(sub, site, spec_for("city-lot-house"))
    d = find(cs, "Deflection")
    assert d.score > 0.9, d.detail     # corner-supported 5.7 m plate, 0.2 m: about 0.7 of L/240
    assert find(cs, "Load path").score == pytest.approx(1.0)


def test_water_tank_is_weighed_as_a_shell_plus_its_water(tmp_path):
    site = make_site("city")
    els = column_frame(True) + [el("TANK", "fixture", "steel", box(22, 22, 3.6, 23.5, 23.5, 4.8),
                                   what="water tank", capacity_l=2000)]
    sub = write_submission(tmp_path, els, site, levels=L01)
    td = structure.load_takedown(sub, site, spec_for("city-lot-house"))
    t = td.elements["TANK"]
    assert t["weight_kN"] < 15.0                                  # not 1.5 x 1.5 x 1.2 m of solid steel
    assert t["applied_kN"][1] == pytest.approx(20.0, rel=1e-6)    # 2,000 l x 10 kN/m3, imposed
    assert t["supports"].keys() == {"SL"}


def test_pier_on_the_boulder_bears_on_it(tmp_path):
    site = make_site("stream")
    els = [el("PB", "column", "stone", box(41, 37, 1.2, 42, 38, 4.0)),
           el("PL", "column", "stone", box(30, 37, 0.0, 31, 38, 4.0)),
           el("SL", "slab", "concrete", box(30, 37, 4.0, 42, 38, 4.3))]
    sub = write_submission(tmp_path, els, site, levels=[{"id": "L0", "elevation": 4.3}])
    td = structure.load_takedown(sub, site, spec_for("stream-retreat"))
    f = td.foundations["PB"]
    assert f["layer"] == "boulder" and f["allowable_kPa"] == 600.0
    assert td.foundations["PL"]["allowable_kPa"] == 1000.0
    cs = checks(sub, site, spec_for("stream-retreat"))
    assert find(cs, "Load path").score == pytest.approx(1.0)
    assert find(cs, "Footing depth").score == pytest.approx(1.0)   # on rock: no minimum depth


# ---------------------------------------------------------------- load path
def test_floating_slab_has_no_load_path(tmp_path):
    site = make_site("meadow")
    sub = write_submission(tmp_path, [el("SL", "slab", "concrete", box(20, 20, 3.0, 26, 26, 3.2))], site, levels=L01)
    cs = checks(sub, site, spec_for("meadow-villa"))
    assert find(cs, "Load path").score == pytest.approx(0.0)
    assert find(cs, "Deflection").score == pytest.approx(0.0)
    assert find(cs, "Wind").score == pytest.approx(0.0)


def test_half_floating_house_scores_its_carried_fraction(tmp_path):
    site = make_site("meadow")
    els = [el("A", "slab", "concrete", box(20, 20, -0.2, 24, 24, 0.0)),
           el("B", "slab", "concrete", box(30, 20, 2.0, 34, 24, 2.2))]
    sub = write_submission(tmp_path, els, site)
    assert find(checks(sub, site, spec_for("meadow-villa")), "Load path").score == pytest.approx(0.5, abs=0.01)


def test_glazing_in_a_wall_opening_is_carried(tmp_path):
    site = make_site("meadow")
    els = walls_on_footings(20, 20, 26, 26, -0.9, 2.8)
    els = [e for e in els if e["id"] != "WS"]
    els += [el("WS1", "wall", "concrete", box(20, 20, -0.4, 22, 20.2, 2.8)),
            el("WS2", "wall", "concrete", box(24, 20, -0.4, 26, 20.2, 2.8)),
            el("WSL", "wall", "concrete", box(22, 20, 2.2, 24, 20.2, 2.8)),
            el("WSS", "wall", "concrete", box(22, 20, -0.4, 24, 20.2, 0.9)),
            el("G1", "glazing", "glass", box(22, 20.09, 0.9, 24, 20.11, 2.2), glass="double", openable=0.5),
            el("SL1", "slab", "concrete", box(20, 20, 2.8, 26, 26, 3.0))]
    sub = write_submission(tmp_path, els, site, levels=L01)
    td = structure.load_takedown(sub, site, spec_for("meadow-villa"))
    assert td.elements["G1"]["grounded"]
    assert td.elements["WSL"]["grounded"]          # the lintel spans to the walls beside the opening
    assert "G1" not in td.elements["SL1"]["supports"]


# ---------------------------------------------------------------- floods
def flood_house(tmp_path, z_floor):
    site = make_site("stream")
    els = [el("SL", "slab", "concrete", box(20, 20, z_floor - 0.3, 26, 26, z_floor))]
    lv = [{"id": "L0", "elevation": z_floor, "floor_to_floor": 3.0}]
    sp = [{"id": "S01", "name": "Living", "type": "living", "level": "L0", "area_m2": 30.0,
           "poly": rect(20.5, 20.5, 25.5, 25.5)}]
    return write_submission(tmp_path, els, site, spaces=sp, levels=lv), site


def test_floor_below_the_flood_fails(tmp_path):
    sub, site = flood_house(tmp_path, -1.5)
    c = find(checks(sub, site, spec_for("stream-retreat")), "Floors above the flood")
    assert c.score == pytest.approx(0.0) and "S01" in c.detail


def test_floor_above_flood_and_freeboard_passes(tmp_path):
    sub, site = flood_house(tmp_path, -0.5)
    assert find(checks(sub, site, spec_for("stream-retreat")), "Floors above the flood").score == pytest.approx(1.0)


def _channel_site():
    """The stream site with its channel drawn: the terrain at z -3.0 across the floodway (y -2 to 10), under the
    100-year flood at -1.2 (the flat test terrain at 0 would stand above the flood everywhere)."""
    site = make_site("stream")
    site._z[14:21, :] = -3.0          # grid rows y -2 .. 10 (origin -30, spacing 2)
    return site


def test_walls_in_the_floodway_fail_and_piers_pass(tmp_path):
    site = _channel_site()
    piers = [el(f"P{i}", "column", "stone", box(10 + 4 * i, 4, -3.0, 10.6 + 4 * i, 4.6, 1.0)) for i in range(3)]
    sub = write_submission(tmp_path / "a", piers, site)
    assert find(checks(sub, site, spec_for("stream-retreat")), "Floodway").score == pytest.approx(1.0)
    wall = [el("W", "wall", "stone", box(10, 4, -3.0, 20, 4.4, 1.0))]
    sub = write_submission(tmp_path / "b", wall, site)
    assert find(checks(sub, site, spec_for("stream-retreat")), "Floodway").score < 0.1


def test_city_room_floor_below_plus_035_fails_and_meadow_skips_floods(tmp_path):
    site = make_site("city")
    els = [el("SL", "slab", "concrete", box(20, 20, 0.0, 26, 26, 0.2))]
    sp = [{"id": "S01", "name": "Living", "type": "living", "level": "L0", "area_m2": 30.0,
           "poly": rect(20.5, 20.5, 25.5, 25.5)}]
    lv = [{"id": "L0", "elevation": 0.2, "floor_to_floor": 3.0}]
    sub = write_submission(tmp_path, els, site, spaces=sp, levels=lv)
    cs = checks(sub, site, spec_for("city-lot-house"))
    assert find(cs, "Floors above the flood").score < 0.1
    assert find(cs, "Ground floor level").score < 0.8          # 0.20 < crown + 0.25 (0 at 0.10)
    msite = make_site("meadow")
    msub = write_submission(tmp_path / "m", els, msite, spaces=sp, levels=lv)
    c = find(checks(msub, msite, spec_for("meadow-villa")), "Floors above the flood")
    assert c.weight == 0.0 and "not applicable" in c.detail


# ---------------------------------------------------------------- lateral system (city)
def test_city_house_with_walls_one_way_only_lacks_lateral_system(tmp_path):
    site = make_site("city")
    els = [el("WA", "wall", "masonry", box(20, 20, 0.0, 20.2, 28, 3.0)),
           el("WB", "wall", "masonry", box(25.8, 20, 0.0, 26, 28, 3.0)),
           el("FA", "foundation", "concrete", box(19.8, 20, -1.2, 20.4, 28, 0.0)),
           el("FB", "foundation", "concrete", box(25.6, 20, -1.2, 26.2, 28, 0.0)),
           el("SL", "slab", "concrete", box(20, 20, 3.0, 26, 28, 3.15))]
    sub = write_submission(tmp_path, els, site, levels=L01)
    c = find(checks(sub, site, spec_for("city-lot-house")), "Lateral system")
    assert c.weight > 0 and 0.3 < c.score < 0.75, c.detail     # y walls only: x direction scores 0
    assert c.passed is False and "L0 x" in c.detail


# ---------------------------------------------------------------- budget
def test_four_hundred_square_metre_house_runs_quickly(tmp_path):
    site = make_site("meadow")
    els = []
    for lvl, (z0, z1) in enumerate([(0.0, 3.0), (3.2, 6.2)]):
        for i in range(5):
            x = 20 + 4.0 * i
            els.append(el(f"WX{lvl}{i}", "wall", "masonry", box(x, 20, z0, x + 0.2, 40, z1)))
        for j in range(5):
            y = 20 + 5.0 * j
            els.append(el(f"WY{lvl}{j}", "wall", "masonry", box(20, y, z0, 36.2, y + 0.2, z1)))
        els.append(el(f"SL{lvl}", "slab", "concrete", box(20, 20, z1, 36.2, 40.2, z1 + 0.2)))
    els.append(el("RAFT", "foundation", "concrete", box(19.5, 19.5, -1.0, 36.7, 40.7, 0.0)))
    lv = [{"id": "L0", "elevation": 0.0, "floor_to_floor": 3.2}, {"id": "L1", "elevation": 3.2, "floor_to_floor": 3.2},
          {"id": "L2", "elevation": 6.4, "floor_to_floor": 3.0}]
    sub = write_submission(tmp_path, els, site, levels=lv)
    t = time.time()
    cs = checks(sub, site, spec_for("meadow-villa"))
    dt = time.time() - t
    print(f"400 m2 two-storey house: {dt:.1f} s")
    assert dt < 60
    assert find(cs, "Load path").score == pytest.approx(1.0)
    assert not any(n.endswith("check failed") for n in cs)


# ---------------------------------------------------------------- rule revision 2026-12-11: unverified snow
def roof_span(tmp_path, span, thick):
    site = make_site("meadow")
    els = [el("WA", "wall", "concrete", box(20, 20, 0.0, 20.2, 24, 3.0)),
           el("WB", "wall", "concrete", box(20.2 + span, 20, 0.0, 20.4 + span, 24, 3.0)),
           el("RF", "roof", "concrete", box(20, 20, 3.0, 20.4 + span, 24, 3.0 + thick))]
    return write_submission(tmp_path, els, site, levels=L01), site


@pytest.mark.parametrize("task, q_roof, snow", [("stream-retreat", 0.96, 0.7 * 2.6), ("meadow-villa", 0.4, 0.56),
                                                ("city-lot-house", 0.96, 0.0)])
def test_a_bare_roof_carries_its_imposed_load_or_snow_whichever_is_larger(tmp_path, task, q_roof, snow):
    # ASCE 7 2.3.1 "Lr or S", EN 1991-1-1 3.3.2 (1): a bare roof's imposed load and snow never act together, and the
    # larger takes the leading factor (stream 1.6 x max(0.96, 1.82), not 1.6 x 0.86 above a roof load at 0.5)
    site = make_site(task.split("-")[0] if task != "city-lot-house" else "city")
    els = [el("WA", "wall", "concrete", box(20, 20, 0.0, 20.2, 24, 3.0)),
           el("WB", "wall", "concrete", box(24.2, 20, 0.0, 24.4, 24, 3.0)),
           el("RF", "roof", "concrete", box(20, 20, 3.0, 24.4, 24, 3.2))]
    sub = write_submission(tmp_path, els, site, levels=L01)
    td = structure.load_takedown(sub, site, spec_for(task))
    area = 4.4 * 4.0
    assert td.totals["live_kN"] == pytest.approx(0.0, abs=1e-6)
    assert td.totals["snow_kN"] == pytest.approx(max(q_roof, snow) * area, rel=0.03)
    cfg = structure._cfg(spec_for(task))
    assert max(c["S"] for c in structure._combos(cfg)) == pytest.approx(1.6 if task != "meadow-villa" else 1.5)


def test_without_unverified_loads_there_is_no_rerun(tmp_path):
    sub, site = roof_span(tmp_path, 4.0, 0.2)
    spec = spec_for("meadow-villa", unverified_loads=[])
    assert find(checks(sub, site, spec), "Bending").verified is None


def test_member_checks_rerun_without_the_unverified_snow(tmp_path):
    # grader v5.0: snow is a verified input in every task; the rerun mechanism stays for a spec that lists one
    sub, site = roof_span(tmp_path, 4.0, 0.2)
    assert spec_for("meadow-villa")["structure"]["unverified_loads"] == []
    spec = spec_for("meadow-villa", unverified_loads=["snow"])
    full = structure.load_takedown(sub, site, spec)
    cfg_v = structure._verified_cfg(structure._cfg(spec), ["snow"])
    # the snow component holds the roof imposed load or snow, whichever is larger: without the snow, the roof's 0.4
    roof = (4.0 + 0.4) * 4.0
    assert full.totals["snow_kN"] > 0.4 * roof * 1.05
    assert structure._takedown(full.model, full.supports, sub, cfg_v).totals["snow_kN"] == pytest.approx(0.4 * roof,
                                                                                                        rel=0.03)
    b = find(checks(sub, site, spec), "Bending")
    assert b.verified["loads_excluded"] == ["snow"] and b.verified["passed"] is True, b.verified


def test_a_slab_too_thin_for_its_own_weight_fails_without_the_snow(tmp_path):
    sub, site = roof_span(tmp_path, 12.0, 0.10)
    b = find(checks(sub, site, spec_for("meadow-villa", unverified_loads=["snow"])), "Bending")
    assert b.verified["passed"] is False and b.verified["score"] < 0.5, b.verified
    assert b.verified["severity"] == "life-safety" and b.verified["ratio"] > 1.0


# ---------------------------------------------------------------- grader v5.0: false failures removed
def box_house(z_found=-0.9, top=2.8):
    """Four concrete walls on 0.9 m strip footings around 20-26 x 20-26 and a roof slab (meadow)."""
    els = walls_on_footings(20, 20, 26, 26, z_found, top)
    els.append(el("RF", "slab", "concrete", box(20, 20, top, 26, 26, top + 0.2)))
    return els


def lp(tmp_path, extra, site_kind="meadow", task="meadow-villa", base=None):
    site = make_site(site_kind)
    sub = write_submission(tmp_path, (base if base is not None else box_house()) + extra, site, levels=L01)
    return checks(sub, site, spec_for(task)), structure.load_takedown(sub, site, spec_for(task))


def test_steps_beside_a_landing_are_carried_by_it(tmp_path):
    # a landing on a wall, then steps each beside the previous one, 1.6 m above the floor: no support under any step
    extra = [el("LW", "wall", "concrete", box(21, 21, 0.0, 21.2, 22.0, 1.6)),
             el("LAND", "stair", "concrete", box(21, 21, 1.6, 22.0, 22.0, 1.8))]
    for i in range(4):
        x = 22.0 + 0.3 * i
        extra.append(el(f"STEP{i}", "stair", "concrete", box(x, 21, 1.6 + 0.18 * (i + 1), x + 0.3, 22.0,
                                                               1.8 + 0.18 * (i + 1))))
    cs, td = lp(tmp_path, extra)
    c = find(cs, "Load path")
    assert c.passed is True, c.detail
    assert all(td.elements[f"STEP{i}"]["grounded"] for i in range(4))


def test_walls_on_a_plate_hung_from_a_wall_are_carried(tmp_path):
    # a plate fixed to the side of a carried wall (nothing under it) carrying a partition: carried in turn
    extra = [el("PLATE", "slab", "concrete", box(26, 21, 1.5, 28, 23, 1.7)),
             el("PART", "wall", "masonry", box(27, 21, 1.7, 27.1, 23, 2.7))]
    cs, td = lp(tmp_path, extra)
    assert find(cs, "Load path").passed is True, find(cs, "Load path").detail
    assert td.elements["PART"]["grounded"] and td.elements["PLATE"]["grounded"]
    assert "WE" in td.elements["PLATE"]["supports"]   # the plate's load goes into the wall it hangs on


def test_plant_is_weighed_at_a_bulk_density_and_is_secondary(tmp_path):
    extra = [el("HP", "fixture", "steel", box(30, 30, 1.0, 31, 31, 2.0))]   # floating 1 m3 box of "steel"
    cs, td = lp(tmp_path, extra)
    assert td.elements["HP"]["weight_kN"] == pytest.approx(5.0, rel=1e-6)   # not 78.5 kN of solid steel
    c = find(cs, "Load path")
    assert c.passed is True and "HP" in c.detail and "secondary" in c.detail


def test_a_floating_tread_is_secondary_but_a_floating_column_fails(tmp_path):
    cs, _ = lp(tmp_path / "a", [el("TREAD", "stair", "timber", box(30, 30, 1.0, 31, 30.3, 1.04))])
    assert find(cs, "Load path").passed is True
    extra = [el("PAD", "foundation", "concrete", box(29.5, 29.5, -0.9, 30.5, 30.5, 0.0)),
             el("COL", "column", "steel", box(29.9, 29.9, 0.6, 30.1, 30.1, 2.8))]   # 0.6 m above its pad
    cs, _ = lp(tmp_path / "b", extra)
    c = find(cs, "Load path")
    # (0.3 m above its own pad would be a buried footing, not certain: test_a_column_a_little_above_its_own_pad...)
    assert c.passed is False and c.outcome == "" and "COL" in c.detail and "0.60 m above" in c.detail


def test_wall_a_build_up_above_its_slab_is_not_verified(tmp_path):
    # a wall drawn from finished floor level 0.12 m above the structural slab top: screed the model leaves out
    extra = [el("GS", "slab", "concrete", box(30, 30, -0.2, 34, 34, 0.0)),
             el("WF", "wall", "masonry", box(31, 31, 0.12, 31.2, 33, 2.8))]
    cs, _ = lp(tmp_path, extra)
    c = find(cs, "Load path")
    assert c.outcome == "NOT_VERIFIED" and c.passed is None and c.detail.startswith("not verified"), c.detail


def test_lintel_over_a_door_is_carried_by_the_walls_beside_it(tmp_path):
    els = [e for e in box_house() if e["id"] != "WS"]
    els += [el("WS1", "wall", "concrete", box(20, 20, -0.4, 22, 20.2, 2.8)),
            el("WS2", "wall", "concrete", box(23, 20, -0.4, 26, 20.2, 2.8)),
            el("HEAD", "wall", "concrete", box(22, 20, 2.1, 23, 20.2, 2.8))]   # nothing under it: a door below
    cs, td = lp(tmp_path, [], base=els)
    assert td.elements["HEAD"]["grounded"]
    assert find(cs, "Load path").passed is True


def test_rendered_concrete_walls_carry_a_lintel(tmp_path):
    # walls named for their render finish, with a concrete core in their layers, are structure
    layers = [{"material": "render", "thickness": 0.015}, {"material": "concrete", "thickness": 0.2}]
    els = [e for e in box_house() if e["id"] != "WS"]
    els += [el("WS1", "wall", "render", box(20, 20, -0.4, 22, 20.2, 2.8), layers=layers),
            el("WS2", "wall", "render", box(23, 20, -0.4, 26, 20.2, 2.8), layers=layers),
            el("HEAD", "wall", "render", box(22, 20, 2.1, 23, 20.2, 2.8), layers=layers)]
    cs, td = lp(tmp_path, [], base=els)
    assert td.elements["HEAD"]["grounded"]


def test_cantilever_rib_framed_into_its_anchor_beam_keeps_the_frame_grounded(tmp_path):
    # a rib under a balcony slab, its end framed into a short connector beside a beam on columns; the floor slab sits
    # on the beam and the connector. The rib must not hang from the slab it carries, and no side connection may make
    # a loop (the connector carried by the rib, the beam framed into the connector). B1 main beam, B2 rib, B3
    # connector: the order the elements are visited in matters.
    site = make_site("meadow")
    els = [el("COL1", "column", "concrete", box(20, 20, -0.6, 20.4, 20.4, 0.4)),
           el("COL2", "column", "concrete", box(25, 20, -0.6, 25.4, 20.4, 0.4)),
           el("B1", "beam", "concrete", box(20, 20, 0.4, 25.4, 20.4, 0.8)),
           el("W", "wall", "concrete", box(19.5, 23.8, -0.6, 25.4, 24.0, 0.8)),
           el("B3", "beam", "concrete", box(24.9, 19.56, 0.6, 25.3, 20.0, 0.8)),
           el("B2", "beam", "concrete", box(24.9, 17.2, 0.6, 25.3, 19.56, 1.0)),
           el("S1", "slab", "concrete", box(19.5, 19.56, 0.8, 25.4, 24.0, 1.2)),
           el("S2", "slab", "concrete", box(23.0, 17.2, 0.96, 25.4, 19.56, 1.2))]
    sub = write_submission(tmp_path, els, site, levels=L01)
    td = structure.load_takedown(sub, site, spec_for("meadow-villa"))
    assert all(td.elements[k]["grounded"] for k in ("B1", "B2", "B3", "S1", "S2"))


def test_ground_slab_a_little_above_the_terrain_bears_on_its_sub_base(tmp_path):
    cs, td = lp(tmp_path / "a", [el("GS", "slab", "concrete", box(30, 30, 0.2, 34, 34, 0.4))], base=[])
    assert td.elements["GS"]["grounded"] and find(cs, "Load path").passed is True
    cs, td = lp(tmp_path / "b", [el("GS", "slab", "concrete", box(30, 30, 0.3, 34, 34, 0.5))], base=[])
    assert not td.elements["GS"]["grounded"] and find(cs, "Load path").passed is False


def test_steel_i_beam_is_checked_with_its_own_section(tmp_path):
    # flanges 0.15 x 0.012 and a 10 mm web (thinner than the 0.05 m grid), 5 m between two walls
    site = make_site("meadow")
    flange = lambda z0, z1: box(20, 20.0, z0, 25.4, 20.15, z1)
    beam = trimesh_union([flange(2.8, 2.812), flange(3.088, 3.1), box(20, 20.07, 2.812, 25.4, 20.08, 3.088)])
    els = [el("WA", "wall", "concrete", box(20, 19.8, 0.0, 20.2, 20.4, 2.8)),
           el("WB", "wall", "concrete", box(25.2, 19.8, 0.0, 25.4, 20.4, 2.8)),
           el("IB", "beam", "steel", beam)]
    sub = write_submission(tmp_path, els, site, levels=L01)
    cs = checks(sub, site, spec_for("meadow-villa"))
    b = find(cs, "Bending")
    assert b.passed is True and b.ratio < 0.5, b.detail


def trimesh_union(meshes):
    import trimesh
    return trimesh.util.concatenate(meshes)


def test_window_sash_typed_beam_is_not_structure(tmp_path):
    extra = [el("Sash-rail-01", "beam", "timber", box(30, 30, 1.0, 32, 30.05, 1.05))]   # floating, spanning
    cs, td = lp(tmp_path, extra)
    assert find(cs, "Load path").passed is True
    assert "Sash-rail-01" not in find(cs, "Bending").detail


def test_roof_without_a_structural_material_is_not_verified(tmp_path):
    site = make_site("meadow")
    els = [el("WA", "wall", "concrete", box(20, 20, 0.0, 20.2, 24, 3.0)),
           el("WB", "wall", "concrete", box(26.2, 20, 0.0, 26.4, 24, 3.0)),
           el("RT", "roof", "roof_tile", box(20, 20, 3.0, 26.4, 24, 3.05))]
    sub = write_submission(tmp_path, els, site, levels=L01)
    b = find(checks(sub, site, spec_for("meadow-villa")), "Bending")
    assert b.outcome == "NOT_VERIFIED" and b.passed is None and "no structural material" in b.detail, b.detail


def test_robust_utilisation_ignores_a_single_cell_but_not_a_failing_zone():
    jj, ii = np.divmod(np.arange(40 * 40), 40)
    u = np.full(1600, 0.5)
    u[0] = 5000.0                                   # one degenerate cell
    assert structure._robust(u, jj, ii, 0.05) == pytest.approx(0.5)
    u[(jj >= 10) & (jj < 31) & (ii >= 10) & (ii < 31)] = 2.4    # a 1 m x 1 m zone at 2.4
    assert structure._robust(u, jj, ii, 0.05) == pytest.approx(2.4)


def test_stringer_framed_into_the_side_of_a_landing_is_supported_there(tmp_path):
    site = make_site("meadow")
    els = [el("W0", "wall", "concrete", box(19.8, 20, 0.0, 20.2, 21, 1.4)),
           el("LW", "wall", "concrete", box(24.6, 20, 0.0, 25.0, 21, 1.5)),
           el("LAND", "slab", "concrete", box(24.0, 20, 1.5, 25.0, 21, 1.7)),
           el("STR", "beam", "timber", box(20, 20.4, 1.4, 24.0, 20.5, 1.7))]   # deeper than the landing: no bearing
    sub = write_submission(tmp_path, els, site, levels=L01)
    td = structure.load_takedown(sub, site, spec_for("meadow-villa"))
    assert "LAND" in td.elements["STR"]["supports"]
    b = find(checks(sub, site, spec_for("meadow-villa")), "Bending")
    assert b.ratio < 1.0, b.detail                  # a 4 m simple span, not a 4 m cantilever


def test_wall_slenderness_is_its_own_informative_check(tmp_path):
    site = make_site("meadow")
    els = [el("W1", "wall", "masonry", box(20, 20, 0.0, 26, 20.09, 3.0)),
           el("F1", "foundation", "concrete", box(19.8, 19.75, -0.9, 26.2, 20.35, 0.0)),
           el("RF", "slab", "timber", box(20, 19.0, 3.0, 26, 21.0, 3.1))]
    sub = write_submission(tmp_path, els, site, levels=L01)
    cs = checks(sub, site, spec_for("meadow-villa"))
    sl = cs["Wall slenderness"]
    assert sl.passed is False and sl.weight == 0.0 and "W1" in sl.detail
    comp = cs["Columns and walls in compression"]
    assert comp.passed is True and "slenderness" not in comp.detail


def test_walls_without_a_structural_material_leave_compression_not_verified(tmp_path):
    site = make_site("meadow")
    els = [el("W1", "wall", "", box(20, 20, 0.0, 26, 20.3, 3.0)),
           el("RF", "slab", "concrete", box(20, 19.0, 3.0, 26, 21.0, 3.2))]
    sub = write_submission(tmp_path, els, site, levels=L01)
    c = checks(sub, site, spec_for("meadow-villa"))["Columns and walls in compression"]
    assert c.outcome == "NOT_VERIFIED" and c.passed is None


def test_doors_and_paving_are_not_footings(tmp_path):
    extra = [el("D1", "door", "timber", box(30, 30, 0.0, 30.9, 30.05, 2.1)),
             el("PAVE", "site", "stone", box(30, 32, -0.1, 34, 34, 0.0))]
    cs, td = lp(tmp_path, extra)
    assert find(cs, "Footing depth").passed is True, find(cs, "Footing depth").detail
    assert find(cs, "Bearing").passed is True


def test_footing_a_centimetre_short_is_not_verified(tmp_path):
    sub, site = slab_house(tmp_path, -0.79)
    c = find(checks(sub, site, spec_for("meadow-villa")), "Footing depth")
    assert c.outcome == "NOT_VERIFIED" and c.passed is None, c.detail


def test_bearing_ratio_is_mean_pressure_over_allowable(tmp_path):
    site = make_site("city")
    els = [el("SL", "slab", "concrete", box(20, 20, 3.0, 26, 26, 3.3))]
    for n, (x, y) in enumerate([(20, 20), (25.7, 20), (20, 25.7), (25.7, 25.7)]):
        els.append(el(f"C{n}", "column", "concrete", box(x, y, -3.5, x + 0.3, y + 0.3, 3.0)))
        els.append(el(f"P{n}", "foundation", "concrete", box(x - 0.15, y - 0.15, -4.0, x + 0.45, y + 0.45, -3.5)))
    sub = write_submission(tmp_path, els, site, levels=L01)
    b = find(checks(sub, site, spec_for("city-lot-house")), "Bearing")
    td = structure.load_takedown(sub, site, spec_for("city-lot-house"))
    p = td.foundations["P0"]
    assert p["base_area_m2"] == pytest.approx(0.36, rel=1e-3)          # the exact 0.6 x 0.6 pad
    assert b.passed is False and b.ratio == pytest.approx(p["mean_kPa"] / 50.0, rel=0.02)


def city_room(tmp_path, z_top, extra=(), sp_type="living"):
    site = make_site("city")
    els = [el("SL", "slab", "concrete", box(20, 20, z_top - 0.2, 26, 26, z_top))] + list(extra)
    sp = [{"id": "S01", "name": "Room", "type": sp_type, "level": "L0", "area_m2": 25.0,
           "poly": rect(20.5, 20.5, 25.5, 25.5)}]
    lv = [{"id": "L0", "elevation": z_top, "floor_to_floor": 3.0}]
    sub = write_submission(tmp_path, els, site, spaces=sp, levels=lv)
    return checks(sub, site, spec_for("city-lot-house"))


def test_room_floor_is_its_slab_not_a_footing_seen_through_a_gap(tmp_path):
    hole_slab = [el("SLB", "slab", "concrete", box(20, 20, 0.2, 26, 23, 0.4)),
                 el("SLC", "slab", "concrete", box(20, 23.1, 0.2, 26, 26, 0.4)),
                 el("FT", "foundation", "concrete", box(20, 22.9, -0.8, 26, 23.2, 0.15))]
    site = make_site("city")
    sp = [{"id": "S01", "name": "Room", "type": "living", "level": "L0", "area_m2": 25.0,
           "poly": rect(20.5, 20.5, 25.5, 25.5)}]
    lv = [{"id": "L0", "elevation": 0.4, "floor_to_floor": 3.0}]
    sub = write_submission(tmp_path, hole_slab, site, spaces=sp, levels=lv)
    cs = checks(sub, site, spec_for("city-lot-house"))
    assert find(cs, "Floors above the flood").passed is True, find(cs, "Floors above the flood").detail
    assert find(cs, "Ground floor level").score == pytest.approx(1.0)


def test_room_floor_is_not_the_footing_under_a_wall_on_its_outline(tmp_path):
    # the room is drawn to the wall's outer face: a strip of it lies inside the wall, over the footing (top +0.15)
    els = [el("SL", "slab", "concrete", box(20.3, 20, 0.2, 26, 26, 0.4)),
           el("FT", "foundation", "concrete", box(19.6, 20, -0.8, 20.6, 26, 0.15)),
           el("W", "wall", "concrete", box(19.9, 20, 0.15, 20.3, 26, 3.0))]
    site = make_site("city")
    sp = [{"id": "S01", "name": "Room", "type": "living", "level": "L0", "area_m2": 30.0,
           "poly": rect(19.9, 20.5, 25.5, 25.5)}]
    lv = [{"id": "L0", "elevation": 0.4, "floor_to_floor": 3.0}]
    sub = write_submission(tmp_path, els, site, spaces=sp, levels=lv)
    c = find(checks(sub, site, spec_for("city-lot-house")), "Floors above the flood")
    assert c.passed is True, c.detail


def test_paved_path_open_to_the_sky_is_not_an_enclosed_room(tmp_path):
    # an outdoor service path drawn as a "circulation" space: paving below, nothing over it
    els = [el("PATH", "site", "stone", box(20, 20, 0.1, 21, 30, 0.25))]
    site = make_site("city")
    sp = [{"id": "G22", "name": "Service path", "type": "circulation", "level": "L0", "area_m2": 10.0,
           "poly": rect(20, 20, 21, 30)}]
    # (level 0.45: more than the 0.15 m floor build-up above the paving, so the floor is the paving for certain)
    lv = [{"id": "L0", "elevation": 0.45, "floor_to_floor": 3.0}]
    sub = write_submission(tmp_path, els, site, spaces=sp, levels=lv)
    c = find(checks(sub, site, spec_for("city-lot-house")), "Floors above the flood")
    assert c.passed is not False and "open to the sky" in c.detail, c.detail
    # the same paving under a roof is an enclosed room on a low floor
    els.append(el("RF", "roof", "timber", box(20, 20, 3.0, 21, 30, 3.2)))
    sub = write_submission(tmp_path / "b", els, site, spaces=sp, levels=lv)
    c = find(checks(sub, site, spec_for("city-lot-house")), "Floors above the flood")
    assert c.passed is False, c.detail


def test_room_floor_within_two_centimetres_is_not_verified(tmp_path):
    c = find(city_room(tmp_path / "a", 0.34), "Floors above the flood")
    assert c.outcome == "NOT_VERIFIED" and c.passed is None
    c = find(city_room(tmp_path / "b", 0.30), "Floors above the flood")
    assert c.passed is False


def test_ramp_space_is_not_a_room_floor(tmp_path):
    c = find(city_room(tmp_path, 0.10, sp_type="ramp"), "Floors above the flood")
    assert c.outcome == "NOT_VERIFIED" and "no enclosed spaces" in c.detail


def test_a_sliver_in_the_floodway_is_ignored(tmp_path):
    site = make_site("stream")
    els = [el("ST", "beam", "timber", box(10, 9.95, -1.25, 10.1, 10.05, 0.5))]   # 0.01 m2 below the flood
    sub = write_submission(tmp_path, els, site)
    c = find(checks(sub, site, spec_for("stream-retreat")), "Floodway")
    assert c.passed is True and c.score == pytest.approx(1.0), c.detail


def test_timber_walls_both_ways_are_a_lateral_system_and_the_area_proxy_is_separate(tmp_path):
    site = make_site("city")
    els = [el("WX", "wall", "timber", box(20, 20, 0.0, 26, 20.15, 3.0)),
           el("WY", "wall", "timber", box(20, 20.15, 0.0, 20.15, 26, 3.0)),
           el("FX", "foundation", "concrete", box(19.8, 19.8, -1.2, 26.2, 20.4, 0.0)),
           el("FY", "foundation", "concrete", box(19.8, 20.4, -1.2, 20.4, 26.2, 0.0)),
           el("SL", "slab", "timber", box(20, 20, 3.0, 26, 26, 3.2))]
    sub = write_submission(tmp_path, els, site, levels=L01)
    cs = checks(sub, site, spec_for("city-lot-house"))
    assert cs["Lateral system in both directions"].passed is True, cs["Lateral system in both directions"].detail
    assert cs["Lateral wall area"].score < 0.999        # timber walls are not in the masonry/concrete area proxy


@pytest.mark.parametrize("kind,glass,ok", [("roof_garden", False, True), ("living", True, False), ("living", False, None)])
def test_open_roof_garden_needs_no_lateral_system_of_its_own(tmp_path, kind, glass, ok):
    # walls both ways on L0, nothing standing on the roof: an open roof garden there sits on the diaphragm below; an
    # enclosed room there (glazed all round) would need walls or frames of its own; a room declared there with nothing
    # drawn across the storey cannot be judged
    site = make_site("city")
    els = [el("WX", "wall", "concrete", box(20, 20, 0.0, 26, 20.2, 3.0)),
           el("WY", "wall", "concrete", box(20, 20.2, 0.0, 20.2, 26, 3.0)),
           el("FX", "foundation", "concrete", box(19.8, 19.8, -1.2, 26.2, 20.4, 0.0)),
           el("FY", "foundation", "concrete", box(19.8, 20.4, -1.2, 20.4, 26.2, 0.0)),
           el("SL", "slab", "concrete", box(20, 20, 3.0, 26, 26, 3.2))]
    if glass:
        els += [el("GS", "glazing", "glass", box(20.5, 20.5, 3.2, 25.5, 20.52, 5.8)),
                el("GW", "glazing", "glass", box(20.5, 20.52, 3.2, 20.52, 25.5, 5.8))]
    sp = [{"id": "S01", "name": "Roof", "type": kind, "level": "L1", "area_m2": 25.0,
           "poly": rect(20.5, 20.5, 25.5, 25.5)}]
    sub = write_submission(tmp_path, els, site, spaces=sp, levels=L01)
    c = checks(sub, site, spec_for("city-lot-house"))["Lateral system in both directions"]
    assert c.passed is ok, c.detail


def test_roof_overhang_and_floor_edge_against_a_wall_are_not_cantilevers(tmp_path):
    site = make_site("stream")
    els = [el("WA", "wall", "concrete", box(20, 30, 0.0, 20.2, 34, 3.0)),
           el("WB", "wall", "concrete", box(22, 30, 0.0, 22.2, 34, 3.0)),
           el("WC", "wall", "concrete", box(26.2, 30, 3.2, 26.4, 34, 6.0)),   # stands beyond the floor's edge
           el("SL", "slab", "concrete", box(20, 30, 3.0, 26.2, 34, 3.2)),
           el("RF", "roof", "concrete", box(20, 30, 6.0, 30, 34, 6.2))]
    lv = [{"id": "L0", "elevation": 0.0, "floor_to_floor": 3.0}, {"id": "L1", "elevation": 3.2}]
    sub = write_submission(tmp_path, els, site, levels=lv)
    c = find(checks(sub, site, spec_for("stream-retreat")), "Cantilevers backed")
    assert c.passed is True, c.detail


def test_a_check_that_raises_is_not_verified_under_its_own_name(tmp_path, monkeypatch):
    sub, site = slab_house(tmp_path, -0.9)

    def boom(*a, **k):
        raise RuntimeError("synthetic")
    monkeypatch.setattr(structure, "_check_bearing", boom)
    c = checks(sub, site, spec_for("meadow-villa"))["Bearing pressure on the ground"]
    assert c.outcome == "NOT_VERIFIED" and c.passed is None and "synthetic" in c.detail


def test_a_support_cycle_is_broken_inside_the_cycle():
    # C and D rest on each other; D also rests on X, which is higher than both but in no cycle. Taking X first (the
    # highest element left) would cut D's sound support on X; the cycle {C, D} is what blocks the order
    succ = [{1}, {0, 2}, set()]
    zmed = np.array([3.0, 4.0, 20.0])
    assert structure._cycle_pick(succ, np.zeros(3, bool), zmed) == 1


def _rolled_beam(x0, x1, y, z, w, d, ang_deg):
    """A box beam along x, its cross-section rotated about its own axis: edge raster columns are only mm deep."""
    import trimesh
    m = trimesh.creation.box(extents=[x1 - x0, w, d])
    m.apply_transform(trimesh.transformations.rotation_matrix(np.radians(ang_deg), [1, 0, 0]))
    m.apply_translation([(x0 + x1) / 2, y, z])
    return m


def test_beam_with_a_rotated_section_is_checked_by_whole_sections(tmp_path):
    # a 0.2 x 0.4 timber beam rolled 30 degrees about its axis, 8 m between two walls, carrying itself: its edge
    # strips are slivers, but the section works as one (analysed strip by strip it came out above 2)
    site = make_site("meadow")
    els = [el("WA", "wall", "concrete", box(19.8, 19.5, 0.0, 20.2, 20.5, 2.6)),
           el("WB", "wall", "concrete", box(27.8, 19.5, 0.0, 28.2, 20.5, 2.6)),
           el("RB", "beam", "timber", _rolled_beam(19.8, 28.2, 20.0, 2.85, 0.2, 0.4, 30))]
    sub = write_submission(tmp_path, els, site, levels=L01)
    b = find(checks(sub, site, spec_for("meadow-villa")), "Bending")
    assert b.ratio < 0.5, b.detail


def test_joist_drawn_inside_a_slab_is_part_of_it(tmp_path):
    site = make_site("meadow")
    els = [el("WA", "wall", "concrete", box(19.8, 19.5, 0.0, 20.2, 24.5, 2.8)),
           el("WB", "wall", "concrete", box(23.8, 19.5, 0.0, 24.2, 24.5, 2.8)),
           el("SL", "slab", "concrete", box(19.8, 19.5, 2.8, 24.2, 24.5, 3.2)),
           el("J", "beam", "timber", box(20.2, 22.0, 2.9, 30.0, 22.1, 3.0))]   # 0.1 m joist, 6 m out past the wall, inside
    # only its first 3.6 m lie inside the slab: not embedded (a real cantilever past the slab edge)
    sub = write_submission(tmp_path / "a", els, site, levels=L01)
    assert "J (timber)" in find(checks(sub, site, spec_for("meadow-villa")), "Bending").detail
    els[-1] = el("J", "beam", "timber", box(20.2, 22.0, 2.9, 23.8, 22.1, 3.0))    # wholly inside the slab
    sub = write_submission(tmp_path / "b", els, site, levels=L01)
    b = find(checks(sub, site, spec_for("meadow-villa")), "Bending")
    assert "inside a slab" in b.detail and "J (timber)" not in b.detail.split("Worst:")[1].split(".")[0], b.detail


def test_an_element_with_no_load_path_cannot_govern_bending(tmp_path):
    # a 6 m timber joist cantilevering from a post that stops short of the ground
    els = [el("POST", "column", "timber", box(30, 30, 1.0, 30.2, 30.2, 2.0)),
           el("FB", "beam", "timber", box(30, 30, 2.0, 36, 30.1, 2.1))]
    cs, td = lp(tmp_path, els)
    b = find(cs, "Bending")
    assert not td.elements["FB"]["grounded"]
    assert "FB (timber)" in b.detail and "no load path" in b.detail
    assert b.passed is not False and b.ratio < 1.0, b.detail


# ---------------------------------------------------------------- v5.1: blocking failures must be certain
def _sloped_site(kind="meadow", drop=0.6):
    """The flat test site with one terrain grid node (x 32, y 30) lowered by `drop`: the cell x 30-32, y 30-32 has a
    relief of `drop` between its nodes."""
    site = make_site(kind)
    site._z[30, 31] = -drop
    return site


@pytest.mark.parametrize("drop,outcome", [(0.0, "FAIL"), (0.6, "NOT_VERIFIED")])
def test_gap_to_the_terrain_within_the_grid_relief_is_not_verified(tmp_path, drop, outcome):
    # a wall 0.3 m above the terrain: a certain gap on a flat grid; on a grid whose nodes under it differ by 0.6 m the
    # terrain between the nodes is not known that well (the contract does not say how the grid is interpolated)
    site = _sloped_site(drop=drop)
    els = [el("W", "wall", "concrete", box(30.5, 30.5, 0.3, 30.7, 31.5, 3.0))]
    sub = write_submission(tmp_path, els, site)
    c = checks(sub, site, spec_for("meadow-villa"))["Load path to the ground"]
    assert (c.outcome or ("FAIL" if c.passed is False else "PASS")) == outcome, c.detail
    assert "terrain grid relief there" in c.detail


@pytest.mark.parametrize("block,outcome", [(False, "NOT_VERIFIED"), (True, "FAIL")])
def test_gap_to_an_element_under_it_is_exact_whatever_the_terrain_relief(tmp_path, block, outcome):
    # a slab 0.4 m up over the uncertain grid cell: within the terrain band on its own; with a footing standing above
    # the terrain under it, the gap is to the footing (0.3 m) and certain
    site = _sloped_site(drop=0.6)
    els = [el("S", "slab", "concrete", box(30.2, 30.2, 0.4, 31.8, 31.8, 0.6))]
    if block:
        els.append(el("B", "foundation", "concrete", box(30.0, 30.0, -0.5, 32.0, 32.0, 0.1)))
    sub = write_submission(tmp_path, els, site)
    c = checks(sub, site, spec_for("meadow-villa"))["Load path to the ground"]
    assert (c.outcome or ("FAIL" if c.passed is False else "PASS")) == outcome, c.detail


def test_an_element_typed_other_carries_what_rests_on_it(tmp_path):
    # a plinth typed "other" in a material that is not structural, with a slab on it: the slab has a path (whether the
    # plinth is strong enough is a strength question)
    els = [el("PL", "other", "render", box(30, 30, 0.0, 32, 32, 1.0)),
           el("SLX", "slab", "concrete", box(30, 30, 1.0, 32, 32, 1.2))]
    cs, td = lp(tmp_path, els)
    assert td.elements["SLX"]["grounded"], td.elements["SLX"]["supports"]
    assert cs["Load path to the ground"].passed is True, cs["Load path to the ground"].detail


def test_wall_runs_typed_other_leave_the_lateral_system_not_verified(tmp_path):
    site = make_site("city")
    els = [el("WX", "other", "concrete", box(20, 20, 0.0, 26, 20.2, 3.0)),
           el("WY", "other", "concrete", box(20, 20.2, 0.0, 20.2, 26, 3.0)),
           el("SL", "slab", "concrete", box(20, 20, 3.0, 26, 26, 3.2))]
    sp = [{"id": "S01", "name": "Living", "type": "living", "level": "L0", "area_m2": 25.0,
           "poly": rect(20.5, 20.5, 25.5, 25.5)}]
    sub = write_submission(tmp_path, els, site, spaces=sp, levels=L01)
    c = checks(sub, site, spec_for("city-lot-house"))["Lateral system in both directions"]
    assert c.outcome == "NOT_VERIFIED" and "typed other" in c.detail, c.detail


def _timber_roof(tmp_path, layers, span):
    els = [el("WA", "wall", "concrete", box(20, 20, 0.0, 20.2, 24, 3.0)),
           el("WB", "wall", "concrete", box(20.2 + span, 20, 0.0, 20.4 + span, 24, 3.0)),
           el("RT", "roof", "timber", box(20, 20, 3.0, 20.4 + span, 24, 3.0 + sum(t for _, t in layers)),
              layers=[{"material": m, "thickness": t} for m, t in layers])]
    site = make_site("meadow")
    sub = write_submission(tmp_path, els, site, levels=L01)
    return find(checks(sub, site, spec_for("meadow-villa")), "Bending")


def test_timber_and_insulation_build_up_may_be_rafters_with_insulation_between(tmp_path):
    # 2 x 19 mm boards around 200 mm of mineral wool over 5 m: fails as drawn, passes as a 238 mm rafter zone
    b = _timber_roof(tmp_path, [("timber", 0.019), ("mineral_wool", 0.2), ("timber", 0.019)], 5.0)
    assert b.outcome == "NOT_VERIFIED" and "rafters" in b.detail, b.detail


def test_timber_build_up_failing_in_both_readings_reports_the_favourable_ratio(tmp_path):
    # 19 mm boards on 40 mm of mineral wool over 12 m fail either way: the ratio is the solid-timber reading's
    b = _timber_roof(tmp_path, [("timber", 0.019), ("mineral_wool", 0.04)], 12.0)
    assert b.passed is False and "read as solid timber" in b.detail, b.detail
    lit = float(b.detail.split("RT (timber) ")[1].split(",")[0])
    assert 1.02 < b.ratio < 0.5 * lit, (b.ratio, lit)


def test_load_hung_on_a_beam_is_not_in_the_gross_failure_ratio(tmp_path):
    # a concrete slab with no support fixed to the side of a timber beam (a heuristic "hung" connection): the beam fails
    # under it, but the ratio that decides gross failure counts only what the grader knows: the beam's own loads
    els = [el("WA", "wall", "concrete", box(20, 20, 0.0, 20.2, 22, 3.0)),
           el("WB", "wall", "concrete", box(24.0, 20, 0.0, 24.2, 22, 3.0)),
           el("BM", "beam", "timber", box(20, 21.85, 3.0, 24.2, 22.0, 3.2)),
           el("HS", "slab", "concrete", box(20.5, 22.0, 3.0, 23.7, 25.0, 3.2))]
    site = make_site("meadow")
    sub = write_submission(tmp_path, els, site, levels=L01)
    td = structure.load_takedown(sub, site, spec_for("meadow-villa"))
    assert td._side[td.model.ids.index("HS")][0] == "hung"
    b = find(checks(sub, site, spec_for("meadow-villa")), "Bending")
    assert b.passed is False and b.value > 2.0 and b.ratio < 1.0, (b.value, b.ratio, b.detail)


def test_treads_stacked_on_each_other_are_not_checked_as_spans(tmp_path):
    # a stone stair drawn as treads, each resting on half of the one below and cantilevering past it: whether fill is
    # under the overhangs is not drawn, so their bending is not verified
    els = [el("PAD", "slab", "concrete", box(19.8, 19.8, -0.2, 21.2, 21.2, 0.0))]
    for i in range(6):
        els.append(el(f"T{i}", "stair", "stone", box(20 + 0.5 * i, 20, 0.04 * i, 21 + 0.5 * i, 21, 0.04 * (i + 1))))
    site = make_site("meadow")
    sub = write_submission(tmp_path, els, site)
    b = find(checks(sub, site, spec_for("meadow-villa")), "Bending")
    assert b.outcome == "NOT_VERIFIED" and "stacked stair" in b.detail, b.detail


def test_a_post_touching_the_ground_at_one_raster_cell_is_not_a_measured_bearing(tmp_path):
    import trimesh
    # a 0.2 m post standing 0.3 m above the terrain except for a 50 mm pin: its contact is a raster artifact
    post = trimesh.util.concatenate([box(30, 30, 0.3, 30.2, 30.2, 3.0), box(30.075, 30.075, 0.0, 30.125, 30.125, 0.3)])
    els = [el("P1", "column", "concrete", post), el("CAP", "slab", "concrete", box(29.6, 29.6, 3.0, 30.6, 30.6, 3.3))]
    site = make_site("city")
    sub = write_submission(tmp_path, els, site, levels=L01)
    c = find(checks(sub, site, spec_for("city-lot-house")), "Bearing")
    assert c.outcome == "NOT_VERIFIED" and "raster artifact" in c.detail, c.detail


@pytest.mark.parametrize("name,ok", [("Bike and garden store", True), ("Garden store", False)])
def test_a_bike_store_takes_the_parking_floor_level(tmp_path, name, ok):
    # city: rooms at +0.35, parking at +0.25; a store at +0.30 named for bikes is parking
    site = make_site("city")
    els = [el("SL", "slab", "concrete", box(20, 20, 0.1, 26, 26, 0.3))]
    sp = [{"id": "S01", "name": name, "type": "storage", "level": "L0", "area_m2": 25.0,
           "poly": rect(20.5, 20.5, 25.5, 25.5)}]
    sub = write_submission(tmp_path, els, site, spaces=sp, levels=[{"id": "L0", "elevation": 0.3, "floor_to_floor": 3.0}])
    c = checks(sub, site, spec_for("city-lot-house"))["Floors above the flood"]
    assert c.passed is ok, c.detail


def test_part_of_a_room_with_no_floor_drawn_is_not_measured_on_the_footing(tmp_path):
    # half the room has a slab at +0.4; under the other half only a raft-like footing top at +0.15 is drawn
    site = make_site("city")
    els = [el("SL", "slab", "concrete", box(20, 20, 0.2, 26, 23, 0.4)),
           el("FT", "foundation", "concrete", box(20, 23, -0.8, 26, 26, 0.15))]
    sp = [{"id": "S01", "name": "Room", "type": "living", "level": "L0", "area_m2": 25.0,
           "poly": rect(20.5, 20.5, 25.5, 25.5)}]
    sub = write_submission(tmp_path, els, site, spaces=sp, levels=[{"id": "L0", "elevation": 0.4, "floor_to_floor": 3.0}])
    c = checks(sub, site, spec_for("city-lot-house"))["Floors above the flood"]
    assert c.outcome == "NOT_VERIFIED" and "no floor drawn" in c.detail, c.detail


# ---------------------------------------------------------------- v5.2: gross ratios against the largest capacity
@pytest.mark.parametrize("t,lo,hi", [(0.15, 0.55, 0.70), (0.30, 0.0, 0.2)])
def test_shear_gross_ratio_uses_the_largest_resistance_the_code_allows(tmp_path, t, lo, hi):
    # a slab carrying a heavy wall near its support fails one-way shear without shear reinforcement. Its reinforcement
    # is not drawn: at least 0.2 m thick it may have links up to strut crushing (V_Rd,max); thinner, no links but up to
    # 2% tension steel (V_Rd,c with rho 2%, about 0.63 of the value at 0.5%). The check still fails as drawn.
    els = [el("WA", "wall", "concrete", box(20.0, 20, 0.0, 20.3, 24, 3.0)),
           el("WB", "wall", "concrete", box(24.0, 20, 0.0, 24.3, 24, 3.0)),
           el("SL", "slab", "concrete", box(20.0, 20, 3.0, 24.3, 24, 3.0 + t)),
           el("BL", "wall", "concrete", box(21.0, 20, 3.0 + t, 22.5, 24, 15.0))]
    site = make_site("meadow")
    sub = write_submission(tmp_path, els, site, levels=L01)
    c = find(checks(sub, site, spec_for("meadow-villa")), "Shear")
    assert c.passed is False and c.value > 2.0 and lo * c.value < c.ratio < hi * c.value, (c.value, c.ratio, c.detail)


def test_punching_gross_ratio_allows_shear_reinforcement(tmp_path):
    # a flat slab on walls and one column with heavy blocks around the column head: punching fails without shear
    # reinforcement (3.5), but with it (v_Rd,max at the column face, 2 x v_Rd,c with rho 2% at 2d) it is about 1.2
    L, c0, t = 8.0, 24.0, 0.2
    els = [el("C", "column", "concrete", box(c0 - 0.15, c0 - 0.15, 0, c0 + 0.15, c0 + 0.15, 3.0)),
           el("W1", "wall", "concrete", box(20.0, 20.0, 0, 20.2, 20 + L, 3.0)),
           el("W2", "wall", "concrete", box(20 + L - 0.2, 20.0, 0, 20 + L, 20 + L, 3.0)),
           el("W3", "wall", "concrete", box(20.0, 20.0, 0, 20 + L, 20.2, 3.0)),
           el("W4", "wall", "concrete", box(20.0, 20 + L - 0.2, 0, 20 + L, 20 + L, 3.0)),
           el("SL", "slab", "concrete", box(20.0, 20.0, 3.0, 20 + L, 20 + L, 3.0 + t))]
    for i, (dx, dy) in enumerate(((1, 0), (-1, 0), (0, 1), (0, -1))):
        x, y = c0 + dx, c0 + dy
        els.append(el(f"B{i}", "wall", "concrete", box(x - 0.4, y - 0.4, 3.0 + t, x + 0.4, y + 0.4, 13.0 + t)))
    site = make_site("meadow")
    sub = write_submission(tmp_path, els, site, levels=L01)
    c = find(checks(sub, site, spec_for("meadow-villa")), "Shear")
    assert c.passed is False and c.value > 2.0 and c.ratio < 1.5, (c.value, c.ratio, c.detail)
    assert "largest resistance with shear reinforcement" in c.detail


# ---------------------------------------------------------------- round 4: blocking failures must be certain
def _outcome(c):
    return c.outcome or ("FAIL" if c.passed is False else "PASS" if c.passed else "NOT_VERIFIED")


def test_concrete_beam_under_a_slab_may_act_as_a_t_beam(tmp_path):
    # a 0.2 x 0.3 m concrete beam over 5.5 m carrying a wall fails alone; with the 0.2 m slab it supports as its flange
    # (0.5 m deep) it passes: the failure depends on that reading (M1)
    els = [el("PA", "column", "concrete", box(19.9, 20.4, 0.0, 20.2, 20.6, 2.7)),
           el("PB", "column", "concrete", box(25.4, 20.4, 0.0, 25.7, 20.6, 2.7)),
           el("BM", "beam", "concrete", box(19.9, 20.4, 2.7, 25.7, 20.6, 3.0)),
           el("SL", "slab", "concrete", box(19.9, 20.0, 3.0, 25.7, 21.0, 3.2)),
           el("WL", "wall", "concrete", box(19.9, 20.4, 3.2, 25.7, 20.6, 6.2))]
    site = make_site("meadow")
    sub = write_submission(tmp_path, els, site, levels=L01)
    b = find(checks(sub, site, spec_for("meadow-villa")), "Bending")
    assert b.outcome == "NOT_VERIFIED" and "T-beam" in b.detail, b.detail


def test_beam_slices_over_a_narrow_post_are_supported_across(tmp_path):
    # a 0.6 m wide beam on a 0.2 m post: in the favourable reading the whole slice over the post is supported (M2)
    els = [el("P", "column", "concrete", box(20.0, 20.2, 0.0, 20.2, 20.4, 3.0)),
           el("W", "wall", "concrete", box(24.0, 20.0, 0.0, 24.2, 20.6, 3.0)),
           el("BM", "beam", "concrete", box(20.0, 20.0, 3.0, 24.2, 20.6, 3.3))]
    site = make_site("meadow")
    sub = write_submission(tmp_path, els, site, levels=L01)
    spec = spec_for("meadow-villa")
    td = structure.load_takedown(sub, site, spec)
    cfg = structure._cfg(spec)
    k = td.model.ids.index("BM")
    plain = structure._element_spans(td, k, cfg)
    held = structure._element_spans(td, k, cfg, slice_sup=True)
    n0, n1 = int(plain["support"].sum()), int(held["support"].sum())
    assert n1 > n0, (n0, n1)


def test_plate_over_a_joist_spanning_the_same_way_carries_with_it(tmp_path):
    # a 0.2 m concrete slab spans 6 m between two walls over a light timber joist on the same walls; the nearest-cell
    # takedown sends the slab's load into the joist, which fails; read together with the plate it passes (M3)
    els = [el("WA", "wall", "concrete", box(20.0, 20.0, 0.0, 20.2, 24.0, 3.0)),
           el("WB", "wall", "concrete", box(26.0, 20.0, 0.0, 26.2, 24.0, 3.0)),
           el("J", "beam", "timber", box(20.0, 21.95, 2.85, 26.2, 22.05, 3.0)),
           el("SL", "slab", "concrete", box(20.0, 20.0, 3.0, 26.2, 24.0, 3.2))]
    site = make_site("meadow")
    sub = write_submission(tmp_path, els, site, levels=L01)
    b = find(checks(sub, site, spec_for("meadow-villa")), "Bending")
    assert b.outcome == "NOT_VERIFIED" and "spanning along it" in b.detail, b.detail


def test_a_roof_deck_on_cantilever_rafters_cantilevers_with_them(tmp_path):
    # light timber rafters at 2 m centres cantilever 4 m off a wall under a 0.15 m timber deck; the nearest-cell
    # takedown sends the deck's load into the rafters, which fail alone; read with the deck cantilevering along them
    # from the wall they pass, so the failure is not certain (M3 for a member supported at one end)
    els = [el("W", "wall", "concrete", box(20.0, 19.9, 0.0, 20.2, 24.15, 3.0))]
    els += [el(f"R{i}", "beam", "timber", box(20.0, y, 3.0, 24.2, y + 0.05, 3.2))
            for i, y in enumerate((20.0, 22.0, 24.0))]
    els.append(el("D", "roof", "timber", box(20.0, 20.0, 3.2, 24.2, 24.05, 3.35)))
    site = make_site("meadow")
    sub = write_submission(tmp_path, els, site, levels=L01)
    b = find(checks(sub, site, spec_for("meadow-villa")), "Bending")
    assert b.outcome == "NOT_VERIFIED" and "cantilevering along it" in b.detail, b.detail


def test_cantilever_sides_touching_walls_at_its_level_are_read_framed_into_them(tmp_path):
    # a 0.15 m slab cantilevers 4.2 m past WM with a parapet at its tip; walls stand 0.10 m beside its two long edges
    # (in the touch band, not the bearing ring): framed into them it spans 4 m across and passes, so the failure as a
    # cantilever is not certain (M4)
    els = [el("WA", "wall", "concrete", box(19.8, 20.0, 0.0, 20.0, 24.0, 3.0)),
           el("WM", "wall", "concrete", box(21.8, 20.0, 0.0, 22.0, 24.0, 3.0)),
           el("SL", "slab", "concrete", box(19.8, 20.0, 3.0, 26.2, 24.0, 3.15)),
           el("PP", "wall", "concrete", box(25.8, 20.0, 3.15, 26.0, 24.0, 4.65)),
           el("WN", "wall", "concrete", box(22.5, 24.1, 0.0, 26.2, 24.3, 6.0)),
           el("WS", "wall", "concrete", box(22.5, 19.7, 0.0, 26.2, 19.9, 6.0))]
    site = make_site("meadow")
    sub = write_submission(tmp_path, els, site, levels=L01)
    b = find(checks(sub, site, spec_for("meadow-villa")), "Bending")
    assert b.outcome == "NOT_VERIFIED" and "framed into what touches it" in b.detail, b.detail


def test_a_carriage_held_by_a_hanger_under_a_bridge_is_read_hung_from_it(tmp_path):
    # a timber carriage carrying a partition cantilevers 3 m off W1 as drawn; at its free end a steel hanger plate
    # under a bridge slab (on W2) is read as resting on the carriage. Read hung from the bridge, the hanger holds the
    # carriage, which then spans 3.3 m and passes, so the failure is not certain (M4: a hanger read the wrong way)
    els = [el("W1", "wall", "concrete", box(23.0, 19.8, 0.0, 23.3, 20.6, 0.5)),
           el("K", "beam", "timber", box(20.0, 20.15, 0.5, 23.3, 20.25, 0.72)),
           el("P", "wall", "masonry", box(20.0, 20.15, 0.72, 23.3, 20.25, 2.0)),
           el("H", "beam", "steel", box(19.95, 19.9, 0.6, 20.0, 20.5, 1.0)),
           el("W2", "wall", "concrete", box(18.0, 19.9, 0.0, 18.2, 20.5, 1.0)),
           el("BR", "slab", "timber", box(18.0, 19.9, 1.0, 20.0, 20.5, 1.15))]
    site = make_site("meadow")
    sub = write_submission(tmp_path, els, site, levels=L01)
    b = find(checks(sub, site, spec_for("meadow-villa")), "Bending")
    assert b.outcome == "NOT_VERIFIED" and "H hung from BR" in b.detail, b.detail


def test_a_joist_between_two_bearers_does_not_carry_the_deck_spanning_over_it(tmp_path):
    # a light timber joist cantilevers 7.3 m off a wall, parallel to and between two bearers on columns 1.24 m apart;
    # the 0.10 m timber deck rests on all three. The nearest-cell takedown sends the deck's load into the joist, which
    # fails, also read cantilevering with the deck; read with the deck spanning over it to the bearers (L/d 12) it
    # carries itself and passes, so the failure is not certain
    els = [el("W", "wall", "concrete", box(19.8, 19.8, 0.0, 20.1, 21.7, 1.0)),
           el("BA", "beam", "timber", box(20.1, 20.0, 0.84, 27.4, 20.16, 1.10)),
           el("BB", "beam", "timber", box(20.1, 21.4, 0.84, 27.4, 21.56, 1.10)),
           el("J", "beam", "timber", box(19.8, 20.74, 1.0, 27.4, 20.82, 1.10)),
           el("D", "slab", "timber", box(19.8, 19.9, 1.10, 27.4, 21.6, 1.20))]
    for i, x in enumerate((20.2, 23.6, 27.0)):
        els.append(el(f"CA{i}", "column", "concrete", box(x, 19.88, 0.0, x + 0.4, 20.28, 0.84)))
        els.append(el(f"CB{i}", "column", "concrete", box(x, 21.28, 0.0, x + 0.4, 21.68, 0.84)))
    site = make_site("meadow")
    sub = write_submission(tmp_path, els, site, levels=L01)
    b = find(checks(sub, site, spec_for("meadow-villa")), "Bending")
    assert b.outcome == "NOT_VERIFIED" and "spans over it" in b.detail, (b.outcome, b.detail)


def test_a_steel_plate_thinner_than_two_centimetres_bears_in_the_favourable_reading(tmp_path):
    # a 6 mm plate wholly under a slab: as drawn no support (it does not start 2 cm below), favourably it bears (M5)
    els = [el("PL", "beam", "steel", box(20.0, 20.0, 2.994, 21.0, 21.0, 3.0)),
           el("SL", "slab", "concrete", box(20.0, 20.0, 3.0, 21.0, 21.0, 3.2))]
    site = make_site("meadow")
    sub = write_submission(tmp_path, els, site, levels=L01)
    M = structure.load_takedown(sub, site, spec_for("meadow-villa")).model
    k = M.ids.index("SL")
    q = M.cells[k]
    e = np.full(len(q), k, np.int64)
    plain = structure._best_support(M, q, e, M.cz0[k])
    thin = structure._best_support(M, q, e, M.cz0[k], fav=("thin",))
    assert (plain == M.ids.index("PL")).sum() == 0 and (thin == M.ids.index("PL")).all()


def test_layers_thicker_than_the_mesh_do_not_shrink_its_structural_depth_for_certain(tmp_path):
    # a 0.2 m mesh whose layers add up to 0.8 m (0.2 concrete + 0.6 wool): struct_frac reads 0.05 m of concrete and
    # fails over 5 m; read as min(mesh, structural layers) = 0.2 m it passes (M6)
    lay = [{"material": "concrete", "thickness": 0.2}, {"material": "mineral_wool", "thickness": 0.6}]
    els = [el("WA", "wall", "concrete", box(20.0, 20.0, 0.0, 20.2, 24.0, 3.0)),
           el("WB", "wall", "concrete", box(25.0, 20.0, 0.0, 25.2, 24.0, 3.0)),
           el("SL", "slab", "concrete", box(20.0, 20.0, 3.0, 25.2, 24.0, 3.2), layers=lay)]
    site = make_site("meadow")
    sub = write_submission(tmp_path, els, site, levels=L01)
    b = find(checks(sub, site, spec_for("meadow-villa")), "Bending")
    assert b.outcome == "NOT_VERIFIED" and "structural depth" in b.detail, b.detail


def test_a_wall_within_the_build_up_band_supports_the_span_favourably(tmp_path):
    # a 0.18 m slab over 12 m with a middle wall 0.12 m under it (beyond the contact tolerance, within the 0.15 m
    # build-up band): it fails as one 12 m span, passes as two 6 m spans (M7)
    els = [el("WA", "wall", "concrete", box(20.0, 20.0, 0.0, 20.2, 24.0, 3.0)),
           el("WM", "wall", "concrete", box(26.0, 20.0, 0.0, 26.2, 24.0, 2.88)),
           el("WB", "wall", "concrete", box(32.0, 20.0, 0.0, 32.2, 24.0, 3.0)),
           el("SL", "slab", "concrete", box(20.0, 20.0, 3.0, 32.2, 24.0, 3.18))]
    site = make_site("meadow")
    sub = write_submission(tmp_path, els, site, levels=L01)
    b = find(checks(sub, site, spec_for("meadow-villa")), "Bending")
    assert b.outcome == "NOT_VERIFIED" and "build-up band" in b.detail, b.detail


def test_a_floor_on_grade_bears_on_its_sub_base_within_the_terrain_relief(tmp_path):
    # a ground slab 0.28 m over a grid cell whose nodes differ by 0.1 m: beyond the 0.25 m sub-base as drawn, within
    # it plus the relief in the favourable reading (M8)
    site = _sloped_site(drop=0.1)
    els = [el("S", "slab", "concrete", box(30.2, 30.2, 0.28, 31.8, 31.8, 0.48))]
    sub = write_submission(tmp_path, els, site)
    M = structure.load_takedown(sub, site, spec_for("meadow-villa")).model
    k = M.ids.index("S")
    plain = structure._find_supports(M, ground_band=0.15)
    fav = structure._find_supports(M, ground_band=0.15, fav=("subbase",))
    assert not plain.ground_mask[k].any() and fav.ground_mask[k].any()


def test_a_span_over_a_steep_planar_slope_is_not_propped_by_the_grid_relief(tmp_path):
    # a planar slope (0.5 m per m): its grid cells have 1 m of relief but every linear reading of the grid gives the
    # same terrain, so a beam 0.4-0.7 m above it does not bear on it in the favourable reading; a ground slab keeps its
    # sub-base reading within the relief (M8)
    site = make_site("meadow")
    xs = float(site._x0) + float(site._s) * np.arange(site._z.shape[1])
    site._z[:, :] = 0.5 * (xs - 30.0)[None, :]
    els = [el("B", "beam", "timber", box(31.0, 30.0, 1.2, 31.6, 30.3, 1.4))]
    sub = write_submission(tmp_path, els, site)
    M = structure.load_takedown(sub, site, spec_for("meadow-villa")).model
    k = M.ids.index("B")
    relief = structure._find_supports(M, ground_band=0.15, fav=("subbase",))
    linear = structure._find_supports(M, ground_band=0.15, fav=("subbase", "linear"))
    assert relief.ground_mask[k].any() and not linear.ground_mask[k].any()


def test_slabs_abutting_at_one_level_are_one_plate_in_the_favourable_reading(tmp_path):
    # a balcony abutting the floor slab at the same level: cast together, one continuous plate (M9)
    els = [el("WA", "wall", "concrete", box(20.0, 20.0, 0.0, 20.2, 24.0, 3.0)),
           el("WB", "wall", "concrete", box(23.8, 20.0, 0.0, 24.0, 24.0, 3.0)),
           el("FL", "slab", "concrete", box(20.0, 20.0, 3.0, 24.0, 24.0, 3.2)),
           el("BA", "slab", "concrete", box(24.0, 20.0, 3.0, 26.0, 24.0, 3.2))]
    site = make_site("meadow")
    sub = write_submission(tmp_path, els, site, levels=L01)
    spec = spec_for("meadow-villa")
    td = structure.load_takedown(sub, site, spec)
    cfg = structure._cfg(spec)
    ids = td.model.ids
    fl, ba = ids.index("FL"), ids.index("BA")

    def together(groups):
        return any(fl in g and ba in g for g in groups)
    assert not together(structure._plate_groups(td, cfg)) and together(structure._plate_groups(td, cfg, abut=True))


def test_bending_gross_ratio_uses_the_largest_capacity_the_code_allows(tmp_path):
    # 12 m of 0.15 m slab fails bending many times over against 0.15 fck b d2; the gross-failure ratio is taken against
    # the doubly reinforced section at 4% steel (EN 1992-1-1 9.2.1.1 (3)), about 2.8 x, at the lower end of the 2% band
    els = [el("WA", "wall", "concrete", box(20, 20, 0.0, 20.2, 24, 3.0)),
           el("WB", "wall", "concrete", box(32.2, 20, 0.0, 32.4, 24, 3.0)),
           el("SL", "slab", "concrete", box(20, 20, 3.0, 32.4, 24, 3.15))]
    site = make_site("meadow")
    sub = write_submission(tmp_path, els, site, levels=L01)
    b = find(checks(sub, site, spec_for("meadow-villa")), "Bending")
    assert b.passed is False and b.ratio < 0.45 * b.value, (b.value, b.ratio, b.detail)
    assert "4% steel" in b.detail and "measurement band" in b.detail


def test_one_way_shear_links_are_allowed_at_a_float32_two_hundred_millimetres():
    cfg = structure._cfg(spec_for("meadow-villa"))
    a = structure._v_upper_MPa(np.array([0.19999997]), cfg)
    b = structure._v_upper_MPa(np.array([0.2]), cfg)
    assert float(a[0]) == pytest.approx(float(b[0]), rel=1e-3)


def test_a_footing_buried_under_the_channel_holds_no_flood_water_back(tmp_path):
    # a buried wall (a footing course) in the floodway whose top lies at the channel bed: below the flood, but not
    # standing in its path
    site = _channel_site()
    sub = write_submission(tmp_path, [el("F", "wall", "concrete", box(10, 4, -3.6, 20, 4.4, -2.95))], site)
    c = find(checks(sub, site, spec_for("stream-retreat")), "Floodway")
    assert c.passed is True, c.detail


def test_a_wall_above_the_channel_bed_by_less_than_the_grid_relief_is_not_verified(tmp_path):
    # the bed has a 1 m bump between grid nodes; a wall 0.3 m above the interpolated bed stands in the flood path as
    # drawn, but by less than the grid's relief there, so whether it rises above the real bed is not measured
    site = _channel_site()
    site._z[17, :] = -2.0             # grid row y 4: the bed at -2.0 between -3.0 at y 2 and y 6
    sub = write_submission(tmp_path, [el("F", "wall", "concrete", box(10, 4.8, -2.8, 20, 5.2, -2.2))], site)
    c = find(checks(sub, site, spec_for("stream-retreat")), "Floodway")
    assert c.outcome == "NOT_VERIFIED" and "terrain grid's relief" in c.detail, c.detail


def test_a_room_slab_within_the_build_up_band_under_its_declared_level_is_not_verified(tmp_path):
    # city rooms at +0.35: slab top +0.28 fails as drawn, but the level is +0.40 and the 0.12 m between is a floor
    # build-up within build_up_m
    site = make_site("city")
    els = [el("SL", "slab", "concrete", box(20, 20, 0.08, 26, 26, 0.28))]
    sp = [{"id": "S01", "name": "Living", "type": "living", "level": "L0", "area_m2": 30.0,
           "poly": rect(20.5, 20.5, 25.5, 25.5)}]
    lv = [{"id": "L0", "elevation": 0.40, "floor_to_floor": 3.0}]
    sub = write_submission(tmp_path, els, site, spaces=sp, levels=lv)
    c = checks(sub, site, spec_for("city-lot-house"))["Floors above the flood"]
    assert c.outcome == "NOT_VERIFIED" and "build-up band" in c.detail, c.detail


def test_a_column_a_little_above_its_own_pad_has_an_uncertain_load_path(tmp_path):
    # a column 0.3 m above its own footing (a buried pad, soil or an undrawn stub between): not a certain failure
    els = [el("F", "foundation", "concrete", box(29.4, 29.4, -0.6, 30.6, 30.6, 0.0)),
           el("C", "column", "concrete", box(29.85, 29.85, 0.3, 30.15, 30.15, 3.0)),
           el("S", "slab", "concrete", box(29.0, 29.0, 3.0, 31.0, 31.0, 3.2))]
    site = make_site("meadow")
    sub = write_submission(tmp_path, els, site, levels=L01)
    c = checks(sub, site, spec_for("meadow-villa"))["Load path to the ground"]
    assert c.outcome == "NOT_VERIFIED" and "over its own footing" in c.detail, c.detail


def test_a_post_cast_through_a_slab_has_an_uncertain_load_path(tmp_path):
    # a post whose bottom is the slab's bottom (cast through it): as drawn nothing is under it
    els = [el("WA", "wall", "concrete", box(20.0, 20.0, 0.0, 20.2, 24.0, 0.8)),
           el("WB", "wall", "concrete", box(23.8, 20.0, 0.0, 24.0, 24.0, 0.8)),
           el("FL", "slab", "concrete", box(20.0, 20.0, 0.8, 24.0, 24.0, 1.2)),
           el("P", "column", "concrete", box(21.9, 21.9, 0.8, 22.15, 22.15, 3.5)),
           el("RS", "slab", "concrete", box(21.0, 21.0, 3.5, 23.0, 23.0, 3.7))]
    site = make_site("meadow")
    sub = write_submission(tmp_path, els, site, levels=L01)
    c = checks(sub, site, spec_for("meadow-villa"))["Load path to the ground"]
    assert c.outcome == "NOT_VERIFIED", c.detail


def test_a_column_over_its_own_buried_pad_may_bear_on_it(tmp_path):
    # a 0.25 m column bottom 0.3 m over a 2 x 2 m pad: on its own section the soil is overloaded many times over; on
    # the pad it is not, so the failure is not certain
    els = [el("F", "foundation", "concrete", box(29.0, 29.0, -1.5, 31.0, 31.0, -0.9)),
           el("C", "column", "concrete", box(29.875, 29.875, -0.6, 30.125, 30.125, 3.0)),
           el("S", "slab", "concrete", box(28.0, 28.0, 3.0, 32.0, 32.0, 3.4))]
    site = make_site("city")
    sub = write_submission(tmp_path, els, site, levels=L01)
    c = find(checks(sub, site, spec_for("city-lot-house")), "Bearing")
    assert c.outcome == "NOT_VERIFIED", c.detail


def test_a_pad_cast_under_a_ground_slab_may_share_its_load(tmp_path):
    # a 0.8 m pad touching the underside of a ground-bearing slab under a heavy column: the slab may share the load
    els = [el("GS", "slab", "concrete", box(20, 20, -0.15, 30, 30, 0.15)),
           el("FP", "foundation", "concrete", box(24.6, 24.6, -0.9, 25.4, 25.4, -0.15)),
           el("C", "column", "concrete", box(24.85, 24.85, 0.15, 25.15, 25.15, 3.0)),
           el("RS", "slab", "concrete", box(22, 22, 3.0, 28, 28, 3.4))]
    site = make_site("city")
    sub = write_submission(tmp_path, els, site, levels=L01)
    c = find(checks(sub, site, spec_for("city-lot-house")), "Bearing")
    assert c.outcome == "NOT_VERIFIED" and "may share its load" in c.detail, c.detail


def test_a_footing_drawn_as_an_open_mesh_has_an_uncertain_bearing_area(tmp_path):
    # an overloaded pad drawn as an open mesh: its contact area is the raster's trace of a sheet, not measured
    pad = box(24.6, 24.6, -0.9, 25.4, 25.4, -0.15)
    pad.update_faces(np.arange(len(pad.faces)) != 0)   # drop one triangle: no longer closed
    els = [el("FP", "foundation", "concrete", pad),
           el("C", "column", "concrete", box(24.85, 24.85, -0.15, 25.15, 25.15, 3.0)),
           el("RS", "slab", "concrete", box(22, 22, 3.0, 28, 28, 3.4))]
    site = make_site("city")
    sub = write_submission(tmp_path, els, site, levels=L01)
    c = find(checks(sub, site, spec_for("city-lot-house")), "Bearing")
    assert c.outcome == "NOT_VERIFIED" and "open mesh" in c.detail, c.detail


def _pier(tmp_path, with_b, h):
    els = [el("A", "wall", "masonry", box(20.0, 20.0, 0.0, 20.4, 20.2, 3.0)),
           el("K", "wall", "steel", box(20.0, 20.0, 3.0, 20.4, 20.2, 3.0 + h))]
    if with_b:
        els.append(el("B", "wall", "masonry", box(20.4, 20.0, 0.0, 20.8, 20.2, 3.0)))
    site = make_site("meadow")
    sub = write_submission(tmp_path, els, site, levels=L01)
    return find(checks(sub, site, spec_for("meadow-villa")), "Columns and walls in compression")


def test_pieces_of_one_pier_take_their_load_together(tmp_path):
    # a steel block on one of two masonry pieces drawn side by side: alone it is overstressed, with its twin it is not
    c = _pier(tmp_path, True, 27.0)
    assert c.outcome == "NOT_VERIFIED" and "pieces of one pier" in c.detail, c.detail


def test_compression_gross_ratio_uses_the_strongest_common_masonry(tmp_path):
    # a masonry pier at about 2 x the estimated 1.5 MPa allowable: against strong units (4 MPa) it is under 2
    c = _pier(tmp_path, False, 40.0)
    assert c.passed is False and c.ratio < 0.45 * c.value, (c.value, c.ratio, c.detail)


def test_untyped_pieces_on_a_sub_base_have_an_uncertain_load_path(tmp_path):
    # two coincident pieces typed 'other' 0.2 m above the terrain: as drawn no path; in the favourable reading they bear
    # on a sub-base like a floor on grade (not on each other at their own level)
    els = [el("W01", "other", "concrete", box(20, 20, 0.2, 26, 26, 0.5)),
           el("F01", "other", "concrete", box(20, 20, 0.2, 26, 26, 0.4))]
    site = make_site("meadow")
    sub = write_submission(tmp_path, els, site)
    c = checks(sub, site, spec_for("meadow-villa"))["Load path to the ground"]
    assert c.outcome == "NOT_VERIFIED", c.detail


def test_walls_over_an_open_mesh_the_raster_barely_resolves_have_an_uncertain_load_path(tmp_path):
    # a site plate drawn as an open sheet (its sides only): the raster resolves 10% of it, so whether the walls 0.1 m
    # over its top stand on it is not measured
    m = box(19.0, 19.0, -0.2, 27.0, 25.0, 0.3)
    m.update_faces(np.abs(m.face_normals[:, 2]) < 0.5)
    els = [el("SL", "site", "concrete", m),
           el("WA", "wall", "masonry", box(20.0, 20.0, 0.4, 20.2, 24.0, 3.0)),
           el("WB", "wall", "masonry", box(25.8, 20.0, 0.4, 26.0, 24.0, 3.0))]
    site = make_site("meadow")
    sub = write_submission(tmp_path, els, site, levels=L01)
    c = checks(sub, site, spec_for("meadow-villa"))["Load path to the ground"]
    assert c.outcome == "NOT_VERIFIED" and "over open mesh SL" in c.detail, c.detail


def test_a_stair_just_under_the_stated_flood_level_is_not_certainly_in_the_floodway(tmp_path):
    # the site report gives the 100-year level to 0.1 m (z = -1.2): a stair whose underside is 4 cm below it is within
    # that precision, so its being in the flood path is not measured; 20 cm below it is
    site = _channel_site()
    near = [el("ST", "stair", "concrete", box(10.0, 4.0, -1.24, 11.3, 4.3, -0.78))]
    c = find(checks(write_submission(tmp_path / "a", near, site), site, spec_for("stream-retreat")), "Floodway")
    assert c.outcome == "NOT_VERIFIED" and "precision" in c.detail, c.detail
    deep = [el("ST", "stair", "concrete", box(10.0, 4.0, -1.40, 11.3, 4.3, -0.78))]
    c = find(checks(write_submission(tmp_path / "b", deep, site), site, spec_for("stream-retreat")), "Floodway")
    assert c.passed is False, c.detail


def _frame_over_sliver(tmp_path, columns_both_ends):
    # a concrete beam on two columns with a heavy wall on it, over a masonry sliver drawn under its soffit: as drawn
    # the sliver takes the beam's load near it; read as infill of the frame, the beam carries it to its columns
    els = [el("C1", "column", "concrete", box(20.0, 20.0, 0.0, 20.3, 20.3, 2.67)),
           el("B", "beam", "concrete", box(20.0, 20.0, 2.67, 20.3, 24.36, 3.0)),
           el("U", "wall", "concrete", box(20.0, 20.0, 3.0, 20.3, 24.36, 6.0)),
           el("W", "wall", "masonry", box(20.09, 21.0, 0.0, 20.21, 21.05, 2.67))]
    if columns_both_ends:
        els.append(el("C2", "column", "concrete", box(20.0, 24.06, 0.0, 20.3, 24.36, 2.67)))
    else:
        els.append(el("W2", "wall", "masonry", box(20.0, 24.06, 0.0, 20.3, 24.36, 2.67)))
    site = make_site("city")
    sub = write_submission(tmp_path, els, site, levels=L01)
    return find(checks(sub, site, spec_for("city-lot-house")), "Columns and walls in compression")


def test_masonry_under_a_beam_framing_between_columns_may_be_infill(tmp_path):
    c = _frame_over_sliver(tmp_path, True)
    assert c.outcome == "NOT_VERIFIED" and "infill" in c.detail, c.detail


def test_masonry_under_a_beam_without_columns_at_both_ends_carries_it(tmp_path):
    c = _frame_over_sliver(tmp_path, False)
    assert c.passed is False and "as infill under" not in c.detail, c.detail


def test_plates_of_different_materials_are_not_cast_together_in_the_split_reading(tmp_path):
    # a stone piece abutting a concrete slab at its level rests on it by side contact: one plate as drawn, two when
    # plates of different materials are not read as cast together
    els = [el("WA", "wall", "concrete", box(20.0, 20.0, 0.0, 20.2, 24.0, 2.8)),
           el("WB", "wall", "concrete", box(23.0, 20.0, 0.0, 23.2, 24.0, 2.8)),
           el("FL", "slab", "concrete", box(20.0, 20.0, 2.8, 24.0, 24.0, 3.2)),
           el("ST", "slab", "stone", box(24.0, 22.0, 2.96, 24.5, 22.5, 3.2))]
    site = make_site("meadow")
    sub = write_submission(tmp_path, els, site, levels=L01)
    spec = spec_for("meadow-villa")
    td = structure.load_takedown(sub, site, spec)
    cfg = structure._cfg(spec)
    ids = td.model.ids
    fl, st = ids.index("FL"), ids.index("ST")

    def together(groups):
        return any(fl in g and st in g for g in groups)
    assert together(structure._plate_groups(td, cfg))
    td._split_mat = True
    assert not together(structure._plate_groups(td, cfg)) and not together(structure._plate_groups(td, cfg, abut=True))
