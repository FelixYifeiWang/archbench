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
    # no spaces on L1: a roof. Roof load 0.4, snow 0.8 x 0.45 + 0.2 (flatter than 3%) = 0.56 governs
    assert td.totals["live_kN"] == pytest.approx(0.4 * 36.0, rel=0.02)
    assert td.totals["live_kN"] + td.totals["snow_kN"] == pytest.approx(0.56 * 36.0, rel=0.02)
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
    sub, site = slab_house(tmp_path, -0.3)
    cs = checks(sub, site, spec_for("meadow-villa"))
    assert find(cs, "Footing depth").score < 0.05
    assert find(cs, "Bearing").score == pytest.approx(0.0)
    td = structure.load_takedown(sub, site, spec_for("meadow-villa"))
    assert td.foundations["FS"]["layer"] == "topsoil" and td.foundations["FS"]["allowable_kPa"] is None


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
    assert lat.score == pytest.approx(1.0) and "frames 2/2" in lat.detail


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


def test_walls_in_the_floodway_fail_and_piers_pass(tmp_path):
    site = make_site("stream")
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


def test_without_unverified_loads_there_is_no_rerun(tmp_path):
    sub, site = roof_span(tmp_path, 4.0, 0.2)
    spec = spec_for("meadow-villa", unverified_loads=[])
    assert find(checks(sub, site, spec), "Bending").verified is None


def test_member_checks_rerun_without_the_unverified_snow(tmp_path):
    sub, site = roof_span(tmp_path, 4.0, 0.2)
    spec = spec_for("meadow-villa")
    assert spec["structure"]["unverified_loads"] == ["snow"]
    full = structure.load_takedown(sub, site, spec)
    cfg_v = structure._verified_cfg(structure._cfg(spec), ["snow"])
    assert full.totals["snow_kN"] > 0
    assert structure._takedown(full.model, full.supports, sub, cfg_v).totals["snow_kN"] == 0.0
    b = find(checks(sub, site, spec), "Bending")
    assert b.verified["loads_excluded"] == ["snow"] and b.verified["passed"] is True, b.verified


def test_a_slab_too_thin_for_its_own_weight_fails_without_the_snow(tmp_path):
    sub, site = roof_span(tmp_path, 12.0, 0.10)
    b = find(checks(sub, site, spec_for("meadow-villa")), "Bending")
    assert b.verified["passed"] is False and b.verified["score"] < 0.5, b.verified
