"""rules.py on synthetic submissions: height, coverage, boundary walls, front building line, roof drainage,
U-values and protected trees."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _rules_helpers import box, make_site, sloped_slab, spec_for, sunken_roof, write_submission  # noqa: E402

from archbench.grader2 import rules  # noqa: E402

PASS = 0.999


def check(checks, prefix):
    found = [c for c in checks if c.name.startswith(prefix)]
    assert found, [c.name for c in checks]
    return found[0]


# ---------------------------------------------------------------- height (meadow: above natural ground at every point)
@pytest.mark.parametrize("top,ok", [(16.0, False), (14.0, True)])
def test_meadow_height_above_ground(tmp_path, top, ok):
    site = make_site(160, 160)
    sub = write_submission(tmp_path, [{"id": "B1", "type": "wall", "material": "concrete",
                                       "mesh": box(70, 70, 0, 80, 80, top)}], site=site)
    spec = spec_for("meadow-villa", "height")
    c = check(rules.run(sub, site, spec), "height")
    assert c.value == pytest.approx(top, abs=0.01)
    assert (c.score >= PASS) == ok
    assert rules.building_height(sub, site, spec) == pytest.approx(top, abs=0.01)


def test_meadow_height_chimney_up_to_1m_not_counted(tmp_path):
    site = make_site(160, 160)
    sub = write_submission(tmp_path, [
        {"id": "B1", "type": "wall", "material": "concrete", "mesh": box(70, 70, 0, 80, 80, 14.6)},
        {"id": "CH1", "type": "fixture", "what": "chimney", "material": "masonry", "mesh": box(74, 74, 14.6, 75, 75, 15.5)},
    ], site=site)
    c = check(rules.run(sub, site, spec_for("meadow-villa", "height")), "height")
    assert c.score >= PASS and c.value == pytest.approx(14.6, abs=0.01)


# ---------------------------------------------------------------- city coverage (KDB)
@pytest.mark.parametrize("depth,ok", [(16.25, False), (13.75, True)])   # 65% and 55% of the 12.2 x 25 lot
def test_city_kdb(tmp_path, depth, ok):
    site = make_site(12.2, 25.0, lot=True, street=True, z=0.15)
    sub = write_submission(tmp_path, [{"id": "B1", "type": "wall", "material": "concrete",
                                       "mesh": box(0, 3.5, 0.15, 12.2, 3.5 + depth, 7.0)}], site=site)
    c = check(rules.run(sub, site, spec_for("city-lot-house", "footprint")), "KDB")
    assert c.value == pytest.approx(12.2 * depth / 305.0, abs=1e-3)
    assert (c.score >= PASS) == ok


# ---------------------------------------------------------------- boundary wall openings
def _boundary_wall(window: bool) -> list:
    """A wall on the west boundary (x 0..0.2), y 5..15, with or without a glazed window."""
    if not window:
        return [{"id": "W1", "type": "wall", "material": "masonry", "mesh": box(0, 5, 0.15, 0.2, 15, 6.0)}]
    parts = [box(0, 5, 0.15, 0.2, 9, 6.0), box(0, 10.5, 0.15, 0.2, 15, 6.0),
             box(0, 9, 0.15, 0.2, 10.5, 1.0), box(0, 9, 2.5, 0.2, 10.5, 6.0)]
    import trimesh

    return [{"id": "W1", "type": "wall", "material": "masonry", "mesh": trimesh.util.concatenate(parts)},
            {"id": "G1", "type": "glazing", "material": "glass", "glass": "double", "openable": 0.0,
             "mesh": box(0.08, 9, 1.0, 0.12, 10.5, 2.5)}]


@pytest.mark.parametrize("window,ok", [(True, False), (False, True)])
def test_city_boundary_wall_without_openings(tmp_path, window, ok):
    site = make_site(12.2, 25.0, lot=True, street=True, z=0.15)
    els = _boundary_wall(window) + [{"id": "S1", "type": "slab", "material": "concrete",
                                     "mesh": box(0, 5, 0.15, 6, 15, 0.45)}]
    sub = write_submission(tmp_path, els, site=site)
    c = check(rules.run(sub, site, spec_for("city-lot-house", "boundary_walls")), "boundary walls without")
    assert (c.score >= PASS) == ok, c.detail
    if window:
        assert c.score == 0.0


# ---------------------------------------------------------------- front building line (GSB 3.0 m)
def test_city_gsb_building_at_1m_fails(tmp_path):
    site = make_site(12.2, 25.0, lot=True, street=True, z=0.15)
    sub = write_submission(tmp_path, [{"id": "B1", "type": "wall", "material": "masonry",
                                       "mesh": box(1, 1.0, 0.15, 11, 12, 6.0)}], site=site)
    c = check(rules.run(sub, site, spec_for("city-lot-house", "gsb")), "front building line")
    assert c.score == 0.0 and c.value == pytest.approx(1.0, abs=0.01)


def test_city_gsb_open_carport_roof_passes(tmp_path):
    site = make_site(12.2, 25.0, lot=True, street=True, z=0.15)
    els = [{"id": "B1", "type": "wall", "material": "masonry", "mesh": box(1, 3.5, 0.15, 11, 12, 6.0)},
           {"id": "R_carport", "type": "roof", "material": "concrete", "mesh": box(1, 0.5, 2.6, 7, 3.6, 2.8)}]
    els += [{"id": f"C{i}", "type": "column", "material": "steel", "mesh": box(x, 0.6, 0.15, x + 0.15, 0.75, 2.6)}
            for i, x in enumerate((1.1, 6.7))]
    els += [{"id": "D1", "type": "slab", "material": "concrete", "mesh": box(1, 0, 0.15, 7, 3.5, 0.30)}]
    sub = write_submission(tmp_path, els, site=site)
    c = check(rules.run(sub, site, spec_for("city-lot-house", "gsb")), "front building line")
    assert c.score >= PASS, c.detail


# ---------------------------------------------------------------- roof drainage
@pytest.mark.parametrize("kind,ok", [("flat", False), ("fall3", True), ("sunken", False)])
def test_roof_drainage(tmp_path, kind, ok):
    site = make_site(160, 160)
    if kind == "flat":
        m = box(70, 70, 3.0, 80, 80, 3.3)
    elif kind == "fall3":
        m = sloped_slab(70, 70, 80, 80, 3.0, 0.3, slope_x=-0.03)
    else:
        m = sunken_roof(70, 70, 80, 80, 3.3, dip=0.15)
    sub = write_submission(tmp_path, [{"id": "R1", "type": "roof", "material": "concrete", "mesh": m}], site=site)
    c = check(rules.run(sub, site, spec_for("meadow-villa", "roof_drainage")), "roof falls")
    if ok:
        assert c.score >= PASS, c.detail
    else:
        assert c.score < 0.2, c.detail


# ---------------------------------------------------------------- envelope U-values
WITH_WOOL = [{"material": "render", "thickness": 0.015}, {"material": "masonry", "thickness": 0.20},
             {"material": "mineral_wool", "thickness": 0.16}, {"material": "render", "thickness": 0.015}]
NO_WOOL = [{"material": "render", "thickness": 0.015}, {"material": "masonry", "thickness": 0.20},
           {"material": "render", "thickness": 0.015}]


@pytest.mark.parametrize("layers,ok", [(WITH_WOOL, True), (NO_WOOL, False)])
def test_meadow_wall_u_value(tmp_path, layers, ok):
    site = make_site(160, 160)
    t = sum(ly["thickness"] for ly in layers)
    x0, y0, x1, y1 = 70.0, 70.0, 78.0, 76.0
    walls = [box(x0 - t, y0 - t, 0, x1 + t, y0, 3), box(x0 - t, y1, 0, x1 + t, y1 + t, 3),
             box(x0 - t, y0, 0, x0, y1, 3), box(x1, y0, 0, x1 + t, y1, 3)]
    els = [{"id": f"W{i}", "type": "wall", "material": "masonry", "layers": layers, "mesh": m}
           for i, m in enumerate(walls)]
    spaces = [{"id": "S01", "name": "Living", "type": "living", "level": "L0", "user": "family",
               "polygon": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]}]
    sub = write_submission(tmp_path, els, spaces, site=site)
    c = check(rules.run(sub, site, spec_for("meadow-villa", "envelope")), "envelope U: walls")
    assert "4 walls" in c.detail, c.detail
    assert (c.score >= PASS) == ok, c.detail
    if not ok:
        assert c.score == 0.0


def test_meadow_wall_layers_not_matching_thickness_not_trusted(tmp_path):
    site = make_site(160, 160)
    walls = [box(69.7, 69.7, 0, 78.3, 70, 3), box(69.7, 76, 0, 78.3, 76.3, 3),
             box(69.7, 70, 0, 70, 76, 3), box(78, 70, 0, 78.3, 76, 3)]       # 0.30 m, layers say 0.39 m
    els = [{"id": f"W{i}", "type": "wall", "material": "masonry", "layers": WITH_WOOL, "mesh": m}
           for i, m in enumerate(walls)]
    spaces = [{"id": "S01", "type": "living", "level": "L0", "polygon": [[70, 70], [78, 70], [78, 76], [70, 76]]}]
    sub = write_submission(tmp_path, els, spaces, site=site)
    c = check(rules.run(sub, site, spec_for("meadow-villa", "envelope")), "envelope U: walls")
    assert c.score == 0.0 and "not trusted" in c.detail


# ---------------------------------------------------------------- protected trees (stream: 1.5 m from the trunk)
@pytest.mark.parametrize("gap,ok", [(1.0, False), (2.0, True)])
def test_stream_footing_near_tree(tmp_path, gap, ok):
    tree = {"id": "HM9", "x": 30.0, "y": 45.0, "trunk_d": 0.6, "crown_r": 5.0, "height": 24, "protected": True}
    site = make_site(80, 70, trees=[tree])
    x0 = 30.0 + 0.3 + gap                       # footing edge `gap` from the trunk's surface
    sub = write_submission(tmp_path, [{"id": "F1", "type": "foundation", "material": "concrete",
                                       "mesh": box(x0, 44, -1.0, x0 + 1.5, 46, 0.0)}], site=site)
    c = check(rules.run(sub, site, spec_for("stream-retreat", "trees")), "hemlocks")
    assert (c.score >= PASS) == ok, c.detail
    if not ok:      # evidence: the tree, the element and how far it reaches into the 1.8 m zone
        assert "HM9 at (30.0, 45.0): F1, up to 0.50 m into its 1.80 m zone" in c.detail, c.detail


# ---------------------------------------------------------------- the module never raises
def test_full_specs_run_on_a_box(tmp_path):
    for task, site in (("meadow-villa", make_site(160, 160)), ("stream-retreat", make_site(80, 70)),
                       ("city-lot-house", make_site(12.2, 25.0, lot=True, street=True, z=0.15))):
        import yaml

        from _rules_helpers import ROOT
        spec = yaml.safe_load((ROOT / "tasks-v2" / task / "spec" / "rules.yaml").read_text())
        x0 = min(4.0, site.survey_area.bounds[2] / 3)
        sub = write_submission(tmp_path / task, [
            {"id": "B1", "type": "wall", "material": "concrete", "mesh": box(x0, 5, 0.15, x0 + 5, 12, 3.0)},
            {"id": "R1", "type": "roof", "material": "concrete", "mesh": box(x0, 5, 3.0, x0 + 5, 12, 3.2)}],
            [{"id": "S01", "type": "living", "level": "L0", "polygon": [[x0 + 0.2, 5.2], [x0 + 4.8, 5.2],
                                                                        [x0 + 4.8, 11.8], [x0 + 0.2, 11.8]]}],
            site=site)
        checks = rules.run(sub, site, spec)
        assert checks and all(c.group == "rules" for c in checks)
        assert not [c for c in checks if c.detail.startswith("could not measure")], \
            [(c.name, c.detail) for c in checks if c.detail.startswith("could not measure")]


# ================================================================ grader v5 regressions: false failures fixed
NV, NA = "NOT_VERIFIED", "NOT_APPLICABLE"


def _city():
    return make_site(12.2, 25.0, lot=True, street=True, z=0.15)


def _house(depth=13.75, y0=3.5, x0=0.0, x1=12.2, top=7.0):
    """A city house block: walls 0.2 m thick round a 12.2 m wide block and a roof slab on them."""
    y1 = y0 + depth
    return [{"id": "W_S", "type": "wall", "material": "masonry", "mesh": box(x0, y0, 0.15, x1, y0 + 0.2, top)},
            {"id": "W_N", "type": "wall", "material": "masonry", "mesh": box(x0, y1 - 0.2, 0.15, x1, y1, top)},
            {"id": "W_W", "type": "wall", "material": "masonry", "mesh": box(x0, y0, 0.15, x0 + 0.2, y1, top)},
            {"id": "W_E", "type": "wall", "material": "masonry", "mesh": box(x1 - 0.2, y0, 0.15, x1, y1, top)},
            {"id": "R1", "type": "roof", "material": "concrete", "mesh": box(x0, y0, top, x1, y1, top + 0.25)}]


def _site_works():
    """Things that are not the building: a ramp on the ground, a named gutter, an unnamed gutter on the roof edge,
    a buried drain pipe, a garden wall and a gate leaf far from the house."""
    return [{"id": "RA1", "type": "ramp", "material": "concrete", "mesh": box(0, 0.5, 0.15, 12.2, 3.5, 0.45)},
            {"id": "G1", "type": "other", "material": "steel", "name": "rain gutter",
             "mesh": box(0, 3.3, 7.0, 12.2, 3.5, 7.15)},
            {"id": "OTHER-9", "type": "other", "material": "steel", "mesh": box(0, 17.25, 7.05, 12.2, 17.45, 7.2)},
            {"id": "Drain-branch", "type": "other", "material": "steel", "mesh": box(2, 1, -0.5, 2.2, 20, -0.3)},
            {"id": "E0261", "type": "wall", "material": "masonry", "mesh": box(0, 19, 0.15, 0.15, 25, 2.35)},
            {"id": "E0263", "type": "wall", "material": "masonry", "mesh": box(0, 24.85, 0.15, 12.2, 25, 2.35)},
            {"id": "DOOR-1", "type": "door", "material": "steel", "mesh": box(8, 0.0, 0.15, 11, 0.06, 1.6)}]


def test_kdb_leaves_out_site_works(tmp_path):
    site = _city()
    sub = write_submission(tmp_path, _house() + _site_works(), site=site)
    c = check(rules.run(sub, site, spec_for("city-lot-house", "footprint")), "KDB")
    assert c.value == pytest.approx(12.2 * 13.75 / 305.0, abs=2e-3), c.detail
    assert c.score >= PASS and not c.outcome, c.detail
    assert "rainwater fitting" in c.detail and "on the ground" in c.detail


def test_kdb_low_walls_carrying_a_roof_still_count(tmp_path):
    """A 2.4 m high annex whose roof sits between its walls: the walls are the building, not garden walls."""
    site = _city()
    els = _house(depth=17.0)
    els += [{"id": "AW1", "type": "wall", "material": "masonry", "mesh": box(0, 20.5, 0.15, 0.3, 24.0, 2.4)},
            {"id": "AW2", "type": "wall", "material": "masonry", "mesh": box(11.9, 20.5, 0.15, 12.2, 24.0, 2.4)},
            {"id": "AR", "type": "roof", "material": "concrete", "mesh": box(0.3, 20.5, 2.2, 11.9, 24.0, 2.4)}]
    sub = write_submission(tmp_path, els, site=site)
    c = check(rules.run(sub, site, spec_for("city-lot-house", "footprint")), "KDB")
    assert c.value == pytest.approx((12.2 * 17.0 + 12.2 * 3.5) / 305.0, abs=2e-3), c.detail


@pytest.mark.parametrize("depth,outcome", [(15.075, NV), (15.35, "FAIL")])   # 60.3% and 61.4%
def test_kdb_band_just_over_the_limit_is_not_verified(tmp_path, depth, outcome):
    site = _city()
    sub = write_submission(tmp_path, _house(depth=depth), site=site)
    c = check(rules.run(sub, site, spec_for("city-lot-house", "footprint")), "KDB")
    if outcome == NV:
        assert c.outcome == NV and c.passed is None and c.detail.startswith("not verified"), c.detail
    else:
        assert not c.outcome and c.score < PASS, c.detail


def test_gsb_allows_fences_gates_gutters_and_buried_pipes(tmp_path):
    site = _city()
    els = _house(y0=3.0) + [
        {"id": "G1", "type": "other", "material": "steel", "name": "box rain gutter", "mesh": box(0, 2.8, 7.0, 12.2, 3.0, 7.15)},
        {"id": "E0264", "type": "wall", "material": "masonry", "mesh": box(0, 0, 0.15, 2.1, 0.15, 1.10)},
        {"id": "DOOR-001", "type": "door", "material": "steel", "mesh": box(2.1, 0.0, 0.15, 6, 0.05, 1.5)},
        {"id": "Drain-branch-4", "type": "other", "material": "steel", "mesh": box(5, 0.5, -0.45, 5.15, 3.0, -0.3)}]
    sub = write_submission(tmp_path, els, site=site)
    c = check(rules.run(sub, site, spec_for("city-lot-house", "gsb")), "front building line")
    assert c.score >= PASS and not c.outcome, c.detail


def test_gsb_within_2cm_is_not_verified(tmp_path):
    site = _city()
    sub = write_submission(tmp_path, _house(y0=2.99), site=site)
    c = check(rules.run(sub, site, spec_for("city-lot-house", "gsb")), "front building line")
    assert c.outcome == NV, c.detail


@pytest.mark.parametrize("y_face,want", [(2.95, NV), (2.5, "FAIL")])
def test_gsb_window_set_proud_of_the_front_wall(tmp_path, y_face, want):
    """A window 5 cm proud of a front wall on the line is NV (the line is measured to the wall); a 0.5 m bay fails."""
    site = _city()
    els = _house(y0=3.0) + [{"id": "GLG1", "type": "glazing", "material": "glass", "mesh": box(4, y_face, 1.0, 7, 3.15, 2.5)}]
    sub = write_submission(tmp_path, els, site=site)
    c = check(rules.run(sub, site, spec_for("city-lot-house", "gsb")), "front building line")
    if want == NV:
        assert c.outcome == NV and "GLG1 at 2.950 m in W_S at 3.000 m" in c.detail, c.detail
    else:
        assert not c.outcome and c.score < PASS, c.detail


def test_rear_clearance_garden_walls_pass_eaves_not_verified(tmp_path):
    site = _city()
    els = _house(y0=5.0, depth=18.0) + [   # house ends at y 23.0: 2.0 m from the rear boundary
        {"id": "E0263", "type": "wall", "material": "masonry", "mesh": box(0, 24.85, 0.15, 12.2, 25, 2.35)}]
    sub = write_submission(tmp_path, els, site=site)
    c = check(rules.run(sub, site, spec_for("city-lot-house", "rear_clearance")), "rear clearance")
    assert c.score >= PASS and not c.outcome, c.detail
    els.append({"id": "EAVE", "type": "roof", "material": "concrete", "mesh": box(0, 23.0, 6.8, 12.2, 24.0, 7.0)})
    sub = write_submission(tmp_path / "eave", els, site=site)
    c = check(rules.run(sub, site, spec_for("city-lot-house", "rear_clearance")), "rear clearance")
    assert c.outcome == NV and "overhang" in c.detail, c.detail


@pytest.mark.parametrize("y1,outcome", [(24.0, "FAIL"), (23.51, NV)])
def test_rear_clearance_wall(tmp_path, y1, outcome):
    site = _city()
    sub = write_submission(tmp_path, _house(y0=5.0, depth=y1 - 5.0), site=site)
    c = check(rules.run(sub, site, spec_for("city-lot-house", "rear_clearance")), "rear clearance")
    assert (c.outcome == NV) if outcome == NV else (not c.outcome and c.score < PASS), c.detail


def test_boundary_glazing_at_right_angles_is_not_an_opening(tmp_path):
    site = _city()
    els = [{"id": "W1", "type": "wall", "material": "masonry", "mesh": box(0.4, 5, 0.15, 0.6, 15, 6.0)},
           {"id": "G1", "type": "glazing", "material": "glass", "glass": "double", "openable": 0.0,
            "mesh": box(0.0, 9.98, 1.0, 0.6, 10.02, 2.5)}]
    sub = write_submission(tmp_path, els, site=site)
    c = check(rules.run(sub, site, spec_for("city-lot-house", "boundary_walls")), "boundary walls without")
    assert c.score >= PASS, c.detail
    assert "right angles" in c.detail


def _courts_house(courts=1, side_gap=0.0, paved=True):
    """A 20 m deep house between the side boundaries with open courts 3 x 4 m (paving at grade in them).
    side_gap: one gap for both sides, or (left, right)."""
    gl, gr = side_gap if isinstance(side_gap, tuple) else (side_gap, side_gap)
    x0, x1, y0, y1 = gl, 12.2 - gr, 3.0, 23.0
    els = [{"id": f"W{i}", "type": "wall", "material": "masonry", "mesh": m} for i, m in enumerate([
        box(x0, y0, 0.15, x1, y0 + 0.2, 6), box(x0, y1 - 0.2, 0.15, x1, y1, 6),
        box(x0, y0, 0.15, x0 + 0.2, y1, 6), box(x1 - 0.2, y0, 0.15, x1, y1, 6)])]
    holes = [(4.0, 8.0), (4.0, 15.0)][:courts]
    from shapely.geometry import box as sbox
    roof = sbox(x0, y0, x1, y1)
    for cx, cy in holes:
        roof = roof.difference(sbox(cx, cy, cx + 3.0, cy + 4.0))
    import trimesh
    from shapely.geometry import Polygon
    parts = [roof] if roof.geom_type == "Polygon" else list(roof.geoms)
    m = trimesh.util.concatenate([trimesh.creation.extrude_polygon(Polygon(p.exterior, [i.coords for i in p.interiors]), 0.25)
                                  for p in parts])
    m.apply_translation([0, 0, 6.0])
    els.append({"id": "R1", "type": "roof", "material": "concrete", "mesh": m})
    if paved:
        els += [{"id": f"PV{k}", "type": "slab", "material": "stone", "mesh": box(cx, cy, 0.15, cx + 3, cy + 4, 0.45)}
                for k, (cx, cy) in enumerate(holes)]
    return els


@pytest.mark.parametrize("courts,gap,want", [(2, 0.0, "PASS"), (1, 0.0, NV), (0, 0.0, "FAIL"), (0, (0.5, 0.0), NV), (0, 0.5, NA)])
def test_open_courts(tmp_path, courts, gap, want):
    site = _city()
    sub = write_submission(tmp_path, _courts_house(courts, gap), site=site)
    c = check(rules.run(sub, site, spec_for("city-lot-house", "light_wells")), "open courts")
    if want == "PASS":
        assert c.score >= PASS and not c.outcome, c.detail
    elif want in (NV, NA):
        assert c.outcome == want, c.detail
    else:
        assert not c.outcome and c.score < PASS, c.detail


def _pickets(open_=True, h=1.45):
    els = [{"id": "FENCE-PLINTH", "type": "site", "material": "concrete", "mesh": box(0, 0, 0.15, 12.2, 0.15, 1.0)}]
    if open_:
        els += [{"id": f"PICKET-{i}", "type": "other", "material": "steel",
                 "mesh": box(0.05 + 0.15 * i, 0.05, 1.0, 0.09 + 0.15 * i, 0.09, h)} for i in range(80)]
    else:
        els += [{"id": "FENCE-PANEL", "type": "site", "material": "steel", "mesh": box(0, 0.05, 1.0, 12.2, 0.08, h)}]
    return els


def test_street_fence_pickets_judged_as_one_run(tmp_path):
    site = _city()
    els = _pickets() + [{"id": "SIDE-FENCE", "type": "wall", "material": "masonry", "mesh": box(0, 0, 0.15, 0.15, 6, 1.9)}]
    sub = write_submission(tmp_path, els, site=site)
    c = check(rules.run(sub, site, spec_for("city-lot-house", "fences")), "street fence")
    assert c.score >= PASS and not c.outcome, c.detail


def test_street_fence_solid_above_1m_fails_partly_open_not_verified(tmp_path):
    site = _city()
    sub = write_submission(tmp_path, _pickets(open_=False), site=site)
    c = check(rules.run(sub, site, spec_for("city-lot-house", "fences")), "street fence")
    assert not c.outcome and c.score < PASS and "solid" in c.detail, c.detail
    els = _pickets(open_=False)
    els[1]["mesh"] = box(0, 0.05, 1.0, 9.0, 0.08, 1.45)          # 26% of the run open above 1 m
    sub = write_submission(tmp_path / "part", els, site=site)
    c = check(rules.run(sub, site, spec_for("city-lot-house", "fences")), "street fence")
    assert c.outcome == NV, c.detail


def test_street_fence_too_high_fails_and_none_is_not_applicable(tmp_path):
    site = _city()
    sub = write_submission(tmp_path, _pickets(h=1.7), site=site)
    c = check(rules.run(sub, site, spec_for("city-lot-house", "fences")), "street fence")
    assert not c.outcome and c.score < PASS, c.detail
    sub = write_submission(tmp_path / "none", _house(), site=site)
    c = check(rules.run(sub, site, spec_for("city-lot-house", "fences")), "street fence")
    assert c.outcome == NA, c.detail


def test_ground_floor_level_without_polygons_uses_the_floor_plate(tmp_path):
    site = _city()
    els = _house() + [{"id": "F1", "type": "other", "material": "concrete", "mesh": box(0.2, 3.7, 0.15, 12.0, 17.05, 0.45)}]
    spaces = [{"id": "S1", "type": "living", "level": "L0"}]                 # no polygon
    levels = [{"id": "L0", "name": "Ground", "elevation": 0.45, "floor_to_floor": 3.0}]
    sub = write_submission(tmp_path, els, spaces, levels=levels, site=site)
    c = check(rules.run(sub, site, spec_for("city-lot-house", "ground_floor_level")), "ground floor level")
    assert c.score >= PASS and not c.outcome, c.detail
    sub = write_submission(tmp_path / "bare", _house(), spaces, levels=levels, site=site)
    c = check(rules.run(sub, site, spec_for("city-lot-house", "ground_floor_level")), "ground floor level")
    assert c.outcome == NV, c.detail


def test_ground_floor_level_accepts_a_floor_typed_other(tmp_path):
    site = _city()
    els = _house() + [{"id": "F1", "type": "other", "material": "concrete", "mesh": box(0.2, 3.7, 0.15, 12.0, 17.05, 0.45)}]
    spaces = [{"id": "S1", "type": "living", "level": "L0", "polygon": [[0.2, 3.7], [12.0, 3.7], [12.0, 17.05], [0.2, 17.05]]}]
    levels = [{"id": "L0", "name": "Ground", "elevation": 0.45, "floor_to_floor": 3.0}]
    sub = write_submission(tmp_path, els, spaces, levels=levels, site=site)
    c = check(rules.run(sub, site, spec_for("city-lot-house", "ground_floor_level")), "ground floor level")
    assert c.score >= PASS and not c.outcome, c.detail


def test_klb_without_polygons_uses_the_storey_bound_or_is_not_verified(tmp_path):
    site = _city()
    spaces = [{"id": "S1", "type": "living", "level": "L0"}, {"id": "S2", "type": "bedroom", "level": "L1"}]
    levels = [{"id": "L0", "name": "Ground", "elevation": 0.45, "floor_to_floor": 3.2},
              {"id": "L1", "name": "Upper", "elevation": 3.65, "floor_to_floor": 3.2}]
    sub = write_submission(tmp_path, _house(), spaces, levels=levels, site=site)
    c = check(rules.run(sub, site, spec_for("city-lot-house", "klb")), "KLB")
    assert c.score >= PASS and not c.outcome and "upper bound" in c.detail, c.detail
    levels += [{"id": f"L{i}", "name": f"L{i}", "elevation": 3.65 + 3.2 * (i - 1), "floor_to_floor": 3.2}
               for i in (2, 3)]
    sub = write_submission(tmp_path / "four", _house(), spaces, levels=levels, site=site)
    c = check(rules.run(sub, site, spec_for("city-lot-house", "klb")), "KLB")
    assert c.outcome == NV, c.detail


def _tank(mesh, **meta):
    return {"id": "TANK1", "type": "fixture", "material": "steel", "what": "water tank", "mesh": mesh, **meta}


def _shell(r=0.75, h=1.2, t=0.01, z0=7.25):
    import trimesh
    outer = trimesh.creation.cylinder(radius=r, height=h, sections=64)
    inner = trimesh.creation.cylinder(radius=r - t, height=h - 2 * t, sections=64)
    inner.invert()
    m = trimesh.util.concatenate([outer, inner])
    m.apply_translation([6, 10, z0 + h / 2])
    return m


def _solid(vol, z0=7.25):
    s = (vol / 1.2) ** 0.5
    return box(6, 10, z0, 6 + s, 10 + s, z0 + 1.2)


@pytest.mark.parametrize("mesh,meta,want", [
    (_shell(), {"capacity_l": 2000}, "PASS"),            # hollow shell: hull less shell, not the shell's volume
    (_solid(1.985), {"capacity_l": 2000}, "PASS"),       # 0.75% short: tessellation
    (_solid(2.05), {}, "PASS"),                          # no capacity_l: the solid's volume
    (_solid(1.99), {}, NV),                              # within 2% below, nothing declared
    (_solid(1.5), {"capacity_l": 2000}, "FAIL"),         # the model cannot hold the declaration
])
def test_water_tank_capacity(tmp_path, mesh, meta, want):
    site = _city()
    sub = write_submission(tmp_path, _house() + [_tank(mesh, **meta)], site=site)
    c = check(rules.run(sub, site, spec_for("city-lot-house", "water_tank")), "2,000 l")
    if want == "PASS":
        assert c.score >= PASS and not c.outcome, c.detail
    elif want == NV:
        assert c.outcome == NV, c.detail
    else:
        assert not c.outcome and c.score < PASS, c.detail


def test_infiltration_well_without_declared_capacity_counts_its_volume(tmp_path):
    site = _city()
    els = _house() + [{"id": "W1", "type": "fixture", "material": "concrete", "what": "infiltration well",
                       "mesh": box(1, 19, -3.0, 4, 23, 0.1)}]
    sub = write_submission(tmp_path, els, site=site)
    c = check(rules.run(sub, site, spec_for("city-lot-house", "infiltration")), "infiltration")
    assert c.value == pytest.approx(3 * 4 * 3.1, rel=1e-3), c.detail


def test_roof_exactly_two_percent_and_oblique_plane_pass(tmp_path):
    import trimesh
    site = make_site(160, 160)
    m = sloped_slab(70, 70, 80, 80, 3.0, 0.3, slope_x=-0.02)
    m.vertices[:, 2] += 1e-7 * np.sin(m.vertices[:, 0])         # float noise as in a glb
    a = sloped_slab(70, 70, 80, 80, 3.0, 0.3, slope_x=0.0)
    v = a.vertices.copy()                                        # 2.05% falling at 22.5 deg between grid axes
    s = 0.0205
    v[:, 2] -= s * (np.cos(np.radians(22.5)) * (v[:, 0] - 70) + np.sin(np.radians(22.5)) * (v[:, 1] - 70))
    m2 = trimesh.Trimesh(v, a.faces, process=False)
    m2.apply_translation([20, 0, 0])
    sub = write_submission(tmp_path, [{"id": "R1", "type": "roof", "material": "concrete", "mesh": m},
                                      {"id": "R2", "type": "roof", "material": "concrete", "mesh": m2}], site=site)
    c = check(rules.run(sub, site, spec_for("meadow-villa", "roof_drainage")), "roof falls")
    assert c.score >= PASS, c.detail


def test_timber_deck_by_the_water_is_not_fill_or_paving(tmp_path):
    water = {"id": "stream", "kind": "water", "polygon": [[0, 30], [80, 30], [80, 34], [0, 34]]}
    site = make_site(80, 70, water=[water])
    els = [{"id": "Bathing_stage", "type": "slab", "material": "timber", "mesh": box(10, 28.5, 0.0, 14, 30, 0.18)}]
    sub = write_submission(tmp_path, els, site=site)
    c = check(rules.run(sub, site, spec_for("stream-retreat", "water_edge")), "no fill or paving")
    assert c.score >= PASS and "timber and steel decks" in c.detail, c.detail
    els[0]["material"] = "concrete"
    sub = write_submission(tmp_path / "concrete", els, site=site)
    c = check(rules.run(sub, site, spec_for("stream-retreat", "water_edge")), "no fill or paving")
    assert c.score < PASS, c.detail


def test_hemlocks_detail_states_the_crown_base_assumption(tmp_path):
    tree = {"id": "HM9", "x": 30.0, "y": 45.0, "trunk_d": 0.6, "crown_r": 5.0, "height": 24, "protected": True}
    site = make_site(80, 70, trees=[tree])
    sub = write_submission(tmp_path, [{"id": "F1", "type": "foundation", "material": "concrete",
                                       "mesh": box(40, 44, -1.0, 41.5, 46, 0.0)}], site=site)
    c = check(rules.run(sub, site, spec_for("stream-retreat", "trees")), "hemlocks")
    assert "can only let a part pass" in c.detail


def test_a_check_that_raises_is_not_verified(tmp_path, monkeypatch):
    site = _city()
    sub = write_submission(tmp_path, _house(), site=site)

    def boom(ctx, c):
        raise ValueError("synthetic")
    monkeypatch.setattr(rules, "CHECKS", [("footprint", boom), ("boundary_walls", boom)])
    checks = rules.run(sub, site, spec_for("city-lot-house", "footprint", "boundary_walls"))
    assert len(checks) == 3 and all(c.outcome == NV and c.passed is None for c in checks)
    assert all(c.detail.startswith("not verified: check raised ValueError") for c in checks)


# ---------------------------------------------------------------- envelope
def _env_box(layers, x0=70.0, y0=70.0, x1=78.0, y1=76.0, h=3.0):
    t = sum(ly["thickness"] for ly in layers)
    walls = [box(x0 - t, y0 - t, 0, x1 + t, y0, h), box(x0 - t, y1, 0, x1 + t, y1 + t, h),
             box(x0 - t, y0, 0, x0, y1, h), box(x1, y0, 0, x1 + t, y1, h)]
    return [{"id": f"W{i}", "type": "wall", "material": "masonry", "layers": layers, "mesh": m}
            for i, m in enumerate(walls)]


def test_wall_facing_an_unlabelled_enclosed_room_is_not_envelope(tmp_path):
    """A partition between a heated room and a closed room drawn without a polygon (a stair void)."""
    site = make_site(160, 160)
    els = _env_box(WITH_WOOL)
    els.append({"id": "P1", "type": "wall", "material": "masonry", "layers": NO_WOOL,
                "mesh": box(73.9, 70, 0, 74.13, 76, 3)})
    els.append({"id": "R1", "type": "roof", "material": "concrete", "mesh": box(69.6, 69.6, 3, 78.4, 76.4, 3.3),
                "layers": [{"material": "concrete", "thickness": 0.1}, {"material": "mineral_wool", "thickness": 0.2}]})
    spaces = [{"id": "S01", "type": "living", "level": "L0", "polygon": [[70, 70], [73.9, 70], [73.9, 76], [70, 76]]}]
    sub = write_submission(tmp_path, els, spaces, site=site)
    c = check(rules.run(sub, site, spec_for("meadow-villa", "envelope")), "envelope U: walls")
    assert c.score >= PASS, c.detail
    assert "P1" not in c.detail


def test_inner_leaf_behind_an_insulated_shell_is_one_assembly(tmp_path):
    site = make_site(160, 160)
    shell = [{"material": "render", "thickness": 0.015}, {"material": "mineral_wool", "thickness": 0.20},
             {"material": "render", "thickness": 0.015}]                  # U 0.163 alone
    els = _env_box(shell)
    leaf = [{"material": "masonry", "thickness": 0.10}]                   # U 3.1 alone
    els.append({"id": "LEAF", "type": "wall", "material": "masonry", "layers": leaf, "mesh": box(70.0, 70.0, 0, 70.1, 76, 3)})
    spaces = [{"id": "S01", "type": "living", "level": "L0", "polygon": [[70.1, 70], [78, 70], [78, 76], [70.1, 76]]}]
    sub = write_submission(tmp_path, els, spaces, site=site)
    c = check(rules.run(sub, site, spec_for("meadow-villa", "envelope")), "envelope U: walls")
    assert c.score >= PASS, c.detail


def test_l_shaped_wall_thickness_from_the_ray_probe(tmp_path):
    import trimesh
    site = make_site(160, 160)
    m = trimesh.util.concatenate([box(69.6, 69.6, 0, 78.4, 70.0, 3), box(69.6, 70.0, 0, 70.0, 76.4, 3)])
    m = m.union(box(69.6, 69.6, 0, 70.0, 70.0, 3)) if hasattr(m, "union") else m
    layers = [{"material": "render", "thickness": 0.015}, {"material": "masonry", "thickness": 0.20},
              {"material": "mineral_wool", "thickness": 0.17}, {"material": "render", "thickness": 0.015}]
    els = [{"id": "WL", "type": "wall", "material": "masonry", "layers": layers, "mesh": m}]
    els += [{"id": "WN", "type": "wall", "material": "masonry", "layers": layers, "mesh": box(69.6, 76.0, 0, 78.4, 76.4, 3)},
            {"id": "WE", "type": "wall", "material": "masonry", "layers": layers, "mesh": box(78.0, 70.0, 0, 78.4, 76.0, 3)}]
    spaces = [{"id": "S01", "type": "living", "level": "L0", "polygon": [[70, 70], [78, 70], [78, 76], [70, 76]]}]
    sub = write_submission(tmp_path, els, spaces, site=site)
    c = check(rules.run(sub, site, spec_for("meadow-villa", "envelope")), "envelope U: walls")
    assert c.score >= PASS and "not trusted" not in c.detail, c.detail


def test_wall_frame_round_a_wide_opening_measures_its_full_thickness(tmp_path):
    """Piers 0.25 m wide in a 0.40 m wall: the probe across the jambs must not stand for the wall's thickness."""
    import trimesh
    from shapely.geometry import Polygon
    site = make_site(160, 160)
    frame = Polygon([(0, 0), (3.0, 0), (3.0, 3.0), (0, 3.0)], [[(0.25, 0.25), (2.75, 0.25), (2.75, 2.6), (0.25, 2.6)]])
    m = trimesh.creation.extrude_polygon(frame, 0.4)              # local (along, up, through)
    u, v, w = m.vertices.T.copy()
    m.vertices = np.column_stack([72.0 + u, 70.0 - w, v])          # a rotation: normals stay outward
    layers = [{"material": "render", "thickness": 0.015}, {"material": "masonry", "thickness": 0.20},
              {"material": "mineral_wool", "thickness": 0.17}, {"material": "render", "thickness": 0.015}]
    walls = [m, box(69.6, 69.6, 0, 72.0, 70.0, 3), box(75.0, 69.6, 0, 78.4, 70.0, 3), box(69.6, 76.0, 0, 78.4, 76.4, 3),
             box(78.0, 70.0, 0, 78.4, 76.0, 3), box(69.6, 70.0, 0, 70.0, 76.0, 3)]
    els = [{"id": f"W{i}", "type": "wall", "material": "masonry", "layers": layers, "mesh": wm} for i, wm in enumerate(walls)]
    spaces = [{"id": "S01", "type": "living", "level": "L0", "polygon": [[70, 70], [78, 70], [78, 76], [70, 76]]}]
    sub = write_submission(tmp_path, els, spaces, site=site)
    ctx = rules._Ctx(sub, site, {})
    assert abs(rules._thickness(ctx, sub.elements["W0"]) - 0.4) < 1e-3
    c = check(rules.run(sub, site, spec_for("meadow-villa", "envelope")), "envelope U: walls")
    assert c.score >= PASS and "not trusted" not in c.detail, c.detail


def test_slab_strip_under_an_upper_wall_is_not_a_roof(tmp_path):
    site = make_site(160, 160)
    good_roof = [{"material": "concrete", "thickness": 0.2}, {"material": "mineral_wool", "thickness": 0.25}]
    els = _env_box(WITH_WOOL, h=3.0)
    els.append({"id": "SL1", "type": "slab", "material": "concrete", "layers": [{"material": "concrete", "thickness": 0.3}],
                "mesh": box(69.61, 69.61, 3.0, 78.39, 76.39, 3.3)})
    up = _env_box(WITH_WOOL, x0=70.3, y0=70.0, x1=78.0, y1=76.0)          # the upper storey stops 0.3 m short in the west
    for e in up:
        e["id"] = "U" + e["id"]
        e["mesh"].apply_translation([0, 0, 3.3])
    els += up
    els.append({"id": "R2", "type": "roof", "material": "concrete", "layers": good_roof,
                "mesh": box(69.9, 69.6, 6.3, 78.4, 76.4, 6.75)})
    levels = [{"id": "L0", "name": "Ground", "elevation": 0.0, "floor_to_floor": 3.3},
              {"id": "L1", "name": "Upper", "elevation": 3.3, "floor_to_floor": 3.0}]
    spaces = [{"id": "S0", "type": "living", "level": "L0", "polygon": [[70, 70], [78, 70], [78, 76], [70, 76]]},
              {"id": "S1", "type": "bedroom", "level": "L1", "polygon": [[70.3, 70], [78, 70], [78, 76], [70.3, 76]]}]
    sub = write_submission(tmp_path, els, spaces, levels=levels, site=site)
    c = check(rules.run(sub, site, spec_for("meadow-villa", "envelope")), "envelope U: roofs")
    assert c.score >= PASS and "SL1" not in c.detail, c.detail


def test_envelope_outcomes_without_glazing_or_polygons(tmp_path):
    site = make_site(160, 160)
    els = _env_box(WITH_WOOL)
    spaces = [{"id": "S01", "type": "living", "level": "L0", "polygon": [[70, 70], [78, 70], [78, 76], [70, 76]]}]
    sub = write_submission(tmp_path, els, spaces, site=site)
    by = {c.name: c for c in rules.run(sub, site, spec_for("meadow-villa", "envelope"))}
    assert by["envelope U: windows (B)"].outcome == NA
    assert by["envelope U: roofs (B)"].outcome == NA
    els.append({"id": "G1", "type": "glazing", "material": "glass", "glass": "double", "mesh": box(72, 72, 2.0, 74, 74, 2.02)})
    sub = write_submission(tmp_path / "flat", els, [dict(spaces[0], polygon=None)], site=site)
    by = {c.name: c for c in rules.run(sub, site, spec_for("meadow-villa", "envelope"))}
    assert all(c.outcome == NV for n, c in by.items() if n != "envelope U: roofs (B)"), [(c.name, c.detail) for c in by.values()]
    # no glazing, but the walls are typed 'other': the windows may be among them too, so not verified
    others = [dict(e, type="other") for e in _env_box(WITH_WOOL)]
    sub = write_submission(tmp_path / "other", others, spaces, site=site)
    by = {c.name: c for c in rules.run(sub, site, spec_for("meadow-villa", "envelope"))}
    assert by["envelope U: windows (B)"].outcome == NV and "typed 'other'" in by["envelope U: windows (B)"].detail


def test_envelope_u_printed_to_three_decimals(tmp_path):
    site = make_site(160, 160)
    lay = [{"material": "render", "thickness": 0.015}, {"material": "masonry", "thickness": 0.20},
           {"material": "mineral_wool", "thickness": 0.155}, {"material": "render", "thickness": 0.015}]
    spaces = [{"id": "S01", "type": "living", "level": "L0", "polygon": [[70, 70], [78, 70], [78, 76], [70, 76]]}]
    sub = write_submission(tmp_path, _env_box(lay), spaces, site=site)
    c = check(rules.run(sub, site, spec_for("meadow-villa", "envelope")), "envelope U: walls")
    assert c.score < PASS and "U=0.203" in c.detail, c.detail


def test_opening_keeps_the_area_of_an_overlay_with_slivers():
    from shapely.geometry import GeometryCollection, LineString, box as sbox
    g = GeometryCollection([sbox(0, 0, 4, 4), sbox(5, 0, 5.4, 4), LineString([(7, 0), (8, 0)])])   # a 0.4 m strip goes
    o = rules._opening(g, 0.3)
    assert abs(o.area - 16.0) < 0.05 and o.geom_type in ("Polygon", "MultiPolygon")


def test_u_just_over_the_limit_is_printed_with_a_fourth_decimal():
    assert rules._u_txt(0.2004, 0.2) == "0.2004"
    assert rules._u_txt(0.203, 0.2) == "0.203" and rules._u_txt(0.19, 0.2) == "0.190"


def test_within_the_lot_names_the_elements_outside(tmp_path):
    site = _city()
    els = [{"id": "HOUSE", "type": "wall", "material": "masonry", "mesh": box(1, 4, 0.15, 11, 20, 6)},
           {"id": "SHED", "type": "wall", "material": "masonry", "mesh": box(11.0, 21, 0.15, 13.0, 23, 2.5)}]
    sub = write_submission(tmp_path, els, site=site)
    c = check(rules.run(sub, site, spec_for("city-lot-house", "within")), "within the lot")
    assert c.score < PASS and "SHED (wall)" in c.detail and "up to 0.80 m beyond" in c.detail, c.detail


def test_cross_walls_abutting_a_thin_outer_wall_are_not_envelope(tmp_path):
    """Three inner cross walls in one element run into a 0.30 m outer wall: the 0.35 m probe ring round their ends
    reaches through that wall, but what lies beyond another wall is not next to them."""
    import trimesh
    site = make_site(160, 160)
    lay = [{"material": "render", "thickness": 0.015}, {"material": "masonry", "thickness": 0.07},
           {"material": "mineral_wool", "thickness": 0.20}, {"material": "render", "thickness": 0.015}]
    outer = [box(69.7, 69.7, 0, 78.3, 70.0, 3), box(69.7, 76.0, 0, 78.3, 76.3, 3),
             box(69.7, 70.0, 0, 70.0, 76.0, 3), box(78.0, 70.0, 0, 78.3, 76.0, 3)]
    els = [{"id": f"EXT{i}", "type": "wall", "material": "masonry", "layers": lay, "mesh": m} for i, m in enumerate(outer)]
    cross = trimesh.util.concatenate([box(x, 70.0, 0, x + 0.15, 76.0, 3) for x in (72.0, 74.0, 76.0)])
    els.append({"id": "INT", "type": "wall", "material": "masonry", "mesh": cross})
    spaces = [{"id": "S01", "type": "living", "level": "L0", "polygon": [[70, 70], [78, 70], [78, 76], [70, 76]]}]
    sub = write_submission(tmp_path, els, spaces, site=site)
    c = check(rules.run(sub, site, spec_for("meadow-villa", "envelope")), "envelope U: walls")
    assert c.score >= PASS and "INT" not in c.detail.split("Failing")[-1], c.detail


def _two_storeys(tmp_path, extra, l1_poly):
    site = make_site(160, 160)
    good_roof = [{"material": "concrete", "thickness": 0.2}, {"material": "mineral_wool", "thickness": 0.25}]
    els = _env_box(WITH_WOOL, h=3.0)
    up = _env_box(WITH_WOOL)
    for e in up:
        e["id"] = "U" + e["id"]
        e["mesh"].apply_translation([0, 0, 3.3])
    els += up + extra
    els.append({"id": "R2", "type": "roof", "material": "concrete", "layers": good_roof,
                "mesh": box(69.6, 69.6, 6.3, 78.4, 76.4, 6.75)})
    levels = [{"id": "L0", "name": "Ground", "elevation": 0.0, "floor_to_floor": 3.3},
              {"id": "L1", "name": "Upper", "elevation": 3.3, "floor_to_floor": 3.0}]
    spaces = [{"id": "S0", "type": "living", "level": "L0", "polygon": [[70, 70], [78, 70], [78, 76], [70, 76]]},
              {"id": "S1", "type": "bedroom", "level": "L1", "polygon": l1_poly}]
    return site, write_submission(tmp_path, els, spaces, levels=levels, site=site)


def test_stair_landing_inside_the_house_is_not_a_roof(tmp_path):
    """The air above a half landing is tested at the height of the upper floor slab, where the walls of the two
    storeys leave a gap: the slab itself must stop the horizontal rays."""
    floor = [{"material": "concrete", "thickness": 0.3}]
    extra = [{"id": f"SL1{k}", "type": "slab", "material": "concrete", "layers": floor, "mesh": m} for k, m in enumerate([
        box(69.61, 73.0, 3.0, 78.39, 76.39, 3.3), box(72.0, 69.61, 3.0, 78.39, 73.0, 3.3),
        box(69.61, 69.61, 3.0, 70.0, 73.0, 3.3), box(70.0, 69.61, 3.0, 72.0, 70.0, 3.3)])]
    extra.append({"id": "LANDING", "type": "slab", "material": "concrete", "mesh": box(70.0, 70.0, 1.8, 72.0, 72.0, 1.95)})
    site, sub = _two_storeys(tmp_path, extra, [[72, 70], [78, 70], [78, 76], [70, 76], [70, 73], [72, 73]])
    c = check(rules.run(sub, site, spec_for("meadow-villa", "envelope")), "envelope U: roofs")
    assert c.score >= PASS and "LANDING" not in c.detail, c.detail


def test_ceiling_under_a_low_roof_void_is_not_a_roof(tmp_path):
    """A ceiling 0.6 m under the insulated roof, the void closed at its sides: the air is tested in the void."""
    floor = [{"material": "concrete", "thickness": 0.25}]
    site = make_site(160, 160)
    good_roof = [{"material": "concrete", "thickness": 0.2}, {"material": "mineral_wool", "thickness": 0.25}]
    els = _env_box(WITH_WOOL, h=3.6)
    els += [{"id": "CEIL", "type": "slab", "material": "concrete", "layers": floor, "mesh": box(70.0, 70.0, 2.75, 78.0, 76.0, 3.0)},
            {"id": "R1", "type": "roof", "material": "concrete", "layers": good_roof, "mesh": box(69.6, 69.6, 3.6, 78.4, 76.4, 4.05)}]
    spaces = [{"id": "S0", "type": "living", "level": "L0", "polygon": [[70, 70], [78, 70], [78, 76], [70, 76]]}]
    sub = write_submission(tmp_path, els, spaces, site=site)
    c = check(rules.run(sub, site, spec_for("meadow-villa", "envelope")), "envelope U: roofs")
    assert c.score >= PASS and "CEIL" not in c.detail, c.detail


def test_kdb_and_klb_on_flat_meshes_are_not_verified(tmp_path):
    """Walls modelled as zero-thickness planes project to nothing: a 2% footprint proves no pass."""
    site = _city()
    els = [{"id": f"WG{i}", "type": "wall", "material": "masonry", "mesh": m} for i, m in enumerate([
        box(0, 3.0, 0.15, 12.2, 3.0, 6.0), box(0, 23.0, 0.15, 12.2, 23.0, 6.0),
        box(0, 3.0, 0.15, 0, 23.0, 6.0), box(12.2, 3.0, 0.15, 12.2, 23.0, 6.0)])]
    els.append({"id": "ST01", "type": "stair", "material": "concrete", "mesh": box(5, 10, 0.15, 6, 13, 3.0)})
    levels = [{"id": "L0", "name": "Ground", "elevation": 0.15, "floor_to_floor": 3.0},
              {"id": "L1", "name": "Upper", "elevation": 3.15, "floor_to_floor": 3.0}]
    spaces = [{"id": "S01", "type": "living", "level": "L0", "polygon": None},
              {"id": "S02", "type": "bedroom", "level": "L1", "polygon": None}]
    sub = write_submission(tmp_path, els, spaces, levels=levels, site=site)
    out = rules.run(sub, site, spec_for("city-lot-house", "footprint", "klb"))
    kdb, klb = check(out, "KDB"), check(out, "KLB")
    assert kdb.outcome == NV and "flat or broken meshes" in kdb.detail, kdb.detail
    assert klb.outcome == NV, klb.detail


def test_round_factor_of_a_sixteen_sided_tank():
    import trimesh
    from types import SimpleNamespace
    m = trimesh.creation.cylinder(radius=0.6, height=1.8, sections=16)
    f = rules._round_factor(SimpleNamespace(mesh=m))
    assert abs(f * m.volume - math.pi * 0.36 * 1.8) < 1e-6
    assert rules._round_factor(SimpleNamespace(mesh=box(0, 0, 0, 1, 1, 1))) == 1.0
