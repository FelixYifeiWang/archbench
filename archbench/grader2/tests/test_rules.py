"""rules.py on synthetic submissions: height, coverage, boundary walls, front building line, roof drainage,
U-values and protected trees."""
from __future__ import annotations

import sys
from pathlib import Path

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
