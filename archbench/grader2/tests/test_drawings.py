"""The six Drawing metrics (rule revision 2026-12-11) on a one-room house drawn well and drawn badly."""
from __future__ import annotations

import re

import pytest

from archbench.grader2 import drawings
from archbench.grader2.model import load_submission
from archbench.grader2.tests._prog_helpers import Build, box, flat_site

# One room inside x 10..14, y 10..15; walls 0.2 thick, 2.8 high; the south wall split by a 0.9 m door at
# x 11.0..11.9; a window in the east wall at y 12..13.5; a kitchen counter; a roof overhanging 0.5 m.
WALLS = {"n": (9.8, 15.0, 14.2, 15.2), "w": (9.8, 10.0, 10.0, 15.0), "e": (14.0, 10.0, 14.2, 15.0),
         "s1": (9.8, 9.8, 11.0, 10.0), "s2": (11.9, 9.8, 14.2, 10.0)}
ROOF = (9.3, 9.3, 14.7, 15.7)
COUNTER = (12.8, 14.2, 13.8, 14.8)


def _model(tmp_path):
    b = Build()
    for k, (x0, y0, x1, y1) in WALLS.items():
        b.el("wall", box(x0, y0, 0.0, x1, y1, 2.8), id=f"W{k}", level="L0", material="masonry")
    b.el("door", box(11.0, 9.85, 0.0, 11.9, 9.95, 2.1), id="D1", level="L0")
    b.el("glazing", box(14.05, 12.0, 0.9, 14.15, 13.5, 2.1), id="G1", level="L0", openable=0.5)
    b.el("fixture", box(*COUNTER[:2], 0.0, *COUNTER[2:], 0.9), id="FX1", level="L0")
    b.el("slab", box(9.8, 9.8, -0.2, 14.2, 15.2, 0.0), id="SL1", level="L0")
    b.el("roof", box(ROOF[0], ROOF[1], 2.8, ROOF[2], ROOF[3], 3.0), id="RF1", level="L0")
    b.el("foundation", box(9.6, 9.6, -0.8, 14.4, 15.4, -0.2), id="FD1", level="L0")
    b.space("S1", "living", [(10, 10), (14, 10), (14, 15), (10, 15)])
    out = b.write(tmp_path / "out")
    return out


def _rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]


def _plan(out, *, wall_lw=50, other_lw=13, same_style=False, offset=0.0, drop=(), door="swing", hatch=False,
          texts=(), label_h=0.25):
    import ezdxf

    doc = ezdxf.new()
    doc.header["$INSUNITS"] = 6
    msp = doc.modelspace()
    lw_w, lw_o = (25, 25) if same_style else (wall_lw, other_lw)
    for k, (x0, y0, x1, y1) in WALLS.items():
        if k in drop:
            continue
        msp.add_lwpolyline(_rect(x0 + offset, y0 + offset, x1 + offset, y1 + offset),
                           dxfattribs={"layer": "A-WALL", "lineweight": lw_w})
        if hatch:
            h = msp.add_hatch(dxfattribs={"layer": "A-WALL"})
            h.paths.add_polyline_path(_rect(x0, y0, x1, y1)[:-1], is_closed=True)
    if door == "swing":
        msp.add_arc((11.0, 10.0), 0.9, 0, 90, dxfattribs={"layer": "A-DOOR", "lineweight": lw_o})
        msp.add_line((11.0, 10.0), (11.0, 10.9), dxfattribs={"layer": "A-DOOR", "lineweight": lw_o})
    elif door == "leaf":
        msp.add_line((11.0, 9.9), (11.9, 9.9), dxfattribs={"layer": "A-DOOR", "lineweight": lw_o})
    for x in (14.08, 14.12):
        msp.add_line((x, 12.0), (x, 13.5), dxfattribs={"layer": "A-GLAZ", "lineweight": lw_o, "color": 4})
    msp.add_lwpolyline(_rect(*COUNTER), dxfattribs={"layer": "A-FIXT", "lineweight": lw_o})
    doc.linetypes.add("DASHED", pattern=[0.5, 0.25, -0.25])
    msp.add_lwpolyline(_rect(*ROOF), dxfattribs={"layer": "A-OVER", "lineweight": lw_o,
                                                  "linetype": "CONTINUOUS" if same_style else "DASHED"})
    msp.add_lwpolyline(_rect(10, 10, 14, 15), close=True, dxfattribs={"layer": "A-ROOM"})
    msp.add_text("S1", dxfattribs={"layer": "A-ROOM", "insert": (11.5, 12.5), "height": label_h})
    for t, x, y, h in texts:
        msp.add_text(t, dxfattribs={"layer": "A-ANNO", "insert": (x, y), "height": h})
    doc.saveas(out / "plans" / "L0.dxf")


def _section(out, name, kind="true", shift=9.0):
    """A cut along y = 12.5 drawn with x = site x - shift, or lines that only span the right heights."""
    import ezdxf

    doc = ezdxf.new()
    doc.header["$INSUNITS"] = 6
    msp = doc.modelspace()
    if kind == "true":
        for (x0, z0, x1, z1) in ((9.8, 0.0, 10.0, 2.8), (14.0, 0.0, 14.2, 2.8), (9.8, -0.2, 14.2, 0.0),
                                 (ROOF[0], 2.8, ROOF[2], 3.0), (9.6, -0.8, 14.4, -0.2)):
            msp.add_lwpolyline(_rect(x0 - shift, z0, x1 - shift, z1), dxfattribs={"layer": "A-SECT"})
        msp.add_line((6.0 - shift, 0.0), (18.0 - shift, 0.0), dxfattribs={"layer": "A-SITE"})
    else:
        pts = [(0.0 + 0.3 * i, -0.8 if i % 2 else 3.0) for i in range(19)]
        msp.add_lwpolyline(pts, dxfattribs={"layer": "A-SECT"})
    (out / "sections").mkdir(exist_ok=True)
    doc.saveas(out / "sections" / f"{name}.dxf")


def _grade(out, site):
    sub = load_submission(out, site)
    return {c.name: c for c in drawings.run(sub, site, {})}


@pytest.fixture()
def site():
    return flat_site(30.0, 30.0)


@pytest.fixture()
def good(tmp_path, site):
    out = _model(tmp_path)
    _plan(out, texts=[("+0.00", 12.0, 11.0, 0.25), ("SCALE 1:100", 10.0, 8.0, 0.25), ("A", 9.0, 12.5, 0.3)])
    _section(out, "A_y12.5")
    _section(out, "B")
    return out


def test_six_checks_named_and_weighted(good, site):
    got = drawings.run(load_submission(good, site), site, {})
    assert [c.name for c in got] == list(drawings.NAMES)
    assert sum(c.weight for c in got) == pytest.approx(1.0)
    assert {c.group for c in got} == {"drawings"} and {c.severity for c in got} == {"drawings"}
    assert all(0.0 <= c.score <= 1.0 for c in got)
    assert all("check failed" not in c.detail for c in got)


def test_a_correct_plan_is_complete_and_faithful(good, site):
    g = _grade(good, site)
    assert g["Spatial information completeness"].score >= 0.9
    assert g["Geometric fidelity"].score >= 0.85


def test_a_missing_wall_lowers_completeness_and_fidelity(tmp_path, site, good):
    ok = _grade(good, site)
    _plan(good, drop=("n",))
    bad = _grade(good, site)
    assert bad["Spatial information completeness"].score < ok["Spatial information completeness"].score - 0.03
    assert bad["Geometric fidelity"].score < ok["Geometric fidelity"].score - 0.05


def test_walls_drawn_ten_centimetres_off_lose_fidelity(site, good):
    ok = _grade(good, site)["Geometric fidelity"].score
    _plan(good, offset=0.10)
    assert _grade(good, site)["Geometric fidelity"].score < ok - 0.3


def test_one_line_style_for_everything_tells_nothing_apart(site, good):
    _plan(good, same_style=True)
    assert _grade(good, site)["Cut and projection semantics"].score <= 0.1


def test_heavy_cut_light_beyond_dashed_overhead_tells_states_apart(site, good):
    assert _grade(good, site)["Cut and projection semantics"].score >= 0.85


def test_a_poched_cut_counts_even_with_one_line_weight(site, good):
    _plan(good, same_style=True, hatch=True)
    s = _grade(good, site)["Cut and projection semantics"]
    assert "fill over" in s.detail
    assert s.score >= 0.3            # cut told apart by its fill; beyond and overhead still share one style


def test_door_swing_scores_full_a_bare_leaf_half(site, good):
    full = _grade(good, site)["Architectural symbol correctness"]
    assert re.search(r"doors 100%", full.detail)
    _plan(good, door="leaf")
    half = _grade(good, site)["Architectural symbol correctness"]
    assert re.search(r"doors 50%", half.detail)
    assert half.score < full.score
    _plan(good, door=None)
    none = _grade(good, site)["Architectural symbol correctness"]
    assert re.search(r"doors 0%", none.detail)


def test_tiny_and_overlapping_text_lowers_legibility(site, good):
    ok = _grade(good, site)["Annotation and legibility"].score
    _plan(good, label_h=0.08, texts=[("+0.00", 12.0, 11.0, 0.08), ("SCALE 1:100", 10.0, 8.0, 0.08),
                                     ("A", 9.0, 12.5, 0.08)] + [(f"note {i}", 12.0, 13.0, 0.08) for i in range(6)])
    bad = _grade(good, site)["Annotation and legibility"]
    assert bad.score < ok - 0.1
    assert "overlap another" in bad.detail and "plotted output NOT_VERIFIED" in bad.detail


def test_missing_annotations_cost_points(site, good):
    ok = _grade(good, site)["Annotation and legibility"].score
    _plan(good)                       # no level mark, no scale, no section reference
    assert _grade(good, site)["Annotation and legibility"].score < ok - 0.1


def test_a_section_matching_a_real_cut_beats_one_that_only_spans_the_heights(tmp_path, site):
    out = _model(tmp_path)
    _plan(out)
    _section(out, "A")
    _section(out, "B")
    real = _grade(out, site)["Cross-view consistency"]
    assert "inferred by best fit" in real.detail
    for n in ("A", "B"):
        _section(out, n, kind="zigzag")
    fake = _grade(out, site)["Cross-view consistency"]
    assert fake.score < real.score - 0.1


def test_a_declared_cut_far_from_the_drawing_gets_no_credit(tmp_path, site):
    out = _model(tmp_path)
    _plan(out)
    _section(out, "A_y12.5")
    _section(out, "B_y13")
    ok = _grade(out, site)["Cross-view consistency"]
    assert "declared y = 12.5" in ok.detail
    (out / "sections" / "B_y13.dxf").rename(out / "sections" / "B_y40.dxf")
    wrong = _grade(out, site)["Cross-view consistency"]
    assert wrong.score < ok.score


def test_no_plan_scores_zero_on_plan_metrics(tmp_path, site):
    out = _model(tmp_path)
    (out / "plans" / "L0.dxf").unlink()
    g = _grade(out, site)
    for n in ("Spatial information completeness", "Cut and projection semantics", "Geometric fidelity",
              "Architectural symbol correctness"):
        assert g[n].score == 0.0, n


def test_a_metric_that_fails_scores_zero_and_says_so(site, good, monkeypatch):
    def boom(ctx):
        raise RuntimeError("boom")

    monkeypatch.setattr(drawings, "METRICS", (boom,) + drawings.METRICS[1:])
    g = _grade(good, site)
    assert g["Spatial information completeness"].score == 0.0
    assert "check failed: RuntimeError: boom" in g["Spatial information completeness"].detail
    assert g["Geometric fidelity"].score > 0.5
