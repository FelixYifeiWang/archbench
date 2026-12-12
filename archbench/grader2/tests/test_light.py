"""Tests for grader2/light.py on small synthetic houses (run on the host: embree is needed)."""
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _light_house import RoomBox, StubSite, Win, big_house, build_house  # noqa: E402

from archbench.grader2 import light  # noqa: E402
from archbench.grader2.model import load_submission  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]


def grade(out, rooms, checks, site=None, **kw):
    site = site or StubSite()
    sub = load_submission(build_house(out, rooms, **kw), site)
    res = light.run(sub, site, {"light": {"checks": {k: dict(v, title=k) for k, v in checks.items()}}})
    return {c.name: c for c in res}


def room(typ="living", wins=(), **kw):
    return [RoomBox("S01", typ, 20.0, 20.0, 25.0, 24.0, windows=list(wins), **kw)]


SOUTH_1_5 = Win("S", 1.25, 3.75, 0.9, 2.5)       # 2.5 x 1.6 = 4.0 m2 = 1/5 of the 20 m2 floor


def test_roof_cover_with_and_without_roof(tmp_path):
    c = grade(tmp_path / "a", room(), {"roof_cover": {}})["roof_cover"]
    assert c.value == pytest.approx(1.0) and c.score == pytest.approx(1.0)
    c = grade(tmp_path / "b", room(), {"roof_cover": {}}, roof=False)["roof_cover"]
    assert c.value == pytest.approx(0.0) and c.score == pytest.approx(0.0)


def test_low_ceiling_fails_the_2_5_m_rule(tmp_path):
    rule = {"ceiling_height": {"rules": [{"types": ["living"], "min": 2.5}]}}
    assert grade(tmp_path / "a", room(h=2.3), rule)["ceiling_height"].score == pytest.approx(0.0)
    assert grade(tmp_path / "b", room(h=2.7), rule)["ceiling_height"].score == pytest.approx(1.0)


def test_window_of_a_fifth_passes_one_sixth_and_gives_plausible_daylight(tmp_path):
    checks = {"glazing_ratio": {"mode": "house", "target": 1 / 6, "types": ["living"]},
              "daylight": {"median_target": 1.5}}
    c = grade(tmp_path / "a", room(wins=[SOUTH_1_5]), checks)
    assert c["glazing_ratio"].value == pytest.approx(0.2, abs=0.01)
    assert c["glazing_ratio"].score == pytest.approx(1.0)
    assert 1.0 <= c["daylight"].value <= 5.0, c["daylight"].detail
    c = grade(tmp_path / "b", room(), checks)
    assert c["glazing_ratio"].value == pytest.approx(0.0)
    assert c["daylight"].value < 0.1


def test_south_window_gets_equinox_sun_north_window_does_not(tmp_path):
    chk = {"sun_living": {"types": ["living"], "day": 80, "min_altitude_deg": 11, "target_h": 1.5}}
    south = grade(tmp_path / "s", room(wins=[SOUTH_1_5]), chk, site=StubSite(48.9))["sun_living"]
    north = grade(tmp_path / "n", room(wins=[Win("N", 1.25, 3.75, 0.9, 2.5)]), chk, site=StubSite(48.9))["sun_living"]
    assert south.value >= 1.5 and south.score == pytest.approx(1.0), south.detail
    assert north.value < 0.1 and north.score < 0.1, north.detail


def test_neighbour_window_sees_a_bedroom_only_through_its_window(tmp_path):
    nb = [{"id": "nb", "windows": [{"id": "w", "center": [22.5, 32.0, 1.8], "width": 1.4, "height": 1.4,
                                    "normal": [0, -1, 0], "room": "bedroom"}]}]
    chk = {"privacy": {"types": ["bedroom"]}}
    blank = grade(tmp_path / "a", room("bedroom"), chk, site=StubSite(-6.9, neighbours=nb))["privacy"]
    assert blank.score == pytest.approx(1.0), blank.detail
    glazed = grade(tmp_path / "b", room("bedroom", [Win("N", 1.0, 4.0, 0.6, 2.4)]), chk,
                   site=StubSite(-6.9, neighbours=nb))["privacy"]
    assert glazed.score < 0.95, glazed.detail


def test_overhang_shelters_a_window_from_rain(tmp_path):
    win = [Win("S", 1.5, 3.5, 0.9, 2.1, openable=0.5)]
    chk = {"rain_shelter": {}}
    site = StubSite(-6.9)
    bare = grade(tmp_path / "a", room(wins=win), chk, site=site)["rain_shelter"]
    eave = grade(tmp_path / "b", room(wins=win), chk, site=site, overhang={"S": 1.5})["rain_shelter"]
    assert bare.score < 0.4, bare.detail
    assert eave.score > 0.8, eave.detail


def test_escape_window_size_and_sill(tmp_path):
    chk = {"escape_windows": {}}
    ok = grade(tmp_path / "a", room("bedroom", [Win("S", 1.0, 2.2, 0.6, 1.8)]), chk)["escape_windows"]
    high = grade(tmp_path / "b", room("bedroom", [Win("S", 1.0, 2.2, 1.4, 2.6)]), chk)["escape_windows"]
    assert ok.score == pytest.approx(1.0), ok.detail
    assert high.score < 0.6, high.detail


# A hall (west) and a 3.6 x 4 m room (east) with a door line across the 0.4 m gap between their walls.
DOOR = {"L0": [[(22.9, 22.0), (23.5, 22.0)]]}
SMALL = Win("N", 1.0, 1.6, 1.0, 1.6)       # 0.6 x 0.6 m on the north wall, half openable: too small to escape through


def _hall_and(typ, wins, extra=()):
    hall = RoomBox("H1", "hall", 20.0, 20.0, 23.0, 24.0, windows=[Win("W", 1.0, 2.0, 0.9, 2.1)])
    return [hall, RoomBox("S02", typ, 23.4, 20.0, 27.0, 24.0, windows=list(wins)), *extra]


def test_study_with_a_door_a_window_and_room_for_a_bed_is_a_sleeping_room(tmp_path):
    """A plan reviewer reads such a 'study' as a possible bedroom: the sleeping-room egress rule applies."""
    chk = {"escape_windows": {"potential_bedrooms": True}}
    esc = grade(tmp_path / "a", _hall_and("study", [SMALL]), chk, doors=DOOR)["escape_windows"]
    assert esc.score < 0.5 and "S02 (study, usable as a bedroom)" in esc.detail, esc.detail


def test_escape_text_names_the_rooms_that_fall_short_first(tmp_path):
    """The text is cut after six rooms, so a short one must never sit behind those that pass."""
    chk = {"escape_windows": {"types": ["hall"], "potential_bedrooms": True}}
    esc = grade(tmp_path / "a", _hall_and("study", [SMALL]), chk, doors=DOOR)["escape_windows"]
    assert esc.detail.index("S02") < esc.detail.index("H1"), esc.detail


def test_sleeping_room_rules_cover_labelled_bedrooms_unless_asked(tmp_path):
    esc = grade(tmp_path / "a", _hall_and("study", [SMALL]), {"escape_windows": {}}, doors=DOOR)["escape_windows"]
    assert esc.score == 1.0 and "no sleeping rooms" in esc.detail, esc.detail


@pytest.mark.parametrize("wins,doors", [([], DOOR), ([SMALL], {})])
def test_a_room_without_a_window_or_a_door_is_no_bedroom(tmp_path, wins, doors):
    chk = {"escape_windows": {"potential_bedrooms": True}}
    esc = grade(tmp_path / "a", _hall_and("study", wins), chk, doors=doors)["escape_windows"]
    assert esc.score == 1.0, esc.detail


def test_a_room_lit_only_by_a_rooflight_is_no_bedroom(tmp_path):
    import trimesh

    sky = trimesh.creation.box(extents=(1.6, 0.6, 0.04))
    sky.apply_translation((25.2, 22.0, 0.3 + 2.7 + 0.27))
    chk = {"escape_windows": {"potential_bedrooms": True}}
    esc = grade(tmp_path / "a", _hall_and("study", []), chk, doors=DOOR, roof=False,
                extras=[("SKY", "glazing", sky, {"glass": "double", "openable": 0.8})])["escape_windows"]
    assert esc.score == 1.0 and "no sleeping rooms" in esc.detail, esc.detail


def test_a_room_walked_through_to_reach_another_is_no_bedroom(tmp_path):
    inner = RoomBox("S03", "storage", 27.4, 20.0, 30.0, 24.0)
    doors = {"L0": DOOR["L0"] + [[(26.9, 22.0), (27.5, 22.0)]]}
    chk = {"escape_windows": {"potential_bedrooms": True}}
    esc = grade(tmp_path / "a", _hall_and("study", [SMALL], [inner]), chk, doors=doors)["escape_windows"]
    assert esc.score == 1.0, esc.detail


def test_room_labels_are_read_against_the_rooms(tmp_path):
    chk = {"room_labels": {"weight": 0}}
    study = grade(tmp_path / "a", _hall_and("study", [SMALL]), chk, doors=DOOR)["room_labels"]
    dark = grade(tmp_path / "b", _hall_and("bedroom", []), chk, doors=DOOR)["room_labels"]
    good = grade(tmp_path / "c", _hall_and("bedroom", [SMALL]), chk, doors=DOOR)["room_labels"]
    assert "S02 study can be used as a bedroom" in study.detail and study.value == 1, study.detail
    assert "S02 labelled bedroom: no window in a wall" in dark.detail and dark.value == 1, dark.detail
    assert good.value == 0 and good.score == 1.0, good.detail


def test_cross_ventilation_needs_two_sides(tmp_path):
    chk = {"cross_ventilation": {"types": ["living"]}}
    two = grade(tmp_path / "a", room(wins=[SOUTH_1_5, Win("N", 1.0, 2.0, 0.9, 2.1)]), chk)["cross_ventilation"]
    one = grade(tmp_path / "b", room(wins=[SOUTH_1_5]), chk)["cross_ventilation"]
    assert two.score == pytest.approx(1.0) and one.score == pytest.approx(0.5)


def test_missing_spec_section_gives_no_checks(tmp_path):
    sub = load_submission(build_house(tmp_path, room()), StubSite())
    assert light.run(sub, StubSite(), {}) == []


@pytest.mark.parametrize("task,origin,z0", [("meadow-villa", (60.0, 80.0), 0.4),
                                            ("stream-retreat", (28.0, 36.0), 0.5),
                                            ("city-lot-house", (1.2, 3.4), 0.45)])
def test_task_specs_run_on_a_400_m2_house(tmp_path, task, origin, z0):
    import yaml

    from archbench.grader2.site import Site

    tdir = ROOT / "tasks-v2" / task
    site = Site.load(tdir / "site.json")
    spec = yaml.safe_load((tdir / "spec" / "light.yaml").read_text())
    out = build_house(tmp_path, big_house(*origin), levels={"L0": z0, "L1": z0 + 3.2})
    sub = load_submission(out, site)
    t0 = time.time()
    res = light.run(sub, site, spec)
    dt = time.time() - t0
    print(f"\n{task}: light.run {dt:.1f} s, {len(res)} checks")
    for c in res:
        print(f"  {c.name:22s} {c.score:.2f}  {c.detail[:150]}")
    assert len(res) == len(spec["light"]["checks"])
    assert not [c.name for c in res if c.detail.startswith("check failed") or "check raised" in c.detail], \
        [c.detail for c in res]
    assert dt < 240


def test_exterior_door_opening_is_checked_for_rain(tmp_path):
    door = [Win("S", 2.0, 3.0, 0.0, 2.1, glazed=False)]
    site = StubSite(-6.9)
    plan = {"L0": [[(22.0, 19.9), (23.0, 19.9)]]}
    bare = grade(tmp_path / "a", room(wins=door), {"rain_shelter": {}}, site=site, doors=plan)["rain_shelter"]
    eave = grade(tmp_path / "b", room(wins=door), {"rain_shelter": {}}, site=site, overhang={"S": 2.0},
                 doors=plan)["rain_shelter"]
    assert "door of S01" in bare.detail and bare.score < 0.4, bare.detail
    assert eave.score > 0.8, eave.detail


def test_north_view_needs_north_glazing(tmp_path):
    site = StubSite(48.9, views=[{"id": "v", "from_bearing": 330, "to_bearing": 30, "distance_m": 10000}])
    chk = {"view": {"view_id": "v", "types": ["living"], "near_m": 200}}
    north = grade(tmp_path / "n", room(wins=[Win("N", 0.5, 4.5, 0.6, 2.4)]), chk, site=site)["view"]
    south = grade(tmp_path / "s", room(wins=[SOUTH_1_5]), chk, site=site)["view"]
    assert north.value > 0.3 and south.value == pytest.approx(0.0), (north.detail, south.detail)


def test_low_sill_upstairs_window_needs_a_guard(tmp_path):
    import trimesh

    r = [RoomBox("S02", "bedroom", 20.0, 20.0, 25.0, 24.0, level="L1", windows=[Win("S", 1.0, 4.0, 0.3, 2.4)])]
    lv = {"L0": 0.3, "L1": 3.5}
    rail = trimesh.creation.box(bounds=[[20.5, 19.68, 3.5], [24.5, 19.73, 4.55]])
    chk = {"low_sill_guards": {}}
    site = StubSite(48.9)
    none = grade(tmp_path / "a", r, chk, site=site, levels=lv)["low_sill_guards"]
    rail = grade(tmp_path / "b", r, chk, site=site, levels=lv, extras=[("GU1", "guard", rail, {})])["low_sill_guards"]
    assert none.score == pytest.approx(0.0), none.detail
    assert rail.score == pytest.approx(1.0), rail.detail


# ---------------------------------------------------------------- rule revision 2026-12-11: IRC R310.1 doors
DOOR_OUT = Win("S", 2.0, 2.9, 0.0, 2.1, glazed=False)      # a 0.9 m door hole in the south wall, floor to 2.1 m


def test_a_door_straight_out_to_the_yard_is_an_escape_opening(tmp_path):
    with_doors = {"escape_windows": {"doors": True}}
    esc = grade(tmp_path / "a", room("bedroom", [DOOR_OUT]), with_doors)["escape_windows"]
    assert esc.score == pytest.approx(1.0) and "door straight out" in esc.detail, esc.detail
    windows_only = grade(tmp_path / "b", room("bedroom", [DOOR_OUT]), {"escape_windows": {}})["escape_windows"]
    assert windows_only.score == pytest.approx(0.0), windows_only.detail


def test_a_door_high_above_the_ground_is_no_escape(tmp_path):
    esc = grade(tmp_path / "a", room("bedroom", [DOOR_OUT]), {"escape_windows": {"doors": True}},
                site=StubSite(ground=-3.0))["escape_windows"]
    assert esc.score == pytest.approx(0.0), esc.detail


# ---------------------------------------------------------------- false-failure fixes 2026-12-12
# A FAIL needs a verified shortfall; when the grader cannot be sure the outcome is NOT_VERIFIED (passed None).
def _box(lo, hi):
    import trimesh

    return trimesh.creation.box(bounds=[lo, hi])


def _nv(c):
    return c.outcome == light.NV and c.passed is None and c.detail.startswith("not verified: ")


def _fail(c):
    return c.passed is False and c.outcome != light.NV


HOUSE_GLAZING = {"glazing_ratio": {"mode": "house", "target": 1 / 6, "types": ["living"]}}


def test_glass_behind_louvres_crossing_it_is_counted_and_tested_for_rain(tmp_path):
    """A louvre screen 0.3 m in front of the window and slats running through the pane: louvres let light and air
    through, and every facet of an exterior pane counts."""
    fins = [("SCREEN", "other", _box([20.8, 19.47, 0.9], [24.2, 19.5, 3.1]), {})]
    fins += [(f"SLAT{k}", "other", _box([21.0, 19.5, z], [24.0, 19.95, z + 0.04]), {}) for k, z in enumerate((1.6, 2.0, 2.4))]
    c = grade(tmp_path / "a", room(wins=[SOUTH_1_5]), {**HOUSE_GLAZING, "rain_shelter": {}}, site=StubSite(-6.9),
              extras=fins)
    assert c["glazing_ratio"].value == pytest.approx(0.2, abs=0.01), c["glazing_ratio"].detail
    assert "G_S01_0" in c["rain_shelter"].detail, c["rain_shelter"].detail


def test_a_thick_glass_box_counts_its_pane_face_only(tmp_path):
    hole = Win("S", 1.25, 3.75, 0.9, 2.5, glazed=False)
    pane = ("GBOX", "glazing", _box([21.25, 19.6, 1.2], [23.75, 20.0, 2.8]), {"glass": "double", "openable": 0.5})
    c = grade(tmp_path / "a", room(wins=[hole]), HOUSE_GLAZING, extras=[pane])["glazing_ratio"]
    assert c.value == pytest.approx(0.2, abs=0.01), c.detail       # 2.5 x 1.6 m over 20 m2; edges not counted


def test_glass_on_an_uncut_wall_is_not_counted_and_the_room_is_not_verified(tmp_path):
    pane = ("GOUT", "glazing", _box([21.25, 19.73, 1.2], [23.75, 19.75, 2.8]), {"glass": "double", "openable": 0.5})
    c = grade(tmp_path / "a", room(), {"glazing_ratio": {"target": 0.1}}, extras=[pane])["glazing_ratio"]
    assert c.value == pytest.approx(0.0) and _nv(c) and "uncut wall" in c.detail, c.detail


def test_internal_glass_is_not_counted_and_the_room_fails(tmp_path):
    pane = ("GIN", "glazing", _box([21.0, 21.0, 0.5], [21.02, 23.0, 2.5]), {"glass": "double", "openable": 0.5})
    c = grade(tmp_path / "a", room(), {"glazing_ratio": {"target": 0.1}}, extras=[pane])["glazing_ratio"]
    assert c.value == pytest.approx(0.0) and _fail(c), c.detail


OPEN_E = Win("E", 0.0, 4.0, 0.0, 2.6, glazed=False)       # the whole east side open (a 0.1 m head left)
OPEN_W = Win("W", 0.0, 4.0, 0.0, 2.6, glazed=False)


def _open_pair(a_wins, b_wins, open_b=True):
    a = RoomBox("S01", "living", 20.0, 20.0, 25.0, 24.0, windows=[*a_wins, OPEN_E])
    b = RoomBox("S02", "dining", 25.1, 20.0, 29.7, 24.0, windows=[*b_wins, *([OPEN_W] if open_b else [])])
    return [a, b]


def test_a_room_open_to_its_neighbour_shares_its_glazing(tmp_path):
    """IRC R303.2: the dining room has no window of its own but is open to the living room."""
    chk = {"glazing_ratio": {"target": 0.1, "types": ["living", "dining"]}}
    open_ = grade(tmp_path / "a", _open_pair([SOUTH_1_5], []), chk)["glazing_ratio"]
    shut = grade(tmp_path / "b", _open_pair([SOUTH_1_5], [], open_b=False), chk)["glazing_ratio"]
    assert open_.score == pytest.approx(1.0) and "with the open room(s)" in open_.detail, open_.detail
    assert _fail(shut), shut.detail


def test_cross_ventilation_through_the_open_room_next_door(tmp_path):
    chk = {"cross_ventilation": {"types": ["living", "dining"]}}
    north = [Win("N", 1.0, 3.0, 0.9, 2.1)]
    open_ = grade(tmp_path / "a", _open_pair([SOUTH_1_5], north), chk)["cross_ventilation"]
    shut = grade(tmp_path / "b", _open_pair([SOUTH_1_5], north, open_b=False), chk)["cross_ventilation"]
    assert open_.score == pytest.approx(1.0), open_.detail
    assert _fail(shut), shut.detail


NB = [{"id": "nb", "windows": [{"id": "w", "center": [22.5, 32.0, 1.8], "width": 1.4, "height": 1.4,
                                "normal": [0, -1, 0], "room": "bedroom"}]}]
DOOR_N = Win("N", 2.0, 2.9, 0.0, 2.1, glazed=False)      # a door hole facing the neighbour


def test_privacy_doorway_is_shut_when_the_plan_draws_a_door(tmp_path):
    chk, site = {"privacy": {"types": ["bedroom"]}}, StubSite(-6.9, neighbours=NB)
    gap = grade(tmp_path / "a", room("bedroom", [DOOR_N]), chk, site=site)["privacy"]
    door = grade(tmp_path / "b", room("bedroom", [DOOR_N]), chk, site=site,
                 doors={"L0": [[(22.0, 24.1), (22.9, 24.1)]]})["privacy"]
    assert _fail(gap), gap.detail                                   # an open passage: seen
    assert door.score == pytest.approx(1.0) and "1 doorways" in door.detail, door.detail


def test_privacy_door_leaf_and_obscure_glass_block_the_view(tmp_path):
    chk, site = {"privacy": {"types": ["bedroom"]}}, StubSite(-6.9, neighbours=NB)
    leaf = ("D1", "door", _box([22.0, 24.08, 0.3], [22.9, 24.12, 2.4]), {})
    door = grade(tmp_path / "a", room("bedroom", [DOOR_N]), chk, site=site, extras=[leaf])["privacy"]
    frosted = grade(tmp_path / "b", room("bedroom", [Win("N", 1.0, 4.0, 0.6, 2.4, meta={"obscure": True})]), chk,
                    site=site)["privacy"]
    assert door.score == pytest.approx(1.0), door.detail
    assert frosted.score == pytest.approx(1.0) and "1 obscure panes" in frosted.detail, frosted.detail


CEIL = {"ceiling_height": {"rules": [{"types": ["living"], "min": 2.5}, {"types": ["storage"], "min": 2.2}],
                           "beam_min": 2.1}}


def test_ceiling_ignores_other_elements_below_it(tmp_path):
    shelf = ("SHELF", "other", _box([21.0, 21.0, 1.8], [22.0, 22.0, 1.9]), {})
    c = grade(tmp_path / "a", room(), CEIL, extras=[shelf])["ceiling_height"]
    assert c.score == pytest.approx(1.0) and c.passed is not False and c.outcome != light.NV, c.detail


def test_a_wall_downstand_across_the_room_keeps_the_beam_rule(tmp_path):
    low = ("DS1", "wall", _box([20.0, 21.75, 2.3], [25.0, 22.25, 3.0]), {})      # 2.0 m clear < 2.1 m
    high = ("DS1", "wall", _box([20.0, 21.75, 2.5], [25.0, 22.25, 3.0]), {})     # 2.2 m clear
    c1 = grade(tmp_path / "a", room(), CEIL, extras=[low])["ceiling_height"]
    c2 = grade(tmp_path / "b", room(), CEIL, extras=[high])["ceiling_height"]
    assert _fail(c1) and "beam or downstand DS1" in c1.detail, c1.detail
    assert c2.score == pytest.approx(1.0) and c2.outcome != light.NV, c2.detail


def _wall_with_door(head):
    import trimesh

    parts = [_box([20.0, 21.7, 0.3], [22.0, 22.3, 3.0]), _box([23.0, 21.7, 0.3], [25.0, 22.3, 3.0]),
             _box([22.0, 21.7, 0.3 + head], [23.0, 22.3, 3.0])]
    return ("IW", "wall", trimesh.util.concatenate(parts), {})


def test_an_opening_head_in_a_wall_is_held_to_door_headroom(tmp_path):
    ok = grade(tmp_path / "a", room(), CEIL, extras=[_wall_with_door(2.0)])["ceiling_height"]
    low = grade(tmp_path / "b", room(), CEIL, extras=[_wall_with_door(1.8)])["ceiling_height"]
    assert ok.score == pytest.approx(1.0) and ok.outcome != light.NV, ok.detail
    assert _fail(low) and "door head IW" in low.detail, low.detail


def test_ceiling_of_an_unroofed_room_is_not_verified(tmp_path):
    c = grade(tmp_path / "a", room(), CEIL, roof=False)["ceiling_height"]
    assert _nv(c) and "open to the sky" in c.detail, c.detail


def test_a_stair_in_a_room_is_skipped_but_a_cupboard_under_it_is_measured(tmp_path):
    flight = ("ST1", "stair", _box([19.9, 19.9, 1.8], [21.4, 24.1, 2.0]), {})       # 1.5 m above the floor
    living = grade(tmp_path / "a", room(), CEIL, extras=[flight])["ceiling_height"]
    cup = [RoomBox("S05", "storage", 20.0, 20.0, 21.3, 24.0)]
    under = grade(tmp_path / "b", cup, CEIL, extras=[flight])["ceiling_height"]
    assert living.score == pytest.approx(1.0) and living.outcome != light.NV, living.detail
    assert _fail(under) and "ST1" in under.detail, under.detail


def test_ceiling_height_is_measured_from_the_floor_drawn(tmp_path):
    raised = ("RF", "slab", _box([20.0, 20.0, 0.3], [25.0, 24.0, 0.6]), {})        # 0.3 m raised floor: 2.4 m clear
    c = grade(tmp_path / "a", room(), CEIL, extras=[raised])["ceiling_height"]
    assert _fail(c), c.detail


def test_ceiling_with_no_floor_drawn_is_not_failed(tmp_path):
    rule = {"ceiling_height": {"rules": [{"types": ["living"], "min": 2.8}]}}       # 2.7 m from the level
    c = grade(tmp_path / "a", room(), rule, floor=False, site=StubSite(ground=-3.0))["ceiling_height"]
    assert _nv(c) and "no floor is drawn" in c.detail, c.detail


def test_a_room_not_drawn_on_the_plan_is_not_verified(tmp_path):
    chk = {"glazing_ratio": {"target": 0.1, "types": ["bedroom"]}}
    c = grade(tmp_path / "a", room("bedroom", [SOUTH_1_5]), chk, undrawn=[("S09", "bedroom", 12.0)])["glazing_ratio"]
    assert _nv(c) and "S09" in c.detail, c.detail


def test_untyped_model_nodes_turn_a_shortfall_into_not_verified(tmp_path):
    lump = ("mystery", _box([40.0, 40.0, 0.0], [50.0, 50.0, 3.0]))
    c = grade(tmp_path / "a", room(), {"glazing_ratio": {"target": 0.1}}, undeclared=[lump])["glazing_ratio"]
    assert _nv(c) and "not named by element id" in c.detail, c.detail


def test_daylight_within_ten_percent_of_the_target_is_not_verified(tmp_path):
    site = StubSite()
    sub = load_submission(build_house(tmp_path, room(wins=[SOUTH_1_5])), site)

    def daylight(target):
        spec = {"light": {"checks": {"daylight": {"median_target": target, "title": "daylight"}}}}
        return light.run(sub, site, spec)[0]

    m = daylight(1.0).value
    assert m > 0.5
    assert _nv(daylight(m / 0.95)), daylight(m / 0.95).detail
    assert _fail(daylight(m / 0.8)), daylight(m / 0.8).detail


def test_a_check_that_raises_is_not_verified(tmp_path, monkeypatch):
    def boom(ctx, p):
        raise RuntimeError("synthetic")

    monkeypatch.setitem(light.CHECKS, "roof_cover", boom)
    c = grade(tmp_path / "a", room(), {"roof_cover": {}})["roof_cover"]
    assert _nv(c) and "check raised RuntimeError" in c.detail, c.detail


def test_low_sill_window_with_a_fixed_lower_pane_needs_no_guard(tmp_path):
    w = Win("S", 1.0, 4.0, 0.3, 2.4, meta={"fixed_lower_pane": True})
    r = [RoomBox("S02", "bedroom", 20.0, 20.0, 25.0, 24.0, level="L1", windows=[w])]
    c = grade(tmp_path / "a", r, {"low_sill_guards": {}}, levels={"L0": 0.3, "L1": 3.5})["low_sill_guards"]
    assert c.score == pytest.approx(1.0) and "1 with guard or fixed-pane metadata" in c.detail, c.detail


def test_escape_evidence_and_undrawn_bedrooms(tmp_path):
    dark = grade(tmp_path / "a", room("bedroom"), {"escape_windows": {}})["escape_windows"]
    assert _fail(dark) and "no glazing within 3 m" in dark.detail, dark.detail
    ok = [Win("S", 1.0, 2.2, 0.6, 1.8)]
    miss = grade(tmp_path / "b", room("bedroom", ok), {"escape_windows": {}},
                 undrawn=[("S09", "bedroom", 12.0)])["escape_windows"]
    assert _nv(miss) and "S09" in miss.detail, miss.detail


def test_a_mostly_sheltered_opening_with_no_door_drawn_is_not_verified(tmp_path):
    door, site = [Win("S", 2.0, 3.0, 0.0, 2.1, glazed=False)], StubSite(-6.9)
    gap = grade(tmp_path / "a", room(wins=door), {"rain_shelter": {}}, site=site, overhang={"S": 1.4})["rain_shelter"]
    drawn = grade(tmp_path / "b", room(wins=door), {"rain_shelter": {}}, site=site, overhang={"S": 1.4},
                  doors={"L0": [[(22.0, 19.9), (23.0, 19.9)]]})["rain_shelter"]
    assert _nv(gap) and "no door drawn" in gap.detail, gap.detail
    assert _fail(drawn), drawn.detail
