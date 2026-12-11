"""Site loader against the three real tasks-v2 site.json files.

    python3 -m pytest -q -p no:cacheprovider archbench/grader2/tests/test_site.py
"""
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import Polygon

from archbench.grader2.site import Site

TASKS = Path(__file__).resolve().parents[3] / "tasks-v2"


@pytest.fixture(scope="module")
def meadow():
    return Site.load(TASKS / "meadow-villa" / "site.json")


@pytest.fixture(scope="module")
def stream():
    return Site.load(TASKS / "stream-retreat" / "site.json")


@pytest.fixture(scope="module")
def city():
    return Site.load(TASKS / "city-lot-house" / "site.json")


# ---------------------------------------------------------------- terrain
def test_meadow_crest_peg_is_zero(meadow):
    assert float(meadow.ground_z(80, 95)) == pytest.approx(0.0, abs=0.01)


def test_meadow_house_area_varies_less_than_one_metre(meadow):
    x, y = np.meshgrid(np.linspace(0, 160, 81), np.linspace(0, 160, 81))
    z = meadow.ground_z(x, y)
    assert np.nanmax(z) - np.nanmin(z) < 1.0


def test_meadow_ground_falls_north_of_survey_area(meadow):
    assert float(meadow.ground_z(80, 200)) < float(meadow.ground_z(80, 150)) - 0.3


def test_ground_z_is_vectorised(stream):
    z = stream.ground_z(np.array([30.0, 30.0, 20.0]), np.array([45.0, 65.0, 70.0]))
    assert z.shape == (3,)
    assert z == pytest.approx([0.0, 5.5, 8.0])


def test_ground_z_broadcasts_scalar_against_array(stream):
    assert stream.ground_z(30.0, np.array([40.0, 50.0])).shape == (2,)


def test_ground_z_is_nan_outside_the_grid(stream):
    assert np.isnan(stream.ground_z(-500, 10))


def test_ground_z_interpolates_bilinearly_between_nodes(stream):
    # cliff: +0.5 at y = 58, +3.0 at y = 60
    assert float(stream.ground_z(30, 59.5)) == pytest.approx(0.5 + 1.25 * 1.5)


def test_stream_drive_end_is_at_plus_eight(stream):
    assert float(stream.ground_z(20, 70)) == pytest.approx(8.0)


def test_stream_bed_below_falls_is_deeper(stream):
    assert float(stream.ground_z(60, 29)) < float(stream.ground_z(30, 29)) - 5


def test_city_lot_is_flat_and_street_crown_is_zero(city):
    assert float(city.ground_z(6.1, 12.5)) == pytest.approx(0.15)
    assert float(city.ground_z(6.1, -3.0)) == pytest.approx(0.0)


def test_terrain_mesh_matches_the_grid_with_normals_up(stream):
    m = stream.terrain_mesh()
    t = stream.raw["terrain"]
    assert len(m.faces) == 2 * (t["nx"] - 1) * (t["ny"] - 1)
    assert (m.face_normals[:, 2] > 0).all()
    v = m.vertices[::97]
    assert v[:, 2] == pytest.approx(stream.ground_z(v[:, 0], v[:, 1]))


def test_terrain_mesh_pad_extends_the_bounds(meadow):
    lo0, hi0 = meadow.terrain_mesh().bounds
    lo, hi = meadow.terrain_mesh(pad=50).bounds
    assert lo[:2] == pytest.approx(lo0[:2] - 50) and hi[:2] == pytest.approx(hi0[:2] + 50)


def test_terrain_mesh_returns_independent_copies(meadow):
    a = meadow.terrain_mesh()
    a.vertices[:, 2] += 100
    assert meadow.terrain_mesh().vertices[:, 2].max() < 1


# ---------------------------------------------------------------- ground and bearing
def test_meadow_topsoil_has_no_bearing(meadow):
    assert meadow.allowable_kPa(80, 95, 0.2) is None


def test_meadow_gravel_and_limestone(meadow):
    assert meadow.allowable_kPa(80, 95, 1.0) == 200
    assert meadow.allowable_kPa(80, 95, 3.5) == 600


def test_layer_boundary_bears_on_the_layer_below(meadow):
    assert meadow.allowable_kPa(80, 95, 0.4) == 200


def test_meadow_min_footing_depth(meadow):
    assert meadow.min_footing_depth(80, 95) == 0.8


def test_meadow_bearing_at_footing_one_metre_down(meadow):
    z = float(meadow.ground_z(80, 95)) - 1.0
    kpa, name = meadow.bearing_at(80, 95, z)
    assert kpa == 200 and "gravel" in name


def test_footing_above_the_ground_bears_nothing(meadow):
    kpa, why = meadow.bearing_at(80, 95, 0.5)
    assert kpa is None and "above" in why


def test_outside_every_zone_is_none(meadow):
    assert meadow.ground_zone(-10, -10) is None
    assert meadow.allowable_kPa(-10, -10, 1.0) is None


def test_boulder_bears_600(stream):
    assert stream.bearing_at(42, 38, 1.2) == (600.0, "boulder")


def test_boulder_within_tolerance_of_its_top(stream):
    assert stream.bearing_at(42, 38, 1.16)[0] == 600


def test_footing_floating_above_boulder_bears_nothing(stream):
    kpa, why = stream.bearing_at(42, 38, 1.5)
    assert kpa is None and "boulder" in why


def test_footing_inside_boulder_bears_nothing(stream):
    kpa, why = stream.bearing_at(42, 38, 0.6)
    assert kpa is None and "inside boulder" in why


def test_ledge_rock_bears_1000_at_its_surface(stream):
    assert stream.bearing_at(30, 45, 0.0) == (1000.0, "massive sandstone")
    assert stream.allowable_kPa(30, 45, 0.1) == 1000


def test_ledge_shale_below_four_metres_has_no_value(stream):
    assert stream.allowable_kPa(30, 45, 4.5) is None


def test_ledge_has_no_minimum_footing_depth(stream):
    assert stream.min_footing_depth(30, 45) is None


def test_hillside_slope_wash(stream):
    assert stream.allowable_kPa(30, 65, 1.0) == 75
    assert stream.min_footing_depth(30, 65) == 0.9


def test_south_bank_slope_wash(stream):
    assert stream.allowable_kPa(40, 10, 1.0) == 75
    assert stream.min_footing_depth(40, 10) == 0.9


def test_rock_shelf_bears_1000(stream):
    assert stream.bearing_at(43, 29, -3.2) == (1000.0, "RS1")
    assert stream.bearing_at(43, 29, -3.5)[0] == 1000


def test_stream_bed_off_the_shelves_has_no_bearing(stream):
    z = float(stream.ground_z(5, 31))
    assert stream.bearing_at(5, 31, z)[0] is None


def test_city_stiff_clay_at_1_2_m(city):
    assert city.allowable_kPa(6, 12, 1.2) == 100


def test_city_layers(city):
    assert city.allowable_kPa(6, 12, 0.3) is None
    assert city.allowable_kPa(6, 12, 5.0) == 50
    assert city.allowable_kPa(6, 12, 12.0) == 2500
    assert city.min_footing_depth(6, 12) == 1.0


def test_city_bearing_at_absolute_level(city):
    kpa, name = city.bearing_at(6, 12, 0.15 - 1.2)
    assert kpa == 100 and "silty clay" in name


# ---------------------------------------------------------------- water and flood
def test_flood_above_the_falls(stream):
    assert stream.flood_z(30, 30) == -1.2


def test_flood_below_the_falls(stream):
    assert stream.flood_z(60, 30) == -7.0


def test_flood_strip_two_metres_onto_the_bank(stream):
    assert stream.flood_z(30, 35.5) == -1.2
    assert stream.flood_z(30, 45) is None


def test_flood_at_the_falls_takes_the_higher_level(stream):
    assert stream.flood_z(46, 30) == -1.2


def test_in_water(stream):
    assert stream.in_water(30, 30)
    assert not stream.in_water(30, 35)


def test_city_street_flood(city):
    assert city.flood_z(6, -3) == 0.2
    assert city.flood_z(6, 10) is None


def test_meadow_has_no_flood(meadow):
    assert meadow.flood_z(80, 95) is None
    assert not meadow.in_water(80, 95)


# ---------------------------------------------------------------- the rest of the file
def test_survey_area_and_lot(meadow, city):
    assert isinstance(meadow.survey_area, Polygon) and meadow.survey_area.area == pytest.approx(160 * 160)
    assert meadow.lot is None
    assert city.lot.area == pytest.approx(305)


def test_trees_and_counts(meadow, stream, city):
    assert len(meadow.trees) == 24 and len(stream.trees) == 8 and city.trees == []
    assert all(t["protected"] for t in meadow.trees + stream.trees)


def test_access_street_neighbours(meadow, stream, city):
    assert meadow.access[0]["point"] == [80, 0]
    assert stream.access[0]["point"] == [20, 70] and stream.access[0]["z"] == 8.0
    assert city.street["right_of_way"] == 6.0 and city.street["flood_z"] == 0.2
    assert {n["id"] for n in city.neighbours} == {"nb-east", "nb-west", "nb-north"}
    assert meadow.street is None and meadow.neighbours == []


def test_views_lines_features(meadow, stream):
    assert meadow.views[0]["from_bearing"] == 330 and meadow.views[0]["to_bearing"] == 30
    assert {ln["kind"] for ln in stream.lines} >= {"top_of_bank", "falls", "cliff_top"}
    assert any(f["id"] == "boulder" for f in stream.features)


def test_bad_terrain_shape_fails_fast(meadow):
    raw = dict(meadow.raw, terrain=dict(meadow.raw["terrain"], nx=5))
    with pytest.raises(ValueError, match="terrain"):
        Site(raw)


def test_footing_just_above_the_ground_bears_within_the_given_tolerance(city):
    g = float(city.ground_z(6.0, 12.0))
    assert city.bearing_at(6.0, 12.0, g + 0.08)[0] is None
    assert city.bearing_at(6.0, 12.0, g + 0.08, tol=0.10)[1] == "fill and topsoil"


def test_ground_just_outside_the_zones_takes_the_nearest_zone(city):
    g = float(city.ground_z(6.0, -1.0))
    assert city.bearing_at(6.0, -1.0, g - 1.0)[1] == "outside the ground zones"
    assert city.bearing_at(6.0, -1.0, g - 1.0, near_m=10.0)[0] == 100.0
