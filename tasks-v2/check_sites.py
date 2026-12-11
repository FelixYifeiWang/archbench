"""Check tasks-v2/<id>/site.json against the schema and against the numbers in each site report.

    python3 tasks-v2/check_sites.py [task_id ...]

Exits 1 if any check fails. Needs numpy and shapely.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

HERE = Path(__file__).resolve().parent
TASKS = ("meadow-villa", "stream-retreat", "city-lot-house")

TOP_KEYS = {"name", "units", "crs", "north", "latitude", "longitude", "altitude_m", "survey_area", "lot",
            "terrain", "ground", "boreholes", "water", "flood", "lines", "features", "trees", "access",
            "street", "neighbours", "views", "services", "notes"}
REQUIRED = {"name", "units", "crs", "north", "latitude", "longitude", "altitude_m", "survey_area", "terrain",
            "ground", "notes"}
ITEM_KEYS = {
    "ground": {"id", "polygon", "surface", "layers", "min_footing_depth", "note"},
    "boreholes": {"id", "x", "y"},
    "water": {"id", "polygon", "normal_z", "flood_100yr_z", "note"},
    "flood": {"id", "polygon", "z_100yr", "kind", "note"},
    "lines": {"id", "kind", "points", "z"},
    "features": {"id", "kind", "polygon", "top_z", "allowable_kPa", "keep", "note"},
    "trees": {"id", "x", "y", "trunk_d", "crown_r", "height", "species", "protected"},
    "access": {"id", "kind", "point", "z", "width", "note"},
    "neighbours": {"id", "polygon", "height", "base_z", "windows"},
    "views": {"id", "from_bearing", "to_bearing", "distance_m", "note"},
    "services": {"id", "kind", "point", "note"},
}
KINDS = {
    "flood": {"floodway", "flood_fringe", "street"},
    "lines": {"top_of_bank", "cliff_top", "cliff_foot", "falls", "street_line", "fence_line", "contour"},
    "features": {"boulder", "cliff", "rock_shelf", "orchard", "woods", "cottage", "other"},
    "access": {"gate", "drive_end", "street_frontage"},
}
WINDOW_KEYS = {"id", "center", "width", "height", "normal", "room"}
STREET_KEYS = {"polygon", "crown_z", "flood_z", "right_of_way", "note"}


class Checker:
    def __init__(self, tid):
        self.tid, self.fails, self.n = tid, [], 0

    def ok(self, cond, msg):
        self.n += 1
        if not cond:
            self.fails.append(msg)
        return cond

    def near(self, a, b, tol, msg):
        return self.ok(a is not None and b is not None and abs(a - b) <= tol, f"{msg}: got {a}, want {b} +/- {tol}")


class Grid:
    def __init__(self, t):
        self.x0, self.y0 = t["origin"]
        self.s, self.nx, self.ny = t["spacing"], t["nx"], t["ny"]
        self.z = np.asarray(t["z"], dtype=float)
        self.x1, self.y1 = self.x0 + (self.nx - 1) * self.s, self.y0 + (self.ny - 1) * self.s

    def at(self, x, y):
        fx, fy = (x - self.x0) / self.s, (y - self.y0) / self.s
        if not (-1e-9 <= fx <= self.nx - 1 + 1e-9 and -1e-9 <= fy <= self.ny - 1 + 1e-9):
            return None
        i, j = min(int(fx), self.nx - 2), min(int(fy), self.ny - 2)
        tx, ty = fx - i, fy - j
        z = self.z
        return float((1 - ty) * ((1 - tx) * z[j, i] + tx * z[j, i + 1]) + ty * ((1 - tx) * z[j + 1, i] + tx * z[j + 1, i + 1]))

    def nodes_in(self, poly):
        xs = self.x0 + self.s * np.arange(self.nx)
        ys = self.y0 + self.s * np.arange(self.ny)
        X, Y = np.meshgrid(xs, ys)
        import shapely
        m = shapely.covers(poly, shapely.points(X, Y))
        return X[m], Y[m], self.z[m]


def ring_ok(c, pts, what):
    c.ok(isinstance(pts, list) and len(pts) >= 3, f"{what}: needs at least 3 points")
    if not isinstance(pts, list) or len(pts) < 3:
        return None
    c.ok(list(pts[0]) != list(pts[-1]), f"{what}: ring repeats its first point")
    poly = Polygon(pts)
    c.ok(poly.is_valid and poly.area > 0, f"{what}: invalid or empty polygon")
    return poly


def generic(c, s):
    keys = set(s)
    c.ok(not (keys - TOP_KEYS), f"unknown keys {sorted(keys - TOP_KEYS)}")
    c.ok(REQUIRED <= keys, f"missing keys {sorted(REQUIRED - keys)}")
    for k, v in s.items():
        c.ok(v not in ([], {}, None, ""), f"{k}: empty (omit it instead)")
    c.ok(s["units"] == "m", "units must be m")
    c.ok(s["north"] == [0, 1], "north must be [0, 1]")
    c.ok(-90 <= s["latitude"] <= 90 and -180 <= s["longitude"] <= 180, "latitude/longitude out of range")
    sa = ring_ok(c, s["survey_area"], "survey_area")
    lot = ring_ok(c, s["lot"], "lot") if "lot" in s else None
    if lot is not None and sa is not None:
        c.ok(sa.buffer(1e-6).covers(lot), "lot must lie inside survey_area")

    t = s["terrain"]
    c.ok({"origin", "spacing", "nx", "ny", "z"} == set(t), "terrain keys")
    c.ok(len(t["z"]) == t["ny"] and all(len(r) == t["nx"] for r in t["z"]), "terrain z must be ny rows of nx")
    g = Grid(t)
    c.ok(np.isfinite(g.z).all(), "terrain has non-finite values")
    if sa is not None:
        bx0, by0, bx1, by1 = sa.bounds
        c.ok(g.x0 <= bx0 - 20 and g.y0 <= by0 - 20 and g.x1 >= bx1 + 20 and g.y1 >= by1 + 20,
             f"terrain grid ({g.x0}, {g.y0})-({g.x1}, {g.y1}) must cover the survey area plus 20 m")

    zones = []
    for z in s["ground"]:
        c.ok(set(z) == ITEM_KEYS["ground"], f"ground {z.get('id')}: keys {sorted(set(z))}")
        c.ok(z["surface"] in ("soil", "rock"), f"ground {z['id']}: surface")
        p = ring_ok(c, z["polygon"], f"ground {z['id']}")
        if p is not None:
            zones.append(p)
        L = z["layers"]
        c.ok(L and L[0]["from_depth"] == 0.0, f"ground {z['id']}: first layer must start at 0")
        for a, b in zip(L, L[1:]):
            c.ok(a["to_depth"] == b["from_depth"], f"ground {z['id']}: layers must be contiguous")
        for i, la in enumerate(L):
            c.ok(set(la) == {"from_depth", "to_depth", "name", "allowable_kPa"}, f"ground {z['id']}: layer keys")
            c.ok(la["to_depth"] is not None or i == len(L) - 1, f"ground {z['id']}: only the last layer may be open")
            c.ok(la["allowable_kPa"] is None or la["allowable_kPa"] > 0, f"ground {z['id']}: allowable must be > 0")
        m = z["min_footing_depth"]
        c.ok(m is None or 0 < m < 5, f"ground {z['id']}: min_footing_depth")
    if sa is not None and zones:
        gap = sa.difference(unary_union(zones)).area
        c.ok(gap < 1e-6, f"ground zones leave {gap:.3f} m2 of the survey area uncovered")

    for key, keys in ITEM_KEYS.items():
        if key == "ground" or key not in s:
            continue
        ids = [it["id"] for it in s[key]]
        c.ok(len(ids) == len(set(ids)), f"{key}: duplicate ids")
        for it in s[key]:
            c.ok(set(it) == keys, f"{key} {it.get('id')}: keys {sorted(set(it) ^ keys)} differ")
            if key in KINDS:
                c.ok(it["kind"] in KINDS[key], f"{key} {it['id']}: kind {it['kind']}")
            if "polygon" in it:
                ring_ok(c, it["polygon"], f"{key} {it['id']}")
    for w in s.get("water", []):
        c.ok(w["normal_z"] < w["flood_100yr_z"], f"water {w['id']}: flood level must be above normal")
        xs, ys, zs = g.nodes_in(Polygon(w["polygon"]).buffer(-0.6))
        c.ok(len(zs) > 0 and (zs < w["normal_z"]).all(), f"water {w['id']}: terrain must give the bed, below the water")
    for tr in s.get("trees", []):
        c.ok(tr["trunk_d"] > 0 and tr["crown_r"] > tr["trunk_d"] / 2 and tr["height"] > 0, f"tree {tr['id']} sizes")
    for v in s.get("views", []):
        c.ok(0 <= v["from_bearing"] < 360 and 0 <= v["to_bearing"] < 360 and v["distance_m"] > 0, f"view {v['id']}")
    for nb in s.get("neighbours", []):
        for w in nb["windows"]:
            c.ok(set(w) == WINDOW_KEYS, f"window {w.get('id')}: keys")
            n = w["normal"]
            c.ok(len(n) == 3 and n[2] == 0 and abs(math.hypot(n[0], n[1]) - 1) < 1e-6, f"window {w['id']}: normal")
            c.ok(len(w["center"]) == 3, f"window {w['id']}: center must be [x, y, z]")
    if "street" in s:
        c.ok(set(s["street"]) == STREET_KEYS, "street keys")
    c.ok(all(isinstance(n, str) and n for n in s["notes"]), "notes must be strings")
    return g, sa


def layers_are(c, zone, want):
    got = [(la["from_depth"], la["to_depth"], la["allowable_kPa"]) for la in zone["layers"]]
    c.ok(got == want, f"ground {zone['id']}: layers {got}, want {want}")


def by_id(items, i):
    return next((it for it in items if it["id"] == i), None)


def meadow(c, s, g, sa):
    c.ok(sa.bounds == (0, 0, 160, 160), "survey area 160 x 160 from (0, 0)")
    c.near(g.at(80, 95), 0.0, 0.01, "z at the crest peg (80, 95)")
    xs, ys, zs = g.nodes_in(sa)
    c.ok(zs.max() <= 1e-9, "the crest peg is the high point of the survey area")
    c.ok(zs.max() - zs.min() < 1.0, f"survey area varies by {zs.max() - zs.min():.2f} m, must be < 1.0")
    c.ok(g.y1 >= 200, "terrain extends 40 m north of the survey area")
    fall = g.at(80, 150) - g.at(80, 200)
    c.ok(0.3 <= fall <= 0.7, f"north fall over y 150-200 is {fall:.2f} m (about 1 m per 100 m)")
    c.ok(g.at(80, 150) > g.at(80, 160) > g.at(80, 200), "ground falls north of y = 150")
    c.ok(s["latitude"] == 48.9 and s["longitude"] == 2.03 and s["altitude_m"] == 70, "location")
    c.ok([(b["x"], b["y"]) for b in s["boreholes"]] == [(70, 80), (90, 95), (75, 110)], "boreholes as reported")
    c.ok(len(s["ground"]) == 1 and s["ground"][0]["surface"] == "soil", "one soil zone")
    z = s["ground"][0]
    layers_are(c, z, [(0.0, 0.4, None), (0.4, 2.8, 200.0), (2.8, None, 600.0)])
    c.ok(z["min_footing_depth"] == 0.8, "min footing depth 0.8")
    tr = s["trees"]
    c.ok(len(tr) == 24, f"24 orchard trees, got {len(tr)}")
    c.ok(all(t["protected"] for t in tr), "orchard trees protected")
    c.ok(all(3.0 <= t["crown_r"] <= 4.0 and 5.0 <= t["height"] <= 7.0 for t in tr), "crown 3-4 m, height 5-7 m")
    c.ok(all(t["x"] > 80 and t["y"] < 95 for t in tr), "orchard south-east of the crest")
    c.ok(all(sa.contains(Point(t["x"], t["y"])) for t in tr), "orchard inside the survey area")
    gate = by_id(s["access"], "gate")
    c.ok(gate is not None and gate["kind"] == "gate" and gate["point"] == [80, 0], "gate at (80, 0)")
    c.near(gate["z"], g.at(80, 0), 0.01, "gate z is the ground there")
    v = s["views"][0]
    c.ok((v["from_bearing"], v["to_bearing"], v["distance_m"]) == (330, 30, 10000), "view north 330-30, 10 km")
    kinds = {sv["kind"] for sv in s["services"]}
    c.ok({"water", "electricity", "gas", "telephone", "sewer"} <= kinds, f"services at the gate: {sorted(kinds)}")
    c.ok(all(math.dist(sv["point"], (80, 0)) <= 5 for sv in s["services"]), "services at the gate")
    woods = [f for f in s["features"] if f["kind"] == "woods"]
    south = by_id(woods, "woods-south")
    c.ok(south is not None and abs(Polygon(south["polygon"]).bounds[3] - (95 - 150)) <= 10, "woods ~150 m south")
    c.ok(all(not sa.intersects(Polygon(f["polygon"]).buffer(-1e-6)) for f in woods), "woods outside the survey area")
    for side in ("woods-east", "woods-west"):
        c.ok(by_id(woods, side) is not None, f"{side} present")
    c.ok(by_id(s["features"], "cottage") is not None, "cottage by the gate")


def stream(c, s, g, sa):
    c.ok(sa.bounds == (0, 0, 80, 70), "survey area 80 x 70")
    c.ok(s["latitude"] == 39.9 and s["longitude"] == -79.47 and s["altitude_m"] == 400, "location")
    xs, ys, zs = g.nodes_in(Polygon([(0, 34), (80, 34), (80, 56), (0, 56)]))
    c.ok(np.abs(zs).max() <= 0.3, f"ledge y 34-56 within 0 +/- 0.3 (max |z| {np.abs(zs).max():.2f})")
    c.near(g.at(20, 70), 8.0, 0.01, "drive end z at (20, 70)")
    for x in (10, 40, 70):
        c.near(g.at(x, 70), 8.0, 0.01, f"hillside reaches +8 at y = 70 (x = {x})")
        c.near(g.at(x, 60) - g.at(x, 58), 2.5, 0.01, f"cliff y 58-60 is 2.5 m (x = {x})")
        c.near(g.at(x, 24), -2.0, 0.3, f"south bank about -2 at the top of the bank (x = {x})")
    ab, be = by_id(s["water"], "stream-above-falls"), by_id(s["water"], "stream-below-falls")
    c.ok(ab and (ab["normal_z"], ab["flood_100yr_z"]) == (-3.0, -1.2), "above the falls: normal -3.0, flood -1.2")
    c.ok(be and (be["normal_z"], be["flood_100yr_z"]) == (-9.0, -7.0), "below the falls: normal -9.0, flood -7.0")
    pa, pb = Polygon(ab["polygon"]), Polygon(be["polygon"])
    c.ok(pa.bounds[1:4:2] == (24, 34) and pb.bounds[1:4:2] == (24, 34), "stream between y = 24 and 34")
    c.ok(pa.bounds[2] == 46 and pb.bounds[0] == 46, "falls at x = 46")
    falls = [ln for ln in s["lines"] if ln["kind"] == "falls"]
    c.ok(len(falls) == 1 and all(p[0] == 46 for p in falls[0]["points"]), "falls line at x = 46")
    c.ok(g.at(60, 29) < g.at(30, 29) - 5, "stream bed below the falls is deeper")
    for f in s["flood"]:
        b = Polygon(f["polygon"]).bounds
        c.ok((b[1], b[3]) == (22, 36), f"flood {f['id']}: water zone plus 2 m onto each bank")
    c.ok(sorted(f["z_100yr"] for f in s["flood"]) == [-7.0, -1.2], "flood levels -1.2 and -7.0")
    banks = sorted(ln["points"][0][1] for ln in s["lines"] if ln["kind"] == "top_of_bank")
    c.ok(banks == [24, 34], "top of bank on both banks")
    b = by_id(s["features"], "boulder")
    pb = Polygon(b["polygon"])
    c.ok(abs(pb.centroid.x - 42) < 0.01 and abs(pb.centroid.y - 38) < 0.01, "boulder centred on (42, 38)")
    bx = pb.bounds
    c.ok(abs(bx[2] - bx[0] - 5) < 0.01 and abs(bx[3] - bx[1] - 4) < 0.01, "boulder 5 x 4 m")
    c.ok(b["top_z"] == 1.2 and b["allowable_kPa"] == 600 and b["keep"], "boulder top +1.2, 600 kPa, kept")
    shelves = [f for f in s["features"] if f["kind"] == "rock_shelf"]
    c.ok(len(shelves) >= 1, "rock shelves present")
    for f in shelves:
        p = Polygon(f["polygon"])
        c.ok(pa.covers(p), f"{f['id']}: in the stream bed above the falls")
        c.ok(f["allowable_kPa"] == 1000 and f["top_z"] < -3.0 + 0.5, f"{f['id']}: 1,000 kPa, at the water")
        c.near(g.at(p.representative_point().x, p.representative_point().y), f["top_z"], 0.01, f"{f['id']}: terrain")
    tr = s["trees"]
    c.ok(len(tr) == 8, f"8 hemlocks, got {len(tr)}")
    c.ok(all(t["protected"] and 0.5 <= t["trunk_d"] <= 0.8 and 4 <= t["crown_r"] <= 7 and 20 <= t["height"] <= 30
             for t in tr), "hemlocks: trunk 0.5-0.8, crown 4-7, height 20-30, protected")
    c.ok(all(34 < t["y"] < 70 and sa.contains(Point(t["x"], t["y"])) for t in tr), "hemlocks on ledge/hillside")
    c.ok(all(not pb.buffer(1.5).contains(Point(t["x"], t["y"])) for t in tr), "no hemlock on the boulder")
    zones = {z["id"]: z for z in s["ground"]}
    if not c.ok({"ledge", "hillside", "south-bank", "stream-bed"} <= set(zones), f"ground zones {sorted(zones)}"):
        return
    c.ok(zones["ledge"]["surface"] == "rock" and zones["ledge"]["layers"][0]["allowable_kPa"] == 1000, "ledge rock 1000")
    for zid in ("hillside", "south-bank"):
        z = zones[zid]
        c.ok(z["surface"] == "soil" and z["layers"][0]["allowable_kPa"] == 75 and z["min_footing_depth"] == 0.9,
             f"{zid}: slope wash 75 kPa, min depth 0.9")
    for f in shelves:
        z = zones.get(f["id"].lower())
        c.ok(z is not None and z["surface"] == "rock" and z["layers"][0]["allowable_kPa"] == 1000,
             f"{f['id']}: ground zone, rock 1000")
    order = [z["id"] for z in s["ground"]]
    c.ok(all(order.index(f["id"].lower()) < order.index("stream-bed") for f in shelves), "shelves before the bed")
    d = by_id(s["access"], "drive-end")
    c.ok(d and d["kind"] == "drive_end" and d["point"] == [20, 70] and d["z"] == 8.0, "drive end (20, 70) at +8")


def city(c, s, g, sa):
    c.ok(sa.bounds == (0, 0, 12.2, 25.0) and abs(sa.area - 305) < 1e-6, "lot 12.2 x 25.0 = 305 m2")
    c.ok(Polygon(s["lot"]).equals(sa), "lot equals the survey area")
    c.ok(s["latitude"] == -6.9 and s["longitude"] == 107.6 and s["altitude_m"] == 720, "location")
    xs, ys, zs = g.nodes_in(sa)
    c.ok(np.allclose(zs, 0.15), "lot flat at +0.15")
    st = s["street"]
    b = Polygon(st["polygon"]).bounds
    c.ok((b[1], b[3]) == (-6, 0) and st["right_of_way"] == 6.0, "street y -6 to 0, 6 m right-of-way")
    c.ok(st["crown_z"] == 0.0 and st["flood_z"] == 0.2, "crown 0, flood +0.20")
    c.near(g.at(6.1, -3), 0.0, 1e-6, "terrain at the street crown")
    c.ok(any(f["kind"] == "street" and f["z_100yr"] == 0.2 for f in s["flood"]), "street flood polygon at +0.20")
    z = s["ground"][0]
    layers_are(c, z, [(0.0, 0.5, None), (0.5, 3.5, 100.0), (3.5, 9.0, 50.0), (9.0, None, 2500.0)])
    c.ok(z["min_footing_depth"] == 1.0, "min footing depth 1.0")
    nb = {n["id"]: n for n in s["neighbours"]}
    c.ok(set(nb) == {"nb-east", "nb-west", "nb-north"}, "neighbours east, west, north")
    for nid, x in (("nb-east", 12.2), ("nb-west", 0.0)):
        n = nb[nid]
        p = Polygon(n["polygon"])
        c.ok(n["height"] == 7.0, f"{nid}: 7 m high")
        wall = p.intersection(Polygon([(x - 0.01, 0), (x + 0.01, 0), (x + 0.01, 25), (x - 0.01, 25)]))
        c.ok(wall.bounds and wall.bounds[3] - wall.bounds[1] > 10, f"{nid}: built to the shared boundary x = {x}")
        c.ok(not p.buffer(-1e-6).intersects(sa), f"{nid}: outside our lot")
        for w in n["windows"]:
            back = 25.0 - w["center"][1]
            c.ok(3.0 <= back <= 6.0, f"{w['id']}: {back:.1f} m back from our rear boundary, want 3-6")
            c.ok(w["normal"][1] > 0, f"{w['id']}: faces its own back garden (north)")
            c.ok(abs(w["center"][0] - x) > 0.5 and (w["center"][0] - x) * (6.1 - x) < 0, f"{w['id']}: on their side")
    n = nb["nb-north"]
    c.ok(abs(Polygon(n["polygon"]).bounds[1] - 33.0) < 1e-6, "north neighbour 8 m beyond our rear boundary")
    c.ok(all(w["normal"] == [0, -1, 0] and w["room"] == "bedroom" and abs(w["center"][1] - 33) < 1e-6
             for w in n["windows"]), "north neighbour: bedroom windows facing south")
    for n in s["neighbours"]:
        c.ok(n["base_z"] == 0.15, f"{n['id']}: base on ground at +0.15")
        for w in n["windows"]:
            sill = w["center"][2] - w["height"] / 2 - n["base_z"]
            c.ok(4.0 - 1e-6 <= sill <= 4.5 + 1e-6, f"{w['id']}: sill {sill:.2f} m above ground, want 4.0-4.5")
            c.near(w["center"][2] - n["base_z"], 5.0, 0.3, f"{w['id']}: centre about 5 m above ground")
    a = s["access"][0]
    c.ok(a["kind"] == "street_frontage" and a["point"][1] == 0 and a["width"] == 12.2, "street frontage along y = 0")


def summary(s, g, sa):
    xs, ys, zs = g.nodes_in(sa)
    parts = [f"grid {g.nx}x{g.ny} @ {g.s} m ({g.x0:g},{g.y0:g})-({g.x1:g},{g.y1:g})",
             f"z {g.z.min():.2f}..{g.z.max():.2f} (survey {zs.min():.2f}..{zs.max():.2f})",
             f"zones {[z['id'] for z in s['ground']]}"]
    for k in ("trees", "features", "water", "flood", "lines", "neighbours", "access", "views", "services", "boreholes"):
        if k in s:
            parts.append(f"{k} {len(s[k])}")
    return "; ".join(parts)


def main(argv):
    bad = 0
    for tid in argv or TASKS:
        s = json.loads((HERE / tid / "site.json").read_text())
        c = Checker(tid)
        g, sa = generic(c, s)
        {"meadow-villa": meadow, "stream-retreat": stream, "city-lot-house": city}[tid](c, s, g, sa)
        status = "OK" if not c.fails else f"FAIL ({len(c.fails)})"
        print(f"{tid}: {status}, {c.n} checks; {summary(s, g, sa)}")
        for f in c.fails:
            print("   -", f)
        bad += bool(c.fails)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main(sys.argv[1:])
