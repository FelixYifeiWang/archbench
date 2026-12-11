"""Reference-solution generator: a simple, rule-following design from a room layout.

Used as the positive control when calibrating the grader. Spaces are rectangles or
polygons per level; walls wrap every enclosed space, slabs sit under every level,
ramps and columns are added from the layout. Plans are cut from the model (the way a
BIM tool derives drawings), so model and drawings agree by construction.

    python -m archbench.refgen layout.json /app/output
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

OPEN_TYPES = {"terrace", "courtyard", "roof_garden", "balcony"}
WALL = 0.20
SLAB = 0.30
PARAPET = (0.15, 1.0)  # thickness, height
CUT = 1.20


def _poly(sp):
    from shapely.geometry import Polygon, box

    return box(*sp["rect"]) if "rect" in sp else Polygon(sp["poly"])


def _extrude(poly, z0: float, z1: float):
    import trimesh
    from shapely.geometry import MultiPolygon

    geoms = poly.geoms if isinstance(poly, MultiPolygon) else [poly]
    out = []
    for g in geoms:
        if g.area < 1e-4:
            continue
        m = trimesh.creation.extrude_polygon(g, z1 - z0)
        m.apply_translation([0, 0, z0])
        out.append(m)
    return out


def _ramp(r: dict):
    import trimesh

    x0, y0, x1, y1 = r["rect"]
    z0, z1 = r["z"]
    t = 0.25
    if r.get("rise_along", "y") == "y":
        top = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z1), (x0, y1, z1)]
    else:
        top = [(x0, y0, z0), (x1, y0, z1), (x1, y1, z1), (x0, y1, z0)]
    pts = np.array(top + [(x, y, z - t) for x, y, z in top], dtype=float)
    return trimesh.convex.convex_hull(pts)


def build_model(layout: dict):
    import trimesh
    from shapely.ops import unary_union

    levels = {lv["id"]: lv for lv in layout["levels"]}
    order = sorted(levels, key=lambda k: levels[k]["elevation"])
    parts = []
    for lid in order:
        lv = levels[lid]
        el, ftf = float(lv["elevation"]), float(lv["floor_to_floor"])
        sps = [sp for sp in layout["spaces"] if sp["level"] == lid]
        floor = [_poly(sp) for sp in sps if sp["type"] != "ramp"]
        if floor:
            slab = unary_union([p.buffer(WALL, join_style="mitre") for p in floor])
            parts += _extrude(slab, el - SLAB, el)
        enclosed = [_poly(sp) for sp in sps if sp["type"] not in OPEN_TYPES and sp["type"] != "ramp"]
        for p in enclosed:
            ring = p.buffer(WALL, join_style="mitre").difference(p)
            parts += _extrude(ring, el, el + ftf - SLAB)
        for sp in sps:
            if sp["type"] in ("terrace", "roof_garden", "balcony"):
                p = _poly(sp)
                ring = p.buffer(PARAPET[0], join_style="mitre").difference(p)
                ring = ring.difference(unary_union([q.buffer(WALL, join_style="mitre") for q in enclosed])) if enclosed else ring
                parts += _extrude(ring, el, el + PARAPET[1])
        if lid == order[-1] or layout.get("roof_every_level"):
            if enclosed:
                roof = unary_union([p.buffer(WALL, join_style="mitre") for p in enclosed])
                upper = [_poly(sp) for sp in layout["spaces"]
                         if levels[sp["level"]]["elevation"] > el and sp["type"] != "ramp"]
                if upper:
                    roof = roof.difference(unary_union([u.buffer(WALL, join_style="mitre") for u in upper]))
                parts += _extrude(roof, el + ftf - SLAB, el + ftf)
    for r in layout.get("ramps", []):
        parts.append(_ramp(r))
    for c in layout.get("columns", []):
        s = c.get("size", 0.3)
        for x in c["xs"]:
            for y in c["ys"]:
                box = trimesh.creation.box(extents=[s, s, c["z"][1] - c["z"][0]])
                box.apply_translation([x, y, (c["z"][0] + c["z"][1]) / 2])
                parts.append(box)
    return trimesh.util.concatenate(parts)


def _cut_polylines(mesh, origin, normal):
    sec = mesh.section(plane_origin=origin, plane_normal=normal)
    return [] if sec is None else [np.asarray(d) for d in sec.discrete]


def write_outputs(layout: dict, out: Path) -> dict:
    import ezdxf
    import trimesh

    out.mkdir(parents=True, exist_ok=True)
    (out / "plans").mkdir(exist_ok=True)
    (out / "sections").mkdir(exist_ok=True)
    mesh = build_model(layout)
    trimesh.Scene([mesh]).export(out / "model.glb")

    for lv in layout["levels"]:
        doc = ezdxf.new("R2010")
        doc.header["$INSUNITS"] = 6
        for name in ("A-WALL", "A-ROOM", "A-ROOM-IDEN", "A-DOOR", "A-GLAZ", "A-RAIL"):
            doc.layers.add(name)
        msp = doc.modelspace()
        for pl in _cut_polylines(mesh, [0, 0, lv["elevation"] + CUT], [0, 0, 1]):
            msp.add_lwpolyline(pl[:, :2].tolist(), dxfattribs={"layer": "A-WALL"})
        from shapely.geometry import LineString
        from shapely.ops import unary_union

        level_sps = [s for s in layout["spaces"] if s["level"] == lv["id"]]
        enclosed = [_poly(s) for s in level_sps if s["type"] not in OPEN_TYPES]
        outline = unary_union(enclosed).boundary if enclosed else None
        for sp in level_sps:
            p = _poly(sp)
            msp.add_lwpolyline(list(p.exterior.coords)[:-1], close=True, dxfattribs={"layer": "A-ROOM"})
            c = p.representative_point()
            msp.add_text(sp["id"], height=0.3, dxfattribs={"layer": "A-ROOM-IDEN", "insert": (c.x, c.y)})
            x0, y0, x1, y1 = p.bounds
            if sp["type"] not in OPEN_TYPES:
                msp.add_arc((x0 + 0.1, y0 + 0.1), 0.8, 0, 90, dxfattribs={"layer": "A-DOOR"})
                msp.add_line((x0 + 0.1, y0 + 0.1), (x0 + 0.9, y0 + 0.1), dxfattribs={"layer": "A-DOOR"})
                coords = list(p.exterior.coords)
                edges = [LineString([a, b]) for a, b in zip(coords[:-1], coords[1:])]
                outside = [e for e in edges if outline is not None and e.within(outline.buffer(0.01))]
                if outside:
                    e = max(outside, key=lambda g: g.length)
                    w = min(e.length - 0.4, max(1.2, 0.09 * p.area))
                    mid = e.interpolate(0.5, normalized=True)
                    (ax, ay), (bx, by) = e.coords
                    ux, uy = (bx - ax) / e.length, (by - ay) / e.length
                    msp.add_line((mid.x - ux * w / 2, mid.y - uy * w / 2), (mid.x + ux * w / 2, mid.y + uy * w / 2),
                                 dxfattribs={"layer": "A-GLAZ"})
        doc.saveas(out / "plans" / f"{lv['id']}.dxf")

    doc = ezdxf.new("R2010")
    doc.header["$INSUNITS"] = 6
    doc.layers.add("A-SECT")
    cx = float(mesh.bounds.mean(axis=0)[0])
    y_min = float(mesh.bounds[0][1])
    for pl in _cut_polylines(mesh, [cx, 0, 0], [1, 0, 0]):
        doc.modelspace().add_lwpolyline([(p[1] - y_min, p[2]) for p in pl], dxfattribs={"layer": "A-SECT"})
    doc.saveas(out / "sections" / "S-A.dxf")

    spaces = []
    for sp in layout["spaces"]:
        spaces.append({"id": sp["id"], "name": sp["name"], "type": sp["type"], "level": sp["level"],
                       "area_m2": round(_poly(sp).area, 3)})
    nfa = sum(s["area_m2"] for s in spaces if s["type"] not in OPEN_TYPES)
    design = {
        "levels": [{k: lv[k] for k in ("id", "name", "elevation", "floor_to_floor")} for lv in layout["levels"]],
        "spaces": spaces,
        "claims": {"net_floor_area_m2": round(nfa, 3),
                   "building_height_m": round(float(mesh.bounds[1][2]) - layout.get("height_datum", 0.0), 3)},
    }
    (out / "design.json").write_text(json.dumps(design, indent=2))
    return design


if __name__ == "__main__":
    write_outputs(json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]))
