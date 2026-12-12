"""Synthetic houses for test_light.py: model.glb with named nodes, design.json and A-ROOM plans.

Each room is its own box: floor slab, four walls with real window holes, a glazing pane in each hole, and
an optional roof slab. Window positions `u0, u1` run along the interior edge (from the west end on the
N and S sides, from the south end on the E and W sides); `sill` and `head` are above the floor.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Win:
    side: str
    u0: float
    u1: float
    sill: float
    head: float
    openable: float = 0.5
    glazed: bool = True       # False: an open door or window hole without glass
    meta: dict = field(default_factory=dict)     # extra element metadata for the pane (e.g. obscure, guard)


@dataclass
class RoomBox:
    id: str
    type: str
    x0: float
    y0: float
    x1: float
    y1: float
    level: str = "L0"
    windows: list = field(default_factory=list)
    h: float = 2.7
    user: str = "family"
    name: str = ""


def _box(lo, hi):
    import trimesh

    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return trimesh.creation.box(bounds=[np.minimum(lo, hi), np.maximum(lo, hi)])


def _uv_box(r: RoomBox, side, u0, u1, v0, v1, z, t, d0=0.0, d1=None):
    """Box on a wall side: u along the wall, v up from the floor z, depth d0..d1 across the wall (0 = inner face)."""
    d1 = t if d1 is None else d1
    if side == "S":
        return _box([r.x0 + u0, r.y0 - d1, z + v0], [r.x0 + u1, r.y0 - d0, z + v1])
    if side == "N":
        return _box([r.x0 + u0, r.y1 + d0, z + v0], [r.x0 + u1, r.y1 + d1, z + v1])
    if side == "W":
        return _box([r.x0 - d1, r.y0 + u0, z + v0], [r.x0 - d0, r.y0 + u1, z + v1])
    return _box([r.x1 + d0, r.y0 + u0, z + v0], [r.x1 + d1, r.y0 + u1, z + v1])


def _wall(r: RoomBox, side, z, t):
    import trimesh

    span = (-t, r.x1 - r.x0 + t) if side in "NS" else (0.0, r.y1 - r.y0)
    parts, cur = [], span[0]
    for w in sorted((w for w in r.windows if w.side == side), key=lambda w: w.u0):
        if w.u0 > cur:
            parts.append(_uv_box(r, side, cur, w.u0, 0, r.h, z, t))
        if w.sill > 0:
            parts.append(_uv_box(r, side, w.u0, w.u1, 0, w.sill, z, t))
        if w.head < r.h:
            parts.append(_uv_box(r, side, w.u0, w.u1, w.head, r.h, z, t))
        cur = w.u1
    if cur < span[1]:
        parts.append(_uv_box(r, side, cur, span[1], 0, r.h, z, t))
    return trimesh.util.concatenate(parts)


def build_house(out: Path, rooms, levels=None, t=0.2, roof=True, overhang=None, extras=(), doors=None, undrawn=(),
                undeclared=(), floor=True):
    """Write model.glb, design.json and plans/<level>.dxf; return the output folder.

    levels: {level id: floor elevation}; overhang: {side: metres the roof slab sticks out};
    extras: (id, type, trimesh, meta) added as they are; doors: {level id: [door lines on the plan]};
    undrawn: (space id, type, area m2) declared in design.json but not drawn on any plan; undeclared: (node name,
    trimesh) in model.glb but not listed as elements (typed from the name, else 'other'); floor: False leaves out
    the rooms' floor slabs.
    """
    import ezdxf
    import trimesh

    out = Path(out)
    (out / "plans").mkdir(parents=True, exist_ok=True)
    levels = levels or {"L0": 0.3}
    overhang = overhang or {}
    scene = trimesh.Scene()
    elements = []

    def add(eid, typ, mesh, **meta):
        scene.add_geometry(mesh, node_name=eid, geom_name=eid)
        elements.append({"id": eid, "type": typ, "material": "glass" if typ == "glazing" else "concrete", **meta})

    for r in rooms:
        z = levels[r.level]
        lo = [r.x0 - t, r.y0 - t]
        hi = [r.x1 + t, r.y1 + t]
        if floor:
            add(f"F_{r.id}", "slab", _box([*lo, z - 0.25], [*hi, z]))
        for side in "NSEW":
            add(f"W_{r.id}_{side}", "wall", _wall(r, side, z, t))
        for k, w in enumerate(w for w in r.windows if w.glazed):
            add(f"G_{r.id}_{k}", "glazing", _uv_box(r, w.side, w.u0, w.u1, w.sill, w.head, z, t, t / 2 - 0.01, t / 2 + 0.01),
                **{"glass": "double", "openable": w.openable, **w.meta})
        if roof:
            rl = [lo[0] - overhang.get("W", 0), lo[1] - overhang.get("S", 0)]
            rh = [hi[0] + overhang.get("E", 0), hi[1] + overhang.get("N", 0)]
            add(f"R_{r.id}", "roof", _box([*rl, z + r.h], [*rh, z + r.h + 0.25]))
    for eid, typ, mesh, meta in extras:
        add(eid, typ, mesh, **meta)
    for name, mesh in undeclared:
        scene.add_geometry(mesh, node_name=name, geom_name=name)
    scene.export(out / "model.glb")

    first = next(iter(levels))
    design = {
        "levels": [{"id": k, "name": k, "elevation": v, "floor_to_floor": 3.2} for k, v in levels.items()],
        "spaces": [{"id": r.id, "name": r.name or r.type, "type": r.type, "level": r.level, "user": r.user,
                    "area_m2": round((r.x1 - r.x0) * (r.y1 - r.y0), 2)} for r in rooms]
        + [{"id": sid, "name": typ, "type": typ, "level": first, "user": "family", "area_m2": a}
           for sid, typ, a in undrawn],
        "elements": elements,
    }
    (out / "design.json").write_text(json.dumps(design, indent=1))
    for lid in levels:
        doc = ezdxf.new()
        doc.header["$INSUNITS"] = 6
        msp = doc.modelspace()
        for r in rooms:
            if r.level != lid:
                continue
            msp.add_lwpolyline([(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1)], close=True,
                               dxfattribs={"layer": "A-ROOM"})
            msp.add_text(r.id, dxfattribs={"layer": "A-ROOM", "insert": ((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)})
        for line in (doors or {}).get(lid, []):
            msp.add_lwpolyline(line, dxfattribs={"layer": "A-DOOR"})
        doc.saveas(out / "plans" / f"{lid}.dxf")
    return out


class StubSite:
    """Flat ground, a latitude, and whatever lists a test needs (same attribute names as grader2.site.Site)."""

    def __init__(self, lat=48.9, ground=0.0, **lists):
        from shapely.geometry import box

        self.raw = {"latitude": lat, "longitude": 2.0}
        self.survey_area = box(0, 0, 100, 100)
        self._g = float(ground)
        for k in ("trees", "neighbours", "lines", "water", "views", "features"):
            setattr(self, k, list(lists.get(k, [])))
        self.street = lists.get("street")

    def ground_z(self, x, y):
        return np.full(np.broadcast(np.asarray(x), np.asarray(y)).shape, self._g)

    def terrain_mesh(self, pad=0.0):
        import trimesh

        g = self._g
        v = [[-300, -300, g], [400, -300, g], [400, 400, g], [-300, 400, g]]
        return trimesh.Trimesh(v, [[0, 1, 2], [0, 2, 3]], process=False)


def big_house(x0, y0):
    """Two storeys of four 10 x 5 m rooms (400 m2), windows east and west in every room."""
    rooms = []
    types = {"L0": ["living", "dining", "kitchen", "hall"], "L1": ["bedroom", "bathroom", "bedroom", "study"]}
    for lid in ("L0", "L1"):
        for k, typ in enumerate(types[lid]):
            ya = y0 + k * 5.4
            wins = [Win("E", 1.0, 4.0, 0.9, 2.4, 0.5), Win("W", 1.0, 4.0, 0.6, 2.4, 0.5)]
            rooms.append(RoomBox(f"{lid}{k}", typ, x0, ya, x0 + 10.0, ya + 5.0, level=lid, windows=wins))
    return rooms
