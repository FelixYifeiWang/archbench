"""Synthetic sites and submissions for the program and vehicle tests (trimesh glb, design.json, ezdxf plans)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from archbench.grader2.model import load_submission
from archbench.grader2.site import Site


def flat_site(x1=30.0, y1=30.0, gate=None, trees=(), z=0.0) -> Site:
    nx, ny = int(x1) + 41, int(y1) + 41
    raw = {
        "survey_area": [[0, 0], [x1, 0], [x1, y1], [0, y1]],
        "terrain": {"origin": [-20, -20], "spacing": 1.0, "nx": nx, "ny": ny, "z": np.full((ny, nx), z).tolist()},
        "ground": [],
        "trees": [{"id": f"T{i}", "x": t[0], "y": t[1], "trunk_d": t[2], "crown_r": 3.0, "protected": True}
                  for i, t in enumerate(trees)],
        "access": [{"id": "gate", "kind": "gate", "point": list(gate or (x1 / 2, 0.0)), "z": z, "width": 4.0}],
    }
    return Site(raw)


def box(x0, y0, z0, x1, y1, z1):
    import trimesh

    m = trimesh.creation.box(extents=(x1 - x0, y1 - y0, z1 - z0))
    m.apply_translation(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))
    return m


class Build:
    """Accumulates elements, spaces and plan entities, then writes an /app/output-like folder."""

    def __init__(self, levels=None):
        self.levels = levels or [{"id": "L0", "name": "Ground", "elevation": 0.0, "floor_to_floor": 3.0}]
        self.elements, self.spaces, self.claims = [], [], {}
        self.plan = {lv["id"]: {"rooms": {}, "walls": [], "doors": [], "glazing": []} for lv in self.levels}
        self.sections = []
        self._n = 0

    def el(self, typ, mesh, **meta):
        self._n += 1
        eid = meta.pop("id", f"{typ[:2].upper()}{self._n:03d}")
        self.elements.append({"id": eid, "type": typ, "mesh": mesh, "meta": {"id": eid, "type": typ, **meta}})
        return eid

    def space(self, sid, typ, coords, level="L0", draw=True, **meta):
        from shapely.geometry import Polygon

        a = Polygon(coords).area
        self.spaces.append({"id": sid, "name": meta.pop("name", sid), "type": typ, "level": level,
                            "area_m2": round(a, 3), **meta})
        if draw:
            self.plan[level]["rooms"][sid] = coords

    def walled_room(self, x0, y0, x1, y1, level="L0", t=0.2, h=2.8, plan_offset=0.0, skip=()):
        """Four walls around the inside rectangle; plan walls drawn on both faces (optionally offset)."""
        e = next(lv["elevation"] for lv in self.levels if lv["id"] == level)
        sides = {"s": (x0 - t, y0 - t, x1 + t, y0), "n": (x0 - t, y1, x1 + t, y1 + t),
                 "w": (x0 - t, y0, x0, y1), "e": (x1, y0, x1 + t, y1)}
        for k, (a, b, c, d) in sides.items():
            if k in skip:
                continue
            self.el("wall", box(a, b, e, c, d, e + h), material="masonry",
                    layers=[{"material": "masonry", "thickness": t}])
            o = plan_offset
            self.plan[level]["walls"].append([(a + o, b + o), (c + o, b + o), (c + o, d + o), (a + o, d + o), (a + o, b + o)])

    def door(self, p0, p1, level="L0"):
        self.plan[level]["doors"].append([tuple(p0), tuple(p1)])

    def write(self, out: Path) -> Path:
        import ezdxf
        import trimesh
        from shapely.geometry import Polygon

        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        scene = trimesh.Scene()
        for e in self.elements:
            scene.add_geometry(e["mesh"], node_name=e["id"], geom_name=e["id"])
        scene.export(out / "model.glb")
        design = {"levels": self.levels, "spaces": self.spaces,
                  "elements": [e["meta"] for e in self.elements], "claims": self.claims}
        (out / "design.json").write_text(json.dumps(design))
        (out / "plans").mkdir(exist_ok=True)
        for lid, p in self.plan.items():
            doc = ezdxf.new()
            doc.header["$INSUNITS"] = 6
            msp = doc.modelspace()
            for sid, coords in p["rooms"].items():
                msp.add_lwpolyline(coords, close=True, dxfattribs={"layer": "A-ROOM"})
                c = Polygon(coords).representative_point()
                msp.add_text(sid, dxfattribs={"layer": "A-ROOM", "insert": (c.x, c.y), "height": 0.2})
            for layer, key in (("A-WALL", "walls"), ("A-DOOR", "doors"), ("A-GLAZ", "glazing")):
                for pl in p[key]:
                    msp.add_lwpolyline(pl, dxfattribs={"layer": layer})
            doc.saveas(out / "plans" / f"{lid}.dxf")
        if self.sections:
            (out / "sections").mkdir(exist_ok=True)
            for name, pls in self.sections:
                doc = ezdxf.new()
                doc.header["$INSUNITS"] = 6
                for pl in pls:
                    doc.modelspace().add_lwpolyline(pl, dxfattribs={"layer": "A-SECT"})
                doc.saveas(out / "sections" / f"{name}.dxf")
        return out

    def load(self, out: Path, site):
        return load_submission(self.write(out), site)
