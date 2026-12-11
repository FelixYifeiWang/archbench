"""Synthetic submissions and sites for test_rules.py: trimesh glb with named nodes, design.json, ezdxf plans."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh
import yaml

from archbench.grader2.model import load_submission
from archbench.grader2.site import Site

ROOT = Path(__file__).resolve().parents[3]


def box(x0, y0, z0, x1, y1, z1) -> trimesh.Trimesh:
    return trimesh.creation.box(bounds=[[x0, y0, z0], [x1, y1, z1]])


def sloped_slab(x0, y0, x1, y1, z0, thick, slope_x=0.0) -> trimesh.Trimesh:
    """A slab whose top and bottom rise by `slope_x` per metre eastwards."""
    m = box(x0, y0, z0, x1, y1, z0 + thick)
    v = m.vertices.copy()
    v[:, 2] += slope_x * (v[:, 0] - x0)
    return trimesh.Trimesh(v, m.faces, process=False)


def sunken_roof(x0, y0, x1, y1, z_top, dip, thick=0.3) -> trimesh.Trimesh:
    """A closed slab whose top falls from every edge to a low point in the middle (an inverted pyramid)."""
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    zb = z_top - dip - thick
    v = np.array([[x0, y0, z_top], [x1, y0, z_top], [x1, y1, z_top], [x0, y1, z_top], [cx, cy, z_top - dip],
                  [x0, y0, zb], [x1, y0, zb], [x1, y1, zb], [x0, y1, zb]], dtype=float)
    f = [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4], [5, 7, 6], [5, 8, 7],
         [0, 5, 6], [0, 6, 1], [1, 6, 7], [1, 7, 2], [2, 7, 8], [2, 8, 3], [3, 8, 5], [3, 5, 0]]
    m = trimesh.Trimesh(v, np.array(f), process=False)
    m.fix_normals()
    return m


def make_site(w, d, *, lot=False, street=False, trees=(), water=(), z=0.0) -> Site:
    """A flat rectangular site 0..w x 0..d at ground level z."""
    poly = [[0, 0], [w, 0], [w, d], [0, d]]
    nx, ny = int(w // 5) + 3, int(d // 5) + 3
    raw = {"survey_area": poly,
           "terrain": {"origin": [-5.0, -5.0], "spacing": 5.0, "nx": nx, "ny": ny, "z": [[z] * nx for _ in range(ny)]},
           "ground": [{"id": "all", "polygon": [[-5, -5], [w + 5, -5], [w + 5, d + 5], [-5, d + 5]], "layers": []}],
           "trees": list(trees), "water": list(water)}
    if lot:
        raw["lot"] = poly
    if street:
        raw["lines"] = [{"id": "street-line", "kind": "street_line", "points": [[0, 0], [w, 0]], "z": z}]
        raw["street"] = {"polygon": [[-5, -6], [w + 5, -6], [w + 5, 0], [-5, 0]], "crown_z": 0.0}
    return Site(raw)


def write_submission(out: Path, elements: list, spaces: list = (), levels: list = None, site=None):
    """elements: dicts with id, type, mesh and any design.json fields; spaces: dicts with id, type, level, polygon."""
    import ezdxf

    out.mkdir(parents=True, exist_ok=True)
    scene = trimesh.Scene()
    for e in elements:
        scene.add_geometry(e["mesh"], node_name=e["id"], geom_name=e["id"])
    scene.export(out / "model.glb")
    levels = levels or [{"id": "L0", "name": "Ground", "elevation": 0.0, "floor_to_floor": 3.0}]
    design = {"levels": levels,
              "spaces": [{k: v for k, v in s.items() if k != "polygon"} for s in spaces],
              "elements": [{k: v for k, v in e.items() if k != "mesh"} for e in elements]}
    (out / "design.json").write_text(json.dumps(design))
    (out / "plans").mkdir(exist_ok=True)
    for lv in levels:
        doc = ezdxf.new()
        doc.header["$INSUNITS"] = 6
        msp = doc.modelspace()
        for s in spaces:
            if s.get("level") != lv["id"] or s.get("polygon") is None:
                continue
            pts = [tuple(p) for p in s["polygon"]]
            msp.add_lwpolyline(pts, close=True, dxfattribs={"layer": "A-ROOM"})
            c = np.mean(np.asarray(pts, dtype=float), axis=0)
            msp.add_text(s["id"], dxfattribs={"layer": "A-ROOM", "insert": (float(c[0]), float(c[1]))})
        doc.saveas(out / "plans" / f"{lv['id']}.dxf")
    return load_submission(out, site)


def spec_for(task: str, *keys: str) -> dict:
    """The task's rules.yaml restricted to the given sections."""
    rules = yaml.safe_load((ROOT / "tasks-v2" / task / "spec" / "rules.yaml").read_text())["rules"]
    return {"rules": {k: rules[k] for k in keys}}
