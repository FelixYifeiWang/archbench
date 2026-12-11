"""Synthetic sites and submissions for test_structure.py: real `Site` objects from small site dicts,
trimesh glb with named nodes, design.json and ezdxf plans."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh
import yaml

from archbench.grader2.model import load_submission
from archbench.grader2.site import Site

ROOT = Path(__file__).resolve().parents[3]
BIG = [[-100, -100], [200, -100], [200, 200], [-100, 200]]


def box(x0, y0, z0, x1, y1, z1) -> trimesh.Trimesh:
    return trimesh.creation.box(bounds=[[x0, y0, z0], [x1, y1, z1]])


def _layer(name, a, b, kpa):
    return {"name": name, "from_depth": a, "to_depth": b, "allowable_kPa": kpa}


def make_site(kind: str, z: float = 0.0) -> Site:
    """'meadow': topsoil / 200 kPa gravel / limestone, footings >= 0.8 m. 'city': fill / 100 kPa stiff clay /
    50 kPa soft clay from 3.5 m / 2,500 kPa sand below 9 m, footings >= 1.0 m. 'stream': a rock ledge north of
    y = 10 (1,000 kPa), a stream at y 0-8 with its 100-year flood at z -1.2, a floodway at y -2-10, and a boulder at
    x 40-45, y 36-40 with its top at z +1.2 (600 kPa)."""
    n = 61
    raw = {"survey_area": [[0, 0], [60, 0], [60, 60], [0, 60]],
           "terrain": {"origin": [-30, -30], "spacing": 2.0, "nx": n, "ny": n, "z": np.full((n, n), z).tolist()}}
    if kind == "meadow":
        raw["ground"] = [{"id": "crest", "surface": "soil", "min_footing_depth": 0.8, "polygon": BIG, "layers": [
            _layer("topsoil", 0.0, 0.4, None), _layer("sand and gravel", 0.4, 2.8, 200.0),
            _layer("limestone, sound", 2.8, None, 600.0)]}]
    elif kind == "city":
        raw["ground"] = [{"id": "lot", "surface": "soil", "min_footing_depth": 1.0, "polygon": BIG, "layers": [
            _layer("fill and topsoil", 0.0, 0.5, None), _layer("stiff silty clay", 0.5, 3.5, 100.0),
            _layer("soft to firm clay, compressible", 3.5, 9.0, 50.0),
            _layer("dense tuffaceous sand", 9.0, None, 2500.0)]}]
        raw["street"] = {"crown_z": 0.0, "flood_z": 0.2}
    elif kind == "stream":
        raw["ground"] = [
            {"id": "ledge", "surface": "rock", "min_footing_depth": None,
             "polygon": [[-100, 10], [200, 10], [200, 200], [-100, 200]],
             "layers": [_layer("massive sandstone", 0.0, 4.0, 1000.0), _layer("shale", 4.0, None, None)]},
            {"id": "stream-bed", "surface": "soil", "min_footing_depth": None,
             "polygon": [[-100, -100], [200, -100], [200, 10], [-100, 10]],
             "layers": [_layer("stream gravel", 0.0, 0.6, None), _layer("sandstone, not investigated", 0.6, None, None)]}]
        raw["water"] = [{"id": "stream", "polygon": [[-100, 0], [200, 0], [200, 8], [-100, 8]],
                         "normal_z": -3.0, "flood_100yr_z": -1.2}]
        raw["flood"] = [{"id": "floodway", "kind": "floodway", "z_100yr": -1.2,
                         "polygon": [[-100, -2], [200, -2], [200, 10], [-100, 10]]}]
        raw["features"] = [{"id": "boulder", "kind": "boulder", "polygon": [[40, 36], [45, 36], [45, 40], [40, 40]],
                            "top_z": 1.2, "allowable_kPa": 600.0}]
    else:
        raise ValueError(kind)
    return Site(raw)


def spec_for(task: str, **over) -> dict:
    spec = yaml.safe_load((ROOT / "tasks-v2" / task / "spec" / "structure.yaml").read_text())
    spec["structure"].update(over)
    return spec


def el(id, type, material, mesh, **meta) -> dict:
    return {"id": id, "type": type, "material": material, "mesh": mesh, **meta}


def write_submission(out: Path, elements: list, site: Site, spaces=(), levels=None, claims=None):
    """Write model.glb, design.json and one plan per level (A-ROOM polygons from `spaces[*]['poly']`)."""
    import ezdxf

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    scene = trimesh.Scene()
    for e in elements:
        scene.add_geometry(e["mesh"], node_name=e["id"], geom_name=e["id"])
    scene.export(out / "model.glb")
    levels = levels or [{"id": "L0", "elevation": 0.0, "floor_to_floor": 3.0}]
    design = {"levels": levels,
              "spaces": [{k: v for k, v in s.items() if k != "poly"} for s in spaces],
              "elements": [{k: v for k, v in e.items() if k != "mesh"} for e in elements],
              "claims": claims or {}}
    (out / "design.json").write_text(json.dumps(design))
    (out / "plans").mkdir(exist_ok=True)
    for lv in levels:
        doc = ezdxf.new()
        doc.header["$INSUNITS"] = 6
        msp = doc.modelspace()
        for s in spaces:
            if s.get("level") == lv["id"] and s.get("poly"):
                msp.add_lwpolyline(s["poly"], close=True, dxfattribs={"layer": "A-ROOM"})
                cx, cy = np.mean(np.asarray(s["poly"], float), axis=0)
                msp.add_text(s["id"], dxfattribs={"layer": "A-ROOM", "insert": (cx, cy)})
        doc.saveas(out / "plans" / f"{lv['id']}.dxf")
    return load_submission(out, site)


def rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def walls_on_footings(x0, y0, x1, y1, z_found, z_wall_top, t=0.2, fw=0.6, fh=0.5, mat="concrete"):
    """Four walls of thickness t around a rectangle, each on a strip footing fw wide whose underside is z_found."""
    ws = [("WS", (x0, y0, x1, y0 + t)), ("WN", (x0, y1 - t, x1, y1)),
          ("WW", (x0, y0 + t, x0 + t, y1 - t)), ("WE", (x1 - t, y0 + t, x1, y1 - t))]
    out = []
    for name, (a, b, c, d) in ws:
        out.append(el(name, "wall", mat, box(a, b, z_found + fh, c, d, z_wall_top)))
        cx0, cx1 = ((a + c) / 2 - fw / 2, (a + c) / 2 + fw / 2) if c - a < d - b else (a - (fw - t) / 2, c + (fw - t) / 2)
        cy0, cy1 = ((b + d) / 2 - fw / 2, (b + d) / 2 + fw / 2) if d - b <= c - a else (b - (fw - t) / 2, d + (fw - t) / 2)
        out.append(el("F" + name[1], "foundation", "concrete", box(cx0, cy0, z_found, cx1, cy1, z_found + fh)))
    return out
