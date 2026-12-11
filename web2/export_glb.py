"""Export light viewer GLBs for the results page (data/glb/), one per graded trial plus one site per brief.

Runs on the host inside the task image, with the grader source mounted read-only:

    docker run --rm --cpus 4 --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONPATH=/src \
        -v ~/archbench/src:/src:ro -v ~/archbench/jobs:/jobs:ro -v ~/archbench/web2x:/x \
        archbench-env:0.2 python3 /x/export_glb.py --results /x/results.json --jobs /jobs \
        --tasks /src/tasks-v2 --out /x/glb

Each trial file holds the building as the grader reads it (grader2.model.load_submission): one mesh per
element type with node extras {"type": ...}; door glass counts as a door, as in the walk module. Closed
solids (watertight, wound outwards) are kept apart with extras {"closed": true}, so the page can draw the
faces a cut opens as solid poche; open meshes stay as they came. The
site file of a brief holds the terrain, water, trees, neighbours, street and site features. Both are
Y-up (three.js): site (x east, y north, z up) -> (x, z, -y). index.json lists the files with byte sizes,
the levels, the building's focus box and the walk start points (the entrance space and the site access).
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import time
from pathlib import Path

import numpy as np

from archbench.grader2.model import load_submission
from archbench.grader2.site import Site
from archbench.grader2.walk import _is_door_glass

COLORS = {  # rgba, linear-ish; the page re-colours by type, these keep the file readable elsewhere
    "slab": (0.80, 0.78, 0.74, 1), "roof": (0.55, 0.55, 0.56, 1), "wall": (0.95, 0.94, 0.91, 1),
    "column": (0.85, 0.83, 0.80, 1), "beam": (0.75, 0.73, 0.69, 1), "stair": (0.80, 0.63, 0.42, 1),
    "ramp": (0.80, 0.70, 0.52, 1), "guard": (0.35, 0.34, 0.33, 1), "glazing": (0.55, 0.66, 0.74, 0.35),
    "door": (0.72, 0.36, 0.17, 1), "foundation": (0.50, 0.49, 0.47, 1), "site": (0.76, 0.73, 0.66, 1),
    "fixture": (0.70, 0.75, 0.68, 1), "other": (0.78, 0.76, 0.73, 1),
    "terrain": (0.72, 0.76, 0.62, 1), "water": (0.45, 0.62, 0.72, 0.6), "trunk": (0.42, 0.33, 0.25, 1),
    "crown": (0.50, 0.62, 0.42, 1), "neighbour": (0.85, 0.84, 0.82, 1), "street": (0.55, 0.55, 0.55, 1),
    "feature": (0.66, 0.62, 0.56, 1), "boundary": (0.78, 0.22, 0.12, 1),
}
MAX_BYTES = 1_500_000
POCHE = {"slab", "roof", "wall", "column", "beam", "stair", "ramp", "foundation", "guard", "fixture", "other", "site"}
CONIFER = ("hemlock", "pine", "spruce", "fir", "cedar", "larch", "yew", "cypress")


def yup(v: np.ndarray) -> np.ndarray:
    """Site coordinates (z up) to glTF / three.js (y up): (x, y, z) -> (x, z, -y). A rotation: winding kept."""
    v = np.asarray(v, dtype=float).reshape(-1, 3)
    return np.column_stack([v[:, 0], v[:, 2], -v[:, 1]])


def weld(vertices: np.ndarray, faces: np.ndarray, tol: float = 0.001):
    """Merge vertices closer than `tol` (grid snap) and drop degenerate and repeated triangles."""
    if len(faces) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    q = np.round(vertices / tol).astype(np.int64)
    uniq, inv = np.unique(q, axis=0, return_inverse=True)
    f = inv.reshape(-1)[faces]
    ok = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
    f = f[ok]
    _, first = np.unique(np.sort(f, axis=1), axis=0, return_index=True)
    f = f[np.sort(first)]
    used = np.unique(f)
    remap = np.full(len(uniq), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return uniq[used] * tol, remap[f]


# ---------------------------------------------------------------- GLB writer
def write_glb(path: Path, parts: list, extras: dict) -> int:
    """parts: dicts with name, type, pos (N,3 float, y up), idx (M,k int; k=3 triangles, k=2 lines)."""
    bin_ = bytearray()
    views, accessors, meshes, nodes, materials, mat_of = [], [], [], [], [], {}

    def add_view(data: bytes, target: int) -> int:
        while len(bin_) % 4:
            bin_.append(0)
        views.append({"buffer": 0, "byteOffset": len(bin_), "byteLength": len(data), "target": target})
        bin_.extend(data)
        return len(views) - 1

    for p in parts:
        pos = np.asarray(p["pos"], dtype=np.float32)
        idx = np.asarray(p["idx"], dtype=np.int64)
        if len(pos) == 0 or len(idx) == 0:
            continue
        t = p["type"]
        if t not in mat_of:
            r, g, b, a = COLORS.get(t, COLORS["other"])
            m = {"name": t, "doubleSided": True,
                 "pbrMetallicRoughness": {"baseColorFactor": [r, g, b, a], "metallicFactor": 0.0, "roughnessFactor": 1.0}}
            if a < 1:
                m["alphaMode"] = "BLEND"
            materials.append(m)
            mat_of[t] = len(materials) - 1
        pv = add_view(pos.tobytes(), 34962)
        accessors.append({"bufferView": pv, "componentType": 5126, "count": len(pos), "type": "VEC3",
                          "min": pos.min(0).tolist(), "max": pos.max(0).tolist()})
        pa = len(accessors) - 1
        small = len(pos) < 65536
        flat = idx.reshape(-1).astype(np.uint16 if small else np.uint32)
        iv = add_view(flat.tobytes(), 34963)
        accessors.append({"bufferView": iv, "componentType": 5123 if small else 5125, "count": int(flat.size),
                          "type": "SCALAR"})
        mode = 4 if idx.shape[1] == 3 else 1
        meshes.append({"name": p["name"], "primitives": [{"attributes": {"POSITION": pa}, "indices": len(accessors) - 1,
                                                          "material": mat_of[t], "mode": mode}]})
        nodes.append({"name": p["name"], "mesh": len(meshes) - 1, "extras": {"type": t, **p.get("extras", {})}})
    while len(bin_) % 4:
        bin_.append(0)
    gltf = {"asset": {"version": "2.0", "generator": "archbench web2/export_glb.py"},
            "scene": 0, "scenes": [{"nodes": list(range(len(nodes))), "extras": extras}],
            "nodes": nodes, "meshes": meshes, "materials": materials, "accessors": accessors,
            "bufferViews": views, "buffers": [{"byteLength": len(bin_)}]}
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    total = 12 + 8 + len(js) + 8 + len(bin_)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<III", 0x46546C67, 2, total))
        fh.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        fh.write(struct.pack("<II", len(bin_), 0x004E4942) + bytes(bin_))
    return total


# ---------------------------------------------------------------- site
def _extrude(poly_xy, z0: float, z1: float):
    import trimesh
    from shapely.geometry import Polygon

    m = trimesh.creation.extrude_polygon(Polygon(poly_xy).buffer(0), max(0.05, z1 - z0))
    m.apply_translation([0, 0, z0])
    return m


def _flat(poly_xy, z: float):
    import trimesh
    from shapely.geometry import Polygon

    v2, f = trimesh.creation.triangulate_polygon(Polygon(poly_xy).buffer(0), engine="earcut")
    return np.column_stack([v2, np.full(len(v2), z)]), f


def _ground_min(site: Site, poly_xy) -> float:
    p = np.asarray(poly_xy, dtype=float)
    xs = np.linspace(p[:, 0].min(), p[:, 0].max(), 8)
    ys = np.linspace(p[:, 1].min(), p[:, 1].max(), 8)
    gx, gy = np.meshgrid(xs, ys)
    z = site.ground_z(gx.ravel(), gy.ravel())
    z = z[np.isfinite(z)]
    return float(z.min()) if len(z) else 0.0


def site_parts(site: Site) -> list:
    import trimesh

    out = []
    t = site.terrain_mesh()
    out.append({"name": "terrain", "type": "terrain", "pos": yup(t.vertices), "idx": t.faces})
    for w in site.water:
        v, f = _flat(w["polygon"], float(w.get("normal_z", 0.0)))
        out.append({"name": f"water {w['id']}", "type": "water", "pos": yup(v), "idx": f})
    if site.street:
        v, f = _flat(site.street["polygon"], float(site.street.get("crown_z", 0.0)) + 0.02)
        out.append({"name": "street", "type": "street", "pos": yup(v), "idx": f})
    for nb in site.neighbours:
        z0 = float(nb.get("base_z", 0.0))
        m = _extrude(nb["polygon"], z0 - 0.3, z0 + float(nb.get("height", 6.0)))
        out.append({"name": f"neighbour {nb['id']}", "type": "neighbour", "pos": yup(m.vertices), "idx": m.faces,
                    "extras": {"closed": True}})
    for ft in site.features:
        if ft.get("kind") not in ("boulder", "cottage") or ft.get("top_z") is None:
            continue
        m = _extrude(ft["polygon"], _ground_min(site, ft["polygon"]) - 0.3, float(ft["top_z"]))
        out.append({"name": f"feature {ft['id']}", "type": "feature", "pos": yup(m.vertices), "idx": m.faces,
                    "extras": {"closed": True}})
    trunks, crowns = [], []
    for tr in site.trees:
        x, y = float(tr["x"]), float(tr["y"])
        g = float(site.ground_z(x, y))
        g = 0.0 if not math.isfinite(g) else g
        h = float(tr.get("height", 8.0))
        r = float(tr.get("crown_r", 3.0))
        tk = trimesh.creation.cylinder(radius=max(0.08, float(tr.get("trunk_d", 0.3)) / 2), height=h * 0.6, sections=8)
        tk.apply_translation([x, y, g + h * 0.3])
        trunks.append(tk)
        if any(c in str(tr.get("species", "")).lower() for c in CONIFER):
            cr = trimesh.creation.cone(radius=r, height=h * 0.8, sections=10)
            cr.apply_translation([x, y, g + h * 0.2])
        else:
            cr = trimesh.creation.icosphere(subdivisions=1, radius=r)
            cr.apply_scale([1, 1, 0.85])
            cr.apply_translation([x, y, g + max(h - r * 0.85, r * 0.85 + 1.2)])
        crowns.append(cr)
    if trunks:
        m = trimesh.util.concatenate(trunks)
        out.append({"name": "trunks", "type": "trunk", "pos": yup(m.vertices), "idx": m.faces})
        m = trimesh.util.concatenate(crowns)
        out.append({"name": "crowns", "type": "crown", "pos": yup(m.vertices), "idx": m.faces})
    ring = site.lot if site.lot is not None else site.survey_area
    pts = np.asarray(ring.exterior.coords)
    dense = []
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(1, int(math.ceil(np.linalg.norm(b - a) / 1.0)))
        dense.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
    dense = np.vstack(dense)
    z = site.ground_z(dense[:, 0], dense[:, 1])
    z = np.where(np.isfinite(z), z, 0.0) + 0.06
    n = len(dense)
    out.append({"name": "lot boundary", "type": "boundary", "pos": yup(np.column_stack([dense, z])),
                "idx": np.column_stack([np.arange(n), (np.arange(n) + 1) % n])})
    return out


# ---------------------------------------------------------------- trial
def _start_points(sub, site: Site) -> dict:
    acc = site.access[0] if site.access else None
    access = None
    if acc:
        x, y = (float(c) for c in acc["point"][:2])
        z = acc.get("z")
        if z is None:
            z = float(site.ground_z(x, y))
        access = [x, y, float(z)]
    entrance = None
    for kind in ("entrance", "hall"):
        cands = [s for s in sub.spaces_of(kind) if s.polygon is not None and not s.polygon.is_empty]
        if cands:
            s = min(cands, key=lambda s: sub.elevation(s.level) if math.isfinite(sub.elevation(s.level)) else 1e9)
            p = s.polygon.representative_point()
            z = sub.elevation(s.level)
            entrance = [float(p.x), float(p.y), float(z if math.isfinite(z) else 0.0)]
            break
    return {"access": yup([access])[0].round(3).tolist() if access else None,
            "entrance": yup([entrance])[0].round(3).tolist() if entrance else None}


def _solid(mesh):
    """(mesh, closed): a closed mesh is welded and wound outwards, so the page can draw its cut faces solid."""
    m = mesh.copy()
    m.merge_vertices()
    if not (m.is_watertight and m.is_winding_consistent):
        return mesh, False
    if m.volume < 0:
        m.invert()
    return m, True


def trial_parts(sub, site: Site):
    import trimesh

    groups: dict = {}
    for e in sub.elements.values():
        t = e.type
        if t == "glazing" and _is_door_glass(e):
            t = "door"
        m, closed = _solid(e.mesh) if t in POCHE else (e.mesh, False)
        groups.setdefault((t, closed), []).append(m)
    parts, tris = [], {}
    for t, closed in sorted(groups):
        m = trimesh.util.concatenate(groups[(t, closed)])
        v, f = weld(np.asarray(m.vertices, dtype=float), np.asarray(m.faces, dtype=np.int64))
        if len(f) == 0:
            continue
        parts.append({"name": t + (" closed" if closed else ""), "type": t, "pos": yup(v), "idx": f,
                      "extras": {"closed": True} if closed else {}})
        tris[t] = tris.get(t, 0) + int(len(f))
    allv = np.vstack([p["pos"] for p in parts]) if parts else np.zeros((0, 3))
    if len(allv):
        from shapely import contains_xy

        near = contains_xy(site.survey_area.buffer(40.0), allv[:, 0], -allv[:, 2])
        fv = allv[near] if near.any() else allv
        focus = np.concatenate([fv.min(0), fv.max(0)]).round(3).tolist()
    else:
        focus = None
    return parts, tris, focus


def export_trial(t: dict, jobs: Path, site: Site, out: Path) -> dict:
    out_dir = jobs / t["job"] / t["id"] / "artifacts" / "app" / "output"
    if not (out_dir / "model.glb").exists() and not (out_dir / "model.gltf").exists():
        raise FileNotFoundError(f"no model in {out_dir}")
    sub = load_submission(out_dir, site)
    parts, tris, focus = trial_parts(sub, site)
    if not parts:
        raise ValueError("no elements: " + "; ".join(sub.errors)[:200])
    levels = [{"id": lid, "name": str(sub.levels[lid].get("name", lid))[:40], "y": round(sub.elevation(lid), 3)}
              for lid in sub.level_order]
    start = _start_points(sub, site)
    extras = {"trial": t["id"], "task": t["task"], "levels": levels, "start": start, "focus": focus,
              "up_axis": sub.up_axis_note, "site_file": f"site-{t['task']}.glb"}
    path = out / f"{t['id']}.glb"
    size = write_glb(path, parts, extras)
    if size > MAX_BYTES:  # weld at 1 cm instead of 1 mm; drops sliver detail, keeps the form
        parts = [dict(p, **dict(zip(("pos", "idx"), _reweld(p)))) for p in parts]
        size = write_glb(path, [p for p in parts if len(p["idx"])], extras)
    return {"file": path.name, "bytes": size, "task": t["task"], "types": tris, "levels": levels,
            "start": start, "focus": focus}


def _reweld(p: dict):
    v = np.column_stack([p["pos"][:, 0], -p["pos"][:, 2], p["pos"][:, 1]])
    v, f = weld(v, p["idx"], tol=0.01)
    return yup(v), f


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="", help="comma-separated trial ids (default: every eligible trial)")
    a = ap.parse_args()
    res = json.loads(Path(a.results).read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = set(res.get("jobs") or [])
    only = {s for s in a.only.split(",") if s}
    trials = [t for t in res["trials"] if t.get("job") in jobs
              and ((t.get("gate") or {}).get("passed") or (t.get("score") or 0) > 0)
              and (not only or t["id"] in only)]
    index_path = out / "index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {"version": 1, "sites": {}, "trials": {}}
    sites: dict = {}
    for task in sorted({t["task"] for t in trials}):
        site = Site.load(Path(a.tasks) / task / "site.json")
        sites[task] = site
        p = out / f"site-{task}.glb"
        size = write_glb(p, site_parts(site), {"task": task})
        index["sites"][task] = {"file": p.name, "bytes": size}
        print(f"site {task}: {size / 1e3:.0f} kB", flush=True)
    failed = []
    for i, t in enumerate(trials, 1):
        t0 = time.time()
        try:
            index["trials"][t["id"]] = export_trial(t, Path(a.jobs), sites[t["task"]], out)
            e = index["trials"][t["id"]]
            print(f"[{i}/{len(trials)}] {t['id']}: {e['bytes'] / 1e3:.0f} kB, {sum(e['types'].values())} tris, "
                  f"{time.time() - t0:.1f}s", flush=True)
        except Exception as exc:
            failed.append(t["id"])
            index["trials"].pop(t["id"], None)
            print(f"[{i}/{len(trials)}] {t['id']}: FAILED {type(exc).__name__}: {exc}"[:300], flush=True)
    index["generated"] = time.strftime("%Y-%m-%d %H:%M")
    index_path.write_text(json.dumps(index, separators=(",", ":")))
    total = sum(e["bytes"] for e in index["trials"].values()) + sum(e["bytes"] for e in index["sites"].values())
    print(f"done: {len(index['trials'])} trials, {len(index['sites'])} sites, {total / 1e6:.1f} MB; failed {failed}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
