"""Render a submission's deliverables to PNG previews for the results page.

    python -m archbench.render <output_dir> <site.json> <dest_dir>

Writes axo.png (shaded axonometric of model.glb), plan-<level>.png per plan,
section.png, and model.json (Y-up, centred, mm integer mesh) for the in-page 3D viewer.
Rendering never raises: a broken file yields a placeholder note in index.json.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

TYPE_FILL = {
    "living": "#f6c98b", "dining": "#f6c98b", "kitchen": "#f2b36d",
    "bedroom": "#a9c8ec", "study": "#c3b5ea", "bathroom": "#9fd8d0", "wc": "#9fd8d0",
    "terrace": "#cfe3b4", "courtyard": "#b6dd9a", "roof_garden": "#cfe3b4", "balcony": "#cfe3b4",
    "garage": "#d8d8d8", "service": "#e4dccb", "storage": "#e4dccb", "laundry": "#e4dccb",
    "circulation": "#efefef", "stair": "#e6e6e6", "ramp": "#e6e6e6", "entrance": "#f1e3b8",
}
MAX_FACES = 60000


def _load_mesh(path: Path):
    sys.path.insert(0, str(Path(__file__).resolve().parent / "grader"))
    from grade import load_mesh  # same axis logic as the grader

    return load_mesh


def render_axo(mesh, png: Path) -> None:
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    tri = mesh.triangles
    normals = mesh.face_normals
    if len(tri) > MAX_FACES:
        keep = np.argsort(-mesh.area_faces)[:MAX_FACES]
        tri, normals = tri[keep], normals[keep]
    light = np.array([-0.45, -0.65, 0.62])
    light /= np.linalg.norm(light)
    shade = 0.45 + 0.55 * np.clip(normals @ light, 0, 1)
    up = normals[:, 2] > 0.9
    base = np.where(up[:, None], np.array([0.86, 0.84, 0.80]), np.array([0.95, 0.94, 0.91]))
    colors = np.clip(base * shade[:, None], 0, 1)
    fig = plt.figure(figsize=(7.2, 5.4), dpi=110)
    ax = fig.add_subplot(111, projection="3d")
    ax.add_collection3d(Poly3DCollection(tri, facecolors=colors, edgecolors=(0.25, 0.25, 0.25, 0.18), linewidths=0.15))
    lo, hi = mesh.bounds
    c, r = (lo + hi) / 2, (hi - lo).max() / 2
    ax.set_xlim(c[0] - r, c[0] + r)
    ax.set_ylim(c[1] - r, c[1] + r)
    ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=28, azim=-57)
    ax.set_axis_off()
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(png, transparent=False, facecolor="white")
    plt.close(fig)


def _dxf_polylines(doc, layer_prefixes):
    from ezdxf import path as ezpath

    s = {0: 1.0, 1: 0.0254, 2: 0.3048, 4: 0.001, 5: 0.01, 6: 1.0}.get(int(doc.header.get("$INSUNITS", 0) or 0), 1.0)
    out = []

    def walk(e):
        if e.dxftype() == "INSERT":
            for sub in e.virtual_entities():
                walk(sub)
            return
        if e.dxftype() in ("TEXT", "MTEXT", "HATCH", "DIMENSION", "POINT"):
            return
        layer = e.dxf.get("layer", "").upper()
        if layer_prefixes and not any(layer.startswith(p) for p in layer_prefixes):
            return
        try:
            pts = np.array([(v.x, v.y) for v in ezpath.make_path(e).flattening(0.03)]) * s
            if len(pts) >= 2:
                out.append((layer, pts))
        except Exception:
            pass

    for e in doc.modelspace():
        walk(e)
    return out, s


def render_plan(dxf: Path, design: dict, level: str, site: dict, png: Path) -> None:
    import ezdxf
    from ezdxf import recover

    try:
        doc = ezdxf.readfile(dxf)
    except Exception:
        doc, _ = recover.readfile(dxf)
    lines, s = _dxf_polylines(doc, None)
    types = {str(sp.get("id")): str(sp.get("type", "other")) for sp in design.get("spaces", [])}
    names = {str(sp.get("id")): str(sp.get("name", "")) for sp in design.get("spaces", [])}
    labels = []
    for e in doc.modelspace().query("TEXT MTEXT"):
        t = (e.plain_text() if e.dxftype() == "MTEXT" else e.dxf.text).strip()
        labels.append((t, e.dxf.insert[0] * s, e.dxf.insert[1] * s))
    fig, ax = plt.subplots(figsize=(6.4, 6.4), dpi=110)
    b = np.array(site["boundary"] + site["boundary"][:1])
    ax.plot(b[:, 0], b[:, 1], color="#9a9a9a", lw=0.8, ls=(0, (4, 3)))
    from shapely.geometry import Point, Polygon

    rooms = [(pts, Polygon(pts)) for layer, pts in lines if layer.startswith("A-ROOM") and len(pts) >= 4]
    for t, x, y in labels:
        hits = [(poly.area, i) for i, (pts, poly) in enumerate(rooms) if poly.is_valid and poly.contains(Point(x, y))]
        if hits and t in types:
            pts = rooms[min(hits)[1]][0]
            ax.fill(pts[:, 0], pts[:, 1], color=TYPE_FILL.get(types[t], "#f4f4f4"), lw=0, zorder=1)
    style = {"A-WALL": ("#111111", 1.1, 3), "A-GLAZ": ("#1f6fd1", 1.6, 4), "A-WIND": ("#1f6fd1", 1.6, 4),
             "A-DOOR": ("#8a8a8a", 0.7, 3), "A-ROOM": ("#b5a58a", 0.4, 2)}
    for layer, pts in lines:
        key = next((k for k in style if layer.startswith(k)), None)
        color, lw, z = style.get(key, ("#c9c9c9", 0.5, 2))
        ax.plot(pts[:, 0], pts[:, 1], color=color, lw=lw, zorder=z, solid_capstyle="butt")
    xs = np.concatenate([p[:, 0] for _, p in lines]) if lines else np.array([0, 1])
    ys = np.concatenate([p[:, 1] for _, p in lines]) if lines else np.array([0, 1])
    span = max(np.ptp(xs), np.ptp(ys), 1.0)
    fs = max(4.5, min(7.5, 160 / span))
    for t, x, y in labels:
        if t in names:
            ax.text(x, y, names[t] or t, fontsize=fs, ha="center", va="center", color="#222", zorder=6)
    pad = 0.06 * span
    ax.set_xlim(xs.min() - pad, xs.max() + pad)
    ax.set_ylim(ys.min() - pad, ys.max() + pad)
    ax.set_aspect("equal")
    ax.set_axis_off()
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(png, facecolor="white")
    plt.close(fig)


def render_section(dxf: Path, png: Path) -> None:
    import ezdxf
    from ezdxf import recover

    try:
        doc = ezdxf.readfile(dxf)
    except Exception:
        doc, _ = recover.readfile(dxf)
    lines, _ = _dxf_polylines(doc, None)
    fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=110)
    for _, pts in lines:
        ax.plot(pts[:, 0], pts[:, 1], color="#111", lw=0.9)
    ax.set_aspect("equal")
    ax.set_axis_off()
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(png, facecolor="white")
    plt.close(fig)


def render_all(out_dir: Path, site: dict, dest: Path) -> dict:
    dest.mkdir(parents=True, exist_ok=True)
    idx: dict = {"plans": [], "notes": []}
    design = {}
    try:
        design = json.loads((out_dir / "design.json").read_text())
    except Exception as exc:
        idx["notes"].append(f"design.json: {type(exc).__name__}")
    glb = out_dir / "model.glb"
    if glb.exists():
        try:
            import trimesh
            from shapely.geometry import Polygon

            mesh, _ = _load_mesh(glb)(glb, Polygon(site["boundary"]))
            render_axo(mesh, dest / "axo.png")
            idx["axo"] = "axo.png"
            m = mesh.copy()
            m.apply_translation(-np.array([*(m.bounds[0][:2] + m.bounds[1][:2]) / 2, m.bounds[0][2]]))
            m.apply_transform(np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=float))
            m.merge_vertices()
            # Y-up, centred, millimetre integers: a plain JSON mesh the results page turns into three.js geometry
            mesh_json = {"unit": 0.001, "positions": np.rint(m.vertices * 1000).astype(int).ravel().tolist(),
                         "indices": m.faces.astype(int).ravel().tolist()}
            (dest / "model.json").write_text(json.dumps(mesh_json, separators=(",", ":")))
            idx["mesh"] = "model.json"
            idx["faces"] = int(len(mesh.faces))
        except Exception as exc:
            idx["notes"].append(f"model: {type(exc).__name__}: {exc}"[:200])
    levels = sorted(design.get("levels", []), key=lambda lv: float(lv.get("elevation", 0) or 0))
    plan_files = {p.stem.lower(): p for p in (out_dir / "plans").glob("*.dxf")} if (out_dir / "plans").is_dir() else {}
    for lv in levels:
        lid = str(lv.get("id"))
        f = plan_files.get(lid.lower())
        if f is None:
            continue
        try:
            name = f"plan-{''.join(ch for ch in lid if ch.isalnum()) or 'x'}.png"
            render_plan(f, design, lid, site, dest / name)
            idx["plans"].append({"level": lid, "name": str(lv.get("name", lid)), "elevation": lv.get("elevation"), "png": name})
        except Exception as exc:
            idx["notes"].append(f"plan {lid}: {type(exc).__name__}: {exc}"[:200])
    secs = sorted((out_dir / "sections").glob("*.dxf")) if (out_dir / "sections").is_dir() else []
    if secs:
        try:
            render_section(secs[0], dest / "section.png")
            idx["section"] = "section.png"
        except Exception as exc:
            idx["notes"].append(f"section: {type(exc).__name__}: {exc}"[:200])
    (dest / "index.json").write_text(json.dumps(idx, indent=1))
    return idx


if __name__ == "__main__":
    print(json.dumps(render_all(Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()), Path(sys.argv[3]))))
