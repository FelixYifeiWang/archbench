"""Render a submission for the style judge: four axonometric views and the floor plans.

    python3 -m archbench.style.render <output_dir> <site.json> <dest_dir>

Runs in the task image (trimesh, matplotlib, ezdxf). Colours follow each element's type and
material, so the judge sees stone as stone and glass as glass. Writes view-<n>.png, plan-<level>.png
and views.json (the list of files, the element counts, or an error).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grader2.model import load_submission  # noqa: E402
from grader2.site import Site  # noqa: E402

FRAME_MARGIN = 1.25  # frame half-size over the house's half-extent
MIN_FRAME_HALF_M = 6.0
MATERIAL_RGB = {
    "concrete": (0.78, 0.78, 0.76), "masonry": (0.72, 0.42, 0.33), "stone": (0.70, 0.62, 0.50),
    "steel": (0.45, 0.47, 0.50), "timber": (0.66, 0.50, 0.33), "glass": (0.55, 0.72, 0.82),
    "render": (0.95, 0.94, 0.91), "roof_tile": (0.70, 0.36, 0.26), "soil": (0.42, 0.55, 0.30),
    "mineral_wool": (0.92, 0.88, 0.60),
}
TYPE_RGB = {"glazing": (0.55, 0.72, 0.82), "site": (0.80, 0.78, 0.72), "foundation": (0.60, 0.60, 0.58)}
VIEWS = [(-135, 28), (-45, 28), (45, 28), (135, 28)]  # (azimuth, elevation) in matplotlib's convention
MAX_FACES = 80000


def _element_colour(el) -> tuple:
    layers = el.meta.get("layers") or []
    outer = layers[-1].get("material") if layers and isinstance(layers[-1], dict) else None
    for key in (outer, el.material):
        if key and str(key).lower() in MATERIAL_RGB:
            return MATERIAL_RGB[str(key).lower()]
    return TYPE_RGB.get(el.type, (0.85, 0.84, 0.80))


def _crop_white(path: Path, pad: int = 16) -> None:
    """Trim the empty white margin a 3D axes leaves around the drawing."""
    from PIL import Image

    img = Image.open(path).convert("RGB")
    a = np.asarray(img)
    ys, xs = np.nonzero((a < 245).any(axis=2))
    if not len(xs):
        return
    box = (max(xs.min() - pad, 0), max(ys.min() - pad, 0),
           min(xs.max() + pad + 1, img.width), min(ys.max() + pad + 1, img.height))
    img.crop(box).save(path)


def render_views(sub, site, dest: Path) -> list:
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    shown = [el for el in sub.elements.values() if el.type != "foundation" and len(el.mesh.faces)]
    if not shown:
        return []
    # Frame the house, not the whole site: long drives and paving (type "site") would shrink it to a speck.
    framing = [el for el in shown if el.type != "site"] or shown
    pts = np.vstack([np.asarray(el.mesh.vertices) for el in framing])
    lo, hi = pts.min(0), pts.max(0)
    c, r = (lo + hi) / 2, max((hi - lo).max() / 2 * FRAME_MARGIN, MIN_FRAME_HALF_M)
    tris, cols = [], []
    for el in shown:
        t = np.asarray(el.mesh.triangles)
        mid = t.mean(axis=1)
        t = t[(np.abs(mid[:, 0] - c[0]) <= r) & (np.abs(mid[:, 1] - c[1]) <= r)]  # drop what lies off the frame
        if not len(t):
            continue
        base = np.array(_element_colour(el))
        alpha = 0.45 if el.type == "glazing" else 1.0
        tris.append(t)
        cols.append(np.tile(np.append(base, alpha), (len(t), 1)))
    tri = np.vstack(tris)
    col = np.vstack(cols)
    if len(tri) > MAX_FACES:
        area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        keep = np.argsort(-area)[:MAX_FACES]
        tri, col = tri[keep], col[keep]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    light = np.array([-0.4, -0.6, 0.7])
    light /= np.linalg.norm(light)
    shade = 0.55 + 0.45 * np.abs(n @ light)
    col = col.copy()
    col[:, :3] = np.clip(col[:, :3] * shade[:, None], 0, 1)
    # ground: the terrain around the building, as a faint surface
    gx = np.linspace(c[0] - r, c[0] + r, 40)
    gy = np.linspace(c[1] - r, c[1] + r, 40)
    GX, GY = np.meshgrid(gx, gy)
    GZ = site.ground_z(GX.ravel(), GY.ravel()).reshape(GX.shape) if site is not None else np.zeros_like(GX)
    files = []
    for i, (az, el) in enumerate(VIEWS):
        fig = plt.figure(figsize=(8, 6), dpi=110)
        ax = fig.add_subplot(111, projection="3d")
        if np.isfinite(GZ).any():
            ax.plot_surface(GX, GY, np.nan_to_num(GZ, nan=float(np.nanmin(GZ))), color=(0.80, 0.86, 0.74),
                            alpha=0.35, linewidth=0, shade=False)
        ax.add_collection3d(Poly3DCollection(tri, facecolors=col, edgecolors=(0.2, 0.2, 0.2, 0.15), linewidths=0.1))
        ax.set_xlim(c[0] - r, c[0] + r)
        ax.set_ylim(c[1] - r, c[1] + r)
        ax.set_zlim(c[2] - r, c[2] + r)
        ax.set_box_aspect((1, 1, 1), zoom=1.4)
        ax.view_init(elev=el, azim=az)
        ax.set_axis_off()
        fig.tight_layout(pad=0)
        f = dest / f"view-{i + 1}.png"
        fig.savefig(f, facecolor="white")
        plt.close(fig)
        _crop_white(f)
        files.append(f.name)
    return files


def render_plans(sub, dest: Path) -> list:
    files = []
    for lid in sub.level_order:
        plan = sub.plans.get(lid)
        if plan is None:
            continue
        fig, ax = plt.subplots(figsize=(7, 7), dpi=100)
        for sp in sub.spaces.values():
            if sp.level == lid and sp.polygon is not None and hasattr(sp.polygon, "exterior"):
                x, y = sp.polygon.exterior.xy
                ax.fill(x, y, color=(0.93, 0.91, 0.86), lw=0)
                p = sp.polygon.representative_point()
                ax.text(p.x, p.y, sp.name or sp.type, fontsize=6, ha="center", va="center")
        for pls, kw in ((plan.walls, dict(color="black", lw=1.2)), (plan.glazing, dict(color="#3b7fb6", lw=1.0)),
                        (plan.doors, dict(color="#b5651d", lw=0.6))):
            for pl in pls:
                ax.plot(pl[:, 0], pl[:, 1], **kw)
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.set_title(f"{lid}: {sub.levels[lid].get('name', '')}", fontsize=9)
        f = dest / f"plan-{lid}.png"
        fig.savefig(f, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        files.append(f.name)
    return files


def main() -> None:
    out_dir, site_path, dest = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    dest.mkdir(parents=True, exist_ok=True)
    info: dict = {}
    try:
        site = Site.load(site_path)
        sub = load_submission(out_dir, site)
        info["views"] = render_views(sub, site, dest)
        info["plans"] = render_plans(sub, dest)
        info["elements"] = len(sub.elements)
        info["errors"] = sub.errors
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"[:400]
    (dest / "views.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info)[:400])


if __name__ == "__main__":
    main()
