"""Planning and site rules, the envelope and the roofs, each measured as the task's regulations define it.

    checks = rules.run(sub, site, spec)            # spec["rules"]: tasks-v2/<task>/spec/rules.yaml
    h = rules.building_height(sub, site, spec)     # the height as the task's regulation measures it (m)

Which checks run is set by the sections of `spec["rules"]`; each section holds its limits, its `source`
and optionally `name` and `weight`. Everything is measured on model.glb; design.json and the plans
give only labels: element and space types, materials and layers, declared capacities, and the room
polygons of the plans.
"""
from __future__ import annotations

import heapq
import math
import re
from types import SimpleNamespace

import numpy as np

from .model import OPAQUE, OPEN_TYPES, Check, RayScene, clamp01, ramp_score, sample_polygon

GROUP = "rules"
BUILDING = frozenset({"slab", "roof", "wall", "column", "beam", "stair", "ramp", "guard", "glazing", "door", "other"})
FENCE_RE = re.compile(r"fence|gate|pagar", re.I)
EXEMPT_RE = re.compile(r"chimney|chemin|flue|antenna|aerial|solar|equipment|technical|hvac|condenser|vent\b", re.I)
TANK_RE = re.compile(r"tank|tandon|toren|cistern", re.I)
WELL_RE = re.compile(r"infiltrat|sumur|resapan|biopor|bioswale|soakaway", re.I)
SEPTIC_RE = re.compile(r"septic|septik", re.I)

CONDUCTIVITY = {"concrete": 2.3, "masonry": 0.7, "stone": 2.3, "steel": 50.0, "timber": 0.13, "glass": 1.0,
                "mineral_wool": 0.035, "render": 0.8, "roof_tile": 1.0, "soil": 1.5}   # contract.md materials
GLASS_U = {"single": 5.8, "double": 1.3, "triple": 0.8}
RSI = {"wall": 0.13, "window": 0.13, "roof": 0.10, "floor": 0.17}
RSE = 0.04
N8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


# ---------------------------------------------------------------- entry points
def run(sub, site, spec) -> list:
    cfg = (spec or {}).get("rules") or {}
    ctx = _Ctx(sub, site, cfg)
    out: list = []
    for key, fn in CHECKS:
        c = cfg.get(key)
        if not isinstance(c, dict) or c.get("enabled", True) is False:
            continue
        try:
            got = fn(ctx, c)
        except Exception as exc:  # a check never takes the module down
            got = [Check(c.get("name", key), GROUP, 0.0, f"could not measure: {type(exc).__name__}: {exc}"[:300])]
        for ch in got:
            ch.group = GROUP
            if not ch.source:
                ch.source = str(c.get("source", ""))
            if "weight" in c and ch.weight != 0.0:
                ch.weight = float(c["weight"])
        out += got
    ns = cfg.get("not_scored") or []
    if ns:
        items = []
        for r in ns:
            if isinstance(r, dict):
                items.append(f"{r.get('rule', '?')} ({r.get('source', '')}): {r.get('reason', '')}")
            else:
                items.append(str(r))
        out.append(Check("not scored", GROUP, 1.0, "not scored, listed for the report: " + "; ".join(items),
                         weight=0.0, source="regulations"))
    return out


def building_height(sub, site, spec) -> float:
    """Height in metres as the task's regulation measures it (for the honesty check of the claims).

    For a storey rule (city) the height is the highest point above the mean ground along the perimeter,
    unless `rules.height.claim_method` says otherwise."""
    cfg = (spec or {}).get("rules") or {}
    c = cfg.get("height") or {}
    ctx = _Ctx(sub, site, cfg)
    method = c.get("claim_method") or c.get("method", "perimeter_mean")
    if method == "storeys":
        method = "perimeter_mean"
    try:
        if method == "above_ground_grid":
            return float(_height_grid(ctx, c)[0])
        return float(_height_perimeter(ctx, c)[0])
    except Exception:
        return float("nan")


# ---------------------------------------------------------------- geometry helpers
def _label(el) -> str:
    m = el.meta if isinstance(el.meta, dict) else {}
    return " ".join(str(x) for x in (el.id, m.get("what", ""), m.get("name", "")))


def _is_fence(el) -> bool:
    return el.type in ("wall", "guard", "site", "column", "door", "other") and bool(FENCE_RE.search(_label(el)))


def _is_exempt(el) -> bool:
    return el.type == "fixture" or bool(EXEMPT_RE.search(_label(el)))


def _empty():
    from shapely.geometry import Polygon

    return Polygon()


def _project_tris(tri) -> object:
    """Union of the plan projection of triangles (n, 3, >=2)."""
    import shapely

    if len(tri) == 0:
        return _empty()
    t = np.asarray(tri, dtype=float)[:, :, :2]
    e1, e2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    a = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    t = t[a > 1e-8]
    if len(t) == 0:
        return _empty()
    polys = shapely.polygons(np.concatenate([t, t[:, :1]], axis=1))
    u = shapely.union_all(polys, grid_size=1e-4)
    return u if u.is_valid else u.buffer(0)


def _project(mesh) -> object:
    if mesh is None or len(mesh.faces) == 0:
        return _empty()
    tri = mesh.vertices[mesh.faces]
    if mesh.is_watertight:  # in a closed mesh the faces of one orientation cover the whole projection
        nz = mesh.face_normals[:, 2]
        up = nz > 1e-6
        tri = tri[up] if up.sum() >= (nz < -1e-6).sum() * 0.5 and up.any() else tri
    return _project_tris(tri)


def _union(geoms) -> object:
    import shapely

    gs = [g for g in geoms if g is not None and not g.is_empty]
    if not gs:
        return _empty()
    u = shapely.union_all(gs, grid_size=1e-4)
    return u if u.is_valid else u.buffer(0)


def _polys(geom) -> list:
    if geom is None or geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [geom]
    return [g for g in getattr(geom, "geoms", []) if g.geom_type == "Polygon"]


def _clip(mesh, normal, origin):
    """Part of the mesh on the side the normal points to (no cap); None if nothing is left."""
    import trimesh

    try:
        m = trimesh.intersections.slice_mesh_plane(mesh, plane_normal=np.asarray(normal, float),
                                                    plane_origin=np.asarray(origin, float), cap=False)
    except Exception:
        return None
    return m if m is not None and len(m.faces) else None


def _clip_z(mesh, z_max):
    return _clip(mesh, [0.0, 0.0, -1.0], [0.0, 0.0, z_max])


def _sample_ring(geom, step: float) -> np.ndarray:
    pts = []
    for p in _polys(geom):
        for ring in [p.exterior, *p.interiors]:
            n = max(4, int(math.ceil(ring.length / step)))
            for k in range(n):
                q = ring.interpolate(k * ring.length / n)
                pts.append((q.x, q.y))
    return np.array(pts, dtype=float).reshape(-1, 2)


def _shim_scene(els) -> RayScene:
    return RayScene(SimpleNamespace(elements={e.id: e for e in els}, site=None), with_terrain=False)


def _f(x, default=float("nan")) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _fmt_ids(ids, n=6) -> str:
    ids = list(ids)
    return ", ".join(ids[:n]) + (f" and {len(ids) - n} more" if len(ids) > n else "")


def _vert_area(el) -> float:
    """Area of one face of a wall-like element: half its near-vertical faces."""
    m = el.mesh
    nz = np.abs(m.face_normals[:, 2])
    return float(m.area_faces[nz < 0.3].sum()) / 2.0


def _edges(poly) -> list:
    """Straight edges (a, b) of a polygon's exterior, counter-clockwise, collinear vertices merged."""
    from shapely.geometry.polygon import orient

    p = orient(poly, 1.0)
    c = np.asarray(p.exterior.coords, dtype=float)[:-1]
    keep = []
    n = len(c)
    for i in range(n):
        p0, p1, p2 = c[i - 1], c[i], c[(i + 1) % n]
        d1, d2 = p1 - p0, p2 - p1
        cross = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(cross) > 1e-6 * (np.linalg.norm(d1) * np.linalg.norm(d2) + 1e-12):
            keep.append(p1)
    c = np.array(keep) if len(keep) >= 3 else c
    return [(c[i], c[(i + 1) % len(c)]) for i in range(len(c))]


# ---------------------------------------------------------------- site access (tolerant of the site format)
def _get(obj, *keys, default=None):
    for k in keys:
        v = obj.get(k) if isinstance(obj, dict) else getattr(obj, k, None)
        if v is not None:
            return v
    return default


def _to_poly(obj):
    from shapely.geometry import Polygon
    from shapely.geometry.base import BaseGeometry

    if obj is None:
        return None
    if isinstance(obj, BaseGeometry):
        if obj.geom_type in ("Polygon", "MultiPolygon"):
            return obj if obj.is_valid else obj.buffer(0)
        return None
    if isinstance(obj, dict):
        return _to_poly(_get(obj, "polygon", "boundary", "coords", "points", "outline"))
    try:
        a = np.asarray(obj, dtype=float)
        if a.ndim == 2 and a.shape[0] >= 3 and a.shape[1] >= 2:
            p = Polygon(a[:, :2])
            return p if p.is_valid else p.buffer(0)
    except (TypeError, ValueError):
        pass
    try:  # a list of polygons
        parts = [_to_poly(o) for o in obj]
        parts = [p for p in parts if p is not None and not p.is_empty]
        return _union(parts) if parts else None
    except TypeError:
        return None


def _to_line(obj):
    from shapely.geometry import LineString, MultiLineString
    from shapely.geometry.base import BaseGeometry

    if obj is None:
        return None
    if isinstance(obj, BaseGeometry):
        if obj.geom_type in ("LineString", "MultiLineString", "LinearRing"):
            return obj
        if obj.geom_type in ("Polygon", "MultiPolygon"):
            return obj.boundary
        return None
    if isinstance(obj, dict):
        return _to_line(_get(obj, "line", "coords", "points", "polyline", "boundary", "edge"))
    try:
        a = np.asarray(obj, dtype=float)
        if a.ndim == 2 and a.shape[0] >= 2:
            return LineString(a[:, :2])
    except (TypeError, ValueError):
        pass
    try:
        parts = [_to_line(o) for o in obj]
        parts = [p for p in parts if p is not None and p.geom_type == "LineString"]
        return MultiLineString(parts) if parts else None
    except TypeError:
        return None


def _site_line(site, *kinds):
    """Union of the site's lines of the given kinds (site.lines: list of {id, kind, points}, or a dict)."""
    from shapely.ops import unary_union

    lines = getattr(site, "lines", None) or []
    found = []
    if isinstance(lines, dict):
        found = [_to_line(lines[k]) for k in kinds if lines.get(k) is not None]
    else:
        for ln in lines:
            if isinstance(ln, dict) and (ln.get("kind") in kinds or ln.get("id") in kinds):
                found.append(_to_line(ln))
    found = [f for f in found if f is not None]
    return unary_union(found) if found else None


def _trees(site) -> list:
    raw = getattr(site, "trees", None)
    if raw is None:
        raw = (getattr(site, "raw", None) or {}).get("trees", [])
    out = []
    for i, t in enumerate(raw or []):
        xy = _get(t, "xy", "pos", "position", "center", "centre", "trunk_xy")
        if xy is None and _get(t, "x") is not None:
            xy = (_get(t, "x"), _get(t, "y"))
        if xy is None:
            continue
        r = _f(_get(t, "trunk_r", "trunk_radius"))
        if not math.isfinite(r):
            r = 0.5 * _f(_get(t, "trunk_d", "trunk_diameter", "trunk_dia", "dbh"), 0.5)
        crown_z = _f(_get(t, "crown_base_z"))
        crown_h = _f(_get(t, "crown_base", "crown_base_m", "crown_base_height", "canopy_base"))
        prot = _get(t, "protected", "keep")
        out.append(SimpleNamespace(id=str(_get(t, "id", "name", default=f"T{i + 1}")), x=float(xy[0]), y=float(xy[1]),
                                   r=r, height=_f(_get(t, "height")), crown_r=_f(_get(t, "crown_r", "crown_radius", "canopy_radius"), 0.0),
                                   crown_z=crown_z, crown_h=crown_h, protected=True if prot is None else bool(prot)))
    return out


def _water_poly(site):
    """Normal-water polygons of the site, if the site gives them as polygons."""
    for attr in ("water", "water_polygons", "stream"):
        p = _to_poly(getattr(site, attr, None)) if not callable(getattr(site, attr, None)) else None
        if p is not None and not p.is_empty:
            return p
    feats = getattr(site, "features", None)
    raw = getattr(site, "raw", None) or {}
    found = []

    def visit(obj, key=""):
        if isinstance(obj, dict):
            tag = " ".join(str(obj.get(k, "")) for k in ("type", "kind", "name", "id")) + " " + key
            if re.search(r"water|stream|channel|river|pool", tag, re.I) and not re.search(r"flood|spring", tag, re.I):
                p = _to_poly(obj)
                if p is not None and not p.is_empty:
                    found.append(p)
                    return
            for k, v in obj.items():
                visit(v, str(k))
        elif isinstance(obj, list):
            for v in obj:
                visit(v, key)

    visit(feats if feats is not None else {}, "features")
    if not found:
        visit({k: v for k, v in raw.items() if k in ("water", "stream", "streams", "features", "zones")})
    return _union(found) if found else None


# ---------------------------------------------------------------- shared context
class _Ctx:
    def __init__(self, sub, site, cfg):
        self.sub, self.site, self.cfg = sub, site, cfg
        self._proj: dict = {}
        self._cache: dict = {}

    # ---- elements
    def els(self, *types) -> list:
        return [e for e in self.sub.elements.values()
                if (not types or e.type in types) and e.mesh is not None and len(e.mesh.faces)]

    def building(self) -> list:
        return [e for e in self.els(*BUILDING) if not _is_fence(e)]

    def proj(self, el):
        if el.id not in self._proj:
            try:
                self._proj[el.id] = _project(el.mesh)
            except Exception:
                self._proj[el.id] = _empty()
        return self._proj[el.id]

    def union(self, els):
        return _union([self.proj(e) for e in els])

    @property
    def footprint(self):
        if "fp" not in self._cache:
            eaves = _f((self.cfg.get("footprint") or {}).get("eaves_excluded_m"), 0.0)
            b = self.building()
            if eaves > 0:
                rest = self.union([e for e in b if e.type != "roof"])
                roofs = self.union([e for e in b if e.type == "roof"])
                eave_band = rest.buffer(eaves).difference(rest)
                self._cache["fp"] = _union([rest, roofs.difference(eave_band)])
            else:
                self._cache["fp"] = self.union(b)
        return self._cache["fp"]

    # ---- site
    def ground(self, x, y) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        shape = np.broadcast(x, y).shape
        f = getattr(self.site, "ground_z", None)
        if f is None:
            return np.zeros(shape)
        z = None
        try:
            z = np.asarray(f(x, y), dtype=float)
            if z.shape != shape:
                z = np.broadcast_to(z, shape).astype(float) if z.size in (1,) else None
        except Exception:
            z = None
        if z is None:
            xx, yy = np.broadcast_arrays(x, y)
            z = np.array([_f(f(float(a), float(b)), np.nan) for a, b in zip(xx.ravel(), yy.ravel())]).reshape(shape)
        if not np.isfinite(z).all():
            fill = np.nanmean(z) if np.isfinite(z).any() else 0.0
            z = np.where(np.isfinite(z), z, fill)
        return z

    @property
    def survey(self):
        return _to_poly(getattr(self.site, "survey_area", None))

    @property
    def lot(self):
        p = _to_poly(getattr(self.site, "lot", None))
        return p if p is not None and not p.is_empty else self.survey

    def street_edge(self):
        """The lot edge along the street, as a LineString."""
        from shapely.geometry import LineString, Point

        lot = self.lot
        edges = _edges(lot)
        ref = _site_line(self.site, "street_line", "street_boundary", "front_boundary")
        if ref is None:
            st = getattr(self.site, "street", None)
            ref = _to_line(st) or _to_poly(st)
        if ref is None:
            acc = getattr(self.site, "access", None)
            acc = acc[0] if isinstance(acc, list) and acc else acc
            pt = _get(acc, "point", "xy", "gate") if acc else None
            if pt is not None:
                ref = Point(np.asarray(pt, dtype=float)[:2])
        segs = [LineString([a, b]) for a, b in edges]
        if ref is None:  # the south edge
            return min(segs, key=lambda s: s.centroid.y)
        return min(segs, key=lambda s: s.centroid.distance(ref) + 0.01 * s.distance(ref))

    # ---- scenes
    def scene(self, key: str, els) -> RayScene:
        if key not in self._cache:
            self._cache[key] = _shim_scene(els)
        return self._cache[key]

    def scene_all(self) -> RayScene:
        return self.scene("scene_all", self.els())

    def scene_sky(self) -> RayScene:
        return self.scene("scene_sky", [e for e in self.els() if e.type != "foundation"])

    # ---- levels and rooms
    def levels(self) -> list:
        """[(level id, elevation)] by elevation."""
        return [(lid, self.sub.elevation(lid)) for lid in self.sub.level_order]

    def rooms(self, lid, include=None, exclude=()) -> object:
        ps = [s.polygon for s in self.sub.spaces.values()
              if s.level == lid and s.polygon is not None and (include is None or s.type in include)
              and s.type not in exclude]
        return _union(ps)

    def enclosed_types(self) -> set:
        from .model import SPACE_TYPES

        return set(SPACE_TYPES) - set(OPEN_TYPES)


# ---------------------------------------------------------------- 1. within the survey area or lot
def _within(ctx, c):
    name = c.get("name", "within the site")
    lot_rule = c.get("boundary") == "lot"
    area = ctx.lot if lot_rule else ctx.survey
    if area is None or area.is_empty:
        return [Check(name, GROUP, 1.0, "the site gives no boundary", weight=0.0)]
    allp = ctx.union(ctx.els())
    if allp.is_empty:
        return [Check(name, GROUP, 0.0, "no geometry")]
    tol = _f(c.get("tolerance_m"), 0.1)
    frac = allp.intersection(area.buffer(tol)).area / allp.area
    out_m2 = allp.area - allp.intersection(area.buffer(tol)).area
    score = ramp_score(frac, _f(c.get("min_fraction"), 0.999), _f(c.get("zero_at"), 0.9))
    what = "lot" if lot_rule else "survey area"
    return [Check(name, GROUP, score, f"{frac:.1%} of the plan area of all built elements lies inside the {what} "
                  f"({out_m2:.1f} m² outside)", value=frac)]


# ---------------------------------------------------------------- 2. height
def _height_grid(ctx, c):
    """Max over a plan grid of (top of the building - natural ground below). Returns (h, x, y, note)."""
    from scipy.ndimage import maximum_filter

    step = _f(c.get("grid_m"), 0.5)
    exempt_m = _f(c.get("exempt_m"), 0.0)
    bld = ctx.building()
    fixtures = ctx.els("fixture")
    main = [e for e in bld if not _is_exempt(e)]
    ex = [e for e in bld + fixtures if _is_exempt(e)]
    if not main:
        raise ValueError("no building elements")
    fp = ctx.footprint
    x0, y0, x1, y1 = fp.bounds
    xs = np.arange(x0 + step / 2, x1, step)
    ys = np.arange(y0 + step / 2, y1, step)
    if len(xs) == 0 or len(ys) == 0:
        xs, ys = np.array([(x0 + x1) / 2]), np.array([(y0 + y1) / 2])
    gx, gy = np.meshgrid(xs, ys)
    ztop = max(float(e.mesh.bounds[1, 2]) for e in main + ex) + 5.0

    def top(scene):
        o = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, ztop)])
        d, _ = scene.first_hit(o, np.tile([0.0, 0.0, -1.0], (len(o), 1)))
        t = np.where(np.isfinite(d), ztop - d, -np.inf)
        return t.reshape(gx.shape)

    t_main = top(ctx.scene("scene_h_main", main))
    g = ctx.ground(gx, gy)
    h = np.where(np.isfinite(t_main), t_main - g, -np.inf)
    note = ""
    if ex:
        t_ex = top(ctx.scene("scene_h_ex", ex))
        k = 2 * int(math.ceil(1.5 / step)) + 1
        local = maximum_filter(t_main, size=k, mode="constant", cval=-np.inf)
        counts = np.isfinite(t_ex) & ((t_ex - local > exempt_m) | ~np.isfinite(local))
        if counts.any():
            h = np.where(counts, np.maximum(h, t_ex - g), h)
            note = " (chimneys or equipment rising more than " f"{exempt_m:g} m counted)"
        elif np.isfinite(t_ex).any():
            note = f" (chimneys and equipment up to {exempt_m:g} m above the roof not counted)"
    if not np.isfinite(h).any():
        raise ValueError("no roof surface found over the footprint")
    i = int(np.argmax(h))
    return float(h.ravel()[i]), float(gx.ravel()[i]), float(gy.ravel()[i]), note


def _height_perimeter(ctx, c):
    """Highest point - mean natural ground along the footprint's perimeter. Returns (h, top, mean ground, note)."""
    exempt_m = _f(c.get("exempt_m"), 0.0)
    bld = ctx.building()
    main = [e for e in bld if not (exempt_m > 0 and _is_exempt(e))]
    if not main:
        raise ValueError("no building elements")
    top = max(float(e.mesh.bounds[1, 2]) for e in main)
    if exempt_m > 0:
        for e in bld + ctx.els("fixture"):
            if _is_exempt(e) and float(e.mesh.bounds[1, 2]) - top > exempt_m:
                top = float(e.mesh.bounds[1, 2])
    fp = ctx.footprint
    from shapely.geometry import Polygon

    pts = _sample_ring(_union([Polygon(p.exterior) for p in _polys(fp)]), 0.5)
    if len(pts) == 0:
        raise ValueError("no footprint")
    mean_g = float(np.mean(ctx.ground(pts[:, 0], pts[:, 1])))
    return top - mean_g, top, mean_g, ""


def _storeys(ctx, c):
    not_rooms = set(c.get("not_room_types", ["stair"])) | set(OPEN_TYPES)
    merge = _f(c.get("merge_m"), 0.5)
    zs = []
    for lid, z in ctx.levels():
        rooms = [s for s in ctx.sub.spaces.values() if s.level == lid and s.type not in not_rooms]
        if rooms:
            zs.append(z)
    zs.sort()
    n, last = 0, None
    for z in zs:
        if last is None or z - last > merge:
            n += 1
            last = z
    return n, zs


def _height(ctx, c):
    method = c.get("method", "above_ground_grid")
    name = c.get("name", "height")
    if method == "storeys":
        n, zs = _storeys(ctx, c)
        mx = int(c.get("max_storeys", 3))
        score = ramp_score(n, mx, mx + 1)
        lv = ", ".join(f"{z:+.2f}" for z in zs)
        return [Check(name, GROUP, score, f"{n} storeys carry enclosed rooms (levels at z = {lv}); at most {mx}. "
                      "A roof terrace with only a stair does not count", value=n)]
    mx = _f(c.get("max_m"))
    zero = _f(c.get("zero_at_m"), mx * 1.1)
    if method == "above_ground_grid":
        h, x, y, note = _height_grid(ctx, c)
        det = (f"highest point above the natural ground below it: {h:.2f} m at ({x:.1f}, {y:.1f}), on a "
               f"{_f(c.get('grid_m'), 0.5):g} m grid over the footprint{note}; at most {mx:g} m")
    else:
        h, top, g, note = _height_perimeter(ctx, c)
        det = (f"highest point z = {top:.2f} minus mean ground along the perimeter z = {g:.2f}: {h:.2f} m; "
               f"at most {mx:g} m")
    return [Check(name, GROUP, ramp_score(h, mx, zero), det, value=h)]


# ---------------------------------------------------------------- 3. footprint and coverage
def _plot_area(ctx, c) -> float:
    a = _f(c.get("plot_area_m2"))
    if math.isfinite(a) and a > 0:
        return a
    lot = ctx.lot
    if lot is None or lot.is_empty:
        raise ValueError("no plot area")
    return float(lot.area)


def _footprint(ctx, c):
    name = c.get("name", "footprint")
    fp = ctx.footprint
    area = float(fp.area)
    if c.get("binding", True) is False:
        return [Check(name, GROUP, 1.0, f"footprint {area:.0f} m² (vertical projection, overhangs included). "
                      f"{c.get('note', 'not binding')}", weight=0.0, value=area)]
    plot = _plot_area(ctx, c)
    frac = area / plot
    mx = _f(c.get("max_fraction"))
    score = ramp_score(frac, mx, _f(c.get("zero_at"), mx + 0.1))
    return [Check(name, GROUP, score, f"footprint {area:.1f} m² (vertical projection of every part, overhangs "
                  f"included) / plot {plot:.0f} m² = {frac:.1%}; at most {mx:.0%}", value=frac)]


def _covered_ground(ctx, include_foundations: bool):
    """Plan area covered by the building and by everything built on or in the ground."""
    parts = [ctx.footprint]
    for e in ctx.els():
        if e.type in BUILDING and not _is_fence(e):
            continue
        if e.type == "foundation" and not include_foundations:
            continue
        if not include_foundations:  # buried tanks and wells do not cover the ground
            c = e.mesh.bounds.mean(axis=0)
            if float(e.mesh.bounds[1, 2]) <= float(ctx.ground(c[0], c[1])) + 0.05:
                continue
        parts.append(ctx.proj(e))
    return _union(parts)


def _open_soil(ctx, c):
    name = c.get("name", "open soil")
    plot = _plot_area(ctx, c)
    cov = _covered_ground(ctx, include_foundations=True)
    frac = (plot - cov.area) / plot
    mn = _f(c.get("min_fraction"))
    score = ramp_score(frac, mn, _f(c.get("zero_at"), mn - 0.05))
    return [Check(name, GROUP, score, f"open soil {plot - cov.area:.0f} m² of the {plot:.0f} m² plot = {frac:.1%} "
                  f"(built over or into: {cov.area:.0f} m²); at least {mn:.0%}", value=frac)]


def _klb(ctx, c):
    name = c.get("name", "floor area ratio")
    lot = _plot_area(ctx, c)
    close = _f(c.get("close_m"), 0.3)
    enclosed = ctx.enclosed_types()
    per, total = [], 0.0
    for lid, z in ctx.levels():
        u = ctx.rooms(lid, include=enclosed)
        if u.is_empty:
            continue
        u = u.buffer(close / 2, join_style=2).buffer(-close / 2, join_style=2)
        total += u.area
        per.append(f"{lid} {u.area:.0f}")
    if total == 0:
        return [Check(name, GROUP, 0.0, "no enclosed room polygons in the plans")]
    r = total / lot
    mx = _f(c.get("max"))
    return [Check(name, GROUP, ramp_score(r, mx, _f(c.get("zero_at"), mx * 1.15)),
                  f"total floor area {total:.0f} m² (enclosed room polygons per level, interior walls closed: "
                  f"{', '.join(per)}) / lot {lot:.0f} m² = {r:.2f}; at most {mx:.2f}", value=r)]


def _kdh(ctx, c):
    name = c.get("name", "green area")
    lot_poly = ctx.lot
    lot = _plot_area(ctx, c)
    cov = _covered_ground(ctx, include_foundations=False)
    green = lot_poly.difference(cov).area if lot_poly is not None else lot - cov.area
    frac = green / lot
    mn = _f(c.get("min_fraction"))
    return [Check(name, GROUP, ramp_score(frac, mn, _f(c.get("zero_at"), mn - 0.05)),
                  f"ground open to the sky and not built or paved {green:.1f} m² / lot {lot:.0f} m² = {frac:.1%} "
                  f"(roof gardens not counted); at least {mn:.0%}", value=frac)]


# ---------------------------------------------------------------- 4. city setbacks and boundaries
def _grade_level(ctx, el, max_above: float) -> bool:
    """An element lying on the ground (paving, a slab on grade, a step)."""
    c = el.mesh.bounds.mean(axis=0)
    return float(el.mesh.bounds[1, 2]) <= float(ctx.ground(c[0], c[1])) + max_above


def _gsb(ctx, c):
    name = c.get("name", "front building line")
    gsb = _f(c.get("distance_m"), 3.0)
    zero = _f(c.get("zero_at_m"), max(0.0, gsb - 1.5))
    grade = _f(c.get("grade_max_m"), 0.6)
    street = ctx.street_edge()
    strip = ctx.lot.buffer(0.5).intersection(street.buffer(gsb, cap_style=2))
    bld = ctx.building()
    inside = [(e, ctx.proj(e).intersection(strip)) for e in bld]
    inside = [(e, p) for e, p in inside if p.area > 0.01]
    walls = _union([p for e, p in inside if e.type in ("wall", "glazing", "door")])
    roofs_ok, bad, notes = [], [], []
    for e, p in inside:
        if e.type == "roof":
            if walls.is_empty or p.intersection(walls.buffer(0.05)).area < 0.02:
                roofs_ok.append(p)
            else:
                bad.append((e, p))
    roof_ok = _union(roofs_ok)
    carports = _union([s.polygon for s in ctx.sub.spaces.values() if s.type == "carport" and s.polygon is not None])
    for e, p in inside:
        if e.type == "roof":
            continue
        if e.type in ("slab", "stair", "ramp") and _grade_level(ctx, e, grade):
            continue
        if e.type == "guard" and _grade_level(ctx, e, 1.6):
            continue
        if e.type in ("column", "beam") and not roof_ok.is_empty and p.difference(roof_ok.buffer(0.3)).area < 0.01:
            continue
        bad.append((e, p))
    if not roof_ok.is_empty:
        notes.append(f"open carport roof {roof_ok.area:.1f} m² in the strip allowed"
                     + (" (over a carport space)" if not carports.is_empty and carports.intersects(roof_ok) else ""))
    if not bad:
        return [Check(name, GROUP, 1.0, f"nothing but fences, gates, paving and open carport roofs within {gsb:g} m "
                      f"of the street boundary. {'; '.join(notes)}", value=gsb)]
    dmin = min(street.distance(p) for _, p in bad)
    return [Check(name, GROUP, ramp_score(dmin, gsb - 0.05, zero),
                  f"{_fmt_ids(e.id for e, _ in bad)} stand within {gsb:g} m of the street boundary, the nearest "
                  f"{dmin:.2f} m from it. {'; '.join(notes)}", value=dmin)]


def _boundary_edges(ctx):
    """(side edges, rear edges) of the lot as (a, b) pairs, CCW."""
    from shapely.geometry import LineString

    street = ctx.street_edge()
    edges = _edges(ctx.lot)
    rest = []
    for a, b in edges:
        s = LineString([a, b])
        if s.hausdorff_distance(street) < 0.5:
            continue
        rest.append((a, b))
    if not rest:
        return [], []
    far = [LineString([a, b]).centroid.distance(street) for a, b in rest]
    mx = max(far)
    rear = [e for e, d in zip(rest, far) if d >= 0.9 * mx]
    side = [e for e, d in zip(rest, far) if d < 0.9 * mx]
    return side, rear


def _rear(ctx, c):
    from shapely.geometry import LineString

    name = c.get("name", "rear clearance")
    need = _f(c.get("distance_m"), 1.5)
    zero = _f(c.get("zero_at_m"), 0.0)
    grade = _f(c.get("grade_max_m"), 0.6)
    _, rear = _boundary_edges(ctx)
    if not rear:
        return [Check(name, GROUP, 1.0, "no rear boundary found", weight=0.0)]
    line = _union([LineString([a, b]).buffer(1e-6) for a, b in rear]).boundary
    bad = []
    for e in ctx.building():
        if e.type in ("slab", "stair", "ramp") and _grade_level(ctx, e, grade):
            continue
        p = ctx.proj(e)
        if p.is_empty:
            continue
        d = p.distance(line)
        if d < need - 0.02:
            bad.append((e.id, d))
    if not bad:
        return [Check(name, GROUP, 1.0, f"the building keeps at least {need:g} m from the rear boundary", value=need)]
    dmin = min(d for _, d in bad)
    return [Check(name, GROUP, ramp_score(dmin, need - 0.02, zero),
                  f"{_fmt_ids(i for i, _ in bad)} within {need:g} m of the rear boundary (nearest {dmin:.2f} m)",
                  value=dmin)]


def _boundary_walls(ctx, c):
    """Walls on a side or rear boundary: no openings (glazing or holes), at most max_height_m high."""
    from shapely.geometry import LineString, Polygon

    zone_m = _f(c.get("zone_m"), 0.3)
    step = _f(c.get("ray_step_m"), 0.15)
    max_h = _f(c.get("max_height_m"), 7.0)
    side, rear = _boundary_edges(ctx)
    edges = side + rear
    if not edges:
        return [Check(c.get("name", "boundary walls: no openings"), GROUP, 1.0, "no side or rear boundary", weight=0.0)]
    scene = ctx.scene_all()
    walls = ctx.els("wall")
    glaz = ctx.els("glazing")
    bld = ctx.building()
    open_area, n_walls, glass_ids, hole_ids, wall_ids = 0.0, 0, set(), set(), set()
    h_top, h_where = 0.0, ""
    for a, b in edges:
        L = float(np.linalg.norm(b - a))
        t = (b - a) / L
        n = np.array([-t[1], t[0]])  # inward for a CCW lot
        zone = LineString([a, b]).buffer(zone_m, cap_style=2)
        t3, n3, a3 = np.array([t[0], t[1], 0.0]), np.array([n[0], n[1], 0.0]), np.array([a[0], a[1], 0.0])

        def clip(mesh):
            m = _clip(mesh, n3, a3 - 0.1 * n3)
            m = _clip(m, -n3, a3 + zone_m * n3) if m is not None else None
            m = _clip(m, t3, a3) if m is not None else None
            return _clip(m, -t3, a3 + L * t3) if m is not None else None

        for e in walls:
            if ctx.proj(e).intersection(zone).area < 0.02:
                continue
            m = clip(e.mesh)
            if m is None:
                continue
            n_walls += 1
            wall_ids.add(e.id)
            rel = m.vertices - a3
            sz = np.column_stack([rel @ t3, m.vertices[:, 2]])
            elev = _project_tris(sz[m.faces])
            filled = _union([Polygon(p.exterior) for p in _polys(elev)])
            pts = sample_polygon(filled, step, inset=0.05) if filled.area > 4 * step * step else np.zeros((0, 2))
            if len(pts) == 0:
                continue
            o2 = a[None, :] + pts[:, :1] * t[None, :] + (zone_m + 0.05) * n[None, :]
            o = np.column_stack([o2, pts[:, 1]])
            d, idx = scene.first_hit(o, np.tile(-n3, (len(o), 1)))
            blocked = np.array([np.isfinite(dd) and dd <= zone_m + 0.2 and scene.element_type(i) in OPAQUE
                                for dd, i in zip(d, idx)], dtype=bool)
            k = int((~blocked).sum())
            if k:
                open_area += k * step * step
                hole_ids.add(e.id)
        for e in glaz:
            if ctx.proj(e).intersection(zone).area > 0.002:
                glass_ids.add(e.id)
        for e in bld:
            if ctx.proj(e).intersection(zone).area < 0.005:
                continue
            m = clip(e.mesh)
            if m is None:
                continue
            i = int(np.argmax(m.vertices[:, 2]))
            v = m.vertices[i]
            h = float(v[2] - ctx.ground(v[0], v[1]))
            if h > h_top:
                h_top, h_where = h, e.id
    out = []
    name_o = c.get("name", "boundary walls: no openings")
    if n_walls == 0 and not glass_ids:
        out.append(Check(name_o, GROUP, 1.0, f"no wall stands within {zone_m:g} m of a side or rear boundary",
                         value=0.0))
    else:
        score = 0.0 if glass_ids else ramp_score(open_area, 0.0, _f(c.get("open_zero_m2"), 0.5))
        det = (f"{n_walls} wall parts within {zone_m:g} m of a side or rear boundary ({_fmt_ids(sorted(wall_ids))}); "
               f"horizontal rays toward the boundary find {open_area:.2f} m² of openings"
               + (f" in {_fmt_ids(sorted(hole_ids))}" if hole_ids else "")
               + (f"; glazing on the boundary: {_fmt_ids(sorted(glass_ids))}" if glass_ids else ""))
        out.append(Check(name_o, GROUP, score, det, value=open_area))
    name_h = c.get("name_height", "boundary walls: height")
    zero_h = _f(c.get("height_zero_at_m"), max_h + 1.0)
    out.append(Check(name_h, GROUP, ramp_score(h_top, max_h, zero_h) if h_top > 0 else 1.0,
                     (f"highest part within {zone_m:g} m of a side or rear boundary: {h_top:.2f} m above the ground "
                      f"({h_where}); at most {max_h:g} m") if h_top > 0 else "nothing built on the side or rear "
                     "boundaries", value=h_top))
    return out


def _light_wells(ctx, c):
    """Open-to-sky spaces of at least w x l for every `per_depth_m` of building depth."""
    from scipy.ndimage import binary_erosion, label
    from shapely import contains_xy

    name = c.get("name", "light and air: open courts")
    w, l = _f(c.get("min_w_m"), 2.0), _f(c.get("min_l_m"), 3.0)
    per = _f(c.get("per_depth_m"), 15.0)
    g = _f(c.get("grid_m"), 0.25)
    street = ctx.street_edge()
    fp = ctx.footprint
    if fp.is_empty:
        return [Check(name, GROUP, 0.0, "no building")]
    a, b = np.asarray(street.coords[0]), np.asarray(street.coords[-1])
    t = (b - a) / np.linalg.norm(b - a)
    n = np.array([-t[1], t[0]])
    if ctx.lot.centroid.distance(street) > 0 and np.dot(np.asarray(ctx.lot.centroid.coords[0]) - a, n) < 0:
        n = -n
    fpts = np.vstack([np.asarray(p.exterior.coords) for p in _polys(fp)])
    dd = (fpts - a) @ n
    dmin, dmax = float(dd.min()), float(dd.max())
    depth = dmax - dmin
    need = max(1, int(math.ceil(depth / per - 1e-9)))
    side, _ = _boundary_edges(ctx)
    if side and c.get("only_without_side_clearance", True):
        from shapely.geometry import LineString

        gaps = [fp.distance(LineString([p, q])) for p, q in side]
        if min(gaps) > _f(c.get("side_clearance_m"), 1.0):
            return [Check(name, GROUP, 1.0, f"the building keeps {min(gaps):.1f} m or more from the side boundaries: "
                          "the rule applies only without side clearance", weight=0.0)]
    lot = ctx.lot
    x0, y0, x1, y1 = lot.bounds
    xs = np.arange(x0 + g / 2, x1, g)
    ys = np.arange(y0 + g / 2, y1, g)
    gx, gy = np.meshgrid(xs, ys)
    pd = (np.column_stack([gx.ravel(), gy.ravel()]) - a) @ n
    region = contains_xy(lot, gx.ravel(), gy.ravel()) & (pd >= dmin - 1e-6) & (pd <= dmax + 1e-6)
    zg = ctx.ground(gx.ravel(), gy.ravel())
    o = np.column_stack([gx.ravel(), gy.ravel(), zg + 0.15])
    hit = np.zeros(len(o), dtype=bool)
    if region.any():
        d, _ = ctx.scene_sky().first_hit(o[region], np.tile([0.0, 0.0, 1.0], (int(region.sum()), 1)))
        hit[np.flatnonzero(region)] = np.isfinite(d)
    open_ = (region & ~hit).reshape(gx.shape)
    lab, nlab = label(open_, structure=np.ones((3, 3)))
    cw, cl = int(round(w / g)), int(round(l / g))
    fits = binary_erosion(open_, structure=np.ones((cw, cl)), border_value=0) | \
        binary_erosion(open_, structure=np.ones((cl, cw)), border_value=0)
    good = sorted(set(np.unique(lab[fits])) - {0})
    areas = [float((lab == k).sum()) * g * g for k in good]
    n_ok = len(good)
    det = (f"building depth {depth:.1f} m needs {need} open court(s) of at least {w:g} x {l:g} m open to the sky; "
           f"found {n_ok}" + (f" ({', '.join(f'{x:.0f} m²' for x in areas)})" if areas else "")
           + f" among {nlab} open patches within the building's depth")
    return [Check(name, GROUP, min(1.0, n_ok / need), det, value=n_ok)]


def _fences(ctx, c):
    """Fence height, and (optionally) see-through above a height, for fence elements near the street or anywhere."""
    name = c.get("name", "fences")
    mx = _f(c.get("max_height_m"), 2.0)
    fences = [e for e in ctx.els() if _is_fence(e) and e.type != "door"]
    if c.get("street_only"):
        street = ctx.street_edge()
        fences = [e for e in fences if ctx.proj(e).distance(street) < _f(c.get("street_within_m"), 1.0)]
    if not fences:
        return [Check(name, GROUP, 1.0, "no fence modelled", weight=0.0)]
    see = _f(c.get("see_through_above_m"))
    min_open = _f(c.get("min_open_fraction"), 0.3)
    scores, notes = [], []
    for e in fences:
        b = e.mesh.bounds
        cx, cy = b.mean(axis=0)[:2]
        h = float(b[1, 2] - ctx.ground(cx, cy))
        s = ramp_score(h, mx, mx + 0.5)
        if math.isfinite(see) and h > see + 0.05:
            ext = b[1, :2] - b[0, :2]
            along = 0 if ext[0] >= ext[1] else 1
            us = np.arange(b[0, along] + 0.05, b[1, along], 0.1)
            zs = np.arange(ctx.ground(cx, cy) + see + 0.05, b[1, 2], 0.1)
            if len(us) and len(zs):
                uu, zz = np.meshgrid(us, zs)
                o = np.zeros((uu.size, 3))
                o[:, along] = uu.ravel()
                o[:, 1 - along] = b[0, 1 - along] - 0.5
                o[:, 2] = zz.ravel()
                dirs = np.zeros_like(o)
                dirs[:, 1 - along] = 1.0
                d, _ = ctx.scene(f"fence_{e.id}", [e]).first_hit(o, dirs)
                frac = float(np.mean(~np.isfinite(d)))
                if frac < min_open:
                    s *= frac / min_open
                    notes.append(f"{e.id} only {frac:.0%} see-through above {see:g} m")
        if h > mx:
            notes.append(f"{e.id} {h:.2f} m high")
        scores.append(s)
    return [Check(name, GROUP, float(np.mean(scores)),
                  f"{len(fences)} fence elements; at most {mx:g} m high"
                  + (f", see-through above {see:g} m" if math.isfinite(see) else "")
                  + (": " + "; ".join(notes) if notes else ": all within the limits"), value=len(fences))]


def _ground_floor_level(ctx, c):
    """Lowest room floor: at least `min_above_street_m` above the street crown, at most `max_above_yard_m` above the yard."""
    name = c.get("name", "ground floor level")
    street_z = _f(c.get("street_crown_z"), 0.0)
    lo, hi = _f(c.get("min_above_street_m"), 0.25), _f(c.get("max_above_yard_m"), 1.2)
    enclosed = ctx.enclosed_types() - set(c.get("exclude_types", ["garage", "carport"]))
    scene = ctx.scene("scene_slabs", ctx.els("slab", "stair", "ramp", "site", "foundation"))
    floors = []
    for s in ctx.sub.spaces.values():
        if s.type not in enclosed or s.polygon is None:
            continue
        pts = sample_polygon(s.polygon, 0.5, inset=0.2)
        if len(pts) > 40:
            pts = pts[np.linspace(0, len(pts) - 1, 40).astype(int)]
        z0 = ctx.sub.elevation(s.level)
        o = np.column_stack([pts, np.full(len(pts), z0 + 1.0)])
        d, _ = scene.first_hit(o, np.tile([0.0, 0.0, -1.0], (len(o), 1)), max_dist=3.0)
        if np.isfinite(d).any():
            floors.append((float(np.median(z0 + 1.0 - d[np.isfinite(d)])), s.id))
    if not floors:
        return [Check(name, GROUP, 0.0, "no room floor found under the room polygons")]
    zf, sid = min(floors)
    lot = ctx.lot
    pts = sample_polygon(lot.difference(ctx.footprint), 1.0) if lot is not None else np.zeros((0, 2))
    yard = float(np.mean(ctx.ground(pts[:, 0], pts[:, 1]))) if len(pts) else float(ctx.ground(*lot.centroid.coords[0]))
    s1 = ramp_score(zf - street_z, lo, lo - 0.25)
    s2 = ramp_score(zf - yard, hi, hi + 0.5)
    return [Check(name, GROUP, min(s1, s2), f"lowest room floor z = {zf:+.2f} ({sid}): {zf - street_z:.2f} m above the "
                  f"street crown (at least {lo:g}), {zf - yard:.2f} m above the yard's mean level z = {yard:+.2f} "
                  f"(at most {hi:g})", value=zf)]


# ---------------------------------------------------------------- 5. stream site rules
def _contact(ctx, el, tol: float):
    """Plan projection of the parts of an element on or in the ground."""
    key = ("contact", el.id, tol)
    if key in ctx._cache:
        return ctx._cache[key]
    v, f = el.mesh.vertices, el.mesh.faces
    try:  # small faces, so a slab half on the ground and half over a drop counts for its grounded half
        import trimesh

        v, f = trimesh.remesh.subdivide_to_size(v, f, max_edge=1.0, max_iter=12)
    except Exception:
        pass
    g = ctx.ground(v[:, 0], v[:, 1])
    low = v[:, 2] <= g + tol
    fm = low[f].all(axis=1)
    p = _project_tris(v[f[fm]]) if fm.any() else _empty()
    ctx._cache[key] = p
    return p


def _earth(ctx, c):
    name = c.get("name", "earth disturbance")
    tol = _f(c.get("contact_tol_m"), 0.3)
    strip = _f(c.get("strip_m"), 3.0)
    mx = _f(c.get("max_m2"), 4047.0)
    all_c, bld_c = [], []
    for e in ctx.els():
        if e.type in ("glazing", "door"):
            continue
        p = _contact(ctx, e, tol)
        if p.is_empty:
            continue
        all_c.append(p)
        if e.type in BUILDING or e.type == "foundation":
            bld_c.append(p)
    built = _union(all_c)
    bc = _union(bld_c)
    total = _union([built, bc.buffer(strip)]) if not bc.is_empty else built
    a = float(total.area)
    return [Check(name, GROUP, ramp_score(a, mx, _f(c.get("zero_at_m2"), mx * 1.25)),
                  f"built on or into the ground {built.area:.0f} m² (footings, ground slabs, terraces, paths, drive) "
                  f"plus a {strip:g} m working strip around the building's ground contact: {a:.0f} m²; "
                  f"under {mx:.0f} m²", value=a)]


def _near_water(ctx, geom, dist: float):
    """Part of a plan geometry within `dist` of the normal water, and the water geometry used."""
    w = _water_poly(ctx.site)
    if w is not None:
        return geom.intersection(w.buffer(dist)), "water polygons"
    f = getattr(ctx.site, "in_water", None)
    if not callable(f):
        raise ValueError("the site gives no water")
    pts = sample_polygon(geom, 0.25)
    if len(pts) == 0:
        return _empty(), "in_water"
    ang = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    near = np.zeros(len(pts), dtype=bool)
    for r in (0.0, dist / 2, dist):
        for a in (ang if r > 0 else [0.0]):
            q = pts + r * np.array([math.cos(a), math.sin(a)])
            try:
                near |= np.asarray(f(q[:, 0], q[:, 1]), dtype=bool).reshape(-1)
            except Exception:
                near |= np.array([bool(f(x, y)) for x, y in q])
    from shapely.geometry import box

    cells = [box(x - 0.125, y - 0.125, x + 0.125, y + 0.125) for x, y in pts[near]]
    return _union(cells), "in_water samples"


def _water_edge(ctx, c):
    name = c.get("name", "no fill or paving at the water's edge")
    dist = _f(c.get("buffer_m"), 2.0)
    tol = _f(c.get("contact_tol_m"), 0.3)
    types = set(c.get("count_types", ["site", "slab", "wall", "ramp", "other"]))
    parts = [(e.id, _contact(ctx, e, tol)) for e in ctx.els(*types) if not _is_fence(e) or e.type == "wall"]
    parts = [(i, p) for i, p in parts if not p.is_empty]
    if not parts:
        return [Check(name, GROUP, 1.0, "nothing built on the ground except piers and footings", value=0.0)]
    bad, total, how = [], 0.0, ""
    for i, p in parts:
        q, how = _near_water(ctx, p, dist)
        if q.area > 0.01:
            bad.append(i)
            total += q.area
    zero = _f(c.get("zero_at_m2"), 10.0)
    det = (f"fill or paving within {dist:g} m of the normal water ({how}): {total:.1f} m²"
           + (f" ({_fmt_ids(bad)})" if bad else "") + "; piers and footings excepted")
    return [Check(name, GROUP, ramp_score(total, 0.0, zero), det, value=total)]


def _floodway(ctx, c):
    name = c.get("name", "floodway structures (informative)")
    dist = _f(c.get("distance_m"), 15.2)
    tob = _site_line(ctx.site, "top_of_bank")
    parts = []
    if tob is not None:
        parts.append(tob.buffer(dist))
    w = _water_poly(ctx.site)
    if w is not None:
        parts.append(w if tob is not None else w.buffer(dist))
    if not parts:
        return [Check(name, GROUP, 1.0, "the site gives no top of bank or water", weight=0.0)]
    fw = _union(parts)
    allp = ctx.union([e for e in ctx.els() if e.type != "foundation"])
    a = float(allp.intersection(fw).area)
    fa = float(ctx.footprint.intersection(fw).area)
    return [Check(name, GROUP, 1.0, f"within the floodway (channel and {dist:g} m from the top of bank): building "
                  f"footprint {fa:.0f} m², everything built {a:.0f} m². Needs a DEP permit (§105.11); the piers are "
                  "scored by the structure module", weight=0.0, value=fa)]


def _trees_check(ctx, c):
    from shapely.geometry import Point

    name = c.get("name", "protected trees")
    clear = _f(c.get("clearance_m"), 1.5)
    below_crown = bool(c.get("below_crown", False))
    crown_default = _f(c.get("crown_base_default_m"), 3.0)
    crown_frac = _f(c.get("crown_base_fraction"))
    paving = bool(c.get("paving_over_trunk", False))
    trees = [t for t in _trees(ctx.site) if t.protected]
    if not trees:
        return [Check(name, GROUP, 1.0, "the site lists no protected trees", weight=0.0)]
    els = ctx.building() + ctx.els("foundation") + ([e for e in ctx.els() if _is_fence(e)] if c.get("fences") else [])
    if c.get("include_site"):
        els += ctx.els("site")
    site_els = ctx.els("site")
    ok, bad = 0, []
    for t in trees:
        zone = Point(t.x, t.y).buffer(t.r + clear, 32)
        gz = float(ctx.ground(t.x, t.y))
        if math.isfinite(t.crown_z):
            cz = t.crown_z
        elif math.isfinite(t.crown_h):
            cz = gz + t.crown_h
        elif math.isfinite(crown_frac) and math.isfinite(t.height):
            cz = gz + crown_frac * t.height
        else:
            cz = gz + crown_default
        hits = []
        for e in els:
            b = e.mesh.bounds
            if b[0, 0] > t.x + t.r + clear or b[1, 0] < t.x - t.r - clear or \
                    b[0, 1] > t.y + t.r + clear or b[1, 1] < t.y - t.r - clear:
                continue
            if below_crown and b[0, 2] >= cz:
                continue
            p = ctx.proj(e) if not below_crown or b[1, 2] <= cz else _project(_clip_z(e.mesh, cz))
            if p.intersection(zone).area > 1e-3:
                hits.append(e.id)
        if paving:
            trunk = Point(t.x, t.y).buffer(max(t.r, 0.05), 16)
            hits += [f"{e.id} (paving over the trunk)" for e in site_els if ctx.proj(e).intersection(trunk).area > 1e-3]
        if hits:
            bad.append(f"{t.id}: {_fmt_ids(hits, 3)}")
        else:
            ok += 1
    frac = ok / len(trees)
    how = (f"trunk radius + {clear:g} m, below the crown base" if below_crown else f"trunk radius + {clear:g} m, in plan")
    return [Check(name, GROUP, frac, f"{ok} of {len(trees)} protected trees kept clear ({how})"
                  + (": " + "; ".join(bad[:6]) if bad else ""), value=frac)]


# ---------------------------------------------------------------- 6. meadow site
def _touch(ctx, c):
    name = c.get("name", "touch the meadow lightly")
    full, zero = _f(c.get("full_m2"), 1200.0), _f(c.get("zero_m2"), 3000.0)
    cov = _union([ctx.footprint] + [ctx.proj(e) for e in ctx.els("site")])
    a = float(cov.area)
    sa = ctx.survey
    frac = a / sa.area if sa is not None and sa.area > 0 else float("nan")
    return [Check(name, GROUP, ramp_score(a, full, zero), f"footprint plus paved site works {a:.0f} m² "
                  f"({frac:.1%} of the survey area); full marks up to {full:.0f} m², none at {zero:.0f} m²", value=a)]


def _parking(ctx, c):
    name = c.get("name", "parking spaces")
    need = _f(c.get("min_cars"), 2.0)
    cars = sum(s.num("cars") for s in ctx.sub.spaces.values() if s.type in ("garage", "carport"))
    return [Check(name, GROUP, clamp01(cars / need), f"{cars:g} car spaces declared in garages and carports (their fit "
                  f"is measured by the program module); at least {need:g}", value=cars)]


# ---------------------------------------------------------------- 7. envelope U-values
def _plate_thickness(m) -> float:
    """Thickness of a closed plate-like solid (wall, slab, roof, sloped or not): volume over the area of its
    two main faces. The main direction is the dominant eigenvector of the area-weighted normal tensor; the
    faces within 45 degrees of it (both sides) count. NaN if the mesh is not a closed solid."""
    if not m.is_watertight:
        return float("nan")
    V = abs(float(m.volume))
    a, n = m.area_faces, m.face_normals
    if V <= 0 or a.sum() <= 0:
        return float("nan")
    T = (n * a[:, None]).T @ n
    w, v = np.linalg.eigh(T)
    d = v[:, -1]
    A = float(a[np.abs(n @ d) > 0.7071].sum())
    return 2.0 * V / A if A > 0 else float("nan")


def _thickness(ctx, el) -> float:
    """Thickness of an element: volume over main-face area for a closed solid (exact for plates, sloped
    ones too); else the median ray probe along face normals; else the OBB's least extent."""
    key = ("thick", el.id)
    if key in ctx._cache:
        return ctx._cache[key]
    m = el.mesh
    t = float("nan")
    try:
        t = _plate_thickness(m)
    except Exception:
        t = float("nan")
    if math.isfinite(t) and t > 0:
        ctx._cache[key] = t
        return t
    try:
        areas = m.area_faces
        ok = areas > 1e-4
        if ok.any():
            idx = np.flatnonzero(ok)
            rng = np.random.default_rng(0)
            pick = rng.choice(idx, size=min(48, len(idx)), replace=len(idx) < 48, p=areas[idx] / areas[idx].sum())
            pick = np.unique(pick)
            cen = m.triangles_center[pick]
            nor = m.face_normals[pick]
            sc = ctx.scene(f"thick_{el.id}", [el])
            best = np.full(len(pick), np.inf)
            for sgn in (-1.0, 1.0):
                d, _ = sc.first_hit(cen + sgn * nor * 1e-4, sgn * nor)
                best = np.minimum(best, d + 1e-4)
            fin = best[np.isfinite(best) & (best > 1e-3)]
            if len(fin) >= 3:
                t = float(np.median(fin))
    except Exception:
        t = float("nan")
    if not math.isfinite(t):
        try:
            t = float(np.min(m.bounding_box_oriented.primitive.extents))
        except Exception:
            t = float(np.min(m.extents))
    ctx._cache[key] = t
    return t


def _u_value(ctx, el, kind: str, lam: dict, tol: float):
    """(U, trusted, note) of an opaque element from its layers (or its main material at its measured thickness)."""
    rsi = RSI[kind]
    t_meas = _thickness(ctx, el)
    layers = el.meta.get("layers") if isinstance(el.meta, dict) else None
    if isinstance(layers, list) and layers:
        R, tot = 0.0, 0.0
        for ly in layers:
            if not isinstance(ly, dict):
                return float("nan"), False, "unreadable layer"
            mat = str(ly.get("material", "")).lower()
            d = _f(ly.get("thickness"))
            if mat not in lam or not (d > 0):
                return float("nan"), False, f"layer '{mat}' {ly.get('thickness')} m not in the materials table"
            R += d / lam[mat]
            tot += d
        U = 1.0 / (rsi + R + RSE)
        if math.isfinite(t_meas) and t_meas > 0 and abs(tot - t_meas) > tol * t_meas:
            return U, False, f"layers {tot:.3f} m but measured {t_meas:.3f} m: not trusted"
        return U, True, f"layers {tot:.3f} m"
    mat = (el.material or "").lower()
    if mat not in lam or not (t_meas > 0):
        return float("nan"), False, f"no layers and material '{mat}' unknown"
    return 1.0 / (rsi + t_meas / lam[mat] + RSE), True, f"no layers: {mat} {t_meas:.3f} m"


class _Levels:
    """Room polygons per level split into heated, unheated (garage...) and enclosed."""

    def __init__(self, ctx, unheated: set):
        self.ctx = ctx
        enclosed = ctx.enclosed_types()
        self.rows = []
        for lid, z in ctx.levels():
            heated = ctx.rooms(lid, include=enclosed - unheated)
            cold = ctx.rooms(lid, include=enclosed & unheated)
            enc = _union([heated, cold])
            self.rows.append(SimpleNamespace(lid=lid, z=z, heated=heated, cold=cold, enc=enc))
        self.any = any(not r.enc.is_empty for r in self.rows)

    def at(self, z: float, tol: float = 0.35):
        best = [r for r in self.rows if abs(r.z - z) <= tol]
        return min(best, key=lambda r: abs(r.z - z)) if best else None

    def below(self, z: float):
        rs = [r for r in self.rows if r.z < z - 0.3]
        return rs[-1] if rs else None

    def classify(self, row, pts: np.ndarray, z_cut: float) -> np.ndarray:
        """0 outside, 1 heated, 2 unheated, for points on a level's plan; voids over lower rooms resolved by rays."""
        from shapely import contains_xy

        cls = np.zeros(len(pts), dtype=int)
        if len(pts) == 0:
            return cls
        if not row.heated.is_empty:
            cls[contains_xy(row.heated, pts[:, 0], pts[:, 1])] = 1
        if not row.cold.is_empty:
            cls[(cls == 0) & contains_xy(row.cold, pts[:, 0], pts[:, 1])] = 2
        out = np.flatnonzero(cls == 0)
        if len(out) and row is not self.rows[0]:
            sc = self.ctx.scene("scene_floors", self.ctx.els("slab", "stair", "ramp", "roof"))
            o = np.column_stack([pts[out], np.full(len(out), z_cut)])
            d, _ = sc.first_hit(o, np.tile([0.0, 0.0, -1.0], (len(out), 1)))
            for k, dd in zip(out, d):
                if not np.isfinite(dd) or z_cut - dd > row.z - 0.5:
                    continue
                low = self.at(z_cut - dd)
                if low is not None:
                    p = pts[k:k + 1]
                    if not low.heated.is_empty and contains_xy(low.heated, p[:, 0], p[:, 1])[0]:
                        cls[k] = 1
                    elif not low.cold.is_empty and contains_xy(low.cold, p[:, 0], p[:, 1])[0]:
                        cls[k] = 2
        return cls


def _vertical_env_fraction(ctx, lv: _Levels, el, probe: float) -> float:
    """Fraction of a wall's (or pane's) length with a heated room on one side and outside on the other."""
    p = ctx.proj(el)
    if p.is_empty:
        return 0.0
    zmin, zmax = float(el.mesh.bounds[0, 2]), float(el.mesh.bounds[1, 2])
    rows = [r for r in lv.rows if zmin - 0.05 <= r.z + 1.2 <= zmax + 0.05 and not r.enc.is_empty]
    if not rows:
        return 0.0
    mrr = p.minimum_rotated_rectangle
    best = 0.0
    if mrr.geom_type == "Polygon" and mrr.area > 0 and p.area / mrr.area > 0.6:
        c = np.asarray(mrr.exterior.coords)[:4]
        e1, e2 = c[1] - c[0], c[2] - c[1]
        if np.linalg.norm(e1) < np.linalg.norm(e2):
            e1, e2 = e2, e1
        L, T = float(np.linalg.norm(e1)), float(np.linalg.norm(e2))
        u, v = e1 / L, e2 / T
        ctr = c.mean(axis=0)
        s = np.arange(0.125, L, 0.25) - L / 2
        mid = ctr[None, :] + s[:, None] * u[None, :]
        from shapely import contains_xy

        on = contains_xy(p.buffer(0.05), mid[:, 0], mid[:, 1])
        mid = mid[on]
        if len(mid) == 0:
            return 0.0
        A = mid + v * (T / 2 + probe)
        B = mid - v * (T / 2 + probe)
        for r in rows:
            zc = r.z + 1.2
            ca, cb = lv.classify(r, A, zc), lv.classify(r, B, zc)
            env = ((ca == 1) & (cb == 0)) | ((ca == 0) & (cb == 1))
            best = max(best, float(env.mean()))
        return best
    ring = _sample_ring(p.buffer(probe), 0.25)
    for r in rows:
        cl = lv.classify(r, ring, r.z + 1.2)
        nh, no = int((cl == 1).sum()), int((cl == 0).sum())
        best = max(best, min(1.0, 2.0 * min(nh, no) / max(1, len(cl))))
    return best


def _sky_fraction(ctx, region, z: float, n: int = 40) -> float:
    pts = sample_polygon(region, 0.5)
    if len(pts) == 0:
        return 0.0
    if len(pts) > n:
        pts = pts[np.linspace(0, len(pts) - 1, n).astype(int)]
    o = np.column_stack([pts, np.full(len(pts), z)])
    d, _ = ctx.scene_sky().first_hit(o, np.tile([0.0, 0.0, 1.0], (len(o), 1)))
    return float(np.mean(~np.isfinite(d)))


def _envelope(ctx, c):
    names = c.get("names") or {}
    if c.get("skip"):
        return [Check(c.get("name", "envelope U-values"), GROUP, 1.0, f"not scored: {c['skip']}", weight=0.0)]
    lam = dict(CONDUCTIVITY, **(c.get("conductivity") or {}))
    tol = _f(c.get("thickness_tol"), 0.20)
    limits = dict(c.get("limits") or {})
    by_kind = c.get("wall_by_kind") or None
    mass = set(c.get("mass_materials", ["stone", "concrete", "masonry"]))
    unheated = set(c.get("unheated_types", ["garage", "carport"]))
    lv = _Levels(ctx, unheated)
    cats = {"wall": [], "window": [], "roof": [], "floor": []}
    if lv.any:
        for el in ctx.els("wall", "glazing", "roof", "slab"):
            b = el.mesh.bounds
            if el.type in ("wall", "glazing"):
                ext = b[1] - b[0]
                p = ctx.proj(el)
                horizontal = el.type == "glazing" and p.minimum_rotated_rectangle.area > 0 and \
                    min(np.ptp(np.asarray(p.minimum_rotated_rectangle.exterior.coords), axis=0)) > 0.5 and ext[2] < 0.5
                if horizontal:  # a roof light
                    heat = _union([r.heated for r in lv.rows if r.z + 1.0 < b[1, 2]])
                    f = p.intersection(heat).area / p.area if p.area > 0 else 0.0
                    area = p.area * f
                else:
                    f = _vertical_env_fraction(ctx, lv, el, 0.5 if el.type == "glazing" else 0.35)
                    area = (float(el.mesh.area) / 2.0 if el.type == "glazing" else _vert_area(el)) * f
                if f < 0.1 or area < 0.05:
                    continue
                if el.type == "glazing":
                    gl = str(el.meta.get("glass", "")).lower()
                    U = GLASS_U.get(gl, GLASS_U["single"])
                    cats["window"].append((el, area, U, True, f"{gl or 'glass type missing: single'}"))
                else:
                    U, ok, note = _u_value(ctx, el, "wall", lam, tol)
                    cats["wall"].append((el, area, U, ok, note))
            elif el.type == "roof":
                heat = _union([r.heated for r in lv.rows if r.z + 1.0 < b[1, 2]])
                area = ctx.proj(el).intersection(heat).area if not heat.is_empty else 0.0
                if area < 0.5:
                    continue
                U, ok, note = _u_value(ctx, el, "roof", lam, tol)
                cats["roof"].append((el, area, U, ok, note))
            else:  # slab: roof over rooms, floor on the ground, or floor over outside air
                p = ctx.proj(el)
                top, bot = lv.at(b[1, 2]), lv.below(b[0, 2])
                cx, cy = b.mean(axis=0)[:2]
                on_ground = b[0, 2] <= float(ctx.ground(cx, cy)) + 0.5
                if bot is not None and not bot.heated.is_empty:
                    reg = p.intersection(bot.heated)
                    if top is not None:
                        reg = reg.difference(top.enc)
                    if reg.area >= 0.5 and (top is not None or _sky_fraction(ctx, reg, b[1, 2] + 0.05) >= 0.5):
                        U, ok, note = _u_value(ctx, el, "roof", lam, tol)
                        cats["roof"].append((el, reg.area, U, ok, note))
                if top is not None and not top.heated.is_empty:
                    reg = p.intersection(top.heated)
                    if not on_ground and bot is not None:
                        reg = reg.difference(bot.enc)
                    if reg.area >= 0.5:
                        U, ok, note = _u_value(ctx, el, "floor", lam, tol)
                        cats["floor"].append((el, reg.area, U, ok, note + (" (on the ground)" if on_ground else
                                                                           " (over outside air)")))
    out = []
    for cat, label in (("wall", "walls"), ("roof", "roofs"), ("window", "windows"), ("floor", "floors")):
        if cat == "wall" and by_kind:
            lim_of = (lambda el: _f(by_kind.get("mass" if _wall_kind(el, mass) else "framed")))
            lim_txt = ", ".join(f"{k} ≤ {v}" for k, v in by_kind.items())
        else:
            lim = _f(limits.get(cat))
            if not math.isfinite(lim):
                continue
            lim_of = (lambda el, lim=lim: lim)
            lim_txt = f"≤ {lim:g}"
        name = names.get(cat, f"envelope U: {label}")
        rows = cats[cat]
        if not lv.any:
            out.append(Check(name, GROUP, 0.0, "no room polygons in the plans: the envelope cannot be found"))
            continue
        if not rows:
            out.append(Check(name, GROUP, 0.0, f"no {label} found between heated rooms and the outside"))
            continue
        tot = sum(a for _, a, *_ in rows)
        good = sum(a for el, a, U, ok, _ in rows if ok and math.isfinite(U) and U <= lim_of(el) + 1e-9)
        worst = sorted(rows, key=lambda r: (r[3] and math.isfinite(r[2]) and r[2] <= lim_of(r[0]), -r[1]))[:4]
        bad = [f"{el.id} U={U:.2f} ({note})" for el, a, U, ok, note in worst
               if not (ok and math.isfinite(U) and U <= lim_of(el) + 1e-9)]
        det = (f"{len(rows)} {label} between heated rooms and outside, {tot:.0f} m²; {good:.0f} m² meet U {lim_txt} "
               f"W/m²K" + (". Failing: " + "; ".join(bad) if bad else ""))
        out.append(Check(name, GROUP, good / tot if tot > 0 else 0.0, det, value=good / tot if tot > 0 else 0.0))
    return out


def _wall_kind(el, mass: set) -> bool:
    """True for a mass wall: its main material, else its thickest structural layer, is stone/concrete/masonry."""
    mat = (el.material or "").lower()
    if mat in mass:
        return True
    if mat in ("timber", "steel"):
        return False
    layers = el.meta.get("layers") if isinstance(el.meta, dict) else None
    if isinstance(layers, list):
        best = max(((_f(ly.get("thickness"), 0.0), str(ly.get("material", "")).lower()) for ly in layers
                    if isinstance(ly, dict) and str(ly.get("material", "")).lower() in mass | {"timber", "steel"}),
                   default=(0.0, ""))
        return best[1] in mass
    return False


# ---------------------------------------------------------------- 8. roof drainage
def _fill_depth(h: np.ndarray, valid: np.ndarray, edge: np.ndarray) -> np.ndarray:
    """Depth of standing water (priority flood from the edge cells)."""
    ny, nx = h.shape
    W = np.where(edge, h, np.inf)
    done = edge.copy()
    heap = [(float(h[i, j]), i, j) for i, j in np.argwhere(edge)]
    heapq.heapify(heap)
    while heap:
        w, i, j = heapq.heappop(heap)
        for di, dj in N8:
            a, b = i + di, j + dj
            if 0 <= a < ny and 0 <= b < nx and valid[a, b] and not done[a, b]:
                done[a, b] = True
                W[a, b] = max(float(h[a, b]), w)
                heapq.heappush(heap, (W[a, b], a, b))
    d = np.where(valid & np.isfinite(W), W - h, 0.0)
    return np.maximum(d, 0.0)


def _drainage_grid(h: np.ndarray, valid: np.ndarray, g: float, pond_tol: float):
    """(passes-to-edge mask, fall per cell, ponding depth) for a height field."""
    ny, nx = h.shape
    H = np.where(valid, h, np.nan)
    pad = np.pad(valid, 1, constant_values=False)
    full = np.ones_like(valid)
    for di, dj in N8:
        full &= pad[1 + di:1 + di + ny, 1 + dj:1 + dj + nx]
    edge = valid & ~full
    Hp = np.pad(H, 1, constant_values=np.nan)
    desc = np.zeros_like(h)
    asc = np.zeros_like(h)
    recv = np.full(h.shape + (2,), -1, dtype=int)
    best = np.zeros_like(h)
    for di, dj in N8:
        hn = Hp[1 + di:1 + di + ny, 1 + dj:1 + dj + nx]
        dist = g * math.hypot(di, dj)
        drop = (H - hn) / dist
        drop = np.where(np.isfinite(drop), drop, -np.inf)
        better = drop > best + 1e-12
        best = np.where(better, drop, best)
        recv[better] = (np.argwhere(better) + [di, dj]) if better.any() else recv[better]
        desc = np.maximum(desc, np.where(np.isfinite(drop), drop, 0.0))
        asc = np.maximum(asc, np.where(np.isfinite(drop), -drop, 0.0))
    fall = np.where(edge, np.maximum(desc, asc), desc)
    depth = _fill_depth(h, valid, edge)
    drains = np.zeros(h.shape, dtype=bool)
    order = np.argsort(np.where(valid, h, np.inf), axis=None)
    for k in order:
        i, j = divmod(int(k), nx)
        if not valid[i, j]:
            break
        a, b = recv[i, j]
        if a >= 0:
            drains[i, j] = drains[a, b]
        else:
            drains[i, j] = bool(edge[i, j]) or depth[i, j] <= pond_tol
    drains &= depth <= pond_tol
    return drains, fall, depth


def _is_tiled(el) -> bool:
    if (el.material or "").lower() == "roof_tile":
        return True
    layers = el.meta.get("layers") if isinstance(el.meta, dict) else None
    return isinstance(layers, list) and any(isinstance(ly, dict) and str(ly.get("material", "")).lower() == "roof_tile"
                                            for ly in layers)


def _roof_drainage(ctx, c):
    from shapely import contains_xy

    name = c.get("name", "roof drainage")
    g0 = _f(c.get("grid_m"), 0.25)
    min_fall = _f(c.get("min_fall"), 0.02)
    tiled_deg = _f(c.get("tiled_min_deg"))
    pond_tol = _f(c.get("pond_tol_m"), 0.01)
    max_cells = int(c.get("max_cells", 60000))
    enclosed = ctx.enclosed_types()
    lv_rows = [(lid, z, ctx.rooms(lid, include=enclosed)) for lid, z in ctx.levels()]
    cand = ctx.els("roof")
    for e in ctx.els("slab"):
        b = e.mesh.bounds
        cx, cy = b.mean(axis=0)[:2]
        if b[0, 2] > float(ctx.ground(cx, cy)) + 1.0:
            cand.append(e)
    sky = ctx.scene_sky()
    tot_a, ok_a, rows, n_roofs = 0.0, 0.0, [], 0
    for el in cand:
        p = ctx.proj(el)
        if p.area < 0.5:
            continue
        x0, y0, x1, y1 = p.bounds
        g = g0
        while ((x1 - x0) / g) * ((y1 - y0) / g) > max_cells:
            g *= 1.5
        xs = np.arange(x0 + g / 2, x1, g)
        ys = np.arange(y0 + g / 2, y1, g)
        if len(xs) < 2 or len(ys) < 2:
            continue
        gx, gy = np.meshgrid(xs, ys)
        inside = contains_xy(p, gx.ravel(), gy.ravel())
        zt = float(el.mesh.bounds[1, 2]) + 1.0
        o = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, zt)])
        d = np.full(gx.size, np.inf)
        if inside.any():
            dd, _ = ctx.scene(f"own_{el.id}", [el]).first_hit(o[inside], np.tile([0.0, 0.0, -1.0], (int(inside.sum()), 1)))
            d[inside] = dd
        valid = np.isfinite(d).reshape(gx.shape)
        if valid.sum() < 4:
            continue
        h = np.where(valid, zt - d.reshape(gx.shape), 0.0)
        vi = np.flatnonzero(valid.ravel())
        o2 = np.column_stack([gx.ravel()[vi], gy.ravel()[vi], h.ravel()[vi] + 0.02])
        ds, _ = sky.first_hit(o2, np.tile([0.0, 0.0, 1.0], (len(vi), 1)))
        exposed = np.zeros(gx.size, dtype=bool)
        exposed[vi] = ~np.isfinite(ds)
        exposed = exposed.reshape(gx.shape)
        if exposed.sum() * g * g < 1.0:
            continue
        if el.type == "slab":  # only slabs acting as roofs: exposed over enclosed rooms
            ex_pts = np.column_stack([gx[exposed], gy[exposed]])
            over = np.zeros(len(ex_pts), dtype=bool)
            for lid, z, enc in lv_rows:
                if z < float(el.mesh.bounds[0, 2]) - 0.3 and not enc.is_empty:
                    over |= contains_xy(enc, ex_pts[:, 0], ex_pts[:, 1])
            if over.sum() * g * g < max(1.0, 0.2 * len(ex_pts) * g * g):
                continue
        need = math.tan(math.radians(tiled_deg)) if math.isfinite(tiled_deg) and _is_tiled(el) else min_fall
        drains, fall, depth = _drainage_grid(h, valid, g, pond_tol)
        good = exposed & drains & (fall >= need - 1e-9)
        a, ga = float(exposed.sum()) * g * g, float(good.sum()) * g * g
        tot_a += a
        ok_a += ga
        n_roofs += 1
        if ga < a - 1e-9:
            ponds = float((exposed & (depth > pond_tol)).sum()) * g * g
            flat = float((exposed & (fall < need - 1e-9)).sum()) * g * g
            rows.append((a - ga, f"{el.id}: {ga / a:.0%} drains (fall under {need:.0%}: {flat:.1f} m²; standing "
                                 f"water: {ponds:.1f} m², max {float(depth.max()) * 100:.0f} cm)"))
    if n_roofs == 0:
        return [Check(name, GROUP, 0.0, "no roof surface open to the sky found")]
    rows.sort(key=lambda r: -r[0])
    frac = ok_a / tot_a
    det = (f"{n_roofs} roof surfaces open to the sky, {tot_a:.0f} m² in plan, sampled on a {g0:g} m grid; water "
           f"followed downhill (D8): {ok_a:.0f} m² drain to an edge with a fall of at least {min_fall:.0%}"
           + (f" ({tiled_deg:g}° for tiles)" if math.isfinite(tiled_deg) else "")
           + (". " + "; ".join(r for _, r in rows[:4]) if rows else ""))
    return [Check(name, GROUP, frac, det, value=frac)]


# ---------------------------------------------------------------- 9. city water
def _capacity_m3(el) -> tuple:
    """(capacity m³ capped by the measured volume, declared m³)."""
    m = el.meta if isinstance(el.meta, dict) else {}
    decl = _f(m.get("capacity_l")) / 1000.0
    if not math.isfinite(decl):
        decl = _f(m.get("volume_m3"), _f(m.get("capacity_m3"), 0.0))
    vol = el.volume if el.is_solid else float(np.prod(el.mesh.extents))
    return min(decl, vol), decl


def _water_tank(ctx, c):
    name = c.get("name", "water tank up high")
    need = _f(c.get("min_capacity_l"), 2000.0) / 1000.0
    above = _f(c.get("min_above_top_floor_m"), 1.0)
    tanks = [e for e in ctx.els("fixture", "other") if TANK_RE.search(_label(e)) and not SEPTIC_RE.search(_label(e))
             and not WELL_RE.search(_label(e))]
    if not tanks:
        return [Check(name, GROUP, 0.0, "no fixture 'water tank' in the model")]
    n, zs = _storeys(ctx, {"not_room_types": ["stair"]})
    top_floor = max(zs) if zs else 0.0
    roofs = ctx.scene("scene_roofs", ctx.els("roof", "slab"))
    high, notes = 0.0, []
    for e in tanks:
        cap, decl = _capacity_m3(e)
        b = e.mesh.bounds
        cx, cy = b.mean(axis=0)[:2]
        base = float(b[0, 2])
        d, idx = roofs.first_hit([[cx, cy, base + 0.01]], [[0.0, 0.0, -1.0]], max_dist=0.6)
        on_roof = bool(np.isfinite(d[0])) and roofs.element_type(int(idx[0])) == "roof"
        if not on_roof and np.isfinite(d[0]):  # on a slab with sky above: a roof terrace
            on_roof = base > top_floor + 0.5
        is_high = base >= top_floor + above or on_roof
        notes.append(f"{e.id} {decl * 1000:.0f} l declared, {cap * 1000:.0f} l counted, base z = {base:+.2f}"
                     + (" on a roof" if on_roof else "") + ("" if is_high else " (not up high)"))
        if is_high:
            high += cap
    score = clamp01(high / need)
    return [Check(name, GROUP, score, f"top floor at z = {top_floor:+.2f}; " + "; ".join(notes)
                  + f". Need {need * 1000:.0f} l with its base above the top floor or on the roof", value=high * 1000)]


def _infiltration(ctx, c):
    name = c.get("name", "infiltration wells")
    rate = _f(c.get("m3_per_100m2"), 4.6)
    d_f = _f(c.get("min_from_foundation_m"), 1.0)
    d_s = _f(c.get("min_from_septic_m"), 5.0)
    lot = ctx.lot
    imp = _union([ctx.footprint] + [ctx.proj(e) for e in ctx.els("site") if not _is_fence(e)])
    if lot is not None:
        imp = imp.intersection(lot)
    need = rate * imp.area / 100.0
    wells = [e for e in ctx.els("fixture", "other", "site") if WELL_RE.search(_label(e))]
    if not wells:
        return [Check(name, GROUP, 0.0, f"roof and paving {imp.area:.0f} m² need {need:.1f} m³ of infiltration "
                      "wells; none modelled (fixtures with 'what' containing 'infiltration' or 'sumur')", value=0.0)]
    found = _union([ctx.proj(e) for e in ctx.els("foundation")])
    septic = _union([ctx.proj(e) for e in ctx.els("fixture", "other") if SEPTIC_RE.search(_label(e))])
    got, notes = 0.0, []
    for e in wells:
        cap, decl = _capacity_m3(e)
        p = ctx.proj(e)
        df = p.distance(found) if not found.is_empty else float("inf")
        ds = p.distance(septic) if not septic.is_empty else float("inf")
        ok = df >= d_f - 1e-6 and ds >= d_s - 1e-6
        notes.append(f"{e.id} {cap:.1f} m³" + ("" if ok else f" not counted ({df:.1f} m from foundations, "
                                                             f"{ds:.1f} m from the septic tank)"))
        if ok:
            got += cap
    return [Check(name, GROUP, clamp01(got / need) if need > 0 else 1.0,
                  f"roof and paving {imp.area:.0f} m² need {need:.1f} m³ ({rate:g} m³ per 100 m²); counted {got:.1f} m³: "
                  + "; ".join(notes), value=got)]


CHECKS = [
    ("within", _within), ("height", _height), ("footprint", _footprint), ("open_soil", _open_soil),
    ("klb", _klb), ("kdh", _kdh), ("gsb", _gsb), ("rear_clearance", _rear), ("boundary_walls", _boundary_walls),
    ("light_wells", _light_wells), ("fences", _fences), ("ground_floor_level", _ground_floor_level),
    ("earth_disturbance", _earth), ("water_edge", _water_edge), ("floodway", _floodway), ("trees", _trees_check),
    ("meadow_touch", _touch), ("parking", _parking), ("envelope", _envelope), ("roof_drainage", _roof_drainage),
    ("water_tank", _water_tank), ("infiltration", _infiltration),
]
