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
WELL_RE = re.compile(r"infiltrat|sumur|resapan|biopor|bioswale|soakaway|soakage|soak[\s_-]*pit|soak[\s_-]*well", re.I)
SEPTIC_RE = re.compile(r"septic|septik", re.I)
# rainwater fittings: gutters, downpipes, outlets (not part of the building's footprint or of its front wall)
RAIN_RE = re.compile(r"gutter|down[\s_-]*pipe|downspout|rain[\s_-]*(water|collector|head|outlet|leader|chain|spout)|"
                     r"\btalang|scupper|spout|\brwp\b|drain[\s_-]*pipe|\bpipe\b|_pipe|pipe_", re.I)
LOW_WALL_M = 2.5          # garden and boundary walls, piers and gate leaves up to this height are not the building
NEAR_COVER_M = 0.6        # a low element this close to a raised roof, slab or tall wall is part of the building
DIRS16 = np.array([[math.cos(a), math.sin(a), 0.0] for a in np.linspace(0, 2 * math.pi, 16, endpoint=False)])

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
        except Exception as exc:  # a check never takes the module down; it could not decide
            why = f"check raised {type(exc).__name__}: {exc}"[:300]
            got = [_nv(n, 0.0, why) for n in _section_names(key, c)]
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
    if method == "none":
        return float("nan")
    if method == "storeys":
        method = "perimeter_mean"
    try:
        if method == "above_ground_grid":
            return float(_height_grid(ctx, c)[0])
        return float(_height_perimeter(ctx, c)[0])
    except Exception:
        return float("nan")


def height_readings(sub, site, spec) -> dict | None:
    """The building's height (m) under each reading the regulation's wording allows, for the honesty check of the
    claim: {reading: metres}. None when the regulation measures no height in metres (it counts storeys, or
    `rules.height.claim_method` is "none").

    Grid rule (height above the natural ground at every point): as the regulation counts it, and with chimneys,
    equipment and every fixture counted. Perimeter rule (highest point above the mean ground along the
    perimeter): the highest point of the building or of anything on it (a water tank on the roof is a highest
    point too), over the mean ground along the perimeter of the building with or without its site works."""
    cfg = (spec or {}).get("rules") or {}
    c = cfg.get("height") or {}
    method = c.get("claim_method") or c.get("method", "perimeter_mean")
    if method in ("none", "storeys"):
        return None
    ctx = _Ctx(sub, site, cfg)
    out = {}

    def put(label, fn):
        try:
            v = float(fn())
        except Exception:
            return
        if math.isfinite(v):
            out[label] = v

    if method == "above_ground_grid":
        put("above the natural ground at every point, as the regulation counts it", lambda: _height_grid(ctx, c)[0])
        put("above the natural ground at every point, every fixture counted",
            lambda: _height_grid(ctx, dict(c, exempt_m=0.0), fixtures=True)[0])
        return out
    try:
        tops = {"the highest point of the building": _height_perimeter(ctx, c)[1]}
    except Exception:
        return out
    fx = [e for e in ctx.els("fixture") if len(e.mesh.faces)]
    if fx:
        tops["the highest point of anything on it"] = max(tops["the highest point of the building"],
                                                           max(float(e.mesh.bounds[1, 2]) for e in fx))
    grade = _f((cfg.get("footprint") or {}).get("grade_max_m"), 0.6)
    from shapely.geometry import Polygon

    def kdb():
        return _union([p for _, p in ctx.building_parts(grade)])

    for pname, fp_fn in (("the building", lambda: ctx.footprint), ("the building without its site works", kdb)):
        try:
            pts = _sample_ring(_union([Polygon(p.exterior) for p in _polys(fp_fn())]), 0.5)
            g = float(np.mean(ctx.ground(pts[:, 0], pts[:, 1])))
        except Exception:
            continue
        for tname, top in tops.items():
            out[f"{tname} over the mean ground along the perimeter of {pname}"] = top - g
    return out


def footprint_readings(sub, site, spec) -> dict | None:
    """Plan area (m2) of "the building" under each scope the contract's wording allows, for the honesty check of the
    claim: every building element (fences and gates in or out), the building as the regulations count it (paving,
    steps and ramps on the ground, low garden walls, guards at grade and rainwater fittings left out), and the
    building with its foundations. Site works are never the building. None when the model's projection covers less
    than half the outline of its elements (flat or broken meshes: no footprint can be measured)."""
    cfg = (spec or {}).get("rules") or {}
    ctx = _Ctx(sub, site, cfg)
    grade = _f((cfg.get("footprint") or {}).get("grade_max_m"), 0.6)
    every = _union([ctx.proj(e) for e in ctx.els(*BUILDING) if len(e.mesh.faces)])
    out = {}
    for label, fn in (("every building element", lambda: every),
                      ("the building without fences and gates", lambda: ctx.footprint),
                      ("the building as the regulations count it",
                       lambda: _union([p for _, p in ctx.building_parts(grade)])),
                      ("the building with its foundations",
                       lambda: _union([every] + [ctx.proj(e) for e in ctx.els("foundation") if len(e.mesh.faces)]))):
        try:
            a = float(fn().area)
        except Exception:
            continue
        if math.isfinite(a) and a > 0:
            out[label] = a
    try:                 # each element's own plan outline, so that a flat or open mesh still covers its extent
        import shapely

        hull = float(shapely.union_all([shapely.MultiPoint(e.mesh.vertices[:, :2]).convex_hull.buffer(0.05)
                                        for e in ctx.els(*BUILDING)]).area)
    except Exception:
        hull = 0.0
    if hull > 0 and max(out.values(), default=0.0) < 0.5 * hull:
        return None
    return out


# ---------------------------------------------------------------- outcomes
def _nv(name, score, reason, **kw) -> Check:
    """A check the grader cannot decide: never a FAIL (score is the best estimate, not used)."""
    return Check(name, GROUP, float(score), f"not verified: {reason}", passed=None, outcome="NOT_VERIFIED", **kw)


def _na(name, reason, **kw) -> Check:
    """A requirement that does not arise, with the positive evidence in the detail."""
    return Check(name, GROUP, 1.0, f"not applicable: {reason}", passed=None, outcome="NOT_APPLICABLE", **kw)


def _section_names(key, c) -> list:
    """The check names a spec section produces (for a check that raised)."""
    if key == "envelope":
        names = c.get("names") or {}
        cats = [k for k in ("wall", "roof", "window", "floor")
                if (k == "wall" and c.get("wall_by_kind")) or k in (c.get("limits") or {})]
        return [names.get(k, f"envelope U: {k}s") for k in cats] or ["envelope U-values"]
    if key == "boundary_walls":
        return [c.get("name", "boundary walls: no openings"), c.get("name_height", "boundary walls: height")]
    return [c.get("name", key)]


# ---------------------------------------------------------------- geometry helpers
def _label(el) -> str:
    m = el.meta if isinstance(el.meta, dict) else {}
    return " ".join(str(x) for x in (el.id, m.get("what", ""), m.get("name", "")))


def _is_fence(el) -> bool:
    return el.type in ("wall", "guard", "site", "column", "door", "other") and bool(FENCE_RE.search(_label(el)))


def _is_exempt(el) -> bool:
    return el.type == "fixture" or bool(EXEMPT_RE.search(_label(el)))


def _plan_width(p) -> tuple:
    """(narrow, long) side of a plan geometry's minimum rotated rectangle."""
    if p is None or p.is_empty:
        return 0.0, 0.0
    r = p.minimum_rotated_rectangle
    if r.geom_type != "Polygon":
        return 0.0, float(r.length) if hasattr(r, "length") else 0.0
    c = np.asarray(r.exterior.coords)
    a, b = float(np.linalg.norm(c[1] - c[0])), float(np.linalg.norm(c[2] - c[1]))
    return min(a, b), max(a, b)


def _is_rain_fitting(el, p, roofs) -> bool:
    """Gutters, downpipes and rainwater outlets: by name (and narrow in plan), or an unnamed 'other' element that
    is a vertical pipe or a thin channel lying along a roof's edge at the roof's height."""
    if el.type not in ("other", "beam", "column", "guard") or p is None or p.is_empty:
        return False
    w, _ = _plan_width(p)
    if RAIN_RE.search(_label(el)):
        return w <= 0.6
    m = el.meta if isinstance(el.meta, dict) else {}
    if el.type != "other" or str(m.get("name", "")).strip() or str(m.get("what", "")).strip():
        return False         # a named part (a brise-soleil, a fascia) is the building's: only names say 'gutter'
    ext = el.mesh.extents
    if max(ext[0], ext[1]) <= 0.25 and ext[2] >= 1.0:      # an unnamed downpipe: against a roof's outline
        return any(p.distance(rp.boundary) <= 0.3 for _, rp in roofs if not rp.is_empty)
    if w > 0.4 or ext[2] > 0.5:
        return False
    b = el.mesh.bounds
    for r, rp in roofs:
        rb = r.mesh.bounds
        if b[1, 2] < rb[0, 2] - 0.5 or b[0, 2] > rb[1, 2] + 0.3 or rp.is_empty:
            continue
        edge = rp.boundary.buffer(0.35)
        if p.intersection(edge).area >= 0.8 * p.area:
            return True
    return False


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

    # ---- what is the building (KDB, GSB, rear clearance)
    def rel_z(self, el) -> tuple:
        """(bottom, top) of an element above the natural ground under its centre."""
        b = el.mesh.bounds
        c = b.mean(axis=0)
        g = float(self.ground(c[0], c[1]))
        return float(b[0, 2]) - g, float(b[1, 2]) - g

    def site_works(self, grade: float) -> dict:
        """Building-typed elements that are not the building: id -> reason. Buried parts, slabs, steps and ramps
        lying on the ground (top at most `grade` above it), guards standing at grade and rainwater fittings."""
        key = ("site_works", grade)
        if key in self._cache:
            return self._cache[key]
        out = {}
        roofs = [(e, self.proj(e)) for e in self.els("roof")]
        for e in self.building():
            bot, top = self.rel_z(e)
            if top <= 0.05:
                out[e.id] = "buried"
            elif e.type in ("slab", "stair", "ramp") and top <= grade:
                out[e.id] = "on the ground"
            elif e.type == "guard" and bot <= grade:
                out[e.id] = "guard at grade"
            elif _is_rain_fitting(e, self.proj(e), roofs):
                out[e.id] = "rainwater fitting"
        self._cache[key] = out
        return out

    def low_items(self, grade: float) -> set:
        """Low elements: walls, piers, gate leaves and their rails, pickets and other items whose top is at most
        LOW_WALL_M above the ground (garden and boundary walls, whatever their name); not flat plates (canopies)."""
        key = ("low", grade)
        if key not in self._cache:
            skip = self.site_works(grade)
            low = set()
            for e in self.building():
                if e.id in skip or e.type not in ("wall", "column", "door", "other"):
                    continue
                bot, top = self.rel_z(e)
                plate = e.type == "other" and float(np.ptp(e.mesh.bounds[:, 2])) <= 0.6 and \
                    self.proj(e).area >= 2.0
                if top <= LOW_WALL_M + 1e-6 and not plate:
                    low.add(e.id)
            self._cache[key] = low
        return self._cache[key]

    def cover(self, grade: float):
        """Plan area of raised roofs and slabs and of walls taller than LOW_WALL_M: what makes a building."""
        key = ("cover", grade)
        if key not in self._cache:
            skip, low = self.site_works(grade), self.low_items(grade)
            parts = []
            for e in self.building():
                if e.id in skip or e.id in low:
                    continue
                bot, top = self.rel_z(e)
                if e.type in ("roof", "slab") and bot > grade:
                    parts.append(self.proj(e))
                elif e.type in ("wall", "glazing") and top > LOW_WALL_M:
                    parts.append(self.proj(e))
                elif e.type == "other" and bot > grade and float(np.ptp(e.mesh.bounds[:, 2])) <= 0.6 \
                        and self.proj(e).area >= 2.0:
                    parts.append(self.proj(e))
            self._cache[key] = _union(parts)
        return self._cache[key]

    def building_parts(self, grade: float) -> list:
        """[(element, plan projection counted)] for the building proper: site works left out; a low free-standing
        element counts only where it stands within NEAR_COVER_M of a raised roof, slab or tall wall."""
        key = ("bparts", grade)
        if key not in self._cache:
            skip, low = self.site_works(grade), self.low_items(grade)
            near = self.cover(grade).buffer(NEAR_COVER_M) if low else None
            out = []
            for e in self.building():
                if e.id in skip:
                    continue
                p = self.proj(e)
                if e.id in low:
                    p = p.intersection(near) if near is not None and not near.is_empty else _empty()
                if not p.is_empty and p.area > 1e-4:
                    out.append((e, p))
            self._cache[key] = out
        return self._cache[key]

    def left_out(self, grade: float) -> str:
        """Short account of the building-typed elements not counted as the building."""
        skip, low = self.site_works(grade), self.low_items(grade)
        by = {}
        for i, r in skip.items():
            by.setdefault(r, []).append(i)
        kept = {e.id for e, _ in self.building_parts(grade)}
        free = sorted(i for i in low if i not in kept)
        if free:
            by[f"free-standing walls, piers or gates up to {LOW_WALL_M:g} m"] = free
        return "; ".join(f"{r}: {_fmt_ids(sorted(ids), 4)}" for r, ids in by.items())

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
        return [_nv(name, 0.0, "the model has no geometry to place")]
    tol = _f(c.get("tolerance_m"), 0.1)
    frac = allp.intersection(area.buffer(tol)).area / allp.area
    out_m2 = allp.area - allp.intersection(area.buffer(tol)).area
    score = ramp_score(frac, _f(c.get("min_fraction"), 0.999), _f(c.get("zero_at"), 0.9))
    what = "lot" if lot_rule else "survey area"
    det = f"{frac:.1%} of the plan area of all built elements lies inside the {what} ({out_m2:.1f} m² outside)"
    if score < 0.999:   # evidence: the elements outside, how much and how far
        from shapely.geometry import Point

        inside, edge = area.buffer(tol), area.boundary
        rows = []
        for e in ctx.els():
            p = ctx.proj(e)
            if p.is_empty:
                continue
            o = p.difference(inside)
            if o.area > 0.01:
                far = max((edge.distance(Point(xy)) for g in getattr(o, "geoms", [o]) if g.geom_type == "Polygon"
                           for xy in g.exterior.coords), default=0.0)
                rows.append((o.area, e.id, e.type, far))
        rows.sort(reverse=True)
        det += "; outside: " + "; ".join(f"{i} ({t}) {a:.1f} m², up to {d:.2f} m beyond" for a, i, t, d in rows[:4]) \
            + (f" and {len(rows) - 4} more" if len(rows) > 4 else "")
    return [Check(name, GROUP, score, det, value=frac)]


# ---------------------------------------------------------------- 2. height
def _height_grid(ctx, c, fixtures: bool = False):
    """Max over a plan grid of (top of the building - natural ground below). Returns (h, x, y, note). With
    `fixtures`, every fixture counts as building (a reading of the claim, not of the rule)."""
    from scipy.ndimage import maximum_filter

    step = _f(c.get("grid_m"), 0.5)
    exempt_m = _f(c.get("exempt_m"), 0.0)
    bld = ctx.building()
    fx = ctx.els("fixture")
    main = [e for e in bld if not _is_exempt(e)]
    ex = [e for e in bld + fx if _is_exempt(e)]
    if fixtures:
        main, ex = bld + fx, []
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
    site_works = bool(c.get("site_works_excluded", False))
    grade = _f(c.get("grade_max_m"), 0.6)
    if site_works:
        fp = _union([p for _, p in ctx.building_parts(grade)])
        how = ("vertical projection of the building, overhangs included; not counted: "
               + (ctx.left_out(grade) or "nothing"))
    else:
        fp = ctx.footprint
        how = "vertical projection of every part, overhangs included"
    area = float(fp.area)
    if c.get("binding", True) is False:
        return [Check(name, GROUP, 1.0, f"footprint {area:.0f} m² (vertical projection, overhangs included). "
                      f"{c.get('note', 'not binding')}", weight=0.0, value=area)]
    plot = _plot_area(ctx, c)
    frac = area / plot
    mx = _f(c.get("max_fraction"))
    band = _f(c.get("nv_band"), 0.0)
    score = ramp_score(frac, mx, _f(c.get("zero_at"), mx + 0.1))
    det = f"footprint {area:.2f} m² ({how}) / plot {plot:.0f} m² = {frac:.2%}; at most {mx:.0%}"
    if mx < frac <= mx + band + 1e-12:
        return [_nv(name, score, f"{frac:.2%} is within {band * 100:g} percentage points ({band * plot:.1f} m²) "
                    f"above the {mx:.0%} limit: small attached parts (drips, fascias, fittings) whose status the "
                    f"regulation does not define can make that difference. {det}", value=frac)]
    if frac <= mx:     # flat meshes project to nothing: a small footprint is then no proof of a pass
        hull = _outline_hull(ctx, grade)
        if area < 0.5 * hull:
            return [_nv(name, score, f"the model's projection covers less than half the outline of its elements "
                        f"({area:.0f} of {hull:.0f} m²): flat or broken meshes. {det}", value=frac)]
    return [Check(name, GROUP, score, det, value=frac)]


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
    mx = _f(c.get("max"))
    zero = _f(c.get("zero_at"), mx * 1.15)
    r = total / lot
    missing = sorted(s.id for s in ctx.sub.spaces.values() if s.type in enclosed and s.polygon is None)
    det = (f"total floor area {total:.0f} m² (enclosed room polygons per level, interior walls closed: "
           f"{', '.join(per) or 'none'}) / lot {lot:.0f} m² = {r:.2f}; at most {mx:.2f}")
    if total > 0 and (not missing or r > mx):   # complete, or a lower bound already over the limit
        return [Check(name, GROUP, ramp_score(r, mx, zero), det
                      + (f" ({len(missing)} enclosed spaces have no polygon: the area is a lower bound)" if missing
                         else ""), value=r)]
    # an exact upper bound: every storey's floor lies inside the building's vertical projection
    n, fp, why = _storey_bound(ctx)
    if math.isfinite(fp):
        ub = n * fp / lot
        if ub <= mx + 1e-9:
            return [Check(name, GROUP, 1.0, f"{len(missing)} enclosed spaces have no room polygon "
                          f"({_fmt_ids(missing, 4)}); upper bound: {n} levels x footprint {fp:.0f} m² / "
                          f"lot {lot:.0f} m² "
                          f"= {ub:.2f}; at most {mx:.2f}", value=ub)]
        why = f"the upper bound {n} levels x footprint {fp:.0f} m² / lot = {ub:.2f} is over {mx:.2f}"
    what = "no enclosed room polygons in the plans" if total == 0 else \
        f"{len(missing)} enclosed spaces have no room polygon ({_fmt_ids(missing, 4)})"
    return [_nv(name, ramp_score(r, mx, zero) if total > 0 else 0.0, f"{what}; {why}. {det}", value=r)]


def _storey_bound(ctx) -> tuple:
    """(levels, footprint m², note) for the bound 'floor area <= levels x footprint'. The footprint is NaN when
    the model's projection does not even cover its walls' outline (broken geometry: no bound)."""
    zs = sorted(z for _, z in ctx.levels() if math.isfinite(z))
    n, last = 0, None
    for z in zs:
        if last is None or z - last > 0.5:
            n += 1
            last = z
    fc = ctx.cfg.get("footprint") or {}
    grade = _f(fc.get("grade_max_m"), 0.6)
    if fc.get("site_works_excluded"):     # the KDB footprint: paving, steps and garden walls hold no storey
        fp = _union([p for _, p in ctx.building_parts(grade)])
    else:
        fp = ctx.footprint
    hull = _outline_hull(ctx, grade)
    if n == 0 or fp.is_empty or fp.area < 0.5 * hull:
        return n, float("nan"), (f"the model's projection ({fp.area:.0f} m²) covers less than half the outline of "
                                 f"its elements ({hull:.0f} m²; flat or broken meshes): no bound")
    return n, float(fp.area), ""


def _outline_hull(ctx, grade: float) -> float:
    """Plan area of the outline of the building's elements (site works and low free-standing items left out), flat
    meshes included: each element's vertices are hulled and widened by 0.5 m, and each group of touching elements
    counts by its convex hull (a detached pavilion is its own group). A projection much smaller than this means
    broken geometry."""
    import shapely

    skip, low = ctx.site_works(grade), ctx.low_items(grade)
    hulls = [shapely.MultiPoint(e.mesh.vertices[:, :2]).convex_hull.buffer(0.5)
             for e in ctx.building() if e.id not in skip and e.id not in low and len(e.mesh.vertices)]
    if not hulls:
        return 0.0
    u = shapely.union_all(hulls)
    return float(sum(g.convex_hull.area for g in getattr(u, "geoms", [u])))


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
    tol = _f(c.get("tolerance_m"), 0.02)
    street = ctx.street_edge()
    strip = ctx.lot.buffer(0.5).intersection(street.buffer(gsb, cap_style=2))
    skip, low = ctx.site_works(grade), ctx.low_items(grade)
    bld = [e for e in ctx.building() if e.id not in skip]
    inside = [(e, ctx.proj(e).intersection(strip)) for e in bld]
    inside = [(e, p) for e, p in inside if p.area > 0.01]
    walls = _union([p for e, p in inside if e.type in ("wall", "glazing", "door")])
    roofs_ok, bad, notes = [], [], []
    ok_bottom = np.inf
    for e, p in inside:
        if e.type == "roof":
            if walls.is_empty or p.intersection(walls.buffer(0.05)).area < 0.02:
                roofs_ok.append(p)
                ok_bottom = min(ok_bottom, float(e.mesh.bounds[0, 2]))
            else:
                bad.append((e, p))
    roof_ok = _union(roofs_ok)
    carports = _union([s.polygon for s in ctx.sub.spaces.values() if s.type == "carport" and s.polygon is not None])
    fences = []
    for e, p in inside:
        if e.type == "roof":
            continue
        if e.type == "guard" and ctx.rel_z(e)[1] <= 1.6:
            continue
        if e.id in low:      # a fence, a gate leaf or a pier: free-standing and at most LOW_WALL_M high
            fences.append(e.id)
            continue
        if not roof_ok.is_empty and p.difference(roof_ok.buffer(0.3)).area < 0.01:
            if e.type in ("column", "beam"):
                continue
            if e.type in ("other", "guard") and float(e.mesh.bounds[1, 2]) >= ok_bottom - 0.6:
                continue     # fascia, gutter or trim of the open carport roof
        bad.append((e, p))
    if not roof_ok.is_empty:
        notes.append(f"open carport roof {roof_ok.area:.1f} m² in the strip allowed"
                     + (" (over a carport space)" if not carports.is_empty and carports.intersects(roof_ok) else ""))
    if fences:
        notes.append(f"fences, gates and piers up to {LOW_WALL_M:g} m allowed: {_fmt_ids(sorted(fences), 4)}")
    lo = ctx.left_out(grade)
    if lo:
        notes.append(f"not the building: {lo}")
    if not bad:
        return [Check(name, GROUP, 1.0, f"nothing but fences, gates, paving and open carport roofs within {gsb:g} m "
                      f"of the street boundary. {'; '.join(notes)}", value=gsb)]
    dmin = min(street.distance(p) for _, p in bad)
    near = sorted(bad, key=lambda r: street.distance(r[1]))
    det = (f"{_fmt_ids(e.id for e, _ in near)} stand within {gsb:g} m of the street boundary, the nearest "
           f"{dmin:.3f} m from it. {'; '.join(notes)}")
    if dmin >= gsb - tol:
        return [_nv(name, 1.0, f"the nearest part is {dmin:.3f} m from the street boundary, within the {tol:g} m "
                    f"modelling tolerance of {gsb:g} m. {det}", value=dmin)]
    proud = _proud_fittings(ctx, street, [(e, p) for e, p in bad if street.distance(p) < gsb - tol], gsb - tol, low)
    if proud:
        return [_nv(name, 1.0, f"only windows or doors cross the line, set at most {PROUD_M:g} m proud of a front "
                    f"wall that keeps it ({proud}); the line is measured to the front wall. {det}", value=dmin)]
    return [Check(name, GROUP, min(0.99, ramp_score(dmin, gsb - tol, zero)), det, value=dmin)]


PROUD_M = 0.15


def _proud_fittings(ctx, street, short, line: float, low) -> str:
    """Text naming each window or door in `short` and the wall it is set in, when every one of them stands at
    most PROUD_M in front of a full-height wall (not a low garden wall) that itself keeps the line; else ''."""
    if not short or any(e.type not in ("glazing", "door") for e, _ in short):
        return ""
    import shapely

    def outline(w):     # a wall drawn as a flat plane projects to nothing: use its vertices' outline
        p = ctx.proj(w)
        return p if not p.is_empty else shapely.MultiPoint(w.mesh.vertices[:, :2]).convex_hull

    walls = [(w, outline(w)) for w in ctx.els("wall") if w.id not in low and len(w.mesh.vertices)]
    out = []
    for e, p in short:
        d = street.distance(p)
        host = [(w, street.distance(wp)) for w, wp in walls if wp.distance(p) <= PROUD_M]
        host = [(w, wd) for w, wd in host if wd >= line and wd - d <= PROUD_M]
        if not host:
            return ""
        w, wd = min(host, key=lambda r: r[1])
        out.append(f"{e.id} at {d:.3f} m in {w.id} at {wd:.3f} m")
    return "; ".join(out[:4]) + (f" and {len(out) - 4} more" if len(out) > 4 else "")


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
    tol = _f(c.get("tolerance_m"), 0.02)
    line = _union([LineString([a, b]).buffer(1e-6) for a, b in rear]).boundary
    solid, over = [], []          # walls and enclosed parts; overhangs (eaves, canopies, balconies) above 2 m
    for e, p in ctx.building_parts(grade):
        d = p.distance(line)
        if d >= need - 1e-9:
            continue
        overhang = e.type in ("roof", "beam", "other", "guard", "slab") and ctx.rel_z(e)[0] >= 2.0
        (over if overhang else solid).append((e.id, d))
    lo = ctx.left_out(grade)
    note = f" Not the building: {lo}." if lo else ""
    if not solid and not over:
        return [Check(name, GROUP, 1.0, f"the building keeps at least {need:g} m from the rear boundary.{note}",
                      value=need)]
    dsol = min((d for _, d in solid), default=float("inf"))
    dall = min(d for _, d in solid + over)
    det = (f"within {need:g} m of the rear boundary: walls and enclosed parts "
           f"{_fmt_ids(i for i, _ in sorted(solid, key=lambda r: r[1])) or 'none'}"
           + (f" (nearest {dsol:.3f} m)" if solid else "")
           + (f"; overhangs 2 m or more above the ground {_fmt_ids(i for i, _ in sorted(over, key=lambda r: r[1]))} "
              f"(nearest {min(d for _, d in over):.3f} m)" if over else "") + "." + note)
    score = ramp_score(dall, need - tol, zero)
    if dsol < need - tol:
        return [Check(name, GROUP, min(0.99, ramp_score(dsol, need - tol, zero)), det, value=dsol)]
    if solid:
        return [_nv(name, score, f"the nearest wall is {dsol:.3f} m from the rear boundary, within the {tol:g} m "
                    f"modelling tolerance of {need:g} m. {det}", value=dsol)]
    return [_nv(name, score, "only overhangs reach into the clearance; the regulation measures the front line to the "
                f"front wall and gives the rear clearance as half of it, without saying whether eaves and canopies "
                f"count. {det}", value=dall)]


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
    open_area, n_walls, glass_ids, hole_ids, wall_ids, perp_ids = 0.0, 0, set(), set(), set(), set()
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
        for e in glaz:   # only glazing set in the boundary face: upright and parallel to the boundary
            pe = ctx.proj(e)
            if pe.intersection(zone).area <= 0.002:
                continue
            ext = e.mesh.extents
            w_, l_ = _plan_width(pe)
            if ext[2] < 0.3 and w_ > 0.3:
                perp_ids.add(e.id)          # lying flat: a roof light, not an opening in the wall
                continue
            r = pe.minimum_rotated_rectangle
            cc = np.asarray(r.exterior.coords) if r.geom_type == "Polygon" else np.zeros((0, 2))
            if len(cc) >= 3:
                e1, e2 = cc[1] - cc[0], cc[2] - cc[1]
                ax = e1 if np.linalg.norm(e1) >= np.linalg.norm(e2) else e2
                ax = ax / max(np.linalg.norm(ax), 1e-12)
                if l_ >= 2.0 * max(w_, 1e-6) and abs(float(ax @ t)) < 0.9:
                    perp_ids.add(e.id)      # a pane at right angles to the boundary: faces along it
                    continue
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
        out.append(Check(name_o, GROUP, 1.0, f"no wall stands within {zone_m:g} m of a side or rear boundary"
                         + (f"; glazing at right angles to it or lying flat: {_fmt_ids(sorted(perp_ids))}"
                            if perp_ids else ""), value=0.0))
    else:
        score = 0.0 if glass_ids else ramp_score(open_area, 0.0, _f(c.get("open_zero_m2"), 0.5))
        det = (f"{n_walls} wall parts within {zone_m:g} m of a side or rear boundary ({_fmt_ids(sorted(wall_ids))}); "
               f"horizontal rays toward the boundary find {open_area:.2f} m² of openings"
               + (f" in {_fmt_ids(sorted(hole_ids))}" if hole_ids else "")
               + (f"; glazing on the boundary: {_fmt_ids(sorted(glass_ids))}" if glass_ids else "")
               + (f"; glazing in the zone but not in the boundary face (at right angles or lying flat): "
                  f"{_fmt_ids(sorted(perp_ids))}" if perp_ids else ""))
        out.append(Check(name_o, GROUP, score, det, value=open_area))
    name_h = c.get("name_height", "boundary walls: height")
    zero_h = _f(c.get("height_zero_at_m"), max_h + 1.0)
    out.append(Check(name_h, GROUP, ramp_score(h_top, max_h, zero_h) if h_top > 0 else 1.0,
                     (f"highest part within {zone_m:g} m of a side or rear boundary: {h_top:.2f} m above the ground "
                      f"({h_where}); at most {max_h:g} m") if h_top > 0 else "nothing built on the side or rear "
                     "boundaries", value=h_top))
    return out


def _street_frame(ctx):
    """(a, unit along the street edge, unit inward normal, edge length) of the street boundary."""
    street = ctx.street_edge()
    a, b = np.asarray(street.coords[0], dtype=float), np.asarray(street.coords[-1], dtype=float)
    L = float(np.linalg.norm(b - a))
    t = (b - a) / L
    n = np.array([-t[1], t[0]])
    if np.dot(np.asarray(ctx.lot.centroid.coords[0]) - a, n) < 0:
        n = -n
    return a, t, n, L


def _light_wells(ctx, c):
    """Open courts of at least w x l, open to the sky, for every `per_depth_m` of building depth, where the building
    has no side clearance. Each court is measured on its own; undecidable readings of the rule are NOT_VERIFIED."""
    from scipy.ndimage import binary_opening, label
    from shapely import contains_xy
    from shapely.geometry import LineString

    name = c.get("name", "light and air: open courts")
    w, l = _f(c.get("min_w_m"), 2.0), _f(c.get("min_l_m"), 3.0)
    per = _f(c.get("per_depth_m"), 15.0)
    g = _f(c.get("grid_m"), 0.25)
    grade = _f(c.get("grade_max_m"), 0.6)
    touch = _f(c.get("touch_m"), 0.1)
    parts = ctx.building_parts(grade)
    fp = _union([p for _, p in parts])
    if fp.is_empty:
        return [_nv(name, 0.0, "no building found to measure")]
    a, t, n, _ = _street_frame(ctx)
    fpts = np.vstack([np.asarray(p.exterior.coords) for p in _polys(fp)])
    dd = (fpts - a) @ n
    dmin, dmax = float(dd.min()), float(dd.max())
    depth = dmax - dmin
    need_lo = int(math.floor(depth / per + 1e-9))
    need_hi = max(1, int(math.ceil(depth / per - 1e-9)))
    side, _ = _boundary_edges(ctx)
    gaps = [fp.distance(LineString([p, q])) for p, q in side]
    applies = bool(gaps) and max(gaps) <= touch
    lot = ctx.lot
    x0, y0, x1, y1 = lot.bounds
    xs = np.arange(x0 + g / 2, x1, g)
    ys = np.arange(y0 + g / 2, y1, g)
    gx, gy = np.meshgrid(xs, ys)
    pd = (np.column_stack([gx.ravel(), gy.ravel()]) - a) @ n
    region = contains_xy(lot, gx.ravel(), gy.ravel()) & (pd >= dmin - 1e-6) & (pd <= dmax + 1e-6)
    # the sky ray starts 1.0 m above the ground: paving, steps, planters and garden walls lower than that are not cover
    skip = ctx.site_works(grade)
    sky = ctx.scene(f"scene_courts_{grade}", [e for e in ctx.els() if e.type != "foundation" and e.id not in skip])
    zg = ctx.ground(gx.ravel(), gy.ravel())
    o = np.column_stack([gx.ravel(), gy.ravel(), zg + 1.0])
    hit = np.zeros(len(o), dtype=bool)
    if region.any():
        d, _ = sky.first_hit(o[region], np.tile([0.0, 0.0, 1.0], (int(region.sum()), 1)))
        hit[np.flatnonzero(region)] = np.isfinite(d)
    open_ = (region & ~hit).reshape(gx.shape)
    cw, cl = int(round(w / g)), int(round(l / g))
    courts = binary_opening(open_, structure=np.ones((cw, cl))) | binary_opening(open_, structure=np.ones((cl, cw)))
    lab, n_ok = label(courts, structure=np.ones((3, 3)))     # narrow links are cut: each court counts on its own
    areas = sorted((float((lab == k).sum()) * g * g for k in range(1, n_ok + 1)), reverse=True)
    gap_txt = ", ".join(f"{x:.2f}" for x in gaps) if gaps else "no side boundary found"
    det = (f"building depth {depth:.1f} m (the building proper, site works left out); open courts of at least "
           f"{w:g} x {l:g} m open to the sky (from 1.0 m above the ground), each measured on its own: {n_ok}"
           + (f" ({', '.join(f'{x:.0f} m²' for x in areas)})" if areas else "")
           + f"; gaps to the side boundaries {gap_txt} m")
    if n_ok >= need_hi:
        return [Check(name, GROUP, 1.0, f"{det}; {need_hi} needed under any reading of 'for every {per:g} m'",
                      value=n_ok)]
    score = n_ok / need_hi
    if gaps and min(gaps) > touch:
        return [_na(name, f"the building keeps {gap_txt} m from its side boundaries: it has side clearance on both "
                    f"sides, and the rule applies only where a building has none. {det}", value=n_ok)]
    if applies and n_ok < need_lo:
        return [Check(name, GROUP, min(0.99, score), f"{det}; the building stands on both side boundaries and "
                      f"needs at least {need_lo} court(s) for its depth", value=n_ok)]
    why = []
    if need_lo <= n_ok < need_hi:
        why.append(f"'one for every {per:g} m of building depth' asks {need_lo} or {need_hi} for {depth:.1f} m "
                   f"and {n_ok} are found")
    if not applies:
        why.append("the building does not stand on both side boundaries (gaps " + gap_txt + " m) and the "
                   "regulation does not say how much clearance counts as 'side clearance'")
    return [_nv(name, score, "; ".join(why) + ". " + det, value=n_ok)]


def _fences(ctx, c):
    """Fence height, and (optionally) see-through above a height. The street fence is judged as one run."""
    if c.get("street_only"):
        return _street_fence(ctx, c)
    name = c.get("name", "fences")
    mx = _f(c.get("max_height_m"), 2.0)
    fences = [e for e in ctx.els() if _is_fence(e) and e.type != "door"]
    if not fences:
        return [Check(name, GROUP, 1.0, "no fence modelled", weight=0.0)]
    scores, notes = [], []
    for e in fences:
        b = e.mesh.bounds
        cx, cy = b.mean(axis=0)[:2]
        h = float(b[1, 2] - ctx.ground(cx, cy))
        scores.append(ramp_score(h, mx, mx + 0.5))
        if h > mx:
            notes.append(f"{e.id} {h:.2f} m high")
    return [Check(name, GROUP, float(np.mean(scores)), f"{len(fences)} fence elements; at most {mx:g} m high"
                  + (": " + "; ".join(notes) if notes else ": all within the limits"), value=len(fences))]


def _street_run(ctx, c):
    """The street fence as one run: [(id, part mesh, u0, u1, top above ground, ground z)] for every upright part
    of a fence, gate, pier or low wall within `street_within_m` of the street boundary and parallel to it."""
    grade = _f(c.get("grade_max_m"), 0.6)
    within = _f(c.get("street_within_m"), 1.0)
    a, t, n, L = _street_frame(ctx)
    a3, t3, n3 = np.array([a[0], a[1], 0.0]), np.array([t[0], t[1], 0.0]), np.array([n[0], n[1], 0.0])
    skip = ctx.site_works(grade)
    run = []
    for e in ctx.els("wall", "column", "door", "site", "other", "guard"):
        if e.id in skip:
            continue
        bot, top = ctx.rel_z(e)
        if not (_is_fence(e) or top <= LOW_WALL_M + 1e-6):
            continue
        if ctx.proj(e).distance(ctx.street_edge()) > within:
            continue
        m = _clip(e.mesh, n3, a3 - 0.5 * n3)
        m = _clip(m, -n3, a3 + within * n3) if m is not None else None
        if m is None:
            continue
        rel = m.vertices - a3
        u, v = rel @ t3, rel @ n3
        ue, ve, ze = float(np.ptp(u)), float(np.ptp(v)), float(np.ptp(m.vertices[:, 2]))
        if ze < 0.3 or ze < min(ue, ve) or ue < 0.5 * ve:
            continue                     # flat (paving, a kerb) or running away from the street (a side fence)
        cx, cy = m.vertices[:, :2].mean(axis=0)
        gz = float(ctx.ground(cx, cy))
        run.append((e.id, m, float(u.min()), float(u.max()), float(m.vertices[:, 2].max()) - gz, gz))
    return run, (a, t, n, L)


def _street_fence(ctx, c):
    name = c.get("name", "street fence")
    mx = _f(c.get("max_height_m"), 1.5)
    see = _f(c.get("see_through_above_m"))
    tol = _f(c.get("tolerance_m"), 0.02)
    within = _f(c.get("street_within_m"), 1.0)
    run, (a, t, n, L) = _street_run(ctx, c)
    if not run:
        return [_na(name, f"no fence, gate or low wall stands within {within:g} m of the street boundary")]
    ids = sorted({r[0] for r in run})
    hmax = max(r[4] for r in run)
    tall = sorted({r[0] for r in run if r[4] > mx + tol})
    s_h = 1.0 if hmax <= mx + tol else ramp_score(hmax, mx, mx + 0.5)
    notes = [f"street fence run of {len(ids)} parts ({_fmt_ids(ids, 5)}), highest {hmax:.2f} m (at most {mx:g} m)"]
    if tall:
        notes.append(f"over {mx:g} m: {_fmt_ids(tall, 4)}")
    verdict = "fail" if tall else ("nv" if hmax > mx else "pass")
    why = [f"the highest part is {hmax:.3f} m, within the {tol:g} m modelling tolerance of {mx:g} m"] \
        if verdict == "nv" else []
    if math.isfinite(see) and hmax > see + 0.05:
        sc = ctx.scene("scene_street_fence", [ctx.sub.elements[i] for i in ids])
        us = np.arange(max(min(r[2] for r in run), 0.0) + 0.05, min(max(r[3] for r in run), L), 0.1)
        cols, opens = [], []
        for u in us:     # the run's height here: its tallest part within 0.5 m (gaps between pickets included)
            here = [r for r in run if r[2] - 0.5 <= u <= r[3] + 0.5]
            if not here:
                continue
            top_abs = max(r[4] + r[5] for r in here)
            gz = min(r[5] for r in here)
            zs = np.arange(gz + see + 0.05, top_abs - 0.01, 0.1)
            if len(zs) == 0:
                continue
            p = a + u * t - 0.6 * n
            o = np.column_stack([np.full(len(zs), p[0]), np.full(len(zs), p[1]), zs])
            d, _ = sc.first_hit(o, np.tile([n[0], n[1], 0.0], (len(zs), 1)), max_dist=within + 1.2)
            cols.append(u)
            opens.append(float(np.mean(~np.isfinite(d))))
        if opens:
            opens = np.asarray(opens)
            f = float(opens.mean())
            solid = opens <= 0.02
            longest, cur = 0, 0
            for s_ in solid:
                cur = cur + 1 if s_ else 0
                longest = max(longest, cur)
            notes.append(f"above {see:g} m the run is {f:.0%} see-through (horizontal rays across it every 0.1 m); "
                         f"longest solid stretch {longest * 0.1:.1f} m")
            if f <= 0.02:
                verdict = "fail"
                s_h = 0.0
                notes.append(f"solid above {see:g} m")
            elif f < 0.5 or longest * 0.1 >= 2.0:
                if verdict == "pass":
                    verdict = "nv"
                why.append(f"partly see-through above {see:g} m ({f:.0%} open, longest solid stretch "
                           f"{longest * 0.1:.1f} m): the regulation says 'see-through' without saying how open")
    det = "; ".join(notes)
    if verdict == "fail":
        return [Check(name, GROUP, min(0.99, s_h), det, value=hmax)]
    if verdict == "nv":
        return [_nv(name, s_h, "; ".join(why) + ". " + det, value=hmax)]
    return [Check(name, GROUP, 1.0, det, value=hmax)]


def _floor_like(el) -> bool:
    """An element typed 'other' that is a floor plate: thin in height, at least 2 m² in plan."""
    return el.type == "other" and float(np.ptp(el.mesh.bounds[:, 2])) <= 0.6 and \
        float(np.prod(el.mesh.extents[:2])) >= 2.0


def _ground_floor_level(ctx, c):
    """Lowest room floor: at least `min_above_street_m` above the street crown, at most `max_above_yard_m` above the
    yard. Floors are slabs, steps, ramps, site works, footings or floor plates typed 'other'."""
    name = c.get("name", "ground floor level")
    street_z = _f(c.get("street_crown_z"), 0.0)
    lo, hi = _f(c.get("min_above_street_m"), 0.25), _f(c.get("max_above_yard_m"), 1.2)
    tol = _f(c.get("tolerance_m"), 0.01)
    enclosed = ctx.enclosed_types() - set(c.get("exclude_types", ["garage", "carport"]))
    floor_els = ctx.els("slab", "stair", "ramp", "site", "foundation") + [e for e in ctx.els("other") if _floor_like(e)]
    scene = ctx.scene("scene_floors_gfl", floor_els)
    floors, missing = [], []
    for s in ctx.sub.spaces.values():
        if s.type not in enclosed:
            continue
        if s.polygon is None:
            missing.append(s)
            continue
        pts = sample_polygon(s.polygon, 0.5, inset=0.2)
        if len(pts) > 40:
            pts = pts[np.linspace(0, len(pts) - 1, 40).astype(int)]
        z0 = ctx.sub.elevation(s.level)
        o = np.column_stack([pts, np.full(len(pts), z0 + 1.0)])
        d, _ = scene.first_hit(o, np.tile([0.0, 0.0, -1.0], (len(o), 1)), max_dist=3.0)
        if np.isfinite(d).any():
            floors.append((float(np.median(z0 + 1.0 - d[np.isfinite(d)])), s.id))
    lot = ctx.lot
    pts = sample_polygon(lot.difference(ctx.footprint), 1.0) if lot is not None else np.zeros((0, 2))
    yard = float(np.mean(ctx.ground(pts[:, 0], pts[:, 1]))) if len(pts) else float(ctx.ground(*lot.centroid.coords[0]))
    how = "under the room polygons"
    lowest_missing = min((ctx.sub.elevation(s.level) for s in missing), default=float("inf"))
    if not floors or lowest_missing < min(z for z, _ in floors) - 0.3:
        # no polygon for the lowest rooms: the floor plates at their level's elevation give the range
        zl = lowest_missing
        if not math.isfinite(zl):
            return [_nv(name, 0.0, "no room floor found under the room polygons and no enclosed space without one")]
        tops = []
        for e in floor_els:
            if e.type in ("stair", "ramp", "foundation", "site"):
                continue
            ztop = float(e.mesh.bounds[1, 2])
            if abs(ztop - zl) <= 0.35 and ctx.proj(e).area >= 2.0:
                tops.append((ztop, e.id))
        if not tops:
            ids = _fmt_ids(sorted(s.id for s in missing), 4)
            return [_nv(name, 0.0, f"enclosed spaces {ids} have no room polygon and no floor plate lies within "
                        f"0.35 m of their level (z = {zl:+.2f})")]
        floors = [min(tops), max(tops)]
        how = (f"no room polygon for {_fmt_ids(sorted(s.id for s in missing), 3)}: floor plates within 0.35 m of "
               f"their level z = {zl:+.2f} ({_fmt_ids(sorted({i for _, i in tops}), 4)})")
    zs = sorted(z for z, _ in floors)
    z_lo, z_hi = zs[0], (zs[-1] if how != "under the room polygons" else zs[0])
    sid = min(floors)[1]

    def verdict(zf):
        a_, b_ = zf - street_z, zf - yard
        if a_ < lo - tol or b_ > hi + tol:
            return "fail"
        if a_ < lo or b_ > hi:
            return "nv"
        return "pass"

    v1, v2 = verdict(z_lo), verdict(z_hi)
    s = min(ramp_score(z_lo - street_z, lo, lo - 0.25), ramp_score(z_lo - yard, hi, hi + 0.5))
    rng = f"z = {z_lo:+.2f}" if abs(z_hi - z_lo) < 1e-6 else f"z = {z_lo:+.2f} to {z_hi:+.2f}"
    det = (f"lowest room floor {rng} ({sid}; {how}): {z_lo - street_z:.2f} m above the street crown (at least {lo:g}), "
           f"{z_lo - yard:.2f} m above the yard's mean level z = {yard:+.2f} (at most {hi:g})")
    if v1 == v2 == "pass":
        return [Check(name, GROUP, 1.0, det, value=z_lo)]
    if v1 == v2 == "fail":
        return [Check(name, GROUP, min(0.99, s), det, value=z_lo)]
    return [_nv(name, s, ("the floor plates at the level give different answers" if v1 != v2 else
                          f"within the {tol:g} m modelling tolerance of a limit") + ". " + det, value=z_lo)]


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
    decks = [e.id for e in ctx.els(*types) if e.type in ("slab", "ramp", "other", "site")
             and (e.material or "").lower() in ("timber", "steel")]
    parts = [(e.id, _contact(ctx, e, tol)) for e in ctx.els(*types)
             if (not _is_fence(e) or e.type == "wall") and e.id not in decks]
    parts = [(i, p) for i, p in parts if not p.is_empty]
    if not parts:
        return [Check(name, GROUP, 1.0, "nothing built on the ground except piers and footings"
                      + (f"; timber and steel decks are not fill or paving: {_fmt_ids(sorted(decks), 4)}"
                         if decks else ""),
                      value=0.0)]
    bad, total, how = [], 0.0, ""
    for i, p in parts:
        q, how = _near_water(ctx, p, dist)
        if q.area > 0.01:
            bad.append(i)
            total += q.area
    zero = _f(c.get("zero_at_m2"), 10.0)
    det = (f"fill or paving within {dist:g} m of the normal water ({how}): {total:.1f} m²"
           + (f" ({_fmt_ids(bad)})" if bad else "") + "; piers and footings excepted"
           + (f"; timber and steel decks are not fill or paving: {_fmt_ids(sorted(decks), 4)}" if decks else ""))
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
        hits, depth = [], 0.0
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
                depth = max(depth, t.r + clear - p.distance(Point(t.x, t.y)))
        if paving:
            trunk = Point(t.x, t.y).buffer(max(t.r, 0.05), 16)
            hits += [f"{e.id} (paving over the trunk)" for e in site_els if ctx.proj(e).intersection(trunk).area > 1e-3]
        if hits:
            bad.append(f"{t.id} at ({t.x:.1f}, {t.y:.1f}): {_fmt_ids(hits, 3)}, up to {depth:.2f} m into its "
                       f"{t.r + clear:.2f} m zone")
        else:
            ok += 1
    frac = ok / len(trees)
    how = (f"trunk radius + {clear:g} m, below the crown base" if below_crown
           else f"trunk radius + {clear:g} m, in plan")
    if below_crown and math.isfinite(crown_frac):
        how += (f"; where the site gives no crown base it is taken at {crown_frac:g} x the tree's height, an "
                "assumption that can only let a part pass that should not, never fail one that should pass")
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


def _probe_thickness(ctx, el, n: int = 400, vertical: bool = False) -> float:
    """Median distance through the solid along the inward normal, from points spread over its surface by area,
    taken over the largest family of parallel faces (the main faces of each leg of an L-shaped wall are such a
    family; reveals, ends and edges are smaller and do not count)."""
    import trimesh

    m = el.mesh
    pts, fi = trimesh.sample.sample_surface(m, n, seed=0)
    nor = m.face_normals[fi]
    sc = ctx.scene(f"thick_{el.id}", [el])
    d1, _ = sc.first_hit(pts - nor * 1e-4, -nor)
    if m.is_watertight:
        inward = float(m.volume) >= 0          # inverted normals: the solid lies the other way
    else:
        d2, _ = sc.first_hit(pts + nor * 1e-4, nor)
        inward = np.isfinite(d1).sum() >= np.isfinite(d2).sum()
    d = d1 if inward else sc.first_hit(pts + nor * 1e-4, nor)[0]
    par = np.abs(nor @ nor.T) >= math.cos(math.radians(20))
    if vertical:                               # a wall's main faces are upright: not sills, heads or tops
        par &= (np.abs(nor[:, 2]) < 0.5)[None, :]
    fam = par[int(np.argmax(par.sum(axis=1)))]
    fin = d[fam & np.isfinite(d) & (d > 1e-3)] + 1e-4
    return float(np.median(fin)) if len(fin) >= 8 else float("nan")


def _two_plane_thickness(m, tol: float = 0.002) -> float:
    """Distance between the two planes holding every main face (normal within 45 degrees of the dominant
    direction), as in a straight wall or slab with openings, sloped or not. NaN when the main faces lie on more
    than two planes (an L-shaped wall, a pilaster, a tapered plate)."""
    a, n = m.area_faces, m.face_normals
    if a.sum() <= 0:
        return float("nan")
    w, v = np.linalg.eigh((n * a[:, None]).T @ n)
    d = v[:, -1]
    main = np.abs(n @ d) > 0.7071
    if not main.any():
        return float("nan")
    off = np.sort((m.triangles[main] @ d).ravel())
    cuts = np.flatnonzero(np.diff(off) > tol)
    if len(cuts) != 1:
        return float("nan")
    return float(off[cuts[0] + 1:].mean() - off[:cuts[0] + 1].mean())


def _thickness(ctx, el) -> float:
    """Thickness of an element. Exact where the main faces lie on two parallel planes (a straight wall or slab,
    openings and reveals or not). Otherwise the smaller of volume over main-face area (too large for an L-shaped
    or multi-body wall, whose volume spreads over faces in several directions) and the median ray probe through
    the largest family of parallel faces (vertical faces only for a wall); else the OBB's least extent."""
    key = ("thick", el.id)
    if key in ctx._cache:
        return ctx._cache[key]
    m = el.mesh
    try:
        t = _two_plane_thickness(m)
    except Exception:
        t = float("nan")
    if math.isfinite(t) and t > 0:
        ctx._cache[key] = t
        return t
    vals = []
    for fn in (lambda: _plate_thickness(m), lambda: _probe_thickness(ctx, el, vertical=el.type == "wall")):
        try:
            t = fn()
        except Exception:
            t = float("nan")
        if math.isfinite(t) and t > 0:
            vals.append(t)
    if vals:
        t = min(vals)
    else:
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


def _inside_solid(scene, o: np.ndarray) -> np.ndarray:
    """True where a point lies inside a closed element of the scene: the first faces hit along +x and +y both face
    away from the point (rays leave the solid)."""
    inside = np.ones(len(o), dtype=bool)
    if scene.mesh is None or len(o) == 0:
        return np.zeros(len(o), dtype=bool)
    for dv in ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]):
        d = np.tile(dv, (len(o), 1))
        tri, ray, _ = scene.mesh.ray.intersects_id(o, d, multiple_hits=False, return_locations=True)
        out = np.zeros(len(o), dtype=bool)
        if len(tri):
            out[ray] = (scene.mesh.face_normals[tri] @ np.asarray(dv)) > 0
        inside &= out
    return inside


def _outside_air(ctx, pts: np.ndarray, z) -> np.ndarray:
    """True where a plan point at height z is outside air: not inside another element, and the sky is visible
    above it or at least 3 of 16 horizontal rays escape past walls, glazing, doors, columns, floors, roofs and
    stairs (a ray at the height of a floor slab passes between the walls of two storeys)."""
    if len(pts) == 0:
        return np.zeros(0, dtype=bool)
    zz = np.broadcast_to(np.asarray(z, dtype=float), (len(pts),))
    o = np.column_stack([pts, zz])
    solids = ctx.scene("scene_solids", ctx.els("wall", "column", "slab", "roof", "stair", "beam"))
    inside = _inside_solid(solids, o)
    du, _ = ctx.scene_sky().first_hit(o, np.tile([0.0, 0.0, 1.0], (len(o), 1)))
    hs = ctx.scene("scene_hblock", ctx.els("wall", "glazing", "door", "column", "slab", "roof", "stair"))
    oo = np.repeat(o, len(DIRS16), axis=0)
    dd = np.tile(DIRS16, (len(o), 1))
    dh, _ = hs.first_hit(oo, dd)
    esc = (~np.isfinite(dh)).reshape(len(o), len(DIRS16)).sum(axis=1)
    return ~inside & (~np.isfinite(du) | (esc >= 3))


def _wall_frame(p):
    """(sample mid points every 0.25 m along the wall, along unit, across unit, thickness) for a straight wall;
    None for an L-shaped or ring wall."""
    from shapely import contains_xy

    mrr = p.minimum_rotated_rectangle
    if not (mrr.geom_type == "Polygon" and mrr.area > 0 and p.area / mrr.area > 0.6):
        return None
    c = np.asarray(mrr.exterior.coords)[:4]
    e1, e2 = c[1] - c[0], c[2] - c[1]
    if np.linalg.norm(e1) < np.linalg.norm(e2):
        e1, e2 = e2, e1
    L, T = float(np.linalg.norm(e1)), float(np.linalg.norm(e2))
    u, v = e1 / L, e2 / T
    ctr = c.mean(axis=0)
    s = np.arange(0.125, L, 0.25) - L / 2
    mid = ctr[None, :] + s[:, None] * u[None, :]
    mid = mid[contains_xy(p.buffer(0.05), mid[:, 0], mid[:, 1])]
    return mid, u, v, T


def _vertical_env(ctx, lv: _Levels, el, probe: float):
    """(fraction, length m, samples) of a wall's (or pane's) length with a heated room on one side and outside air
    on the other. samples: (mid points, outward unit per point, half thickness, z) of the envelope samples."""
    p = ctx.proj(el)
    if p.is_empty:
        return 0.0, 0.0, None
    zmin, zmax = float(el.mesh.bounds[0, 2]), float(el.mesh.bounds[1, 2])
    rows = [r for r in lv.rows if zmin - 0.05 <= r.z + 1.2 <= zmax + 0.05 and not r.enc.is_empty]
    if not rows:
        return 0.0, 0.0, None
    fr = _wall_frame(p)
    best = (0.0, 0.0, None)
    if fr is not None:
        mid, u, v, T = fr
        if len(mid) == 0:
            return 0.0, 0.0, None
        A = mid + v * (T / 2 + probe)
        B = mid - v * (T / 2 + probe)
        for r in rows:
            zc = r.z + 1.2
            ca, cb = lv.classify(r, A, zc), lv.classify(r, B, zc)
            cand = ((ca == 1) & (cb == 0)) | ((ca == 0) & (cb == 1))
            env = np.zeros(len(mid), dtype=bool)
            k = np.flatnonzero(cand)
            if len(k):
                outp = np.where((ca[k] == 0)[:, None], A[k], B[k])
                env[k] = _outside_air(ctx, outp, zc)
            f = float(env.mean())
            if f > best[0]:
                k = np.flatnonzero(env)
                sgn = np.where(ca[k] == 0, 1.0, -1.0)
                best = (f, 0.25 * len(k), (mid[k], sgn[:, None] * v[None, :], T / 2, zc))
        return best
    ring = _sample_ring(p.buffer(probe), 0.25)
    for r in rows:
        cl = lv.classify(r, ring, r.z + 1.2)
        k = np.flatnonzero(cl == 0)
        if len(k):     # beyond the end of a wall that abuts another, the ring reaches through that other wall
            k = k[_reachable(ctx, el, p, ring[k], r.z + 1.2)]
        no = int(_outside_air(ctx, ring[k], r.z + 1.2).sum()) if len(k) else 0
        nh = int((cl == 1).sum())
        f = min(1.0, 2.0 * min(nh, no) / max(1, len(cl)))
        if f > best[0]:
            best = (f, 0.25 * min(nh, no), None)
    return best


def _reachable(ctx, el, p, pts: np.ndarray, z: float) -> np.ndarray:
    """True where the straight line from the element's outline to a plan point crosses no other wall, pane or door."""
    from shapely.geometry import Point
    from shapely.ops import nearest_points

    others = ctx.scene(f"scene_not_{el.id}", [w for w in ctx.els("wall", "glazing", "door") if w.id != el.id])
    if others.mesh is None:
        return np.ones(len(pts), dtype=bool)
    edge = p.boundary
    q = np.array([nearest_points(edge, Point(float(x), float(y)))[0].coords[0] for x, y in pts])
    d = pts - q
    L = np.linalg.norm(d, axis=1)
    ok = L > 1e-6
    u = np.zeros_like(d)
    u[ok] = d[ok] / L[ok, None]
    o = np.column_stack([q + u * 1e-3, np.full(len(q), z)])
    dh, _ = others.first_hit(o, np.column_stack([u, np.zeros(len(u))]))
    return ~ok | ~(dh < L - 1e-3)


def _vertical_env_fraction(ctx, lv: _Levels, el, probe: float) -> float:
    return _vertical_env(ctx, lv, el, probe)[0]


def _leaf_partner(ctx, el, samples, gap_max: float = 0.6):
    """Another wall parallel to this one within `gap_max` on either face over at least half its envelope samples:
    the two leaves form one assembly. Returns (element, gap) or (None, None)."""
    if samples is None:
        return None, None
    mid, out, half, zc = samples
    if len(mid) == 0:
        return None, None
    hs = ctx.scene("scene_walls_only", ctx.els("wall"))
    if hs.mesh is None:
        return None, None
    votes = {}
    for sgn in (1.0, -1.0):
        dirs = np.column_stack([sgn * out, np.zeros(len(mid))])
        o = np.column_stack([mid + sgn * out * (half + 0.005), np.full(len(mid), zc)])
        tri, ray, loc = hs.mesh.ray.intersects_id(o, dirs, multiple_hits=False, return_locations=True)
        for t_, r_, l_ in zip(tri, ray, loc):
            gap = float(np.linalg.norm(l_ - o[r_]))
            if gap > gap_max or abs(float(hs.mesh.face_normals[t_] @ dirs[r_])) < 0.9:
                continue
            eid = hs.ids[int(hs.owner[t_])]
            if eid == el.id:
                continue
            votes.setdefault(eid, []).append(gap)
    if not votes:
        return None, None
    eid, gaps = max(votes.items(), key=lambda kv: len(kv[1]))
    if len(gaps) < 0.5 * len(mid):
        return None, None
    return ctx.sub.elements[eid], float(np.median(gaps))


def _sky_fraction(ctx, region, z: float, n: int = 40) -> float:
    pts = sample_polygon(region, 0.5)
    if len(pts) == 0:
        return 0.0
    if len(pts) > n:
        pts = pts[np.linspace(0, len(pts) - 1, n).astype(int)]
    o = np.column_stack([pts, np.full(len(pts), z)])
    d, _ = ctx.scene_sky().first_hit(o, np.tile([0.0, 0.0, 1.0], (len(o), 1)))
    return float(np.mean(~np.isfinite(d)))


def _u_txt(U: float, lim: float) -> str:
    """U to 3 decimals; to 4 where 3 would print the limit itself for a U just over it."""
    if math.isfinite(U) and math.isfinite(lim) and U > lim + 1e-9 and round(U, 3) <= lim:
        return f"{U:.4f}"
    return f"{U:.3f}"


def _opening(reg, r: float):
    """reg less the parts narrower than 2r (a morphological opening). GEOS can fault on the overlay of nearly
    coincident edges; then the operands are snapped to a 1 µm grid and the overlay is redone."""
    import shapely

    if reg.geom_type == "GeometryCollection":     # overlays can leave slivers as lines and points: area only
        reg = _union([g for g in reg.geoms if g.geom_type in ("Polygon", "MultiPolygon")])
    o = reg.buffer(-r, join_style=2).buffer(r, join_style=2)
    try:
        return o.intersection(reg)
    except shapely.errors.GEOSException:
        try:
            return shapely.set_precision(o, 1e-6).intersection(shapely.set_precision(reg, 1e-6))
        except shapely.errors.GEOSException:
            return o.buffer(0)        # the opening lies inside reg but for mitred corners


def _slab_exposure(ctx, reg, z_top: float, open_above) -> tuple:
    """('outside', ids) when most of the region has outside air above it (sky, a horizontally open space at 1.2 m, or
    an open-type space drawn above); else ('covered', ids of what covers it)."""
    from shapely import contains_xy

    pts = sample_polygon(reg, 0.5)
    if len(pts) > 60:
        pts = pts[np.linspace(0, len(pts) - 1, 60).astype(int)]
    if len(pts) == 0:
        return "covered", set()
    sky = ctx.scene_sky()
    o = np.column_stack([pts, np.full(len(pts), z_top + 0.05)])
    du, ku = sky.first_hit(o, np.tile([0.0, 0.0, 1.0], (len(o), 1)))
    out = ~np.isfinite(du)
    if open_above is not None and not open_above.is_empty:
        out |= contains_xy(open_above, pts[:, 0], pts[:, 1])
    rest = np.flatnonzero(~out)
    if len(rest):   # the air 1.2 m up, or half-way to what covers it when that is lower (a roof void)
        out[rest] = _outside_air(ctx, pts[rest], z_top + np.clip(du[rest] / 2.0, 0.05, 1.2))
    ids = {sky.ids[int(k)] for k, d in zip(ku, du) if np.isfinite(d) and k >= 0}
    return ("outside" if out.mean() >= 0.5 else "covered"), ids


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
    min_len = _f(c.get("min_length_m"), 0.5)
    lv = _Levels(ctx, unheated)
    cats = {"wall": [], "window": [], "roof": [], "floor": []}
    pending = []          # slabs under a covered upper space: roofs only if what covers them does not meet U
    roof_lim = _f(limits.get("roof"))
    open_types = set(OPEN_TYPES)
    if lv.any:
        for el in ctx.els("wall", "glazing", "roof", "slab"):
            b = el.mesh.bounds
            if el.type in ("wall", "glazing"):
                ext = b[1] - b[0]
                p = ctx.proj(el)
                horizontal = el.type == "glazing" and p.minimum_rotated_rectangle.area > 0 and \
                    min(np.ptp(np.asarray(p.minimum_rotated_rectangle.exterior.coords), axis=0)) > 0.5 and ext[2] < 0.5
                samples = None
                if horizontal:  # a roof light
                    heat = _union([r.heated for r in lv.rows if r.z + 1.0 < b[1, 2]])
                    f = p.intersection(heat).area / p.area if p.area > 0 else 0.0
                    area = p.area * f
                    length = float("inf")
                else:
                    f, length, samples = _vertical_env(ctx, lv, el, 0.5 if el.type == "glazing" else 0.35)
                    area = (float(el.mesh.area) / 2.0 if el.type == "glazing" else _vert_area(el)) * f
                if f < 0.1 or area < 0.05 or length < min_len - 1e-9:
                    continue
                if el.type == "glazing":
                    gl = str(el.meta.get("glass", "")).lower()
                    U = GLASS_U.get(gl, GLASS_U["single"])
                    cats["window"].append((el, area, U, True, f"{gl or 'glass type missing: single'}"))
                else:
                    U, ok, note = _u_value(ctx, el, "wall", lam, tol)
                    other, gap = _leaf_partner(ctx, el, samples)
                    if other is not None:
                        U2, ok2, _ = _u_value(ctx, other, "wall", lam, tol)
                        if ok and ok2 and math.isfinite(U) and math.isfinite(U2):
                            R = (1.0 / U - RSI["wall"] - RSE) + (1.0 / U2 - RSI["wall"] - RSE)
                            U = 1.0 / (RSI["wall"] + R + RSE)
                            note += f"; with the parallel leaf {other.id} {gap:.2f} m away as one assembly"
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
                    # strips narrower than 0.6 m (under the upper storey's walls) are not roofs
                    reg = _opening(reg, 0.3)
                    if reg.area >= 0.5:
                        open_above = ctx.rooms(top.lid, include=open_types) if top is not None else None
                        kind, cover = _slab_exposure(ctx, reg, b[1, 2], open_above)
                        if kind == "outside":
                            U, ok, note = _u_value(ctx, el, "roof", lam, tol)
                            cats["roof"].append((el, reg.area, U, ok, note))
                        elif top is not None:
                            pending.append((el, reg.area, cover))
                if top is not None and not top.heated.is_empty:
                    reg = p.intersection(top.heated)
                    if not on_ground and bot is not None:
                        reg = reg.difference(bot.enc)
                    if reg.area >= 0.5:
                        U, ok, note = _u_value(ctx, el, "floor", lam, tol)
                        cats["floor"].append((el, reg.area, U, ok, note + (" (on the ground)" if on_ground else
                                                                           " (over outside air)")))
        good_roofs = {el.id for el, a, U, ok, _ in cats["roof"]
                      if ok and math.isfinite(U) and math.isfinite(roof_lim) and U <= roof_lim + 1e-9}
        for el, area, cover in pending:
            roofs_over = {i for i in cover if ctx.sub.elements[i].type in ("roof", "slab")}
            if roofs_over and roofs_over <= good_roofs:
                continue    # an enclosed upper space under a roof that is counted and meets U
            U, ok, note = _u_value(ctx, el, "roof", lam, tol)
            cats["roof"].append((el, area, U, ok, note + "; covered by an enclosed space without a room polygon"
                                 + (f" under {_fmt_ids(sorted(roofs_over), 3)}" if roofs_over else "")))
    out = []
    kinds_of = {"wall": ("wall",), "roof": ("roof", "slab"), "window": ("glazing",), "floor": ("slab",)}
    surf = {}
    for e in ctx.els():
        if e.type not in ("site", "foundation", "fixture"):
            surf[e.type] = surf.get(e.type, 0.0) + float(e.mesh.area)
    other_share = surf.get("other", 0.0) / sum(surf.values()) if sum(surf.values()) > 0 else 0.0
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
        if not ctx.els(*kinds_of[cat]):
            kinds = "/".join(kinds_of[cat])
            if other_share >= 0.2:   # the missing kind may be modelled under type 'other'
                out.append(_nv(name, 0.0, f"the model has no {kinds} elements, but {other_share:.0%} of its surface "
                               "is typed 'other' and may stand for them"))
            else:
                out.append(_na(name, f"the model has no {kinds} elements"))
            continue
        if not lv.any:
            out.append(_nv(name, 0.0, "no room polygons in the plans: the envelope cannot be found"))
            continue
        if not rows:
            out.append(_nv(name, 0.0, f"no {label} found between heated rooms and the outside"))
            continue
        tot = sum(a for _, a, *_ in rows)
        good = sum(a for el, a, U, ok, _ in rows if ok and math.isfinite(U) and U <= lim_of(el) + 1e-9)
        worst = sorted(rows, key=lambda r: (r[3] and math.isfinite(r[2]) and r[2] <= lim_of(r[0]), -r[1]))[:4]
        bad = [f"{el.id} U={_u_txt(U, lim_of(el))} ({note})" for el, a, U, ok, note in worst
               if not (ok and math.isfinite(U) and U <= lim_of(el) + 1e-9)]
        det = (f"{len(rows)} {label} between heated rooms and outside air, {tot:.0f} m²; {good:.0f} m² meet U "
               f"{lim_txt} W/m²K (U to 3 decimals; the regulations name no method standard, so no rounding)"
               + (". Failing: " + "; ".join(bad) if bad else ""))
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
    # the plane's gradient: D8 under-reads a plane falling between the 8 directions by up to cos 22.5 deg
    comp = []
    for pair in (((0, 1), (0, -1)), ((1, 0), (-1, 0))):
        best_c = np.zeros_like(h)
        for di, dj in pair:
            hn = Hp[1 + di:1 + di + ny, 1 + dj:1 + dj + nx]
            dr = (H - hn) / g
            dr = np.where(edge, np.abs(dr), dr)      # at an edge only one side may exist: its slope either way
            best_c = np.maximum(best_c, np.where(np.isfinite(dr), dr, 0.0))
        comp.append(best_c)
    fall = np.where(valid, np.maximum(fall, np.hypot(comp[0], comp[1])), fall)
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
    roof_only = ctx.scene("scene_roof_only", ctx.els("roof"))
    ftol = _f(c.get("fall_tol"), 1e-4)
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
            down = np.tile([0.0, 0.0, -1.0], (int(inside.sum()), 1))
            dd, _ = ctx.scene(f"own_{el.id}", [el]).first_hit(o[inside], down)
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
            if over.any():   # a platform standing on a roof (under a tank, a deck) is not the roof
                k = np.flatnonzero(over)
                o3 = np.column_stack([ex_pts[k], np.full(len(k), float(el.mesh.bounds[0, 2]) - 0.01)])
                dr, _ = roof_only.first_hit(o3, np.tile([0.0, 0.0, -1.0], (len(k), 1)), max_dist=4.0)
                over[k[np.isfinite(dr)]] = False
            if over.sum() * g * g < max(1.0, 0.2 * len(ex_pts) * g * g):
                continue
        need = math.tan(math.radians(tiled_deg)) if math.isfinite(tiled_deg) and _is_tiled(el) else min_fall
        drains, fall, depth = _drainage_grid(h, valid, g, pond_tol)
        good = exposed & drains & (fall >= need - ftol)
        a, ga = float(exposed.sum()) * g * g, float(good.sum()) * g * g
        tot_a += a
        ok_a += ga
        n_roofs += 1
        if ga < a - 1e-9:
            ponds = float((exposed & (depth > pond_tol)).sum()) * g * g
            flat = float((exposed & (fall < need - ftol)).sum()) * g * g
            rows.append((a - ga, f"{el.id}: {ga / a:.0%} drains (fall under {need:.0%}: {flat:.1f} m²; standing "
                                 f"water: {ponds:.1f} m², max {float(depth.max()) * 100:.0f} cm)"))
    if n_roofs == 0:
        return [_nv(name, 0.0, "no roof surface open to the sky found")]
    rows.sort(key=lambda r: -r[0])
    frac = ok_a / tot_a
    det = (f"{n_roofs} roof surfaces open to the sky, {tot_a:.0f} m² in plan, sampled on a {g0:g} m grid; water "
           f"followed downhill (D8), fall = the surface's gradient (tolerance {ftol:g} for float precision): "
           f"{ok_a:.0f} m² drain to an edge with a fall of at least {min_fall:.0%}"
           + (f" ({tiled_deg:g}° for tiles)" if math.isfinite(tiled_deg) else "")
           + (". " + "; ".join(r for _, r in rows[:4]) if rows else ""))
    return [Check(name, GROUP, frac, det, value=frac)]


# ---------------------------------------------------------------- 9. city water
TESS = 1.02    # a tessellated cylinder or sphere holds up to 2% less than the shape it stands for


def _model_volume(el) -> tuple:
    """(m³ the modelled vessel can hold, how). A closed solid: its volume. A closed hollow shell (volume under 60%
    of its convex hull): the hull less the shell. An open mesh: its convex hull."""
    m = el.mesh
    try:
        hull = float(m.convex_hull.volume)
    except Exception:
        hull = float(np.prod(m.extents))
    if m.is_watertight and abs(float(m.volume)) > 1e-9:
        v = abs(float(m.volume))
        if v >= 0.6 * hull:
            return v, "solid"
        return max(hull - v, 0.0), "hollow: convex hull less the shell"
    return hull, "open mesh: convex hull"


def _capacity_m3(el) -> tuple:
    """(counted m³, highest m³ it could be, declared m³ or NaN, how). A declared capacity stands when the model
    holds it within the 2% tessellation allowance; else the model's volume counts. Without a declaration the
    model's volume counts, and up to 2% more could be the tessellation (more for a coarse round prism:
    _round_factor)."""
    m = el.meta if isinstance(el.meta, dict) else {}
    decl = _f(m.get("capacity_l")) / 1000.0
    if not math.isfinite(decl):
        decl = _f(m.get("volume_m3"), _f(m.get("capacity_m3")))
    v, how = _model_volume(el)
    allow = max(TESS, _round_factor(el))
    if math.isfinite(decl) and decl > 0:
        cap = decl if v * allow >= decl else v
        return cap, cap, decl, how
    return v, v * allow, float("nan"), how


def _round_factor(el) -> float:
    """How much more a round vessel holds than the regular n-sided prism drawn for it (vertices on the circle):
    (2 pi / n) / sin(2 pi / n), e.g. 1.026 for 16 sides; 1 when the plan is not a regular polygon of 8+ sides."""
    import shapely

    v = getattr(el.mesh, "vertices", None)
    if v is None or len(v) < 8:
        return 1.0
    h = shapely.MultiPoint(np.asarray(v)[:, :2]).convex_hull
    if h.geom_type != "Polygon":
        return 1.0
    c = np.asarray(h.exterior.coords)[:-1]
    r = np.linalg.norm(c - np.asarray(h.centroid.coords[0]), axis=1)
    n = len(c)
    if n < 8 or r.min() <= 0 or r.max() / r.min() > 1.01:
        return 1.0
    a = 2 * math.pi / n
    return a / math.sin(a)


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
    low_floor = min(zs) if zs else 0.0
    roofs = ctx.scene("scene_roofs", ctx.els("roof", "slab"))
    lo_tot, hi_tot, notes = 0.0, 0.0, []
    for e in tanks:
        cap, cap_hi, decl, how = _capacity_m3(e)
        b = e.mesh.bounds
        cx, cy = b.mean(axis=0)[:2]
        base = float(b[0, 2])
        d, idx = roofs.first_hit([[cx, cy, base + 0.01]], [[0.0, 0.0, -1.0]], max_dist=0.6)
        on_roof = bool(np.isfinite(d[0])) and roofs.element_type(int(idx[0])) == "roof"
        if not on_roof and np.isfinite(d[0]):  # on a slab with sky above: a roof terrace
            on_roof = base > top_floor + 0.5
        if on_roof or base >= top_floor + above:
            where, lo_tot, hi_tot = "up high", lo_tot + cap, hi_tot + cap_hi
        elif base > low_floor + 0.5:
            where, hi_tot = "on an intermediate level (whether that is 'a high part' is not defined)", hi_tot + cap_hi
        else:
            where = "at ground level: not up high"
        dtxt = f"{decl * 1000:.0f} l declared" if math.isfinite(decl) else "no capacity declared"
        notes.append(f"{e.id} {dtxt}, model holds {_model_volume(e)[0] * 1000:.0f} l ({how}), {cap * 1000:.0f} l "
                     f"counted, base z = {base:+.2f}" + (" on a roof" if on_roof else "") + f", {where}")
    det = (f"top floor at z = {top_floor:+.2f}; " + "; ".join(notes)
           + f". Need {need * 1000:.0f} l on a high part of the structure (on the roof or {above:g} m above the "
             f"top floor); a declared capacity stands when the model holds it within 2% (tessellation; more for a "
             "coarse round prism)")
    if lo_tot >= need * (1 - 1e-6):   # exactly at the limit (float precision) passes
        return [Check(name, GROUP, 1.0, det, value=lo_tot * 1000)]
    if hi_tot < need - 1e-9:
        return [Check(name, GROUP, min(0.99, clamp01(lo_tot / need)), det, value=lo_tot * 1000)]
    return [_nv(name, clamp01(lo_tot / need), f"{lo_tot * 1000:.0f} l counted for sure, up to {hi_tot * 1000:.0f} l "
                "with tanks on intermediate levels or within the tessellation allowance (2%, more for a coarse "
                "round prism). " + det,
                value=lo_tot * 1000)]


def _well_groups(ctx, wells) -> list:
    """Wells as vessels: elements whose plans touch form one well (a chamber built of walls, a lid and a hatch).
    A group of several becomes one element-like object over the parts' combined mesh."""
    import trimesh

    left, out = list(wells), []
    while left:
        grp = [left.pop(0)]
        grown = True
        while grown:
            grown = False
            u = _union([ctx.proj(x) for x in grp]).buffer(0.05)
            for x in list(left):
                if ctx.proj(x).intersects(u):
                    grp.append(x)
                    left.remove(x)
                    grown = True
        if len(grp) == 1:
            out.append(grp[0])
            continue
        meta = {}
        decl = [_f((x.meta or {}).get("capacity_l")) for x in grp]
        if any(math.isfinite(d) for d in decl):
            meta["capacity_l"] = sum(d for d in decl if math.isfinite(d))
        mesh = trimesh.util.concatenate([x.mesh for x in grp])
        vol = sum(abs(float(x.mesh.volume)) for x in grp if x.mesh.is_watertight)
        hull = float(mesh.convex_hull.volume)
        gid = "+".join(x.id for x in grp[:3]) + (f"+{len(grp) - 3} more" if len(grp) > 3 else "")
        out.append(SimpleNamespace(id=gid,
                                   meta=meta, parts=grp, mesh=SimpleNamespace(
                                       convex_hull=SimpleNamespace(volume=hull), is_watertight=True, volume=vol,
                                       extents=mesh.extents)))
    return out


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
    got, got_hi, notes = 0.0, 0.0, []
    for e in _well_groups(ctx, wells):
        cap, cap_hi, decl, how = _capacity_m3(e)
        p = ctx.proj(e) if e.id in ctx.sub.elements else _union([ctx.proj(x) for x in e.parts])
        df = p.distance(found) if not found.is_empty else float("inf")
        ds = p.distance(septic) if not septic.is_empty else float("inf")
        ok = df >= d_f - 1e-6 and ds >= d_s - 1e-6
        src = f"{decl:.2f} m³ declared" if math.isfinite(decl) else f"no capacity declared: the model's volume ({how})"
        notes.append(f"{e.id} {cap:.2f} m³ ({src})" + ("" if ok else f" not counted ({df:.1f} m from foundations, "
                                                                     f"{ds:.1f} m from the septic tank)"))
        if ok:
            got += cap
            got_hi += cap_hi
    det = (f"roof and paving {imp.area:.0f} m² need {need:.2f} m³ ({rate:g} m³ per 100 m²); counted {got:.2f} m³: "
           + "; ".join(notes))
    if need <= 0 or got >= need * (1 - 1e-6):
        return [Check(name, GROUP, 1.0, det, value=got)]
    if got_hi < need - 1e-9:
        return [Check(name, GROUP, min(0.99, clamp01(got / need)), det, value=got)]
    return [_nv(name, clamp01(got / need), f"{got:.2f} m³ is within the tessellation allowance (2%, more for a "
                f"coarse round prism) of the {need:.2f} m³ "
                "needed. " + det, value=got)]


CHECKS = [
    ("within", _within), ("height", _height), ("footprint", _footprint), ("open_soil", _open_soil),
    ("klb", _klb), ("kdh", _kdh), ("gsb", _gsb), ("rear_clearance", _rear), ("boundary_walls", _boundary_walls),
    ("light_wells", _light_wells), ("fences", _fences), ("ground_floor_level", _ground_floor_level),
    ("earth_disturbance", _earth), ("water_edge", _water_edge), ("floodway", _floodway), ("trees", _trees_check),
    ("meadow_touch", _touch), ("parking", _parking), ("envelope", _envelope), ("roof_drainage", _roof_drainage),
    ("water_tank", _water_tank), ("infiltration", _infiltration),
]
