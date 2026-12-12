"""Submission loader and shared geometry services for grader v2.

Everything the check modules (walk, light, structure, rules, program, vehicle) need about a
submission lives here:

    sub = load_submission(Path("/app/output"), site)      # site: grader2.site.Site
    sub.elements["W01"].mesh                              # trimesh.Trimesh, site coords, z up, metres
    sub.mesh(types={"wall", "column"})                    # concatenation of those elements
    sub.spaces["S01"].polygon                             # shapely polygon from the level's plan (or None)
    rs = sub.rays()                                       # embree ray scene over all elements (+ terrain)
    d, elem = rs.first_hit(origins, directions)           # distance (inf if none) and element index (-1 if none / terrain = -2)

Checks return `Check` objects. Every check module exposes `run(sub, site, spec) -> list[Check]`.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any
from pathlib import Path

import numpy as np

ELEMENT_TYPES = ("slab", "roof", "wall", "column", "beam", "stair", "ramp", "guard", "glazing", "door",
                 "foundation", "site", "fixture", "other")
SPACE_TYPES = ("living", "dining", "kitchen", "pantry", "bedroom", "bathroom", "wc", "dressing", "study", "workroom",
               "family_room", "entrance", "hall", "circulation", "stair", "ramp", "garage", "carport", "laundry",
               "service", "storage", "plant", "terrace", "courtyard", "roof_garden", "balcony", "other")
OPEN_TYPES = {"terrace", "courtyard", "roof_garden", "balcony"}
HABITABLE = {"living", "dining", "kitchen", "bedroom", "study", "workroom", "family_room"}
WET = {"bathroom", "wc"}
STRUCTURAL = {"slab", "roof", "wall", "column", "beam", "stair", "ramp", "foundation"}
# Elements that people cannot walk through. Doors are taken to be open; glazing blocks bodies but not light.
OBSTACLES = {"slab", "roof", "wall", "column", "beam", "stair", "ramp", "guard", "glazing", "foundation", "site",
             "fixture", "other"}
OPAQUE = OBSTACLES - {"glazing"}
CUT_HEIGHT = 1.20
DXF_UNITS = {0: 1.0, 1: 0.0254, 2: 0.3048, 4: 0.001, 5: 0.01, 6: 1.0}
Z_UP_FROM_Y_UP = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=float)
TERRAIN = -2  # element index reported for hits on the terrain

_TYPE_WORDS = [  # (regex on a lower-case node name, element type), first match wins
    (r"glaz|glass|window|pane", "glazing"), (r"door", "door"), (r"found|footing|pile|raft|pad_f|strip_f", "foundation"),
    (r"stair|step|tread|flight", "stair"), (r"ramp", "ramp"), (r"rail|guard|parapet|balustr|balust", "guard"),
    (r"roof", "roof"), (r"slab|floor|deck", "slab"), (r"col|pillar|pilot|post", "column"), (r"beam|girder|lintel", "beam"),
    (r"wall", "wall"), (r"terrace|path|drive|paving|bridge|retain", "site"),
    (r"fire|hearth|chimney|counter|bath|tank|fixture|kitchen", "fixture"),
]


# ---------------------------------------------------------------- results
@dataclass
class Check:
    name: str
    group: str            # module group, e.g. "walk", "light", "structure", "rules", "program", "vehicle"
    score: float          # 0..1, continuous where possible
    detail: str = ""
    weight: float = 1.0
    value: float | None = None   # the measured quantity, if there is one
    source: str = ""      # where the requirement comes from: "brief", "site", "regulations A", "regulations B"
    passed: bool | None = None   # the requirement fully met (worst case governs); None: run.py decides from score
    severity: str = ""    # "life-safety", "code", "brief", "drawings"; empty: run.py decides
    # Rule revision 2026-12-11 (safety.py): life-safety outcome and rule admission
    # Grader v5.0: a module sets outcome itself when it cannot decide. "NOT_VERIFIED": nothing drawn to measure,
    # ambiguous geometry, an exception, or a result inside the measurement tolerance of the limit (start detail with
    # the reason). "NOT_APPLICABLE": positive evidence that the requirement does not arise. Left empty, safety.py
    # reads PASS / FAIL from passed or score. NOT_VERIFIED never blocks and is left out of the score.
    outcome: str = ""     # "PASS", "FAIL", "NOT_VERIFIED", "NOT_APPLICABLE"
    ratio: float | None = None   # strength checks: robust element-level demand / limit (gross failure at >= 2)
    disposition: str = ""  # "keep", "exclude", "project" (spec safety table)
    admission: dict | None = None   # source, clause, units, threshold, applicability, exceptions, reason
    verified: dict | None = None    # the same check re-run with the unverified inputs taken out

    def as_dict(self) -> dict:
        d = {"name": self.name, "group": self.group, "score": round(float(clamp01(self.score)), 4),
             "weight": self.weight, "detail": self.detail[:600]}
        if self.passed is not None:
            d["passed"] = bool(self.passed)
        if self.severity:
            d["severity"] = self.severity
        if self.outcome:
            d["outcome"] = self.outcome
        if self.disposition:
            d["disposition"] = self.disposition
        if self.admission:
            d["admission"] = self.admission
        if self.verified:
            d["verified"] = {k: (v[:400] if isinstance(v, str) else v) for k, v in self.verified.items()}
        if self.ratio is not None and np.isfinite(self.ratio):
            d["ratio"] = round(float(self.ratio), 3)
        if self.value is not None and np.isfinite(self.value):
            d["value"] = round(float(self.value), 4)
        if self.source:
            d["source"] = self.source
        return d


def clamp01(x: float) -> float:
    x = float(x)
    return 0.0 if not np.isfinite(x) else min(1.0, max(0.0, x))


def ramp_score(x: float, good: float, bad: float) -> float:
    """1 at `good`, 0 at `bad`, linear between (works for either direction)."""
    if good == bad:
        return 1.0 if x == good else 0.0
    return clamp01((x - bad) / (good - bad))


# ---------------------------------------------------------------- data
@dataclass
class Element:
    id: str
    type: str
    material: str
    meta: dict
    mesh: Any                       # trimesh.Trimesh
    declared: bool = True           # listed in design.json elements

    @property
    def is_solid(self) -> bool:
        return bool(self.mesh.is_watertight) and abs(float(self.mesh.volume)) > 1e-6

    @property
    def volume(self) -> float:
        """m3. Closed meshes: exact. Open meshes: 0 (a surface has no volume); see `Submission.not_solid`."""
        return abs(float(self.mesh.volume)) if self.is_solid else 0.0

    @property
    def bounds(self) -> np.ndarray:
        return self.mesh.bounds


@dataclass
class Space:
    id: str
    name: str
    type: str
    level: str
    meta: dict
    polygon: object = None          # shapely Polygon from the plan of its level, None if not drawn

    @property
    def user(self) -> str:
        return str(self.meta.get("user", "shared")).lower()

    def num(self, key: str, default: float = 0.0) -> float:
        try:
            return float(self.meta.get(key, default) or 0)
        except (TypeError, ValueError):
            return default

    @property
    def is_open(self) -> bool:
        return self.type in OPEN_TYPES


@dataclass
class Plan:
    level: str
    rooms: dict = field(default_factory=dict)            # space id -> Polygon
    unlabeled_rooms: int = 0
    walls: list = field(default_factory=list)            # polylines (Nx2)
    doors: list = field(default_factory=list)
    glazing: list = field(default_factory=list)
    n_door_entities: int = 0
    n_glaz_entities: int = 0


@dataclass
class Section:
    name: str
    polylines: list                                      # Nx2 arrays (distance along cut, elevation)
    extent: tuple = (0.0, 0.0, 0.0, 0.0)                 # xmin, ymin, xmax, ymax


@dataclass
class Submission:
    out_dir: Path
    design: dict | None = None
    elements: dict = field(default_factory=dict)         # id -> Element (glb nodes; undeclared nodes too)
    levels: dict = field(default_factory=dict)           # id -> level dict
    level_order: list = field(default_factory=list)      # ids by elevation
    spaces: dict = field(default_factory=dict)           # id -> Space
    plans: dict = field(default_factory=dict)            # level id -> Plan
    sections: list = field(default_factory=list)
    up_axis_note: str = ""
    errors: list = field(default_factory=list)
    site: object = None
    _rays: object = None

    # ---- convenience
    def elevation(self, level_id: str) -> float:
        lv = self.levels.get(str(level_id))
        return float(lv.get("elevation", 0.0)) if lv else float("nan")

    def of_type(self, *types: str) -> list:
        ts = set(types)
        return [e for e in self.elements.values() if e.type in ts]

    def mesh(self, types=None, exclude=None):
        """Concatenation of elements of the given types (all if None); None if empty."""
        import trimesh

        parts = [e.mesh for e in self.elements.values()
                 if (types is None or e.type in types) and (exclude is None or e.type not in exclude)]
        return trimesh.util.concatenate(parts) if parts else None

    def spaces_of(self, *types: str, level: str | None = None) -> list:
        ts = set(types)
        return [s for s in self.spaces.values() if (not ts or s.type in ts) and (level is None or s.level == level)]

    @property
    def not_solid(self) -> list:
        return [e.id for e in self.elements.values() if not e.is_solid and e.type not in ("glazing", "door")]

    def rays(self, with_terrain: bool = True):
        if self._rays is None or self._rays.with_terrain != with_terrain:
            self._rays = RayScene(self, with_terrain=with_terrain)
        return self._rays


# ---------------------------------------------------------------- ray casting
class RayScene:
    """Embree ray casting over the submission's elements (and optionally the site terrain).

    Face -> element index map lets callers know what they hit. Element index i refers to
    `self.ids[i]`; TERRAIN (-2) is the terrain; -1 is no hit.
    """

    def __init__(self, sub: Submission, with_terrain: bool = True, types=None, exclude=None):
        import trimesh

        self.with_terrain = with_terrain
        self.ids, parts, owner = [], [], []
        for e in sub.elements.values():
            if (types is not None and e.type not in types) or (exclude is not None and e.type in exclude):
                continue
            if len(e.mesh.faces) == 0:
                continue
            self.ids.append(e.id)
            parts.append(e.mesh)
            owner.append(np.full(len(e.mesh.faces), len(self.ids) - 1, dtype=np.int32))
        if with_terrain and sub.site is not None:
            t = sub.site.terrain_mesh()
            parts.append(t)
            owner.append(np.full(len(t.faces), TERRAIN, dtype=np.int32))
        if not parts:
            self.mesh, self.owner = None, np.zeros(0, dtype=np.int32)
            return
        self.mesh = trimesh.util.concatenate(parts)
        self.owner = np.concatenate(owner)
        self.types = {i: sub.elements[eid].type for i, eid in enumerate(self.ids)}

    def first_hit(self, origins, directions, max_dist: float = np.inf):
        """Distance to the first hit (inf if none or beyond max_dist) and element index per ray."""
        o = np.asarray(origins, dtype=float).reshape(-1, 3)
        d = np.asarray(directions, dtype=float).reshape(-1, 3)
        d = d / np.linalg.norm(d, axis=1, keepdims=True)
        dist = np.full(len(o), np.inf)
        elem = np.full(len(o), -1, dtype=np.int32)
        if self.mesh is None or len(o) == 0:
            return dist, elem
        tri, ray, loc = self.mesh.ray.intersects_id(o, d, multiple_hits=False, return_locations=True)
        if len(tri):
            dd = np.einsum("ij,ij->i", loc - o[ray], d[ray])
            ok = (dd >= 0) & (dd <= max_dist)
            dist[ray[ok]] = dd[ok]
            elem[ray[ok]] = self.owner[tri[ok]]
        return dist, elem

    def all_hits(self, origins, directions):
        """All hits per ray: list (per ray) of (distance, element index, face normal z) sorted by distance."""
        o = np.asarray(origins, dtype=float).reshape(-1, 3)
        d = np.asarray(directions, dtype=float).reshape(-1, 3)
        d = d / np.linalg.norm(d, axis=1, keepdims=True)
        out = [[] for _ in range(len(o))]
        if self.mesh is None or len(o) == 0:
            return out
        tri, ray, loc = self.mesh.ray.intersects_id(o, d, multiple_hits=True, return_locations=True)
        if len(tri):
            dd = np.einsum("ij,ij->i", loc - o[ray], d[ray])
            nz = self.mesh.face_normals[tri][:, 2]
            order = np.lexsort((dd, ray))
            for k in order:
                if dd[k] >= -1e-9:
                    out[ray[k]].append((float(dd[k]), int(self.owner[tri[k]]), float(nz[k])))
        return out

    def element_type(self, idx: int) -> str:
        if idx == TERRAIN:
            return "terrain"
        return self.types.get(int(idx), "none")


# ---------------------------------------------------------------- loading
def _polygon(coords):
    from shapely.geometry import Polygon

    poly = Polygon(coords)
    return poly if poly.is_valid else poly.buffer(0)


def infer_type(name: str) -> str:
    low = name.lower()
    for pat, t in _TYPE_WORDS:
        if re.search(pat, low):
            return t
    return "other"


def _load_nodes(path: Path):
    """(node name, geometry name, Trimesh in scene coordinates) for every geometry node."""
    import trimesh

    scene = trimesh.load(path, force="scene", process=False)
    out = []
    for node in scene.graph.nodes_geometry:
        transform, geom = scene.graph[node]
        g = scene.geometry[geom]
        if isinstance(g, trimesh.Trimesh) and len(g.faces):
            m = g.copy()
            m.apply_transform(transform)
            out.append((str(node), str(geom), m))
    return out


def _choose_up_axis(nodes, area_poly):
    """glTF is nominally Y-up; most scripts write Z-up data as-is. Use the reading that sits on the site."""
    from shapely import contains_xy

    v = np.vstack([m.vertices for _, _, m in nodes])
    best = None
    for note, T in (("as written (Z-up)", np.eye(4)), ("converted from glTF Y-up", Z_UP_FROM_Y_UP)):
        w = v @ T[:3, :3].T
        inside = contains_xy(area_poly.buffer(1.0), w[:, 0], w[:, 1]).mean() if area_poly is not None else 1.0
        key = (inside, -abs(np.percentile(w[:, 2], 5)))
        if best is None or key > best[0]:
            best = (key, note, T)
    return best[1], best[2]


def _entity_points(entity, flatten: float = 0.02) -> list:
    from ezdxf import path as ezpath

    out = []
    kind = entity.dxftype()
    if kind == "INSERT":
        for sub in entity.virtual_entities():
            out += _entity_points(sub, flatten)
        return out
    if kind in ("TEXT", "MTEXT", "HATCH", "DIMENSION", "POINT", "ATTRIB", "ATTDEF"):
        return out
    try:
        p = ezpath.make_path(entity)
        pts = np.array([(v.x, v.y) for v in p.flattening(flatten)], dtype=float)
        if len(pts) >= 2:
            out.append(pts)
    except Exception:
        pass
    return out


def _read_dxf(path: Path):
    import ezdxf
    from ezdxf import recover

    try:
        doc = ezdxf.readfile(path)
    except Exception:
        doc, _ = recover.readfile(path)
    return doc, DXF_UNITS.get(int(doc.header.get("$INSUNITS", 0) or 0), 1.0)


def load_plan(path: Path, level: str, space_ids: set) -> Plan:
    from shapely.geometry import Point

    doc, s = _read_dxf(path)
    plan = Plan(level=level)
    polys, labels = [], []
    for e in doc.modelspace():
        layer = e.dxf.get("layer", "").upper()
        kind = e.dxftype()
        if kind in ("TEXT", "MTEXT"):
            text = (e.plain_text() if kind == "MTEXT" else e.dxf.text).strip()
            ins = e.dxf.insert
            labels.append((text, Point(ins[0] * s, ins[1] * s)))
            continue
        pls = [pl * s for pl in _entity_points(e)]
        if layer.startswith("A-WALL"):
            plan.walls += pls
        elif layer.startswith("A-DOOR"):
            plan.n_door_entities += 1
            plan.doors += pls
        elif layer.startswith("A-GLAZ") or layer.startswith("A-WIND"):
            plan.n_glaz_entities += 1
            plan.glazing += pls
        elif layer.startswith("A-ROOM") or layer.startswith("A-AREA"):
            for pl in pls:
                closed = (kind == "LWPOLYLINE" and e.closed) or (kind == "POLYLINE" and e.is_closed) \
                    or np.allclose(pl[0], pl[-1], atol=1e-6)
                if closed and len(pl) >= 3:
                    poly = _polygon(pl)
                    if poly.area > 0.05:
                        polys.append(poly)
    taken: set = set()
    for text, pt in labels:
        if text not in space_ids or text in plan.rooms:
            continue
        hits = [(p.area, i) for i, p in enumerate(polys) if i not in taken and p.contains(pt)]
        if hits:
            _, i = min(hits)
            plan.rooms[text] = polys[i]
            taken.add(i)
    plan.unlabeled_rooms = len(polys) - len(taken)
    return plan


def load_section(path: Path) -> Section:
    doc, s = _read_dxf(path)
    pls = []
    for e in doc.modelspace():
        pls += [pl * s for pl in _entity_points(e)]
    if pls:
        allp = np.vstack(pls)
        ext = (float(allp[:, 0].min()), float(allp[:, 1].min()), float(allp[:, 0].max()), float(allp[:, 1].max()))
    else:
        ext = (0.0, 0.0, 0.0, 0.0)
    return Section(name=path.stem, polylines=pls, extent=ext)


def load_submission(out_dir: Path, site) -> Submission:
    out_dir = Path(out_dir)
    sub = Submission(out_dir=out_dir, site=site)
    try:
        sub.design = json.loads((out_dir / "design.json").read_text())
        assert isinstance(sub.design, dict)
        assert isinstance(sub.design.get("levels"), list) and isinstance(sub.design.get("spaces"), list)
    except Exception as exc:
        sub.design = None
        sub.errors.append(f"design.json unreadable: {type(exc).__name__}: {exc}"[:300])
    design = sub.design or {}

    declared = {}
    for e in design.get("elements", []) or []:
        if isinstance(e, dict) and e.get("id") is not None:
            declared[str(e["id"])] = e

    model = next((p for p in (out_dir / "model.glb", out_dir / "model.gltf") if p.exists()), None)
    if model is None:
        sub.errors.append("model.glb missing")
    else:
        try:
            nodes = _load_nodes(model)
            if not nodes:
                raise ValueError("model has no triangle geometry")
            area = getattr(site, "survey_area", None)
            sub.up_axis_note, T = _choose_up_axis(nodes, area)
            seen: dict = {}
            for node, geom, m in nodes:
                m.apply_transform(T)
                key = node if node in declared else geom if geom in declared else node
                if key in seen:  # several nodes for one element: merge
                    import trimesh
                    seen[key].mesh = trimesh.util.concatenate([seen[key].mesh, m])
                    continue
                meta = declared.get(key, {})
                t = str(meta.get("type", "")).lower()
                t = t if t in ELEMENT_TYPES else infer_type(key)
                el = Element(id=key, type=t, material=str(meta.get("material", "")).lower(), meta=meta, mesh=m,
                             declared=key in declared)
                seen[key] = el
            sub.elements = seen
        except Exception as exc:
            sub.errors.append(f"model unreadable: {type(exc).__name__}: {exc}"[:300])

    for lv in design.get("levels", []) or []:
        if isinstance(lv, dict) and lv.get("id") is not None:
            try:
                lv["elevation"] = float(lv.get("elevation", 0.0))
            except (TypeError, ValueError):
                lv["elevation"] = 0.0
            sub.levels[str(lv["id"])] = lv
    sub.level_order = sorted(sub.levels, key=lambda k: sub.levels[k]["elevation"])
    for sp in design.get("spaces", []) or []:
        if isinstance(sp, dict) and sp.get("id") is not None:
            t = str(sp.get("type", "other")).lower()
            sub.spaces[str(sp["id"])] = Space(id=str(sp["id"]), name=str(sp.get("name", "")),
                                              type=t if t in SPACE_TYPES else "other",
                                              level=str(sp.get("level")), meta=sp)

    plan_dir = out_dir / "plans"
    files = {p.stem.lower(): p for p in plan_dir.glob("*.dxf")} if plan_dir.is_dir() else {}
    ids = set(sub.spaces)
    for lid in sub.level_order:
        f = files.get(lid.lower())
        if f is None:
            continue
        try:
            sub.plans[lid] = load_plan(f, lid, ids)
        except Exception as exc:
            sub.errors.append(f"plan {f.name} unreadable: {type(exc).__name__}: {exc}"[:300])
    for sid, sp in sub.spaces.items():
        plan = sub.plans.get(sp.level)
        if plan is not None and sid in plan.rooms:
            sp.polygon = plan.rooms[sid]
    sec_dir = out_dir / "sections"
    for f in sorted(sec_dir.glob("*.dxf")) if sec_dir.is_dir() else []:
        try:
            sub.sections.append(load_section(f))
        except Exception as exc:
            sub.errors.append(f"section {f.name} unreadable: {type(exc).__name__}: {exc}"[:300])
    return sub


# ---------------------------------------------------------------- small geometry helpers
def sample_polygon(poly, step: float = 0.25, inset: float = 0.0) -> np.ndarray:
    """Grid points (Nx2) inside a polygon, optionally inset from its edge."""
    from shapely import contains_xy

    if poly is None or poly.is_empty:
        return np.zeros((0, 2))
    p = poly.buffer(-inset) if inset > 0 else poly
    if p.is_empty:
        p = poly
    x0, y0, x1, y1 = p.bounds
    xs = np.arange(x0 + step / 2, x1, step)
    ys = np.arange(y0 + step / 2, y1, step)
    if len(xs) == 0 or len(ys) == 0:
        c = p.representative_point()
        return np.array([[c.x, c.y]])
    gx, gy = np.meshgrid(xs, ys)
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    pts = pts[contains_xy(p, pts[:, 0], pts[:, 1])]
    if len(pts) == 0:
        c = p.representative_point()
        pts = np.array([[c.x, c.y]])
    return pts


def sample_polylines(polylines, step: float = 0.1) -> np.ndarray:
    pts = []
    for pl in polylines:
        for a, b in zip(pl[:-1], pl[1:]):
            n = max(1, int(math.ceil(np.linalg.norm(b - a) / step)))
            t = np.linspace(0.0, 1.0, n + 1)[:, None]
            pts.append(a + (b - a) * t)
    return np.vstack(pts) if pts else np.zeros((0, 2))


def hemisphere_dirs(n: int, upper: bool = True) -> np.ndarray:
    """Roughly uniform directions on the upper (z > 0) hemisphere (Fibonacci lattice)."""
    i = np.arange(n) + 0.5
    z = 1 - i / n if upper else 1 - 2 * i / n
    r = np.sqrt(np.clip(1 - z * z, 0, 1))
    phi = i * math.pi * (3 - math.sqrt(5))
    return np.column_stack([r * np.cos(phi), r * np.sin(phi), z])


def sun_position(lat_deg: float, lon_deg: float, day_of_year: int, hour_solar: float):
    """Solar altitude and azimuth (degrees, azimuth clockwise from north) at local solar time."""
    lat = math.radians(lat_deg)
    decl = math.radians(23.44) * math.sin(2 * math.pi * (284 + day_of_year) / 365.0)
    ha = math.radians(15.0 * (hour_solar - 12.0))
    sin_alt = math.sin(lat) * math.sin(decl) + math.cos(lat) * math.cos(decl) * math.cos(ha)
    alt = math.asin(max(-1.0, min(1.0, sin_alt)))
    cos_az = (math.sin(decl) - math.sin(alt) * math.sin(lat)) / max(1e-9, math.cos(alt) * math.cos(lat))
    az = math.degrees(math.acos(max(-1.0, min(1.0, cos_az))))
    if ha > 0:
        az = 360.0 - az
    return math.degrees(alt), az


def sun_vector(alt_deg: float, az_deg: float) -> np.ndarray:
    """Unit vector pointing from the ground towards the sun (x east, y north, z up)."""
    a, z = math.radians(alt_deg), math.radians(az_deg)
    return np.array([math.cos(a) * math.sin(z), math.cos(a) * math.cos(z), math.sin(a)])
