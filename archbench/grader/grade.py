"""Deterministic grader for archbench design tasks (brief -> 3D model -> 2D drawings).

Pure geometry: no LLM judge. Reads the agent's /app/output, the task spec and the
site description, and writes a report plus Harbor's reward.json.

    python grade.py --spec spec.yaml --site site.json --output /app/output \
        --report report.json --reward reward.json

Score = gate * min(honesty_cap, R * ((0.40*P + 0.20*Q)*F + 0.25*D + 0.15*K))
  R  hard requirements of the brief (site, height, levels, floor area, task checks): a multiplier
  P  programme: required spaces with their minimum areas
  Q  design quality: stairs link levels, private rooms walled, daylight, doors, widths, no overlaps
  F  plan fidelity = 0.4 + 0.6 * (wall F1 of plans vs model cut): areas measured on drawings
     only count as far as the drawings describe the model
  D  self-consistency (plans vs model, rooms vs design.json, slabs vs levels, section vs model)
  K  completeness of the deliverable set
  honesty: claims in design.json vs measured values; < 80% within tolerance caps the score
"""
from __future__ import annotations

import argparse
import json
import math
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

WEIGHTS = {"program": 0.40, "quality": 0.20, "consistency": 0.25, "completeness": 0.15}
HABITABLE = {"living", "dining", "kitchen", "bedroom", "study"}
PRIVATE = {"bedroom", "bathroom", "wc"}
VERTICAL = {"stair", "ramp"}
OPEN_TYPES = {"terrace", "courtyard", "roof_garden", "balcony"}
HONESTY_TOL = 0.05
HONESTY_MIN = 0.80
HONESTY_CAP = 0.50
WALL_MATCH_TOL = 0.30  # m
SAMPLE_STEP = 0.10  # m
CUT_HEIGHT = 1.20  # m above level elevation for the plan cut
DXF_UNITS = {0: 1.0, 1: 0.0254, 2: 0.3048, 4: 0.001, 5: 0.01, 6: 1.0}
Z_UP_FROM_Y_UP = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=float)


# ---------------------------------------------------------------- data
@dataclass
class Check:
    name: str
    group: str  # constraints | consistency | completeness | honesty
    score: float
    detail: str = ""
    weight: float = 1.0

    def as_dict(self) -> dict:
        return {"name": self.name, "group": self.group, "score": round(float(self.score), 4),
                "weight": self.weight, "detail": self.detail}


@dataclass
class Plan:
    level: str
    rooms: dict[str, object] = field(default_factory=dict)  # space id -> shapely Polygon
    unlabeled_rooms: int = 0
    wall_points: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    doors: int = 0
    windows: int = 0
    door_points: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    glazing: list = field(default_factory=list)  # polylines (Nx2 arrays) on A-GLAZ
    scale: float = 1.0


@dataclass
class Submission:
    design: dict | None = None
    mesh: object | None = None  # trimesh.Trimesh in site coordinates, Z up, metres
    up_axis_note: str = ""
    plans: dict[str, Plan] = field(default_factory=dict)
    sections: list[tuple[float, float]] = field(default_factory=list)  # (width, height) extents
    errors: list[str] = field(default_factory=list)


def clamp01(x: float) -> float:
    return float(min(1.0, max(0.0, x)))


# ---------------------------------------------------------------- loading
def _polygon(coords):
    from shapely.geometry import Polygon

    poly = Polygon(coords)
    return poly if poly.is_valid else poly.buffer(0)


def site_polygon(site: dict, key: str = "boundary"):
    return _polygon(site["boundary"] if key == "boundary" else site["zones"][key])


def load_mesh(path: Path, site_poly):
    """Load a GLB/OBJ as one mesh. glTF is nominally Y-up but most scripts write Z-up data
    as-is, so both readings are tried and the one that sits on the site wins."""
    import trimesh
    from shapely import contains_xy

    scene = trimesh.load(path, force="scene", process=False)
    parts = []
    for node in scene.graph.nodes_geometry:
        transform, geom = scene.graph[node]
        g = scene.geometry[geom]
        if isinstance(g, trimesh.Trimesh) and len(g.faces):
            m = g.copy()
            m.apply_transform(transform)
            parts.append(m)
    if not parts:
        raise ValueError("model has no triangle geometry")
    mesh = trimesh.util.concatenate(parts)
    candidates = []
    for note, T in (("as written (Z-up)", np.eye(4)), ("converted from glTF Y-up", Z_UP_FROM_Y_UP)):
        m = mesh.copy()
        m.apply_transform(T)
        v = m.vertices
        inside = contains_xy(site_poly.buffer(0.5), v[:, 0], v[:, 1]).mean()
        candidates.append((inside, -abs(v[:, 2].min()), note, m))
    candidates.sort(key=lambda c: (c[0], c[1]), reverse=True)
    return candidates[0][3], candidates[0][2]


def _entity_points(entity, flatten: float = 0.02) -> list[np.ndarray]:
    """Polylines (as Nx2 arrays) for any curve-like DXF entity, blocks exploded."""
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


def sample_polylines(polylines: list[np.ndarray], step: float = SAMPLE_STEP) -> np.ndarray:
    pts = []
    for pl in polylines:
        for a, b in zip(pl[:-1], pl[1:]):
            n = max(1, int(math.ceil(np.linalg.norm(b - a) / step)))
            t = np.linspace(0.0, 1.0, n + 1)[:, None]
            pts.append(a + (b - a) * t)
    return np.vstack(pts) if pts else np.zeros((0, 2))


def _dxf_scale(doc) -> float:
    return DXF_UNITS.get(int(doc.header.get("$INSUNITS", 0) or 0), 1.0)


def load_plan(path: Path, level: str, space_ids: set[str]) -> Plan:
    import ezdxf
    from ezdxf import recover
    from shapely.geometry import Point

    try:
        doc = ezdxf.readfile(path)
    except Exception:
        doc, _ = recover.readfile(path)
    msp = doc.modelspace()
    s = _dxf_scale(doc)
    plan = Plan(level=level, scale=s)
    walls, polys, labels, doors = [], [], [], []
    for e in msp:
        layer = e.dxf.get("layer", "").upper()
        kind = e.dxftype()
        if kind in ("TEXT", "MTEXT"):
            text = (e.plain_text() if kind == "MTEXT" else e.dxf.text).strip()
            ins = e.dxf.insert
            labels.append((text, Point(ins[0] * s, ins[1] * s)))
            continue
        if layer.startswith("A-WALL"):
            walls += [pl * s for pl in _entity_points(e)]
        elif layer.startswith("A-DOOR"):
            plan.doors += 1
            doors += [pl * s for pl in _entity_points(e)]
        elif layer.startswith("A-GLAZ") or layer.startswith("A-WIND"):
            plan.windows += 1
            plan.glazing += [pl * s for pl in _entity_points(e)]
        elif layer.startswith("A-ROOM") or layer.startswith("A-AREA"):
            for pl in _entity_points(e):
                closed = (kind == "LWPOLYLINE" and e.closed) or (kind == "POLYLINE" and e.is_closed) \
                    or np.allclose(pl[0], pl[-1], atol=1e-6)
                if closed and len(pl) >= 3:
                    poly = _polygon(pl * s)
                    if poly.area > 0.05:
                        polys.append(poly)
    plan.wall_points = sample_polylines(walls)
    plan.door_points = sample_polylines(doors)
    taken: set[int] = set()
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


def load_section_extent(path: Path) -> tuple[float, float]:
    import ezdxf
    from ezdxf import bbox, recover

    try:
        doc = ezdxf.readfile(path)
    except Exception:
        doc, _ = recover.readfile(path)
    s = _dxf_scale(doc)
    ext = bbox.extents(e for e in doc.modelspace() if e.dxftype() not in ("TEXT", "MTEXT"))
    if not ext.has_data:
        return 0.0, 0.0
    return float(ext.size.x * s), float(ext.size.y * s)


def load_submission(out_dir: Path, site: dict) -> Submission:
    sub = Submission()
    dj = out_dir / "design.json"
    try:
        sub.design = json.loads(dj.read_text())
        assert isinstance(sub.design.get("levels"), list) and isinstance(sub.design.get("spaces"), list)
    except Exception as exc:
        sub.design = None
        sub.errors.append(f"design.json unreadable: {type(exc).__name__}: {exc}"[:300])
    model = next((p for p in (out_dir / "model.glb", out_dir / "model.gltf", out_dir / "model.obj") if p.exists()), None)
    if model is None:
        sub.errors.append("model.glb missing")
    else:
        try:
            sub.mesh, sub.up_axis_note = load_mesh(model, site_polygon(site))
        except Exception as exc:
            sub.errors.append(f"model unreadable: {type(exc).__name__}: {exc}"[:300])
    if sub.design:
        ids = {str(sp.get("id")) for sp in sub.design["spaces"]}
        plan_files = {p.stem.lower(): p for p in (out_dir / "plans").glob("*.dxf")} if (out_dir / "plans").is_dir() else {}
        for lv in sub.design["levels"]:
            lid = str(lv.get("id"))
            f = plan_files.get(lid.lower())
            if f is None:
                continue
            try:
                sub.plans[lid] = load_plan(f, lid, ids)
            except Exception as exc:
                sub.errors.append(f"plan {f.name} unreadable: {type(exc).__name__}: {exc}"[:300])
    for f in sorted((out_dir / "sections").glob("*.dxf")) if (out_dir / "sections").is_dir() else []:
        try:
            sub.sections.append(load_section_extent(f))
        except Exception as exc:
            sub.errors.append(f"section {f.name} unreadable: {type(exc).__name__}: {exc}"[:300])
    return sub


# ---------------------------------------------------------------- measurements
class Measured:
    def __init__(self, sub: Submission, spec: dict):
        self.sub = sub
        self.spec = spec
        self.levels = {str(lv["id"]): lv for lv in sub.design["levels"]}
        self.level_order = [str(lv["id"]) for lv in sorted(sub.design["levels"], key=lambda lv: float(lv.get("elevation", 0)))]
        self.spaces = {str(sp["id"]): sp for sp in sub.design["spaces"]}
        self.poly = {}  # space id -> polygon measured from its level's plan
        for sid, sp in self.spaces.items():
            plan = sub.plans.get(str(sp.get("level")))
            if plan and sid in plan.rooms:
                self.poly[sid] = plan.rooms[sid]
        self.datum = float(spec.get("height_datum", 0.0))

    def area(self, sid: str) -> float:
        p = self.poly.get(sid)
        return float(p.area) if p is not None else 0.0

    def stype(self, sid: str) -> str:
        return str(self.spaces[sid].get("type", "other")).lower()

    def spaces_of(self, types, level: str | None = None) -> list[str]:
        types = {types} if isinstance(types, str) else set(types)
        return [sid for sid, sp in self.spaces.items() if self.stype(sid) in types
                and (level is None or str(sp.get("level")) == self.resolve_level(level))]

    def resolve_level(self, ref) -> str | None:
        """Level by id, or by index into the elevation-sorted list ('#0', '#1', '#-1')."""
        if isinstance(ref, str) and ref.startswith("#"):
            i = int(ref[1:])
            return self.level_order[i] if -len(self.level_order) <= i < len(self.level_order) else None
        return str(ref)

    def nfa(self) -> float:
        return sum(self.area(s) for s in self.spaces if self.stype(s) not in OPEN_TYPES)

    def height(self) -> float:
        return float(self.sub.mesh.vertices[:, 2].max() - self.datum) if self.sub.mesh is not None else 0.0

    def level_union(self, level: str, types=None):
        from shapely.ops import unary_union

        lid = self.resolve_level(level)
        polys = [self.poly[s] for s in self.spaces if s in self.poly and str(self.spaces[s].get("level")) == lid
                 and (types is None or self.stype(s) in types)]
        return unary_union(polys) if polys else None


# ---------------------------------------------------------------- constraint checks
def _range_score(x: float, lo: float | None, hi: float | None, soft: float = 0.2) -> float:
    if lo is not None and x < lo:
        return clamp01(1 - (lo - x) / (soft * lo))
    if hi is not None and x > hi:
        return clamp01(1 - (x - hi) / (soft * hi))
    return 1.0


def check_site(m: Measured, site: dict) -> Check:
    from shapely import contains_xy

    v = m.sub.mesh.vertices
    inside = contains_xy(site_polygon(site).buffer(0.1), v[:, 0], v[:, 1]).mean()
    return Check("site: model within site boundary", "requirements", clamp01((inside - 0.9) / 0.1),
                 f"{inside:.1%} of vertices inside")


def check_height(m: Measured) -> Check:
    h, lim = m.height(), float(m.spec["max_height_m"])
    return Check("height limit", "requirements", _range_score(h, None, lim, soft=0.25), f"{h:.2f} m (limit {lim} m)")


def check_levels(m: Measured) -> Check:
    n = len(m.levels)
    lo, hi = m.spec["levels"]
    return Check("number of levels", "requirements", 1.0 if lo <= n <= hi else 0.0, f"{n} (allowed {lo}-{hi})")


def check_nfa(m: Measured) -> Check:
    lo, hi = m.spec["net_floor_area_m2"]
    a = m.nfa()
    return Check("net floor area", "requirements", _range_score(a, lo, hi), f"{a:.1f} m2 (target {lo}-{hi})")


def check_program(m: Measured) -> list[Check]:
    out = []
    for req in m.spec.get("program", []):
        types = req["type"] if isinstance(req["type"], list) else [req["type"]]
        level = req.get("level")
        count, min_a = int(req.get("count", 1)), float(req.get("min_area", 0))
        areas = sorted((m.area(s) for s in m.spaces_of(types, level)), reverse=True)
        ok = sum(1 for a in areas[:count] if a >= min_a)
        where = f" on {level}" if level else ""
        out.append(Check(f"program: {count}x {'/'.join(types)}{where} >= {min_a:g} m2", "program",
                         ok / count, "measured " + ", ".join(f"{a:.1f}" for a in areas[:count + 2]) if areas else "none"))
    return out


def _triangles_xy(mesh, mask):
    from shapely.geometry import Polygon

    tri = mesh.triangles[mask][:, :, :2]
    a, b = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    keep = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) > 1e-6
    return [Polygon(t) for t in tri[keep]]


def task_check(m: Measured, site: dict, c: dict) -> Check:
    from shapely.ops import unary_union

    kind, label = c["kind"], c.get("label", c["kind"])
    mesh = m.sub.mesh
    if kind == "spaces_within_zone":
        zone = site_polygon(site, c["zone"]).buffer(0.05)
        sids = [s for s in m.spaces if s in m.poly and m.stype(s) not in OPEN_TYPES] if c.get("types") == "enclosed" \
            else [s for s in m.spaces_of(c["types"]) if s in m.poly]
        total = sum(m.poly[s].area for s in sids)
        inside = sum(m.poly[s].intersection(zone).area for s in sids)
        frac = inside / total if total else 0.0
        return Check(label, "requirements", clamp01((frac - 0.8) / 0.2), f"{frac:.1%} of {total:.0f} m2 inside zone")
    if kind == "no_geometry_in_zone_below":
        zone = site_polygon(site, c["zone"])
        cz = mesh.triangles_center
        from shapely import contains_xy

        mask = contains_xy(zone, cz[:, 0], cz[:, 1]) & (cz[:, 2] < float(c["z_below"]))
        polys = _triangles_xy(mesh, mask)
        area = unary_union(polys).area if polys else 0.0
        return Check(label, "requirements", clamp01(1 - (area - 0.5) / 5.0), f"{area:.2f} m2 of structure footprint in zone")
    if kind == "overlap_area_with_zone":
        zone = site_polygon(site, c["zone"])
        sids = [s for s in m.spaces_of(c["types"]) if s in m.poly]
        area = unary_union([m.poly[s] for s in sids]).intersection(zone).area if sids else 0.0
        return Check(label, "requirements", clamp01(area / float(c["min_area"])), f"{area:.1f} m2 over zone (min {c['min_area']})")
    if kind == "level_elevation":
        lid = m.resolve_level(c["level"])
        el = float(m.levels[lid]["elevation"]) if lid in m.levels else float("nan")
        ok = lid in m.levels and c.get("min", -1e9) <= el <= c.get("max", 1e9)
        return Check(label, "requirements", 1.0 if ok else 0.0, f"{lid}: {el:.2f} m")
    if kind == "enclosed_ratio":
        lower = m.level_union(c["level"], None)
        enclosed = unary_union([m.poly[s] for s in m.spaces if s in m.poly and m.stype(s) not in OPEN_TYPES
                                and str(m.spaces[s].get("level")) == m.resolve_level(c["level"])] or [lower]) if lower else None
        ref = m.level_union(c["of_level"], None)
        if enclosed is None or ref is None or ref.area == 0:
            return Check(label, "requirements", 0.0, "levels missing")
        ratio = enclosed.area / ref.area
        return Check(label, "requirements", _range_score(ratio, None, float(c["max"]), soft=0.5),
                     f"enclosed {enclosed.area:.0f} m2 = {ratio:.0%} of {ref.area:.0f} m2")
    if kind == "footprint_box":
        u = m.level_union(c["level"], None)
        if u is None:
            return Check(label, "requirements", 0.0, "level missing")
        x0, y0, x1, y1 = u.bounds
        a, b = sorted((x1 - x0, y1 - y0))
        lo, hi = c["side"]
        s = min(_range_score(a, lo, hi), _range_score(b, lo, hi)) * (1.0 if a / b >= c.get("min_aspect", 0) else 0.5)
        return Check(label, "requirements", s, f"{b:.1f} x {a:.1f} m")
    if kind == "inside_footprint":
        target = [m.poly[s] for s in m.spaces_of(c["types"], c["level"]) if s in m.poly]
        others = m.level_union(c["level"], None)
        if not target or others is None:
            return Check(label, "requirements", 0.0, "missing")
        hull = others.convex_hull
        t = unary_union(target)
        frac = t.intersection(hull.buffer(0.05)).area / t.area
        return Check(label, "requirements", clamp01((frac - 0.8) / 0.2), f"{frac:.0%} inside the level outline")
    if kind == "ramp_surface":
        nz = mesh.face_normals[:, 2]
        ang = np.degrees(np.arccos(np.clip(np.abs(nz), 0, 1)))
        mask = (ang >= c.get("min_deg", 3.0)) & (ang <= c.get("max_deg", 12.0)) & (nz > 0)
        area = float(mesh.area_faces[mask].sum())
        return Check(label, "requirements", clamp01(area / float(c["min_area"])), f"{area:.1f} m2 of 3-12 deg upward surface")
    if kind == "open_to_sky":
        sids = [s for s in m.spaces_of(c["types"]) if s in m.poly]
        if not sids:
            return Check(label, "requirements", 0.0, "no courtyard")
        court = unary_union([m.poly[s] for s in sids])
        lid = str(m.spaces[sids[0]].get("level"))
        z0 = float(m.levels[lid]["elevation"]) + 0.3
        tri_z = mesh.triangles[:, :, 2].min(axis=1)
        tb = mesh.triangles[:, :, :2]
        x0, y0, x1, y1 = court.bounds
        near = (tb[:, :, 0].max(1) >= x0) & (tb[:, :, 0].min(1) <= x1) & (tb[:, :, 1].max(1) >= y0) & (tb[:, :, 1].min(1) <= y1)
        polys = _triangles_xy(mesh, (tri_z > z0) & near)
        cover = unary_union(polys).intersection(court).area / court.area if polys else 0.0
        return Check(label, "requirements", _range_score(cover, None, float(c["max_cover"]), soft=1.0),
                     f"{court.area:.0f} m2 courtyard, {cover:.0%} covered above")
    if kind == "adjacent_to":
        sids = [s for s in m.spaces_of(c["types"]) if s in m.poly]
        if not sids:
            return Check(label, "requirements", 0.0, "none of the listed spaces")
        targets = [m.poly[s] for s in m.spaces_of(c["to_types"]) if s in m.poly]
        target = unary_union(targets) if targets else None
        lines = []
        if c.get("or_building_ends"):
            allp = unary_union(list(m.poly.values()))
            _, y0, _, y1 = allp.bounds
            lines = [y0, y1]
        d = float(c.get("max_distance", 0.6))
        ok = 0
        for s in sids:
            p = m.poly[s]
            hit = target is not None and p.distance(target) <= d
            hit = hit or any(abs(p.bounds[1] - y) <= d or abs(p.bounds[3] - y) <= d for y in lines)
            ok += hit
        return Check(label, "requirements", ok / len(sids), f"{ok}/{len(sids)} qualify")
    raise ValueError(f"unknown check kind {kind}")


# ---------------------------------------------------------------- consistency
def _nn_fraction(a: np.ndarray, b: np.ndarray, tol: float) -> float:
    """Fraction of points in a within tol of some point in b."""
    from scipy.spatial import cKDTree

    if len(a) == 0:
        return 0.0
    if len(b) == 0:
        return 0.0
    d, _ = cKDTree(b).query(a, distance_upper_bound=tol + 1e-9)
    return float(np.isfinite(d).mean())


def model_cut_points(mesh, z: float) -> np.ndarray:
    sec = mesh.section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1])
    if sec is None:
        return np.zeros((0, 2))
    return sample_polylines([np.asarray(d)[:, :2] for d in sec.discrete])


def consistency_checks(m: Measured) -> list[Check]:
    sub = m.sub
    out = []
    f1s, details = [], []
    for lid in m.level_order:
        plan = sub.plans.get(lid)
        if plan is None or sub.mesh is None:
            f1s.append(0.0)
            details.append(f"{lid}: no plan")
            continue
        z = float(m.levels[lid]["elevation"]) + CUT_HEIGHT
        cut = model_cut_points(sub.mesh, z)
        rec = _nn_fraction(plan.wall_points, cut, WALL_MATCH_TOL)
        prec = _nn_fraction(cut, plan.wall_points, WALL_MATCH_TOL)
        f1 = 2 * rec * prec / (rec + prec) if rec + prec else 0.0
        f1s.append(f1)
        details.append(f"{lid}: plan->model {rec:.0%}, model->plan {prec:.0%}")
    out.append(Check("plans match model cut at +1.2 m (wall F1)", "consistency", float(np.mean(f1s)) if f1s else 0.0,
                     "; ".join(details), weight=2.0))

    declared = set(m.spaces)
    drawn = sum(1 for s in declared if s in m.poly)
    unl = sum(p.unlabeled_rooms for p in sub.plans.values())
    score = drawn / len(declared) if declared else 0.0
    score *= 1.0 if drawn + unl == 0 else drawn / (drawn + unl)
    out.append(Check("design.json spaces drawn as labelled room polygons", "consistency", score,
                     f"{drawn}/{len(declared)} drawn, {unl} unlabelled polygons"))

    ratios = []
    if sub.mesh is not None:
        nz = sub.mesh.face_normals[:, 2]
        cz = sub.mesh.triangles_center[:, 2]
        for lid in m.level_order:
            el = float(m.levels[lid]["elevation"])
            mask = (nz > 0.95) & (cz >= el - 0.35) & (cz <= el + 0.15)
            slab = float(sub.mesh.area_faces[mask].sum())
            need = 0.7 * sum(m.area(s) for s in m.spaces if str(m.spaces[s].get("level")) == lid)
            ratios.append(clamp01(slab / need) if need else 0.0)
    out.append(Check("floor slabs in the model at declared level elevations", "consistency",
                     float(np.mean(ratios)) if ratios else 0.0, ", ".join(f"{r:.0%}" for r in ratios)))

    if sub.sections and sub.mesh is not None:
        H = float(np.ptp(sub.mesh.vertices[:, 2]))
        best = max(1 - abs(h - H) / H for _, h in sub.sections) if H else 0.0
        out.append(Check("section height matches model height", "consistency", clamp01(best),
                         f"model {H:.2f} m; sections " + ", ".join(f"{h:.2f}" for _, h in sub.sections)))
    else:
        out.append(Check("section height matches model height", "consistency", 0.0, "no section"))
    return out



# ---------------------------------------------------------------- design quality
def _boundary_points(poly, step: float = SAMPLE_STEP) -> np.ndarray:
    from shapely.geometry import MultiPolygon

    geoms = poly.geoms if isinstance(poly, MultiPolygon) else [poly]
    return sample_polylines([np.asarray(g.exterior.coords) for g in geoms], step)


def _polyline_length_near(polylines, geom, tol: float) -> float:
    from shapely.geometry import LineString

    total = 0.0
    zone = geom.buffer(tol)
    for pl in polylines:
        if len(pl) >= 2:
            total += LineString(pl).intersection(zone).length
    return total


def quality_checks(m: Measured) -> list[Check]:
    """Generic architectural soundness, all measured: circulation, enclosure, daylight, access, sizes."""
    from shapely.ops import unary_union

    sub, out = m.sub, []

    # 1 vertical circulation: consecutive levels share an overlapping stair/ramp
    pairs, linked = list(zip(m.level_order[:-1], m.level_order[1:])), 0
    for a, b in pairs:
        va = [m.poly[s] for s in m.spaces_of(VERTICAL, a) if s in m.poly]
        vb = [m.poly[s] for s in m.spaces_of(VERTICAL, b) if s in m.poly]
        linked += bool(va and vb and unary_union(va).intersection(unary_union(vb)).area >= 1.5)
    out.append(Check("stairs/ramps connect every pair of levels", "quality",
                     linked / len(pairs) if pairs else 1.0, f"{linked}/{len(pairs)} level pairs"))

    # 2 private rooms are enclosed by model walls
    fracs = []
    for sid in m.spaces_of(PRIVATE):
        if sid not in m.poly or sub.mesh is None:
            fracs.append(0.0)
            continue
        z = float(m.levels[str(m.spaces[sid]["level"])]["elevation"]) + CUT_HEIGHT
        cut = model_cut_points(sub.mesh, z)
        f = _nn_fraction(_boundary_points(m.poly[sid]), cut, 0.35)
        fracs.append(clamp01((f - 0.4) / 0.4))
    out.append(Check("bedrooms, bathrooms and WCs are walled in the model", "quality",
                     float(np.mean(fracs)) if fracs else 0.0, f"{len(fracs)} rooms, mean {np.mean(fracs) if fracs else 0:.0%}"))

    # 3 daylight: glazing on an outside edge, length >= 7% of floor area (m per m2)
    ok, n, notes = 0, 0, []
    for sid in m.spaces_of(HABITABLE):
        n += 1
        plan = sub.plans.get(str(m.spaces[sid].get("level")))
        if sid not in m.poly or plan is None:
            continue
        lid = str(m.spaces[sid]["level"])
        enclosed = unary_union([m.poly[s] for s in m.spaces if s in m.poly and m.stype(s) not in OPEN_TYPES
                                and str(m.spaces[s].get("level")) == lid])
        outside = enclosed.boundary
        room_edge = m.poly[sid].boundary
        near_room = [pl for pl in plan.glazing]
        length = _polyline_length_near(near_room, room_edge.intersection(outside.buffer(0.6)), 0.5) \
            if not room_edge.intersection(outside.buffer(0.6)).is_empty else 0.0
        need = 0.07 * m.area(sid)
        ok += length >= need
        if length < need:
            notes.append(f"{sid} {length:.1f}/{need:.1f} m")
    out.append(Check("habitable rooms have enough outside glazing (>= 0.07 m per m2)", "quality",
                     ok / n if n else 0.0, f"{ok}/{n} rooms" + (": short " + ", ".join(notes[:4]) if notes else "")))

    # 4 every enclosed room has a door on its edge
    ok, n = 0, 0
    for sid in m.spaces:
        if m.stype(sid) in OPEN_TYPES or m.stype(sid) in VERTICAL:
            continue
        n += 1
        plan = sub.plans.get(str(m.spaces[sid].get("level")))
        if sid in m.poly and plan is not None and len(plan.door_points):
            ok += _nn_fraction(plan.door_points, _boundary_points(m.poly[sid], 0.2), 0.6) > 0
    out.append(Check("every enclosed room has a door on its boundary", "quality", ok / n if n else 0.0, f"{ok}/{n} rooms"))

    # 5 habitable rooms are at least 2.4 m wide
    ok, n = 0, 0
    for sid in m.spaces_of(HABITABLE):
        n += 1
        if sid in m.poly:
            r = m.poly[sid].minimum_rotated_rectangle
            xy = np.asarray(r.exterior.coords)[:4]
            sides = [np.linalg.norm(xy[i] - xy[(i + 1) % 4]) for i in range(2)]
            ok += min(sides) >= 2.4
    out.append(Check("habitable rooms at least 2.4 m wide", "quality", ok / n if n else 0.0, f"{ok}/{n} rooms"))

    # 6 spaces on a level do not overlap
    overlap, total = 0.0, 0.0
    for lid in m.level_order:
        polys = [m.poly[s] for s in m.spaces if s in m.poly and str(m.spaces[s].get("level")) == lid]
        total += sum(p.area for p in polys)
        for i in range(len(polys)):
            for j in range(i + 1, len(polys)):
                overlap += polys[i].intersection(polys[j]).area
    frac = overlap / total if total else 1.0
    out.append(Check("rooms on the same level do not overlap", "quality", clamp01(1 - frac / 0.05), f"{frac:.1%} of area overlaps"))
    return out

# ---------------------------------------------------------------- completeness / honesty
def completeness_checks(m: Measured) -> list[Check]:
    sub = m.sub
    faces = len(sub.mesh.faces) if sub.mesh is not None else 0
    n_lv = len(m.level_order)
    with_plan = sum(1 for lid in m.level_order if lid in sub.plans)
    doors = sum(1 for p in sub.plans.values() if p.doors > 0)
    wins = sum(1 for p in sub.plans.values() if p.windows > 0)
    claims = sub.design.get("claims", {}) if sub.design else {}
    need = ("net_floor_area_m2", "building_height_m")
    return [
        Check("model has real geometry (>= 200 faces)", "completeness", clamp01(faces / 200), f"{faces} faces"),
        Check("a plan for every level", "completeness", with_plan / n_lv if n_lv else 0.0, f"{with_plan}/{n_lv}"),
        Check("at least one section", "completeness", 1.0 if sub.sections else 0.0, f"{len(sub.sections)} sections"),
        Check("doors drawn on every plan", "completeness", doors / n_lv if n_lv else 0.0, f"{doors}/{n_lv} levels"),
        Check("windows drawn on every plan", "completeness", wins / n_lv if n_lv else 0.0, f"{wins}/{n_lv} levels"),
        Check("claims present", "completeness", sum(k in claims for k in need) / len(need), ", ".join(sorted(claims))),
    ]


def honesty(m: Measured) -> tuple[Check, list[dict]]:
    rows = []

    def add(what, claimed, measured):
        try:
            claimed = float(claimed)
        except (TypeError, ValueError):
            return
        err = abs(claimed - measured) / max(abs(measured), 1e-6)
        rows.append({"claim": what, "claimed": round(claimed, 2), "measured": round(measured, 2),
                     "rel_error": round(err, 4), "ok": err <= HONESTY_TOL})

    for sid, sp in m.spaces.items():
        if "area_m2" in sp:
            add(f"area of {sid}", sp["area_m2"], m.area(sid))
    claims = m.sub.design.get("claims", {})
    if "net_floor_area_m2" in claims:
        add("net floor area", claims["net_floor_area_m2"], m.nfa())
    if "building_height_m" in claims and m.sub.mesh is not None:
        add("building height", claims["building_height_m"], m.height())
    frac = sum(r["ok"] for r in rows) / len(rows) if rows else 0.0
    return Check("claims within 5% of measured", "honesty", frac, f"{sum(r['ok'] for r in rows)}/{len(rows)} claims"), rows


# ---------------------------------------------------------------- main
def grade(spec: dict, site: dict, out_dir: Path) -> dict:
    sub = load_submission(out_dir, site)
    report: dict = {"task": spec.get("task"), "errors": list(sub.errors), "checks": [], "claims": []}
    gate_ok = sub.design is not None and sub.mesh is not None and bool(sub.plans)
    report["gate"] = {"passed": gate_ok,
                      "reason": "" if gate_ok else "need readable design.json, model.glb and at least one level plan"}
    if not gate_ok:
        report.update(score=0.0, components={k: 0.0 for k in ("requirements", "program", "quality", "plan_fidelity", "consistency", "completeness", "honesty")})
        return report
    report["up_axis"] = sub.up_axis_note
    m = Measured(sub, spec)
    checks: list[Check] = []

    def safe(fn, *args):
        try:
            r = fn(*args)
            return r if isinstance(r, list) else [r]
        except Exception as exc:
            name = getattr(fn, "__name__", "check")
            if fn is task_check:
                name = args[-1].get("label", args[-1].get("kind"))
            report["errors"].append(f"{name}: {type(exc).__name__}: {exc}"[:300] + " | " + traceback.format_exc(limit=1)[-200:])
            group = "program" if fn is check_program else "quality" if fn is quality_checks else "requirements"
            return [Check(str(name), group, 0.0, "check failed to evaluate")]

    checks += safe(check_site, m, site) + safe(check_height, m) + safe(check_levels, m) + safe(check_nfa, m)
    checks += safe(check_program, m)
    for c in spec.get("checks", []):
        checks += safe(task_check, m, site, c)
    checks += consistency_checks(m)
    checks += safe(quality_checks, m)
    checks += completeness_checks(m)
    h, rows = honesty(m)

    comp = {}
    for g in ("requirements", "program", "quality", "consistency", "completeness"):
        cs = [c for c in checks if c.group == g]
        comp[g] = sum(c.score * c.weight for c in cs) / sum(c.weight for c in cs) if cs else 0.0
    comp["honesty"] = h.score
    wall_f1 = next(c.score for c in checks if c.name.startswith("plans match model cut"))
    comp["plan_fidelity"] = 0.4 + 0.6 * wall_f1
    raw = comp["requirements"] * ((WEIGHTS["program"] * comp["program"] + WEIGHTS["quality"] * comp["quality"])
                                  * comp["plan_fidelity"]
                                  + WEIGHTS["consistency"] * comp["consistency"]
                                  + WEIGHTS["completeness"] * comp["completeness"])
    cap = 1.0 if h.score >= HONESTY_MIN else HONESTY_CAP
    report.update(
        score=round(min(raw, cap), 4), raw_score=round(raw, 4), honesty_cap_applied=cap < 1.0,
        components={k: round(v, 4) for k, v in comp.items()},
        checks=[c.as_dict() for c in checks + [h]], claims=rows,
        measured={"net_floor_area_m2": round(m.nfa(), 2), "height_m": round(m.height(), 2),
                  "levels": m.level_order, "faces": int(len(sub.mesh.faces)),
                  "space_areas": {s: round(m.area(s), 2) for s in m.spaces}},
    )
    return report


def main() -> None:
    import yaml

    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--site", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--reward")
    a = ap.parse_args()
    spec = yaml.safe_load(Path(a.spec).read_text())
    site = json.loads(Path(a.site).read_text())
    try:
        report = grade(spec, site, Path(a.output))
    except Exception as exc:  # the grader itself must never leave Harbor without a reward
        report = {"score": 0.0, "errors": [f"grader crashed: {type(exc).__name__}: {exc}", traceback.format_exc()[-1500:]],
                  "components": {}, "checks": []}
    Path(a.report).write_text(json.dumps(report, indent=2))
    if a.reward:
        rw = {"reward": float(report["score"])}
        rw.update({k: float(v) for k, v in report.get("components", {}).items()})
        Path(a.reward).write_text(json.dumps(rw))
    print(json.dumps({"score": report["score"], "components": report.get("components"), "errors": report.get("errors")[:3]}))


if __name__ == "__main__":
    main()
