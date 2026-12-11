"""Drawings module of grader v4 (rule revision updated-metrics-2026-12-11): six measured Drawing metrics.

    checks = drawings.run(sub, site, spec)     # reads spec["drawings"] (optional overrides of DEFAULTS)

Drawing stays 10% of the total score; the six metrics below are weighted inside it, as the rule
specification (web2/evaluation-rules.json, "drawings") fixes them:

    Spatial information completeness  0.20    Cut and projection semantics  0.20
    Geometric fidelity                0.20    Architectural symbol correctness 0.15
    Cross-view consistency            0.15    Annotation and legibility     0.10

Declared convention, set before evaluation: the contract names no output scale, so drawings are read at
1:100 (spec drawings.scale). Tolerances follow from it: boundaries 0.05 m (0.5 mm on paper); wall
thickness full credit within 0.02 m, none at 0.10 m; opening widths and positions full within 0.05 m,
none at 0.25 m; text at least 1.8 mm on paper (ISO 3098's smallest height, 0.18 m in the model), full
credit at 2.5 mm. No plotted output is part of the deliverables, so everything is measured on the DXF
source files, never on the site's thumbnails.

The DXFs are read again here (model.load_plan keeps only geometry): every entity keeps its layer, its
effective line weight, line type and colour (BYLAYER and BYBLOCK resolved to the layer), whether it is a
fill (HATCH, SOLID), its arcs (ARC, polyline bulges, flattened arcs found by a circle fit) and, for text,
its content, height and an approximate box.

Elements are counted as assemblies: same-type elements of one level whose footprints touch (0.05 m)
form one door, stair or window, so a gate built from laths and stiles counts once.

1. Spatial information completeness. Per level: is the plan there and correctly identified (its A-WALL
   linework matches this level's model cut better than any other level's)? Then the required content,
   taken from the model, design.json and the brief together: walls and columns cut at +1.2 m (share of
   their cut outline, sampled every 0.1 m, with drawn linework within 0.10 m), openings (door and wall
   glazing assemblies crossing the storey's plan band), stairs (linework spanning the footprint) and
   fixed fixtures standing below the plan plane (linework inside the footprint). Room polygons, text and
   dimensions never count as geometry. Elements declared in design.json with no geometry, and a stair a
   multi-level house lacks altogether, count 0: an element missing from both model and drawing gets no
   credit. Level score = mean over groups with required items, halved when the plan is not the best
   match for its level; a level without a plan scores 0, a level with nothing required but declared
   spaces scores 0, a level with neither is not applicable.
2. Cut and projection semantics. Per plan the model gives three states: cut (walls and columns crossing
   the plan plane), beyond (elements of the storey entirely below the plane: fixtures, guards, lower
   flights, low walls) and overhead (above the plane but below the next floor: upper flights, beams,
   slab and roof edges). Each drawn entity takes the state of most of its points (within 0.10 m; cut
   first). Its style key is (line weight, line type, colour, fill). An entity expresses its state when
   its style key is used for at most 20% of the length of every other drawn state; cut is also expressed
   by a fill (poché) over at least half of the cut outline, and then the others are compared with the
   other non-cut states only. Score per plan = mean over the states the model has; a state not drawn
   scores 0, and with only one state drawn nothing can be told apart (0). Line weight is never read as
   "load-bearing"; colour pens, line types and fills are accepted conventions.
3. Geometric fidelity. Boundary F1 between A-WALL linework and the model wall and column cut at 0.05 m
   (missing and extra geometry both count); wall thickness as the separation of the drawn faces measured
   across each rectangular cut wall piece every 0.5 m (a face is the outermost of a run of parallel lines
   spaced at most 0.12 m, so layer lines inside the wall are ignored), and column and stub sizes by face
   rays along both axes, against the model; door and window widths and centres along the wall from
   A-DOOR / A-GLAZ / A-WIND linework. Weights F1 0.5, thickness and columns 0.2, openings 0.3,
   renormalised over the parts that apply. Non-rectangular wall pieces are disclosed as NOT_VERIFIED
   with the coverage of the pieces measured.
4. Architectural symbol correctness. Doors: a swing arc of radius within 25% of the leaf (the opening,
   or half of it for a pair) centred within 0.15 m of a jamb scores 1; door linework in the opening but
   no matching swing 0.5 (a slider looks like that); nothing 0. Glazing: share of the opening covered by
   drawn lines parallel to the wall. Stairs: drawn treads (parallel segments at least 0.4 of the stair
   width inside its footprint) against the model's treads, 70%, and a direction arrow or UP/DN text,
   30%. Ramps: linework 50% and an arrow or slope text 50%. Guards: share of their length drawn. Mean
   over the symbol classes the model has. A named layer alone never scores.
5. Cross-view consistency. Room identities (design.json spaces drawn as labelled polygons that sit on
   the model's storey), floors at the level elevations under the spaces, sections located (each section
   is matched to the vertical model cut it best fits: planes x = const and y = const every 0.25 m, both
   directions, horizontal offset aligned; a cut location written in the file name, e.g. "_x76.5", is
   the declared one and is the plane scored; otherwise "inferred by best fit, not declared"). Each
   section scores 0.5 x its cut F1 + 0.5 x its elevations at the located cut: horizontal drawn lines at
   each level elevation, at the roof top and at the foundations, and a ground line following the
   terrain's slope (NOT_VERIFIED where the terrain grid does not reach the cut). Plus design.json <->
   model.glb agreement. Fewer than two sections count the missing ones as 0. Mean of the four parts.
6. Annotation and legibility. Required annotations: room labels (the space id inside its polygon),
   dimensions (DIMENSION entities, or linework with numeric text on a DIM layer), level marks (a signed
   elevation such as +3.35, or EL / FFL with a number, matching the level within 0.02 m, in its plan or
   in a section), a scale (1:n, the word, or a scale bar) on every drawing, section references (the
   section's tag written in a plan). Legibility: share of texts not overlapping another, share not
   crossed by wall linework, and text height (0 below 1.8 mm, 0.5 at 1.8 mm, 1 from 2.5 mm). Score =
   0.6 x annotations + 0.4 x legibility. Measured on the DXF source; plotted output is NOT_VERIFIED.
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .model import CUT_HEIGHT, DXF_UNITS, Check, clamp01, ramp_score, sample_polygon, sample_polylines

GROUP = "drawings"
SOURCE = "contract"
NAMES = ("Spatial information completeness", "Cut and projection semantics", "Geometric fidelity",
         "Architectural symbol correctness", "Cross-view consistency", "Annotation and legibility")

DEFAULTS: dict = {
    "scale": 100,                      # declared output scale 1:n (the contract specifies none)
    "weights": {"Spatial information completeness": 0.20, "Cut and projection semantics": 0.20,
                "Geometric fidelity": 0.20, "Architectural symbol correctness": 0.15,
                "Cross-view consistency": 0.15, "Annotation and legibility": 0.10},
    "coverage_tol_m": 0.10,            # completeness: drawn linework near the model's outline
    "classify_tol_m": 0.10,            # semantics: a drawn point takes the state of model geometry this close
    "boundary_tol_m": 0.05,            # fidelity: boundary precision / recall
    "thickness_good_m": 0.02, "thickness_bad_m": 0.10,
    "opening_good_m": 0.05, "opening_bad_m": 0.25,
    "style_share_max": 0.20,           # a style key used for more than this share of another state's length is shared
    "poche_share": 0.50,               # fill over this share of the cut outline expresses "cut"
    "swing_radius_tol": 0.25, "swing_centre_tol_m": 0.15,
    "section_step_m": 0.25, "section_tol_m": 0.10, "level_tol_m": 0.05,
    "text_min_mm": 1.8, "text_full_mm": 2.5,
    "annotation_share": 0.6,
}

CUT_TYPES = {"wall", "column"}
BEYOND_TYPES = {"stair", "ramp", "fixture", "guard", "wall", "column", "other", "beam"}
OVERHEAD_TYPES = {"stair", "ramp", "beam", "slab", "roof", "other"}
NOT_GEOMETRY = ("A-ROOM", "A-AREA")
DIM_RX = re.compile(r"DIM", re.I)
ARROW_TEXT = re.compile(r"\b(UP|DN|DOWN|NAIK|TURUN|MONTE|MONTEE|MONTÉE|DESCEND|DESCENTE|UPSTAIRS)\b", re.I)
SLOPE_TEXT = re.compile(r"(\d+(\.\d+)?\s*%|1\s*:\s*\d+|\bRAMP\b|\bUP\b|\bDN\b)", re.I)
SCALE_TEXT = re.compile(r"(\b1\s*:\s*\d{1,4}\b|\bSCALE\b|\bÉCHELLE\b|\bECHELLE\b|\bSKALA\b)", re.I)
SCALE_BAR = re.compile(r"^\s*\d+(\.\d+)?\s*m\s*$", re.I)
LEVEL_WORD = re.compile(r"\b(EL|ELEV|FFL|SFL|LEVEL|LVL|NIV|NIVEAU|PEIL|TOS|TOC)\b\.?", re.I)
SIGNED_NUM = re.compile(r"(?:^|[\s(])([+±\-−])\s?(\d+[.,]\d{2,3})\b")
ANY_NUM = re.compile(r"[+±\-−]?\s?\d+[.,]\d{2,3}")
NUMERIC = re.compile(r"^\s*[\d.,]+\s*(m|mm|cm)?\s*$", re.I)
DECLARED_CUT = re.compile(r"(?:^|[_\-\s@=])([xy])\s*=?\s*(-?\d+(?:[.,]\d+)?)(?=$|[_\-\s])", re.I)


# ================================================================ reading DXF with styles
@dataclass
class Ent:
    kind: str
    layer: str
    style: tuple = ()                       # (line weight, line type, colour, filled)
    pls: list = field(default_factory=list)  # Nx2 polylines (m)
    fills: list = field(default_factory=list)  # shapely polygons of HATCH / SOLID fills
    arcs: list = field(default_factory=list)   # (cx, cy, r, sweep_deg)
    text: str | None = None
    height: float = 0.0
    box: object = None                       # shapely polygon of the text
    dim: bool = False

    @property
    def geometry(self) -> bool:
        return self.text is None and not self.dim and not self.layer.startswith(NOT_GEOMETRY)

    @property
    def length(self) -> float:
        return float(sum(np.linalg.norm(np.diff(p, axis=0), axis=1).sum() for p in self.pls))


def _read_doc(path: Path):
    import ezdxf
    from ezdxf import recover

    try:
        doc = ezdxf.readfile(path)
    except Exception:
        doc, _ = recover.readfile(path)
    return doc, DXF_UNITS.get(int(doc.header.get("$INSUNITS", 0) or 0), 1.0)


def _layer_attrs(doc) -> dict:
    out = {}
    for l in doc.layers:
        try:
            tc = l.dxf.get("true_color", None)
        except Exception:
            tc = None
        out[l.dxf.name.upper()] = (int(l.dxf.get("lineweight", -3)), str(l.dxf.get("linetype", "CONTINUOUS")).upper(),
                                   ("rgb", int(tc)) if tc is not None else ("aci", abs(int(l.dxf.get("color", 7)))))
    return out


def _style(e, layers: dict, filled: bool) -> tuple:
    L = e.dxf.get("layer", "0").upper()
    llw, llt, lcol = layers.get(L, (-3, "CONTINUOUS", ("aci", 7)))
    lw = int(e.dxf.get("lineweight", -1))
    lw = llw if lw in (-1, -2) else lw
    lt = str(e.dxf.get("linetype", "BYLAYER")).upper()
    lt = llt if lt in ("BYLAYER", "BYBLOCK") else lt
    lt = "CONTINUOUS" if lt in ("", "CONTINUOUS", "SOLID") else lt
    tc = e.dxf.get("true_color", None) if e.dxf.hasattr("true_color") else None
    if tc is not None:
        col = ("rgb", int(tc))
    else:
        c = int(e.dxf.get("color", 256))
        col = lcol if c in (0, 256) else ("aci", abs(c))
    return (lw, lt, col, bool(filled))


def _circle_fit(P):
    """Algebraic circle fit: (cx, cy, r, rms residual)."""
    A = np.column_stack([P[:, 0], P[:, 1], np.ones(len(P))])
    b = (P ** 2).sum(1)
    try:
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    except Exception:
        return None
    cx, cy = sol[0] / 2, sol[1] / 2
    r2 = sol[2] + cx * cx + cy * cy
    if r2 <= 0:
        return None
    r = math.sqrt(r2)
    res = np.sqrt(((np.hypot(P[:, 0] - cx, P[:, 1] - cy) - r) ** 2).mean())
    return cx, cy, r, res


def _sweep(P, cx, cy) -> float:
    a = np.unwrap(np.arctan2(P[:, 1] - cy, P[:, 0] - cx))
    return float(np.degrees(abs(a[-1] - a[0])))


def _flat_arcs(P) -> list:
    """Arcs drawn as many short segments (a door swing flattened into a polyline, possibly with the leaf)."""
    if len(P) < 5:
        return []
    best = None
    for i0, i1 in ((0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (0, 2), (2, 1), (1, 2)):
        Q = P[i0:len(P) - i1]
        if len(Q) < 4:
            continue
        f = _circle_fit(Q)
        if f is None:
            continue
        cx, cy, r, res = f
        if not (0.25 <= r <= 2.6) or res > 0.01 + 0.02 * r:
            continue
        sw = _sweep(Q, cx, cy)
        if sw < 30 or sw > 200:
            continue
        if best is None or len(Q) > best[0]:
            best = (len(Q), (cx, cy, r, sw))
    return [best[1]] if best else []


def _text_box(e, s: float):
    from shapely import affinity
    from shapely.geometry import box as sbox

    kind = e.dxftype()
    if kind == "TEXT":
        txt = str(e.dxf.text or "")
        h = float(e.dxf.get("height", 0.0) or 0.0) * s
        w = 0.6 * h * len(txt)
        ha, va = int(e.dxf.get("halign", 0)), int(e.dxf.get("valign", 0))
        p = e.dxf.align_point if (ha or va) and e.dxf.hasattr("align_point") else e.dxf.insert
        dx = {1: -w / 2, 2: -w, 4: -w / 2}.get(ha, 0.0)
        dy = {2: -h / 2, 3: -h}.get(va, 0.0)
        rot = float(e.dxf.get("rotation", 0.0) or 0.0)
        lines_h = h
    else:  # MTEXT
        try:
            txt = e.plain_text()
        except Exception:
            txt = str(e.text or "")
        h = float(e.dxf.get("char_height", 0.0) or 0.0) * s
        lines = [ln for ln in str(txt).split("\n")] or [""]
        w = 0.6 * h * max(len(ln) for ln in lines)
        lines_h = h * (1.5 * len(lines) - 0.5)
        ap = int(e.dxf.get("attachment_point", 1) or 1)
        col, row = (ap - 1) % 3, (ap - 1) // 3
        dx = -col * w / 2
        dy = -lines_h if row == 0 else (-lines_h / 2 if row == 1 else 0.0)
        p = e.dxf.insert
        rot = float(e.dxf.get("rotation", 0.0) or 0.0)
        if e.dxf.hasattr("text_direction"):
            v = e.dxf.text_direction
            if abs(v[0]) + abs(v[1]) > 1e-9:
                rot = math.degrees(math.atan2(v[1], v[0]))
    x, y = float(p[0]) * s, float(p[1]) * s
    if h <= 0 or w <= 0:
        return str(txt).strip(), h, None
    b = sbox(x + dx, y + dy, x + dx + w, y + dy + lines_h)
    if rot:
        b = affinity.rotate(b, rot, origin=(x, y))
    return str(txt).strip(), h, b


def _ent(e, layers, s, out: list, depth: int = 0) -> None:
    from ezdxf import path as ezpath
    from shapely.geometry import Polygon

    kind = e.dxftype()
    layer = e.dxf.get("layer", "0").upper()
    if kind == "INSERT":
        if depth < 4:
            try:
                for v in e.virtual_entities():
                    _ent(v, layers, s, out, depth + 1)
            except Exception:
                pass
        return
    if kind in ("TEXT", "MTEXT"):
        txt, h, b = _text_box(e, s)
        if txt:
            out.append(Ent(kind, layer, _style(e, layers, False), text=txt, height=h, box=b))
        return
    if kind in ("ATTRIB", "ATTDEF", "POINT", "VIEWPORT", "IMAGE", "WIPEOUT"):
        return
    if kind == "DIMENSION":
        out.append(Ent(kind, layer, _style(e, layers, False), dim=True))
        return
    ent = Ent(kind, layer, _style(e, layers, kind in ("HATCH", "SOLID", "TRACE")))
    try:
        if kind == "HATCH":
            for p in ezpath.from_hatch(e):
                P = np.array([(v.x, v.y) for v in p.flattening(0.02)], dtype=float) * s
                if len(P) >= 3:
                    poly = Polygon(P)
                    poly = poly if poly.is_valid else poly.buffer(0)
                    if not poly.is_empty:
                        ent.fills.append(poly)
                    ent.pls.append(np.vstack([P, P[:1]]))
        elif kind in ("SOLID", "TRACE"):
            v = [e.dxf.get(f"vtx{i}") for i in range(4)]
            P = np.array([(q[0], q[1]) for q in (v[0], v[1], v[3], v[2]) if q is not None], dtype=float) * s
            if len(P) >= 3:
                poly = Polygon(P)
                poly = poly if poly.is_valid else poly.buffer(0)
                if not poly.is_empty:
                    ent.fills.append(poly)
                ent.pls.append(np.vstack([P, P[:1]]))
        else:
            p = ezpath.make_path(e)
            P = np.array([(v.x, v.y) for v in p.flattening(0.02)], dtype=float) * s
            if len(P) >= 2:
                ent.pls.append(P)
            if kind == "ARC":
                c = e.dxf.center
                a0, a1 = float(e.dxf.start_angle), float(e.dxf.end_angle)
                ent.arcs.append((c[0] * s, c[1] * s, float(e.dxf.radius) * s, (a1 - a0) % 360 or 360))
            elif kind == "LWPOLYLINE":
                from ezdxf.math import bulge_to_arc

                pts = list(e.get_points("xyb"))
                n = len(pts)
                segs = [(pts[i], pts[(i + 1) % n]) for i in range(n if e.closed else n - 1)]
                had = False
                for (x0, y0, b), (x1, y1, _) in segs:
                    if abs(b) > 1e-6:
                        c, sa, ea, r = bulge_to_arc((x0, y0), (x1, y1), b)
                        ent.arcs.append((c[0] * s, c[1] * s, r * s, math.degrees(abs(4 * math.atan(b)))))
                        had = True
                if not had:
                    ent.arcs += _flat_arcs(np.array([(q[0], q[1]) for q in pts], dtype=float) * s)
            elif kind in ("POLYLINE", "SPLINE") and len(P) >= 5:
                ent.arcs += _flat_arcs(P)
    except Exception:
        return
    if ent.pls or ent.fills:
        out.append(ent)


def read_drawing(path: Path) -> list:
    doc, s = _read_doc(path)
    layers = _layer_attrs(doc)
    out: list = []
    for e in doc.modelspace():
        _ent(e, layers, s, out)
    return out


# ================================================================ model helpers
def _footprint(mesh):
    """Plan footprint of a mesh: union of its non-vertical triangles projected to z = 0."""
    from shapely import union_all
    from shapely.geometry import MultiPoint, Polygon

    try:
        if len(mesh.faces) > 20000:
            return MultiPoint(mesh.vertices[:, :2]).convex_hull
        n = mesh.face_normals
        keep = np.abs(n[:, 2]) > 1e-3
        tri = mesh.triangles[keep][:, :, :2]
        polys = [Polygon(t) for t in tri if abs(np.cross(t[1] - t[0], t[2] - t[0])) > 1e-9]
        if not polys:
            return MultiPoint(mesh.vertices[:, :2]).convex_hull
        u = union_all(polys)
        return u.buffer(0.001).buffer(-0.001) if not u.is_empty else MultiPoint(mesh.vertices[:, :2]).convex_hull
    except Exception:
        return MultiPoint(mesh.vertices[:, :2]).convex_hull


def _outline_pts(poly, step=0.1) -> np.ndarray:
    if poly is None or poly.is_empty:
        return np.zeros((0, 2))
    geoms = getattr(poly, "geoms", [poly])
    pls = []
    for g in geoms:
        if g.geom_type != "Polygon":
            continue
        pls.append(np.asarray(g.exterior.coords)[:, :2])
        pls += [np.asarray(r.coords)[:, :2] for r in g.interiors]
    return sample_polylines(pls, step)


def _section_pls(mesh, origin, normal) -> list:
    try:
        sec = mesh.section(plane_origin=origin, plane_normal=normal)
    except Exception:
        sec = None
    if sec is None:
        return []
    return [np.asarray(d) for d in sec.discrete]


def _rect(poly):
    """(centre, unit long axis, long side, short side) of a polygon's minimum rotated rectangle."""
    r = poly.minimum_rotated_rectangle
    c = np.asarray(r.exterior.coords)[:4] if r.geom_type == "Polygon" else None
    if c is None or len(c) < 4:
        b = poly.bounds
        c = np.array([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]])
    e1, e2 = c[1] - c[0], c[2] - c[1]
    l1, l2 = np.linalg.norm(e1), np.linalg.norm(e2)
    u = e1 / l1 if l1 >= l2 and l1 > 0 else (e2 / l2 if l2 > 0 else np.array([1.0, 0.0]))
    return c.mean(0), u, max(l1, l2), min(l1, l2)


def _kd(P):
    from scipy.spatial import cKDTree

    return cKDTree(P) if len(P) else None


def _near(A, tree, tol) -> np.ndarray:
    if tree is None or len(A) == 0:
        return np.zeros(len(A), bool)
    d, _ = tree.query(A, distance_upper_bound=tol + 1e-9)
    return np.isfinite(d)


def _f1(A, B, tol):
    """(F1, recall of A in B, precision of B against A)."""
    if len(A) == 0 or len(B) == 0:
        return 0.0, 0.0, 0.0
    rec = float(_near(A, _kd(B), tol).mean())
    prec = float(_near(B, _kd(A), tol).mean())
    return (2 * rec * prec / (rec + prec) if rec + prec else 0.0), rec, prec


def _segments(pls) -> np.ndarray:
    segs = [np.column_stack([p[:-1], p[1:]]) for p in pls if len(p) >= 2]
    return np.vstack(segs) if segs else np.zeros((0, 4))


def _face_dist(p, v, segs, max_d) -> float | None:
    """Distance from p along v to a wall's drawn face: among lines roughly parallel to the wall (within 20
    degrees of perpendicular to v) beyond 0.02 m, the outermost of a run spaced at most 0.12 m apart (layer
    lines drawn inside a wall belong to it; a separate parallel line further out does not)."""
    if len(segs) == 0:
        return None
    a, b = segs[:, :2], segs[:, 2:]
    e = b - a
    ln = np.linalg.norm(e, axis=1)
    par = np.abs(e @ v) <= np.sin(np.radians(20)) * np.maximum(ln, 1e-12)
    den = v[0] * e[:, 1] - v[1] * e[:, 0]
    ok = (np.abs(den) > 1e-12) & par
    w = a - p
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (w[:, 0] * e[:, 1] - w[:, 1] * e[:, 0]) / den
        u = (w[:, 0] * v[1] - w[:, 1] * v[0]) / den
    hit = ok & (t > 0.02) & (t <= max_d) & (u >= -1e-9) & (u <= 1 + 1e-9)
    if not hit.any():
        return None
    ts = np.sort(t[hit])
    out = ts[0]
    for x in ts[1:]:
        if x - out > 0.12:
            break
        out = x
    return float(out)


def _fmt(x) -> str:
    return "n/a" if x is None else f"{x:.0%}"


# ================================================================ context
@dataclass
class Group:
    """An assembly: elements of one type on one level whose footprints touch (a gate of laths and stiles, a
    window of panes, a stair of separate treads, a balustrade of posts). Symbols are checked per assembly."""
    id: str
    type: str
    members: list
    fp: object
    zr: tuple

    @property
    def mesh(self):
        import trimesh

        return trimesh.util.concatenate([e.mesh for e in self.members])


class _Ctx:
    def __init__(self, sub, site, spec):
        cfg = dict(DEFAULTS)
        over = (spec or {}).get("drawings") or {}
        if isinstance(over, dict):
            cfg.update({k: v for k, v in over.items() if k != "weights"})
            cfg["weights"] = dict(DEFAULTS["weights"], **(over.get("weights") or {}))
        self.cfg, self.sub, self.site = cfg, sub, site
        self.order = list(sub.level_order)
        self.elev = {l: sub.elevation(l) for l in self.order}
        self.plans: dict = {}
        self.plan_errors: list = []
        plan_dir = Path(sub.out_dir) / "plans"
        files = {p.stem.lower(): p for p in plan_dir.glob("*.dxf")} if plan_dir.is_dir() else {}
        for l in self.order:
            f = files.get(l.lower())
            if f is None:
                continue
            try:
                self.plans[l] = read_drawing(f)
            except Exception as exc:
                self.plan_errors.append(f"{f.name}: {type(exc).__name__}")
        self.sections: list = []
        sec_dir = Path(sub.out_dir) / "sections"
        for f in sorted(sec_dir.glob("*.dxf")) if sec_dir.is_dir() else []:
            try:
                self.sections.append((f.stem, read_drawing(f)))
            except Exception:
                self.sections.append((f.stem, []))
        self.els = [e for e in sub.elements.values() if len(e.mesh.faces) and e.type != "site"]
        self._fp: dict = {}
        self._lev: dict = {}
        self._cut: dict = {}
        self._geo: dict = {}

    # ---- levels
    def top(self, l) -> float:
        i = self.order.index(l)
        if i + 1 < len(self.order):
            return self.elev[self.order[i + 1]]
        lv = self.sub.levels.get(l, {})
        try:
            return self.elev[l] + float(lv.get("floor_to_floor") or 3.0)
        except (TypeError, ValueError):
            return self.elev[l] + 3.0

    def cutz(self, l) -> float:
        return self.elev[l] + CUT_HEIGHT

    def level_of(self, e) -> str | None:
        if e.id in self._lev:
            return self._lev[e.id]
        lv = e.meta.get("level") if isinstance(e.meta, dict) else None
        out = None
        if lv is not None and str(lv) in self.sub.levels:
            out = str(lv)
        elif self.order:
            z0 = float(e.mesh.bounds[0][2])
            out = self.order[0]
            for l in self.order:
                if self.elev[l] <= z0 + 0.3:
                    out = l
        self._lev[e.id] = out
        return out

    def fp(self, e):
        if e.id not in self._fp:
            self._fp[e.id] = _footprint(e.mesh)
        return self._fp[e.id]

    def zr(self, e):
        b = e.mesh.bounds
        return float(b[0][2]), float(b[1][2])

    def cut_pieces(self, e, z) -> list:
        """Closed cut loops of one element at height z, as shapely polygons (+ the raw polylines)."""
        key = (e.id, round(z, 3))
        if key not in self._cut:
            from shapely.geometry import Polygon

            pls = [d[:, :2] for d in _section_pls(e.mesh, [0, 0, z], [0, 0, 1])]
            polys = []
            for p in pls:
                if len(p) >= 4 and np.allclose(p[0], p[-1], atol=1e-6):
                    q = Polygon(p)
                    q = q if q.is_valid else q.buffer(0)
                    if not q.is_empty and q.area > 1e-4:
                        polys += list(getattr(q, "geoms", [q]))
            self._cut[key] = (pls, polys)
        return self._cut[key]

    def walls_cut(self, l, types=CUT_TYPES):
        """Elements of `types` crossing the plan plane of level l."""
        z = self.cutz(l)
        return [e for e in self.els if e.type in types and self.zr(e)[0] <= z <= self.zr(e)[1]]

    def model_cut_pts(self, l, step=0.1, types=CUT_TYPES) -> np.ndarray:
        z = self.cutz(l)
        pls = []
        for e in self.walls_cut(l, types):
            pls += self.cut_pieces(e, z)[0]
        return sample_polylines(pls, step)

    # ---- drawn geometry of a plan
    def geo(self, l, step=0.1, walls_only=False, exclude_walls=False, layers=None):
        key = (l, step, walls_only, exclude_walls, layers)
        if key in self._geo:
            return self._geo[key]
        pls, idx = [], []
        for i, en in enumerate(self.plans.get(l, [])):
            if not en.geometry:
                continue
            w = en.layer.startswith("A-WALL")
            if walls_only and not w or exclude_walls and w:
                continue
            if layers and not en.layer.startswith(layers):
                continue
            pls += en.pls
            idx += [i] * len(en.pls)
        P = sample_polylines(pls, step)
        self._geo[key] = P
        return P

    def storey_elements(self, l, types) -> list:
        return [e for e in self.els if e.type in types and self.level_of(e) == l]

    def groups(self, typ: str, l: str) -> list:
        key = ("grp", typ, l)
        if key in self._geo:
            return self._geo[key]
        from shapely import STRtree, union_all

        els = self.storey_elements(l, {typ})
        fps = [self.fp(e) for e in els]
        parent = list(range(len(els)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        if els:
            buf = [f.buffer(0.05) for f in fps]
            tree = STRtree(buf)
            for i, f in enumerate(buf):
                for j in tree.query(f, predicate="intersects"):
                    a, b = find(i), find(int(j))
                    if a != b:
                        parent[a] = b
        comp: dict = {}
        for i in range(len(els)):
            comp.setdefault(find(i), []).append(i)
        out = []
        for idx in comp.values():
            mem = [els[i] for i in idx]
            zs = [self.zr(e) for e in mem]
            out.append(Group(mem[0].id + (f" (+{len(mem) - 1})" if len(mem) > 1 else ""), typ, mem,
                             union_all([fps[i] for i in idx]), (min(z[0] for z in zs), max(z[1] for z in zs))))
        self._geo[key] = out
        return out


def _wrap(name, fn, ctx, cfg):
    w = float(cfg["weights"].get(name, 0.0))
    try:
        score, detail = fn(ctx)
    except Exception as exc:
        score, detail = 0.0, f"check failed: {type(exc).__name__}: {exc}"
    return Check(name, GROUP, clamp01(score), detail, weight=w, source=SOURCE, severity="drawings")


def _declared(ctx) -> str:
    c = ctx.cfg
    return f"read at the declared 1:{int(c['scale'])} (the contract names no scale)"


# ================================================================ 1. spatial information completeness
def m_completeness(ctx: _Ctx):
    c = ctx.cfg
    tol = float(c["coverage_tol_m"])
    sub = ctx.sub
    if not ctx.order:
        return 0.0, "no levels in design.json: nothing to verify"
    has_stair = any(e.type in ("stair", "ramp") for e in ctx.els)
    declared_no_mesh = {}
    for d in (sub.design or {}).get("elements") or []:
        if isinstance(d, dict) and d.get("id") is not None and str(d["id"]) not in sub.elements:
            t = str(d.get("type", "")).lower()
            if t in ("wall", "column", "door", "glazing", "stair", "fixture"):
                declared_no_mesh.setdefault(str(d.get("level")), []).append((str(d["id"]), t))
    wall_cuts = {l: ctx.model_cut_pts(l, 0.1) for l in ctx.order}
    scores, notes = [], []
    for li, l in enumerate(ctx.order):
        if l not in ctx.plans:
            scores.append(0.0)
            notes.append(f"{l}: no plan (0)")
            continue
        G = ctx.geo(l)                                   # all drawn geometry except rooms, text, dimensions
        W = ctx.geo(l, walls_only=True)
        tree = _kd(G)
        # identified: this plan's walls match this level's cut best
        mine = W if len(W) else G
        f1s = {k: _f1(wall_cuts[k], mine, tol)[0] for k in ctx.order if len(wall_cuts[k])}
        ident = len(ctx.order) == 1 or not f1s or f1s.get(l, 0.0) >= max(f1s.values()) - 1e-9
        groups = {}
        cut = wall_cuts[l]
        miss_w = [i for i, t in declared_no_mesh.get(l, []) if t in ("wall", "column")]
        if len(cut) or miss_w:
            cov = float(_near(cut, tree, tol).mean()) if len(cut) else 0.0
            n_mesh = len(ctx.walls_cut(l))
            groups["walls/columns"] = cov * (n_mesh / (n_mesh + len(miss_w)) if n_mesh + len(miss_w) else 0.0)
        G_nw = ctx.geo(l, exclude_walls=True)
        tree_nw = _kd(G_nw)
        z0, zc = ctx.elev[l], ctx.cutz(l)

        def inside(g, buf=tol, need=2):
            from shapely import contains_xy

            if len(G_nw) == 0:
                return False
            poly = g.fp.buffer(buf)
            bx = poly.bounds
            m = (G_nw[:, 0] >= bx[0]) & (G_nw[:, 0] <= bx[2]) & (G_nw[:, 1] >= bx[1]) & (G_nw[:, 1] <= bx[3])
            return int(contains_xy(poly, G_nw[m, 0], G_nw[m, 1]).sum()) >= need

        ops = [g for t in ("door", "glazing") for g in ctx.groups(t, l)
               if g.zr[0] < zc + 1.0 and g.zr[1] > z0 + 0.05 and g.zr[1] - g.zr[0] > 0.3]
        miss_o = [i for i, t in declared_no_mesh.get(l, []) if t in ("door", "glazing")]
        if ops or miss_o:
            groups["openings"] = sum(inside(e) for e in ops) / (len(ops) + len(miss_o))
        st = ctx.groups("stair", l)
        miss_s = [i for i, t in declared_no_mesh.get(l, []) if t == "stair"]
        need_stair = len(ctx.order) > 1 and not has_stair and li == 0
        if st or miss_s or need_stair:
            vals = []
            for e in st:
                P = sample_polygon(e.fp, 0.25)
                spanned = float(_near(P, tree_nw, 0.35).mean()) if len(P) else 0.0
                vals.append(0.0 if not inside(e, 0.05) else min(1.0, spanned / 0.5))
            vals += [0.0] * (len(miss_s) + int(need_stair))
            groups["stairs"] = float(np.mean(vals))
        fx = [g for g in ctx.groups("fixture", l) if g.zr[0] < zc]      # ceiling-mounted items are not plan content
        miss_f = [i for i, t in declared_no_mesh.get(l, []) if t == "fixture"]
        if fx or miss_f:
            groups["fixtures"] = sum(inside(e) for e in fx) / (len(fx) + len(miss_f))
        if not groups:
            if sub.spaces_of(level=l):
                scores.append(0.0)
                notes.append(f"{l}: rooms declared but no walls, openings, stairs or fixtures in model or drawing (0)")
            else:
                notes.append(f"{l}: nothing to draw on this level: not applicable")
            continue
        s = float(np.mean(list(groups.values()))) * (1.0 if ident else 0.5)
        scores.append(s)
        notes.append(f"{l}{'' if ident else ' (plan matches another level better: x0.5)'}: "
                     + ", ".join(f"{k} {v:.0%}" for k, v in groups.items())
                     + (" (stair missing from model and drawing)" if need_stair else ""))
    d = (f"per level, required content covered by drawn linework within {tol:g} m (rooms, text, dimensions "
         f"excluded): " + "; ".join(notes))
    if not scores:
        return 0.0, "no level has anything to draw (missing content scores 0); " + d
    return float(np.mean(scores)), d


# ================================================================ 2. cut and projection semantics
def _state_pts(ctx, l):
    """Model outline points of the three states at level l: cut, beyond, overhead."""
    z0, zc, z1 = ctx.elev[l], ctx.cutz(l), ctx.top(l)
    cut = ctx.model_cut_pts(l, 0.1)
    beyond, over = [], []
    for e in ctx.els:
        a, b = ctx.zr(e)
        if e.type in ("stair", "ramp") and a < zc < b and a < z1 and b > z0 - 0.1:
            try:
                lo = e.mesh.slice_plane([0, 0, zc], [0, 0, -1])
                hi = e.mesh.slice_plane([0, 0, zc], [0, 0, 1])
                if lo is not None and len(lo.faces):
                    beyond.append(_outline_pts(_footprint(lo)))
                if hi is not None and len(hi.faces) and float(hi.bounds[0][2]) < z1 + 0.5:
                    over.append(_outline_pts(_footprint(hi)))
            except Exception:
                pass
            continue
        if e.type in BEYOND_TYPES and b < zc and b > z0 - 0.1:
            beyond.append(_outline_pts(ctx.fp(e)))
        elif e.type in OVERHEAD_TYPES and a > zc and a < z1 + 0.5:
            over.append(_outline_pts(ctx.fp(e)))
    def st(L):
        return np.vstack(L) if L else np.zeros((0, 2))

    return {"cut": cut, "beyond": st(beyond), "overhead": st(over)}


def m_semantics(ctx: _Ctx):
    from shapely import union_all

    c = ctx.cfg
    tol, share_max = float(c["classify_tol_m"]), float(c["style_share_max"])
    if not ctx.order:
        return 0.0, "no levels in design.json: nothing to verify"
    scores, notes = [], []
    for l in ctx.order:
        S = _state_pts(ctx, l)
        required = [k for k in ("cut", "beyond", "overhead") if len(S[k]) >= 5]
        if l not in ctx.plans:
            scores.append(0.0)
            notes.append(f"{l}: no plan (0)")
            continue
        if len(required) < 2:
            notes.append(f"{l}: the model has only {', '.join(required) or 'no'} geometry here: not applicable")
            continue
        trees = {k: _kd(S[k]) for k in required}
        length = {k: {} for k in required}       # state -> style key -> drawn length
        fills = []
        for en in ctx.plans[l]:
            if not en.geometry:
                continue
            if en.fills:
                fills += en.fills
            P = sample_polylines(en.pls, 0.1)
            if len(P) == 0:
                continue
            lab = np.full(len(P), "", dtype=object)
            dists = {}
            for k in required:
                d, _ = trees[k].query(P, distance_upper_bound=tol + 1e-9)
                dists[k] = d
            if "cut" in dists:
                lab[np.isfinite(dists["cut"])] = "cut"
            rest = [k for k in required if k != "cut"]
            for i in np.where(lab == "")[0]:
                best = min(rest, key=lambda k: dists[k][i]) if rest else None
                if best is not None and np.isfinite(dists[best][i]):
                    lab[i] = best
            labs, cnt = np.unique(lab[lab != ""], return_counts=True)
            if not len(labs) or cnt.max() < 0.5 * len(P):
                continue
            k = labs[cnt.argmax()]
            L = en.length or 0.1 * len(P)
            length[k][en.style] = length[k].get(en.style, 0.0) + L
        drawn = [k for k in required if sum(length[k].values()) > 0]
        poche = 0.0
        if fills and len(S["cut"]):
            from shapely import contains_xy

            U = union_all(fills).buffer(0.05)
            poche = float(contains_xy(U, S["cut"][:, 0], S["cut"][:, 1]).mean())
        per = {}
        for k in required:
            tot = sum(length[k].values())
            if tot <= 0 or len(drawn) < 2:
                per[k] = 0.0
                continue
            if k == "cut" and poche >= c["poche_share"]:
                per[k] = 1.0
                continue
            others = [o for o in drawn if o != k and not (o == "cut" and poche >= c["poche_share"])]
            if not others:
                per[k] = 1.0
                continue
            ok = 0.0
            for key, ln in length[k].items():
                if all(length[o].get(key, 0.0) / max(sum(length[o].values()), 1e-9) <= share_max for o in others):
                    ok += ln
            per[k] = ok / tot
        s = float(np.mean([per[k] for k in required]))
        scores.append(s)
        notes.append(f"{l}: " + ", ".join(f"{k} {per[k]:.0%}" for k in required)
                     + (f" (fill over {poche:.0%} of the cut)" if poche else "")
                     + ("" if len(drawn) >= 2 else " (one state drawn: nothing told apart)"))
    if not scores:
        return 0.0, "no level of the model has both cut and projected geometry (missing content scores 0); " + "; ".join(notes)
    d = ("states from the model (cut at +1.2 m, beyond below it, overhead above it); an entity expresses its "
         f"state when its line weight/type/colour/fill is used for at most {share_max:.0%} of every other drawn "
         "state; " + "; ".join(notes))
    return float(np.mean(scores)), d


# ================================================================ 3. geometric fidelity
def _thickness_scores(ctx, l, segs):
    c = ctx.cfg
    g, b = float(c["thickness_good_m"]), float(c["thickness_bad_m"])
    z = ctx.cutz(l)
    wall_s, col_s, skipped = [], [], 0
    for e in ctx.walls_cut(l):
        for poly in ctx.cut_pieces(e, z)[1]:
            ctr, u, L, t = _rect(poly)
            if t <= 0.02 or poly.area < 0.85 * L * t:
                skipped += 1
                continue
            n = np.array([-u[1], u[0]])
            if e.type == "column" or L < 2.5 * t:
                # columns (and stubby piers): drawn faces found by rays from the centre along both axes
                d = [_face_dist(ctr, v, segs, half + 0.3) for v, half in ((u, L / 2), (-u, L / 2), (n, t / 2), (-n, t / 2))]
                if any(x is None for x in d):
                    col_s.append(0.0)
                    continue
                err = max(abs(d[0] + d[1] - L), abs(d[2] + d[3] - t))
                col_s.append(ramp_score(err, g, b))
                continue
            proj = np.array([np.dot(np.asarray(q) - ctr, u) for q in np.asarray(poly.exterior.coords)])
            lo, hi = proj.min() + 0.15, proj.max() - 0.15
            if hi <= lo:
                continue
            vals = []
            for sx in np.arange(lo, hi + 1e-9, 0.5):
                p = ctr + u * sx
                d1 = _face_dist(p, n, segs, t / 2 + 0.3)
                d2 = _face_dist(p, -n, segs, t / 2 + 0.3)
                vals.append(0.0 if d1 is None or d2 is None else ramp_score(abs(d1 + d2 - t), g, b))
            if vals:
                wall_s.append(float(np.mean(vals)))
    return wall_s, col_s, skipped


def m_fidelity(ctx: _Ctx):
    c = ctx.cfg
    tol = float(c["boundary_tol_m"])
    og, ob = float(c["opening_good_m"]), float(c["opening_bad_m"])
    if not ctx.order:
        return 0.0, "no levels in design.json: nothing to verify"
    f1s, thick, cols, opens, notes = [], [], [], [], []
    skipped = 0
    for l in ctx.order:
        M = ctx.model_cut_pts(l, 0.05)
        if not len(M):
            continue
        if l not in ctx.plans:
            f1s.append(0.0)
            notes.append(f"{l}: no plan")
            continue
        W = ctx.geo(l, 0.05, walls_only=True)
        f1, rec, prec = _f1(M, W, tol)
        f1s.append(f1)
        segs = _segments([p for en in ctx.plans[l] if en.geometry and en.layer.startswith("A-WALL") for p in en.pls])
        ws, cs, sk = _thickness_scores(ctx, l, segs)
        thick += ws
        cols += cs
        skipped += sk
        # openings crossing the plan plane
        zc = ctx.cutz(l)
        opl = [p for en in ctx.plans[l] if en.geometry and re.match(r"A-(DOOR|GLAZ|WIND)", en.layer) for p in en.pls]
        OP = sample_polylines(opl, 0.02)
        lo_list = []
        for e in [g for t in ("door", "glazing") for g in ctx.groups(t, l)]:
            if not (e.zr[0] <= zc <= e.zr[1]):
                continue
            ctr, u, w, t = _rect(e.fp)
            if w < 0.3:
                continue
            if not len(OP):
                lo_list.append(0.0)
                continue
            n = np.array([-u[1], u[0]])
            rel = OP - ctr
            along, across = rel @ u, rel @ n
            m = (np.abs(along) <= w / 2 + 0.3) & (np.abs(across) <= max(0.3, t / 2 + 0.1))
            if m.sum() < 2:
                lo_list.append(0.0)
                continue
            a0, a1 = along[m].min(), along[m].max()
            lo_list.append(0.5 * ramp_score(abs((a1 - a0) - w), og, ob) + 0.5 * ramp_score(abs((a0 + a1) / 2), og, ob))
        opens += lo_list
        notes.append(f"{l}: walls F1 {f1:.0%} (recall {rec:.0%}, precision {prec:.0%})")
    parts = {}
    if f1s:
        parts["boundary F1"] = (0.5, float(np.mean(f1s)))
    tc = thick + cols
    if tc:
        parts["thickness and columns"] = (0.2, float(np.mean(tc)))
    if opens:
        parts["openings"] = (0.3, float(np.mean(opens)))
    if not parts:
        return 0.0, "the model has no walls or columns cut by any plan plane (missing content scores 0)"
    s = sum(w * v for w, v in parts.values()) / sum(w for w, _ in parts.values())
    d = (f"{_declared(ctx)}; boundary tolerance {tol:g} m, thickness {c['thickness_good_m']:g}-{c['thickness_bad_m']:g} m, "
         f"openings {og:g}-{ob:g} m. " + ", ".join(f"{k} {v:.0%}" for k, (_, v) in parts.items())
         + f" ({len(thick)} wall pieces, {len(cols)} columns, {len(opens)} openings"
         + (f"; NOT_VERIFIED: thickness of {skipped} non-rectangular wall pieces, coverage "
            f"{len(thick) / (len(thick) + skipped):.0%} of the wall pieces" if skipped else "") + ")"
         + ("" if len(parts) == 3 else "; renormalised over the parts that apply") + ". " + "; ".join(notes))
    return float(s), d


# ================================================================ 4. architectural symbol correctness
def _arcs(ents):
    return [a for en in ents if en.text is None for a in en.arcs]


def _arrow_in(ents, poly) -> bool:
    from shapely.geometry import Point

    for en in ents:
        if en.text is not None:
            if en.box is not None and en.box.intersects(poly) and ARROW_TEXT.search(en.text):
                return True
            continue
        if not en.geometry:
            continue
        for p in en.pls:
            if len(p) < 3:
                continue
            for i in range(1, len(p) - 1):
                a, b, cc = p[i - 1], p[i], p[i + 1]
                l1, l2 = np.linalg.norm(a - b), np.linalg.norm(cc - b)
                if not (0.03 <= l1 <= 0.45 and 0.03 <= l2 <= 0.45):
                    continue
                cosang = np.dot(a - b, cc - b) / (l1 * l2)
                ang = math.degrees(math.acos(max(-1.0, min(1.0, cosang))))
                if 15 <= ang <= 100 and poly.contains(Point(*b)):
                    return True
        if en.fills and any(f.area < 0.1 and f.intersects(poly) for f in en.fills):
            return True
    return False


def _drawn_treads(segs, region, width) -> int:
    """Tread lines drawn inside a stair footprint: the largest family of parallel segments at least 0.4 of
    the footprint's short side long (a dog-leg's flights sit side by side), counted as distinct lines."""
    from shapely import contains_xy

    if len(segs) == 0:
        return 0
    ln = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    inside = contains_xy(region, segs[:, 0], segs[:, 1]) & contains_xy(region, segs[:, 2], segs[:, 3])
    S = segs[inside & (ln >= max(0.4, 0.4 * width))]
    if len(S) == 0:
        return 0
    ang = np.degrees(np.arctan2(S[:, 3] - S[:, 1], S[:, 2] - S[:, 0])) % 180
    diff = np.abs(ang[:, None] - ang[None, :])
    close = np.minimum(diff, 180 - diff) <= 5
    a0 = ang[close.sum(1).argmax()]
    G = S[np.minimum(np.abs(ang - a0), 180 - np.abs(ang - a0)) <= 5]
    u = np.array([math.cos(math.radians(a0)), math.sin(math.radians(a0))])
    nn = np.array([-u[1], u[0]])
    mid = (G[:, :2] + G[:, 2:]) / 2
    key = {(round(float(m @ nn) / 0.05), round(float(m @ u) / 0.3)) for m in mid}
    return len(key)


def _tread_count(e) -> int:
    m = e.mesh
    n = m.face_normals
    up = n[:, 2] > 0.9
    if up.sum():
        zs = m.triangles_center[up][:, 2]
        ar = m.area_faces[up]
        order = np.argsort(zs)
        groups = []
        start = 0
        for i in range(1, len(order) + 1):
            if i == len(order) or zs[order[i]] - zs[order[i - 1]] > 0.02:
                groups.append(order[start:i])
                start = i
        k = sum(1 for g in groups if ar[g].sum() >= 0.05)
        if k >= 3:
            return k
    rise = float(m.bounds[1][2] - m.bounds[0][2])
    return max(1, int(round(rise / 0.175)))


def m_symbols(ctx: _Ctx):
    c = ctx.cfg
    rt, ct = float(c["swing_radius_tol"]), float(c["swing_centre_tol_m"])
    if not ctx.order:
        return 0.0, "no levels in design.json: nothing to verify"
    cls = {"doors": [], "glazing": [], "stairs": [], "ramps": [], "guards": []}
    for l in ctx.order:
        ents = ctx.plans.get(l)
        zc = ctx.cutz(l)
        doors = [g for g in ctx.groups("door", l) if g.zr[1] - g.zr[0] > 0.3]
        glaz = [g for g in ctx.groups("glazing", l) if g.zr[0] <= zc <= g.zr[1] and g.zr[1] - g.zr[0] > 0.3]
        stairs = ctx.groups("stair", l)
        ramps = ctx.groups("ramp", l)
        guards = ctx.groups("guard", l)
        if ents is None:
            for k, L in (("doors", doors), ("glazing", glaz), ("stairs", stairs), ("ramps", ramps), ("guards", guards)):
                cls[k] += [0.0] * len(L)
            continue
        arcs = _arcs(ents)
        door_pts = sample_polylines([p for en in ents if en.geometry and en.layer.startswith("A-DOOR") for p in en.pls], 0.05)
        nonwall = [en for en in ents if en.geometry and not en.layer.startswith("A-WALL")]
        nw_segs = _segments([p for en in nonwall for p in en.pls])
        NW = sample_polylines([p for en in nonwall for p in en.pls], 0.05)
        for e in doors:
            ctr, u, w, t = _rect(e.fp)
            if w < 0.3:
                continue
            jambs = [ctr + u * w / 2, ctr - u * w / 2]
            ok = any(min(math.dist((ax, ay), j) for j in jambs) <= ct
                     and any(abs(r - leaf) <= rt * leaf for leaf in (w, w / 2))
                     for (ax, ay, r, sw) in arcs)
            if ok:
                cls["doors"].append(1.0)
                continue
            region = e.fp.buffer(0.15)
            from shapely import contains_xy

            has = len(door_pts) and contains_xy(region, door_pts[:, 0], door_pts[:, 1]).sum() >= 2
            cls["doors"].append(0.5 if has else 0.0)
        for e in glaz:
            ctr, u, w, t = _rect(e.fp)
            if w < 0.2:
                continue
            n = np.array([-u[1], u[0]])
            ivs = []
            for sg in nw_segs:
                a, b = sg[:2] - ctr, sg[2:] - ctr
                d = b - a
                ln = np.linalg.norm(d)
                if ln < 0.05 or abs(np.dot(d / ln, n)) > math.sin(math.radians(10)):
                    continue
                if max(abs(np.dot(a, n)), abs(np.dot(b, n))) > max(0.3, t / 2 + 0.15):
                    continue
                s0, s1 = sorted((float(np.dot(a, u)), float(np.dot(b, u))))
                s0, s1 = max(s0, -w / 2), min(s1, w / 2)
                if s1 > s0:
                    ivs.append((s0, s1))
            ivs.sort()
            cov, cur = 0.0, None
            for s0, s1 in ivs:
                if cur is None or s0 > cur[1]:
                    if cur:
                        cov += cur[1] - cur[0]
                    cur = [s0, s1]
                else:
                    cur[1] = max(cur[1], s1)
            if cur:
                cov += cur[1] - cur[0]
            cls["glazing"].append(min(1.0, cov / w))
        for e in stairs:
            poly = e.fp
            _, _, L, width = _rect(poly)
            region = poly.buffer(0.05)

            drawn = _drawn_treads(nw_segs, region, width)
            exp = _tread_count(e)
            r = drawn / exp if exp else 0.0
            tr = min(1.0, r) if r <= 1.5 else max(0.0, 1.0 - (r - 1.5))
            cls["stairs"].append(0.7 * tr + 0.3 * float(_arrow_in(ents, poly.buffer(0.1))))
        for e in ramps:
            poly = e.fp
            from shapely import contains_xy

            lines = len(NW) and contains_xy(poly.buffer(0.05), NW[:, 0], NW[:, 1]).sum() >= 20
            txt = any(en.text is not None and en.box is not None and en.box.intersects(poly.buffer(0.3))
                      and SLOPE_TEXT.search(en.text) for en in ents)
            cls["ramps"].append(0.5 * bool(lines) + 0.5 * bool(txt or _arrow_in(ents, poly.buffer(0.1))))
        tree = _kd(NW)
        for e in guards:
            P = _outline_pts(e.fp, 0.1)
            if len(P) < 3:
                continue
            # a guard is thin: its outline runs along it; drawn within 0.10 m of either face counts
            cls["guards"].append(float(_near(P, tree, 0.10).mean()))
    present = {k: float(np.mean(v)) for k, v in cls.items() if v}
    if not present:
        return 0.0, "the model has no doors, glazing, stairs, ramps or guards (missing content scores 0)"
    d = ("swing arcs within 25% of the leaf centred at a jamb (door linework without a swing 0.5: a slider looks "
         "like that); glazing lines parallel to the wall; stair treads vs the model and a direction arrow; "
         "guards drawn along their length. " + ", ".join(f"{k} {v:.0%} (n={len(cls[k])})" for k, v in present.items()))
    return float(np.mean(list(present.values()))), d


# ================================================================ 5. cross-view consistency
def _section_planes(ctx):
    """Model cut point clouds for vertical planes x = const and y = const, every section_step_m."""
    els = [e for e in ctx.els if e.type not in ("site",)]
    if not els:
        return []
    import trimesh

    M = trimesh.util.concatenate([e.mesh for e in els])
    b = M.bounds
    step = float(ctx.cfg["section_step_m"])
    out = []
    for axis in ("x", "y"):
        k = 0 if axis == "x" else 1
        for v in np.arange(b[0][k] + step / 2, b[1][k], step):
            normal = [1, 0, 0] if axis == "x" else [0, 1, 0]
            origin = [v, 0, 0] if axis == "x" else [0, v, 0]
            pls = _section_pls(M, origin, normal)
            if not pls:
                continue
            h = 1 if axis == "x" else 0
            P = sample_polylines([np.column_stack([p[:, h], p[:, 2]]) for p in pls], 0.1)
            if len(P) > 1500:
                P = P[np.linspace(0, len(P) - 1, 1500).astype(int)]
            out.append((axis, float(v), P))
    return out


def _align_f1(D, P, tol, offsets=None):
    """Best F1 of drawn D (x, y) against model P (h, z) over direction and horizontal offset."""
    best = (0.0, 1, 0.0)
    tP = _kd(P)
    for sgn in (1, -1):
        X = D.copy()
        X[:, 0] *= sgn
        cands = offsets if offsets is not None else [
            P[:, 0].min() - X[:, 0].min(), P[:, 0].max() - X[:, 0].max(),
            (P[:, 0].min() + P[:, 0].max()) / 2 - (X[:, 0].min() + X[:, 0].max()) / 2]
        for off in cands:
            Y = X + [off, 0.0]
            rec = float(_near(P, _kd(Y), tol).mean())
            prec = float(_near(Y, tP, tol).mean())
            f = 2 * rec * prec / (rec + prec) if rec + prec else 0.0
            if f > best[0]:
                best = (f, sgn, float(off))
    return best


def _fine(D, P, tol, sgn, off):
    """Best (F1, offset) for one direction, offsets within 0.6 m of `off` every 0.1 m."""
    X = D.copy()
    X[:, 0] *= sgn
    tP = _kd(P)
    best = (0.0, float(off))
    for o2 in np.arange(off - 0.6, off + 0.61, 0.1):
        Y = X + [o2, 0.0]
        rec = float(_near(P, _kd(Y), tol).mean())
        prec = float(_near(Y, tP, tol).mean())
        g = 2 * rec * prec / (rec + prec) if rec + prec else 0.0
        if g > best[0]:
            best = (g, float(o2))
    return best


def _locate(ctx, D, planes, declared):
    """(scored location, best-fit location, declared?) with locations (F1, axis, value, sign, offset, P)."""
    tol = float(ctx.cfg["section_tol_m"])
    step = float(ctx.cfg["section_step_m"])
    if len(D) > 1500:
        D = D[np.linspace(0, len(D) - 1, 1500).astype(int)]

    def refine(axis, v, P):
        f, sgn, off = _align_f1(D, P, tol)
        g, o2 = _fine(D, P, tol, sgn, off)
        return (max(f, g), axis, v, sgn, o2 if g >= f else off, P)

    coarse = sorted(((_align_f1(D, P, tol)[0], axis, v, P) for axis, v, P in planes), key=lambda t: -t[0])
    best = max((refine(axis, v, P) for _, axis, v, P in coarse[:5]), key=lambda t: t[0])
    if declared is None:
        return best, best, False
    dax, dv = declared
    same = [(axis, v, P) for axis, v, P in planes if axis == dax]
    if same:
        axis, v, P = min(same, key=lambda t: abs(t[1] - dv))
        if abs(v - dv) <= step:
            return refine(axis, v, P), best, True
    return (0.0, dax, dv, 1, 0.0, np.zeros((0, 2))), best, True


def _section_elevations(ctx, pls, loc):
    """At the located cut, from the section's line segments: horizontal lines at each level elevation the
    model has a floor at, at the roof top and at the foundations' underside, and a ground line that follows
    the terrain along the cut (its points within 0.15 m and its segments within 15 degrees of the
    terrain's slope). Points alone are not enough: lines merely crossing a height do not draw a floor."""
    f, axis, v, sgn, off, P = loc
    tol = float(ctx.cfg["level_tol_m"])
    if not len(P) or not pls:
        return {}
    segs = _segments([np.column_stack([p[:, 0] * sgn + off, p[:, 1]]) for p in pls if len(p) >= 2])
    if not len(segs):
        return {}
    dx, dz = segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1]
    ln = np.hypot(dx, dz)
    flat = (np.abs(dz) <= np.tan(np.radians(5)) * np.maximum(np.abs(dx), 1e-12)) & (ln > 1e-6)
    zmid = (segs[:, 1] + segs[:, 3]) / 2

    def flat_at(z, t, need):
        return float(ln[flat & (np.abs(zmid - z) <= t)].sum()) >= need

    parts = {}
    lv = []
    for l in ctx.order:
        e = ctx.elev[l]
        mz = P[np.abs(P[:, 1] - e) <= tol]
        if len(mz) == 0 or np.ptp(mz[:, 0]) < 0.5:
            continue
        lv.append(1.0 if flat_at(e, tol, 0.5) else 0.0)
    if lv:
        parts["floors at level elevations"] = float(np.mean(lv))
    parts["roof top"] = 1.0 if flat_at(float(P[:, 1].max()), 0.10, 0.5) else 0.0
    h0, h1 = float(P[:, 0].min()), float(P[:, 0].max())
    hs = np.linspace(h0, h1, 25)
    xy = np.column_stack([np.full_like(hs, v), hs]) if axis == "x" else np.column_stack([hs, np.full_like(hs, v)])
    try:
        g = np.asarray(ctx.site.ground_z(xy[:, 0], xy[:, 1]), dtype=float)
    except Exception:
        g = np.full(len(hs), np.nan)
    ok = np.isfinite(g)
    if ok.sum() >= 2:
        slope = np.gradient(np.where(ok, g, np.nanmean(g)), hs)
        seg_ang = np.degrees(np.arctan2(dz, dx))
        hits = 0
        for h, z, sl in zip(hs[ok], g[ok], slope[ok]):
            t = np.clip(((h - segs[:, 0]) * dx + (z - segs[:, 1]) * dz) / np.maximum(ln ** 2, 1e-12), 0, 1)
            d = np.hypot(segs[:, 0] + t * dx - h, segs[:, 1] + t * dz - z)
            ang_ok = np.abs(((seg_ang - np.degrees(np.arctan(sl))) + 90) % 180 - 90) <= 15
            hits += bool(((d <= 0.15) & ang_ok).any())
        parts["ground line"] = float(hits / ok.sum() >= 0.5)
    else:
        parts["ground line NOT_VERIFIED (terrain grid does not reach the cut)"] = None
    fnd = []
    for e in ctx.els:
        if e.type != "foundation":
            continue
        bb = e.mesh.bounds
        k = 0 if axis == "x" else 1
        if bb[0][k] <= v <= bb[1][k]:
            fnd.append(float(bb[0][2]))
    # none in the model at this cut: no credit either way (missing from model and drawing)
    parts["foundations"] = (1.0 if flat_at(min(fnd), 0.15, 0.3) else 0.0) if fnd else 0.0
    return parts


def m_crossview(ctx: _Ctx):
    from shapely import union_all

    from .program import check_floors, check_nodes, check_rooms_drawn

    sub = ctx.sub
    pc = SimpleNamespace(sub=sub, site=ctx.site)
    parts, notes = {}, []
    # room identities
    rd = check_rooms_drawn(pc)
    ov, n_ov = 0, 0
    for l in ctx.order:
        base = [ctx.fp(e) for e in ctx.els if ctx.level_of(e) == l and e.type not in ("foundation",)]
        U = union_all(base).buffer(0.3) if base else None
        for sp in sub.spaces_of(level=l):
            if sp.polygon is None:
                continue
            n_ov += 1
            if U is not None and sp.polygon.area > 0 and sp.polygon.intersection(U).area >= 0.8 * sp.polygon.area:
                ov += 1
    on_storey = ov / n_ov if n_ov else 0.0
    parts["room identities"] = rd.score * on_storey
    notes.append(f"rooms: {rd.detail[:80]}; {ov}/{n_ov} drawn rooms on the model's storey")
    fl = check_floors(pc)
    parts["floors at level elevations"] = fl.score
    # sections
    planes = _section_planes(ctx) if ctx.sections else []
    sec_scores = []
    for stem, ents in ctx.sections:
        pls = [p for en in ents if en.text is None and not en.dim for p in en.pls]
        D = sample_polylines(pls, 0.1)
        m = DECLARED_CUT.search(stem)
        declared = (m.group(1).lower(), float(m.group(2).replace(",", "."))) if m else None
        if not len(D) or not planes:
            sec_scores.append(0.0)
            notes.append(f"{stem}: empty")
            continue
        loc, best, is_decl = _locate(ctx, D, planes, declared)
        el = _section_elevations(ctx, pls, loc)
        ev = [v for v in el.values() if v is not None]
        sec_scores.append(0.5 * loc[0] + 0.5 * (float(np.mean(ev)) if ev else 0.0))
        where = (f"declared {declared[0]} = {declared[1]:g}" if is_decl else
                 f"inferred by best fit at {loc[1]} = {loc[2]:.2f}, not declared")
        if is_decl and best[0] > loc[0] + 0.1:
            where += f" (best fit {best[1]} = {best[2]:.2f}, F1 {best[0]:.0%})"
        notes.append(f"{stem}: cut {where}, linework F1 {loc[0]:.0%}; "
                     + ", ".join(k if v is None else f"{k} {v:.0%}" for k, v in el.items()))
    n_missing = max(0, 2 - len(ctx.sections))
    sec_scores += [0.0] * n_missing
    parts["sections located"] = float(np.mean(sec_scores)) if sec_scores else 0.0
    if n_missing:
        notes.append(f"{n_missing} of the 2 required sections missing (0)")
    nd = check_nodes(pc)
    parts["design.json <-> model.glb"] = nd.score
    s = float(np.mean(list(parts.values())))
    d = ", ".join(f"{k} {v:.0%}" for k, v in parts.items()) + ". " + "; ".join(notes)
    return s, d


# ================================================================ 6. annotation and legibility
def _section_tags(stem: str) -> set:
    toks = [t for t in re.split(r"[_\-\s.]+", stem) if t]
    tags = set()
    for t in toks[:2]:
        T = t.upper()
        if re.fullmatch(r"[A-Z]{1,3}|[A-Z]?\d{1,2}|S\d{1,2}", T) and not re.fullmatch(r"[XY]\d.*", T):
            tags.add(T)
            if len(T) == 2 and T[0] == T[1]:
                tags.add(T[0])
    return tags


def _nums(txt: str) -> list:
    out = []
    for m in ANY_NUM.finditer(txt):
        s = m.group(0).replace(" ", "").replace(",", ".").replace("±", "").replace("−", "-")
        try:
            out.append(float(s))
        except ValueError:
            pass
    return out


def m_annotation(ctx: _Ctx):
    from shapely.geometry import LineString

    c = ctx.cfg
    sc = float(c["scale"])
    tmin, tfull = float(c["text_min_mm"]), float(c["text_full_mm"])
    sub = ctx.sub
    if not ctx.order:
        return 0.0, "no levels in design.json: nothing to verify"
    e0 = ctx.elev[ctx.order[0]]
    sec_texts = [en for _, ents in ctx.sections for en in ents if en.text is not None]
    all_plan_tokens = set()
    for l in ctx.order:
        for en in ctx.plans.get(l, []):
            if en.text is not None:
                all_plan_tokens |= {t.upper() for t in re.split(r"[\s,;:/()\[\]]+", en.text) if t}
                all_plan_tokens.add(en.text.strip().upper())
    tags = [(stem, _section_tags(stem)) for stem, _ in ctx.sections]
    refd = [stem for stem, tg in tags if tg and (tg & all_plan_tokens or
            any(f"{t}-{t}" in all_plan_tokens or f"{t}—{t}" in all_plan_tokens for t in tg))]
    sec_ref = len(refd) / len(tags) if tags else None

    def is_mark(t: str) -> bool:
        return bool(SIGNED_NUM.search(t) or (LEVEL_WORD.search(t) and ANY_NUM.search(t)))

    def has_scale(ents) -> bool:
        tx = [en.text for en in ents if en.text is not None]
        return any(SCALE_TEXT.search(t) for t in tx) or (any(SCALE_BAR.match(t) for t in tx)
                                                         and any(t.strip() == "0" for t in tx))

    req, notes = [], []
    for l in ctx.order:
        ents = ctx.plans.get(l)
        if ents is None:
            req.append(0.0)
            notes.append(f"{l}: no plan")
            continue
        sp = sub.spaces_of(level=l)
        labels = sum(1 for s in sp if s.polygon is not None) / len(sp) if sp else None
        dims = any(en.dim for en in ents)
        dim_kind = "DIMENSION entities" if dims else ""
        if not dims:
            dl = [en for en in ents if DIM_RX.search(en.layer)]
            if any(en.text is None for en in dl) and any(en.text is not None and (NUMERIC.match(en.text) or _nums(en.text)) for en in dl):
                dims, dim_kind = True, "linework and numbers on a DIM layer"
        e = ctx.elev[l]
        marks = [en.text for en in ents + sec_texts if en.text is not None and is_mark(en.text)]
        match = any(abs(v - e) <= 0.02 or abs(v - (e - e0)) <= 0.02 or abs(abs(v) - abs(e - e0)) <= 0.02
                    for t in marks for v in _nums(t))
        lev = 1.0 if match else (0.5 if marks else 0.0)
        scl = 1.0 if has_scale(ents) else 0.0
        items = {"labels": labels, "dimensions": float(dims), "level mark": lev, "scale": scl,
                 "section refs": sec_ref}
        got = {k: v for k, v in items.items() if v is not None}
        req.append(float(np.mean(list(got.values()))))
        notes.append(f"{l}: " + ", ".join(f"{k} {v:.0%}" for k, v in got.items())
                     + (f" [{dim_kind}]" if dim_kind else ""))
    sec_scale = [1.0 if has_scale(ents) else 0.0 for _, ents in ctx.sections]
    A = float(np.mean(req + sec_scale)) if req or sec_scale else 0.0
    # legibility over every drawing's text
    texts = [(en, ents) for ents in list(ctx.plans.values()) + [e for _, e in ctx.sections] for en in ents
             if en.text is not None and en.box is not None and en.text.strip()]
    if texts:
        from shapely import STRtree

        boxes = [t[0].box for t in texts]
        tree = STRtree(boxes)
        overl = 0
        for i, b in enumerate(boxes):
            for j in tree.query(b):
                if j != i:
                    inter = b.intersection(boxes[j]).area
                    if inter > 0.1 * min(b.area, boxes[j].area):
                        overl += 1
                        break
        obstr = 0
        wall_lines = {}
        for en, ents in texts:
            key = id(ents)
            if key not in wall_lines:
                ls = [LineString(p) for x in ents if x.geometry and x.layer.startswith("A-WALL") for p in x.pls if len(p) >= 2]
                wall_lines[key] = (STRtree(ls), ls) if ls else (None, [])
            tr, ls = wall_lines[key]
            if tr is None:
                continue
            bx = en.box.buffer(-0.1 * en.height) if en.height > 0 else en.box
            if bx.is_empty:
                bx = en.box
            if any(ls[k].intersects(bx) for k in tr.query(bx)):
                obstr += 1
        hs = np.array([en.height * 1000.0 / sc for en, _ in texts])
        leg = np.where(hs < tmin, 0.0, 0.5 + 0.5 * np.clip((hs - tmin) / max(tfull - tmin, 1e-9), 0, 1))
        n = len(texts)
        L = float(np.mean([1 - overl / n, 1 - obstr / n, float(leg.mean())]))
        lnote = (f"{n} texts: {overl} overlap another, {obstr} crossed by wall lines, median height "
                 f"{np.median(hs):.1f} mm at 1:{int(sc)}, {int((hs < tmin).sum())} under {tmin:g} mm")
    else:
        L, lnote = 0.0, "no text in any drawing"
    a = float(c["annotation_share"])
    s = a * A + (1 - a) * L
    d = (f"measured on the DXF source at the declared 1:{int(sc)}; plotted output NOT_VERIFIED (none was submitted). "
         f"Required annotations {A:.0%}, legibility {L:.0%} ({lnote}). "
         + "; ".join(notes) + (f"; sections with a scale {sum(sec_scale):.0f}/{len(sec_scale)}" if sec_scale else ""))
    return float(s), d


METRICS = (m_completeness, m_semantics, m_fidelity, m_symbols, m_crossview, m_annotation)


def run(sub, site, spec) -> list:
    t0 = time.time()
    ctx = _Ctx(sub, site, spec)
    out = [_wrap(name, fn, ctx, ctx.cfg) for name, fn in zip(NAMES, METRICS)]
    if ctx.plan_errors:
        out[0].detail = (out[0].detail + "; unreadable plans: " + ", ".join(ctx.plan_errors))
    ctx.elapsed = time.time() - t0
    return out
