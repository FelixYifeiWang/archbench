"""Programme module of grader v2: the brief, and whether the drawings and claims tell the truth.

    checks = program.run(sub, site, spec)          # reads spec["program"] only

Groups:
- "program": required spaces, capacities verified by fitting furniture and cars into the drawn room
  polygons, sleeping total, space per person, relations (together / ensuite / close), level rules;
- "consistency": plan walls vs a model cut, rooms drawn, floors at level elevations, sections vs model,
  glb nodes vs design.json elements;
- "completeness": the deliverable set;
- "honesty": declared areas, claims and layer build-ups vs what is measured (run.py caps the score
  when under 80%).

The briefs give no areas, so capacities are checked by fitting rectangles (tables, beds, cars, seating
groups) into the drawn polygons with an exact rectangle-in-polygon erosion, never by trusting declared
numbers. Furniture sizes come from spec.program.furniture (Neufert values, sourced in the spec).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

from .model import (CUT_HEIGHT, OPEN_TYPES, Check, RayScene, clamp01, ramp_score, sample_polygon,
                    sample_polylines)

GROUP = "program"
EPS_FIT = 0.005          # m: an exact fit passes (rectangles are shrunk by this on every side)
WALL_TOL = 0.30          # m: plan wall vs model cut tolerance (v1)
HONESTY_TOL = 0.05
WEIGHT_TOL = 0.10
FLOOR_TYPES = {"slab", "stair", "ramp", "site", "foundation", "roof"}
VERTICAL_SPACES = {"stair", "ramp"}
LIFT_RX = re.compile(r"\blift|elevator|ascenseur", re.I)

# Fallback furniture (m): used when the spec has no catalogue. w x d body, margins (left, right, front=-y, back=+y).
DEFAULT_FURNITURE = {
    "bed_single": {"w": 0.9, "d": 2.0, "clear": [0.6, 0.0, 0.0, 0.0]},
    "bed_double": {"w": 1.6, "d": 2.0, "clear": [0.6, 0.6, 0.0, 0.0]},
    "wardrobe": {"w": 1.2, "d": 0.6, "clear": [0.0, 0.0, 0.6, 0.0]},
    "desk": {"w": 1.2, "d": 0.6, "clear": [0.0, 0.0, 0.8, 0.0]},
}
DEFAULT_TABLE = {"seat_width": 0.6, "min_length": 1.8, "end_allowance": 0.3, "depth": 1.0, "clearance": 0.9}


# ================================================================ small helpers
def _section(spec, key):
    cfg = (spec or {}).get(key) or {}
    if isinstance(cfg, dict) and set(cfg) == {key}:      # tolerate a doubly nested file
        cfg = cfg[key] or {}
    return cfg if isinstance(cfg, dict) else {}


def _f(x, default=float("nan")):
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _rx(p):
    return re.compile(p, re.I) if p else None


def _parts(geom):
    from shapely.geometry import Polygon

    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    return [g for g in getattr(geom, "geoms", []) if isinstance(g, Polygon) and not g.is_empty]


def _fmt(ids, n=6):
    ids = list(ids)
    return ", ".join(map(str, ids[:n])) + (f" (+{len(ids) - n})" if len(ids) > n else "")


# ================================================================ rectangle fitting
def erode(poly, rx0, ry0, rx1, ry1):
    """Points c such that the axis-aligned rectangle c + [rx0, rx1] x [ry0, ry1] lies inside poly.

    Exact Minkowski erosion: c + R lies inside P iff a reference point of c + R is in P and c + R
    touches no boundary edge; the c where c + R touches edge ab is the hull of (a - R) and (b - R).
    (A mitred negative buffer is exact only for edges parallel to the rectangle.)"""
    import shapely
    from shapely import affinity
    from shapely.geometry import Polygon

    rx0, ry0, rx1, ry1 = rx0 + EPS_FIT, ry0 + EPS_FIT, rx1 - EPS_FIT, ry1 - EPS_FIT
    parts = _parts(poly)
    if not parts or rx1 <= rx0 or ry1 <= ry0:
        return Polygon()
    x0, y0, x1, y1 = shapely.union_all(parts).bounds
    if x1 - x0 < rx1 - rx0 or y1 - y0 < ry1 - ry0:
        return Polygon()
    segs = []
    for p in parts:
        for ring in [p.exterior, *p.interiors]:
            c = np.asarray(ring.coords)[:, :2]
            segs.append(np.stack([c[:-1], c[1:]], axis=1))
    segs = np.concatenate(segs)
    corners = np.array([[rx0, ry0], [rx1, ry0], [rx1, ry1], [rx0, ry1]])
    pts = (segs[:, :, None, :] - corners[None, None, :, :]).reshape(len(segs), 8, 2)
    bad = shapely.union_all(shapely.convex_hull(shapely.multipoints(pts)))
    base = affinity.translate(shapely.union_all(parts), -(rx0 + rx1) / 2, -(ry0 + ry1) / 2)
    return base.difference(bad)


def frame_angles(poly) -> list:
    """Principal orientations (deg, mod 90) to try: 0, the minimum rotated rectangle, the longest edge."""
    angs = [0.0]
    parts = _parts(poly)
    if parts:
        p = max(parts, key=lambda g: g.area)
        c = np.asarray(p.minimum_rotated_rectangle.exterior.coords)
        if len(c) >= 3:
            e = c[1] - c[0]
            angs.append(math.degrees(math.atan2(e[1], e[0])))
        ext = np.asarray(p.exterior.coords)
        d = np.diff(ext, axis=0)
        if len(d):
            i = int(np.argmax(np.hypot(d[:, 0], d[:, 1])))
            angs.append(math.degrees(math.atan2(d[i, 1], d[i, 0])))
    out = []
    for a in angs:
        a = a % 90.0
        if all(min(abs(a - b), 90 - abs(a - b)) > 0.5 for b in out):
            out.append(a)
    return out


@dataclass
class Item:
    """A rectangle to place: body w x d (frame x, y) and clearance margins (left, right, front, back).

    Clearances may overlap other clearances but not other bodies."""
    name: str
    w: float
    d: float
    clear: tuple = (0.0, 0.0, 0.0, 0.0)

    def variants(self):
        out, seen = [], set()
        w, d = self.w, self.d
        l, r, f, b = self.clear
        for _ in range(4):
            key = (round(w, 3), round(d, 3), round(l, 3), round(r, 3), round(f, 3), round(b, 3))
            if key not in seen:
                seen.add(key)
                out.append((w, d, (l, r, f, b)))
            # rotate 90 deg ccw: +x -> +y, +y -> -x
            w, d, l, r, f, b = d, w, b, f, l, r
        return out

    @property
    def env_area(self):
        l, r, f, b = self.clear
        return (self.w + l + r) * (self.d + f + b)


def _box(x0, y0, x1, y1):
    from shapely.geometry import box

    return box(x0, y0, x1, y1)


def pack(poly, items: list, budget: int = 300, branch: int = 2):
    """Place every item in poly (depth-first, corner-hugging candidates, frames from frame_angles).

    Returns (n_placed, placements) where placements are world polygons of the item envelopes for the
    best attempt; n_placed counts items in decreasing envelope size."""
    from shapely import affinity

    if poly is None or poly.is_empty or not items:
        return 0, []
    items = sorted(items, key=lambda it: -it.env_area)
    best = [0, []]
    calls = [0]
    origin = poly.centroid

    for phi in frame_angles(poly):
        room = affinity.rotate(poly, -phi, origin=origin)
        cx, cy = room.centroid.x, room.centroid.y
        placed: list = []   # (body rect abs, env rect abs)

        def feasible(w, d, m):
            calls[0] += 1
            l, r, f, b = m
            bx = (-w / 2, -d / 2, w / 2, d / 2)
            ex = (-w / 2 - l, -d / 2 - f, w / 2 + r, d / 2 + b)
            F = erode(room, *ex)
            if F.is_empty:
                return F, bx, ex
            cuts = []
            for (B, E) in placed:
                for A, R in ((E, bx), (B, ex)):
                    x0, y0 = A[0] - R[2] + EPS_FIT, A[1] - R[3] + EPS_FIT
                    x1, y1 = A[2] - R[0] - EPS_FIT, A[3] - R[1] - EPS_FIT
                    if x1 > x0 and y1 > y0:
                        cuts.append(_box(x0, y0, x1, y1))
            if cuts:
                import shapely
                F = F.difference(shapely.union_all(cuts))
            return F, bx, ex

        def candidates(F):
            pts = []
            for p in _parts(F):
                if p.area < 1e-9:
                    continue
                pts += [tuple(c) for c in np.asarray(p.exterior.coords)[:-1, :2]]
                rp = p.representative_point()
                pts.append((rp.x, rp.y))
            pts.sort(key=lambda c: -((c[0] - cx) ** 2 + (c[1] - cy) ** 2))
            return pts

        def dfs(k):
            if k > best[0]:
                best[0] = k
                best[1] = [affinity.rotate(_box(*E), phi, origin=origin) for _, E in placed]
            if k == len(items):
                return True
            for w, d, m in items[k].variants():
                if calls[0] > budget:
                    return False
                F, bx, ex = feasible(w, d, m)
                for c in candidates(F)[:branch]:
                    sh = lambda R: (R[0] + c[0], R[1] + c[1], R[2] + c[0], R[3] + c[1])  # noqa: E731
                    placed.append((sh(bx), sh(ex)))
                    if dfs(k + 1):
                        return True
                    placed.pop()
            return False

        if dfs(0):
            return len(items), best[1]
    return best[0], best[1]


def max_fit(n_req: int, fits, floor: int = 0) -> int:
    """Largest n in (floor, n_req] with fits(n) true (fits is monotone: fewer people never fit worse); floor if none."""
    if n_req <= floor:
        return floor
    if fits(n_req):
        return n_req
    lo, hi = floor, n_req - 1           # fits(lo) assumed true (or floor), fits(hi + 1) false
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if fits(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo


def table_item(n: int, t: dict) -> Item:
    """Dining table for n: length max(min_length, seat_width * ceil(n/2) + end_allowance) x depth,
    clearance all round (chairs and passage)."""
    length = max(t["min_length"], t["seat_width"] * math.ceil(n / 2) + t["end_allowance"])
    c = t["clearance"]
    return Item(f"table for {n}", length, t["depth"], (c, c, c, c))


def group_item(n: int, m2_per_person: float, ratio: float) -> Item:
    a = n * m2_per_person
    s = math.sqrt(a / ratio)
    return Item(f"seating for {n}", s * ratio, s)


def _union_close(polys):
    from shapely.ops import unary_union

    u = unary_union([p.buffer(0.2, join_style=2) for p in polys]).buffer(-0.2, join_style=2)
    return u if not u.is_empty else unary_union(polys)


# ================================================================ plan topology
class Topology:
    """Rooms and how they connect, read from the plans: doors on shared walls, open boundaries, stairs."""

    def __init__(self, sub):
        import networkx as nx
        from scipy.spatial import cKDTree

        self.sub = sub
        self.g = nx.Graph()
        self.poly = {sid: sp.polygon for sid, sp in sub.spaces.items() if sp.polygon is not None}
        for sid in sub.spaces:
            self.g.add_node(sid)
        self.wall_tree, self.door_geom = {}, {}
        for lid, plan in sub.plans.items():
            pts = sample_polylines(plan.walls, 0.1)
            self.wall_tree[lid] = cKDTree(pts) if len(pts) else None
            self.door_geom[lid] = self._doors(plan)
        for lid in sub.plans:
            ids = [s for s in self.poly if sub.spaces[s].level == lid]
            for i, a in enumerate(ids):
                for b in ids[i + 1:]:
                    kind, pt = self._connection(lid, a, b, ids)
                    if kind:
                        self._edge(a, b, kind, pt)
        self._vertical()

    @staticmethod
    def _doors(plan):
        from shapely.geometry import LineString
        from shapely.ops import unary_union

        lines = [LineString(pl) for pl in plan.doors if len(pl) >= 2 and np.ptp(pl, axis=0).max() > 1e-6]
        return unary_union([ln.buffer(0.05) for ln in lines]) if lines else None

    def _edge(self, a, b, kind, pt):
        ca, cb = self._center(a), self._center(b)
        w = math.dist(ca, pt) + math.dist(pt, cb) if pt is not None else math.dist(ca, cb)
        self.g.add_edge(a, b, kind=kind, weight=w)

    def _center(self, sid):
        p = self.poly[sid]
        c = p.centroid if p.contains(p.centroid) else p.representative_point()
        return (c.x, c.y)

    def _connection(self, lid, a, b, ids):
        from shapely.ops import unary_union

        A, B = self.poly[a], self.poly[b]
        gap = A.distance(B)
        if gap > 0.8:
            return None, None
        if A.intersection(B).area > 0.5:
            c = A.intersection(B).representative_point()
            return "open", (c.x, c.y)
        g = gap + 0.25
        strip = A.buffer(g).intersection(B.buffer(g))
        others = [self.poly[s] for s in ids if s not in (a, b) and self.poly[s].distance(strip) < g]
        if others:
            strip = strip.difference(unary_union([o.buffer(g) for o in others]))
        doors = self.door_geom.get(lid)
        if doors is not None and not strip.is_empty:
            hit = doors.intersection(strip)
            if not hit.is_empty:
                r = np.asarray(hit.minimum_rotated_rectangle.exterior.coords) if hit.area > 0 else None
                ext = 0.0 if r is None or len(r) < 4 else max(math.dist(r[0], r[1]), math.dist(r[1], r[2]))
                if ext >= 0.5:
                    c = hit.centroid
                    return "door", (c.x, c.y)
        # open boundary: A's edge within 0.15 m of B with no wall line within 0.3 m
        if gap <= 0.15:
            pts = sample_polylines([np.asarray(r.coords)[:, :2] for p in _parts(A)
                                    for r in [p.exterior, *p.interiors]], 0.1)
            import shapely
            near = pts[shapely.distance(shapely.points(pts), B) <= 0.15] if len(pts) else pts
            tree = self.wall_tree.get(lid)
            if len(near) and tree is not None:
                d, _ = tree.query(near, distance_upper_bound=0.3)
                near = near[~np.isfinite(d)]
            if len(near) * 0.1 >= 0.8:
                m = near.mean(axis=0)
                return "open", (float(m[0]), float(m[1]))
        return None, None

    def _vertical(self):
        sub = self.sub
        order = sub.level_order
        for i, la in enumerate(order[:-1]):
            lb = order[i + 1]
            dz = abs(sub.elevation(lb) - sub.elevation(la))
            for a in [s for s in self.poly if sub.spaces[s].level == la]:
                for b in [s for s in self.poly if sub.spaces[s].level == lb]:
                    sa, sb = sub.spaces[a], sub.spaces[b]
                    lift = bool(LIFT_RX.search(sa.name + " " + sa.id)) and bool(LIFT_RX.search(sb.name + " " + sb.id))
                    stair = sa.type in VERTICAL_SPACES and sb.type in VERTICAL_SPACES
                    if (lift or stair) and self.poly[a].intersection(self.poly[b]).area >= 0.5:
                        w = math.dist(self._center(a), self._center(b)) + (dz if lift else 2 * dz)
                        self.g.add_edge(a, b, kind="lift" if lift else "stair", weight=w)

    def direct(self, a, b) -> bool:
        return a == b or self.g.has_edge(a, b)

    def path_length(self, a, b):
        import networkx as nx

        if a == b:
            return 0.0, "same space"
        try:
            return float(nx.shortest_path_length(self.g, a, b, weight="weight")), "through the plans"
        except Exception:
            pa, pb = self.poly.get(a), self.poly.get(b)
            if pa is None or pb is None:
                return float("inf"), "not drawn"
            sub = self.sub
            dz = abs(sub.elevation(sub.spaces[a].level) - sub.elevation(sub.spaces[b].level))
            dz = 0.0 if not math.isfinite(dz) else dz
            return 1.4 * (pa.distance(pb) + 2 * dz) + 1.0, "not connected in the plans: 1.4 x straight distance"


# ================================================================ requirements
@dataclass
class Req:
    key: str
    label: str
    kind: str
    types: list
    count: int
    raw: dict
    name: object = None
    name_not: object = None
    users: tuple = ()
    name_required: bool = False
    user_required: bool = False
    strict_types: tuple = ()
    count_by: str = "rooms"
    shared: bool = False
    min_occupants: float = 0
    prefer_connected: tuple = ()


def _parse_reqs(cfg) -> list:
    out = []
    for i, r in enumerate(cfg.get("required") or []):
        if not isinstance(r, dict):
            continue
        out.append(Req(key=str(r.get("key", f"req{i}")), label=str(r.get("label", r.get("key", f"req{i}"))),
                       kind=str(r.get("kind", "space")), types=[str(t) for t in r.get("types") or []],
                       count=int(r.get("count", 1)), raw=r, name=_rx(r.get("name")), name_not=_rx(r.get("name_not")),
                       users=tuple(r.get("users") or ()), name_required=bool(r.get("name_required")),
                       user_required=bool(r.get("user_required")), strict_types=tuple(r.get("strict_types") or ()),
                       count_by=str(r.get("count_by", "rooms")), shared=bool(r.get("shared")),
                       min_occupants=_f(r.get("min_occupants"), 0.0),
                       prefer_connected=tuple(r.get("prefer_connected") or ())))
    return out


def _occupants(sp) -> float:
    v = _f(sp.meta.get("occupants"), float("nan"))
    return 1.0 if not math.isfinite(v) else max(0.0, v)


class Ctx:
    def __init__(self, sub, site, spec, cfg):
        self.sub, self.site, self.spec, self.cfg = sub, site, spec, cfg
        self._topo = None
        self._match = None
        self.furniture = dict(DEFAULT_FURNITURE, **(cfg.get("furniture") or {}))
        self.table = dict(DEFAULT_TABLE, **(cfg.get("table") or {}))
        self.reqs = _parse_reqs(cfg)
        self.dining_placement = []          # world envelopes of tables placed by the dining check

    @property
    def topo(self) -> Topology:
        if self._topo is None:
            self._topo = Topology(self.sub)
        return self._topo

    def item(self, name) -> Item:
        f = self.furniture.get(name)
        if f is None:
            raise KeyError(f"furniture '{name}' not in spec.program.furniture")
        c = f.get("clear") or [0, 0, 0, 0]
        if isinstance(c, (int, float)):
            c = [c] * 4
        return Item(name, float(f["w"]), float(f["d"]), tuple(float(v) for v in c))

    # ---- matching
    @property
    def match(self) -> dict:
        if self._match is None:
            self._match = self._do_match()
        return self._match

    def _qualify(self, r: Req, sp):
        if sp.type not in r.types:
            return None
        text = f"{sp.name} {sp.id}"
        name_ok = bool(r.name.search(text)) if r.name else None
        if r.name_not and r.name_not.search(text):
            return None
        user_ok = (sp.user in r.users) if r.users else None
        if (r.name_required or sp.type in r.strict_types) and not name_ok:
            return None
        if r.user_required and not user_ok:
            return None
        if name_ok is not None and user_ok is not None and not (name_ok or user_ok):
            return None
        rank = 4 * bool(name_ok) + 2 * bool(user_ok) + (len(r.types) - r.types.index(sp.type)) / len(r.types)
        if r.min_occupants and _occupants(sp) >= r.min_occupants:
            rank += 1
        if r.prefer_connected and sp.polygon is not None:
            g = self.topo.g
            if any(self.sub.spaces[n].type in r.prefer_connected for n in g.neighbors(sp.id)):
                rank += 1
        if sp.polygon is not None:
            rank += 0.5 + min(sp.polygon.area, 500) / 1e4
        return rank

    def _do_match(self) -> dict:
        pairs = []
        for ri, r in enumerate(self.reqs):
            if r.kind != "space":
                continue
            for sid, sp in self.sub.spaces.items():
                rank = self._qualify(r, sp)
                if rank is not None:
                    pairs.append((-rank, ri, sid))
        pairs.sort()
        got = {r.key: [] for r in self.reqs}
        taken = set()
        for _, ri, sid in pairs:
            r = self.reqs[ri]
            have = got[r.key]
            if self._filled(r, have) or sid in have:
                continue
            if sid in taken and not r.shared:
                continue
            have.append(sid)
            if not r.shared:
                taken.add(sid)
        return got

    def _filled(self, r: Req, have) -> bool:
        if r.count_by == "occupants":
            return sum(_occupants(self.sub.spaces[s]) for s in have) >= r.count or len(have) >= r.count
        return len(have) >= r.count

    def satisfied(self, r: Req) -> float:
        if r.kind == "fixture":
            return float(min(r.count, len(self.fixtures(r))))
        have = self.match.get(r.key, [])
        if r.count_by == "occupants":
            return float(min(r.count, sum(_occupants(self.sub.spaces[s]) for s in have)))
        return float(min(r.count, len(have)))

    def fixtures(self, r: Req) -> list:
        rx = r.name or re.compile(".", re.I)
        inside = [s.polygon for s in self.sub.spaces.values()
                  if s.polygon is not None and (not r.raw.get("in_types") or s.type in r.raw["in_types"])]
        out = []
        from shapely.geometry import Point

        for e in self.sub.elements.values():
            if e.type != "fixture" and not r.raw.get("any_type"):
                continue
            text = f"{e.id} {e.meta.get('what', '')} {e.meta.get('name', '')}"
            if not rx.search(text):
                continue
            b = e.mesh.bounds
            p = Point((b[0][0] + b[1][0]) / 2, (b[0][1] + b[1][1]) / 2)
            if not inside or any(q.distance(p) <= 1.0 for q in inside):
                out.append(e.id)
        return out

    def spaces_for(self, key) -> list:
        """Space ids for a requirement key, or for a selector dict {types, users, name}."""
        if isinstance(key, dict):
            rx = _rx(key.get("name"))
            return [s.id for s in self.sub.spaces.values()
                    if (not key.get("types") or s.type in key["types"])
                    and (not key.get("users") or s.user in key["users"])
                    and (rx is None or rx.search(f"{s.name} {s.id}"))]
        return list(self.match.get(str(key), []))

    def req(self, key):
        return next((r for r in self.reqs if r.key == key), None)


# ================================================================ entry point
def run(sub, site, spec) -> list:
    cfg = _section(spec, "program")
    ctx = Ctx(sub, site, spec, cfg)
    out: list = []
    for fn, name, group in CHECKS:
        try:
            r = fn(ctx)
            out += [c for c in (r if isinstance(r, list) else [r]) if c is not None]
        except Exception as exc:   # the check could not decide: never a FAIL
            out.append(Check(name, group, 0.0, f"not verified: check raised {type(exc).__name__}: {exc}"[:400],
                             passed=None, outcome="NOT_VERIFIED"))
    try:   # grader 5.3: the brief's required spaces and what design.json offers for each, for run.completeness
        sub.program_required = required_record(ctx)
    except Exception:
        sub.program_required = None
    return out


def required_record(ctx: Ctx) -> list:
    """Each requirement of spec.program.required with the design.json spaces matched to it (as check_required counts
    them) or, for a fixture, how many were found. The walk module later says which of those spaces are built."""
    out = []
    for r in ctx.reqs:
        rec = {"key": r.key, "label": r.label, "count": r.count, "kind": r.kind, "count_by": r.count_by}
        if r.kind == "fixture":
            rec["fixtures"] = len(ctx.fixtures(r))
        else:
            sids = list(ctx.match.get(r.key, []))
            rec["spaces"] = sids
            rec["occupants"] = {s: _occupants(ctx.sub.spaces[s]) for s in sids}
        out.append(rec)
    return out


# ================================================================ brief checks
def check_required(ctx: Ctx):
    reqs = ctx.reqs
    if not reqs:
        return None
    need = sum(r.count for r in reqs)
    got = 0.0
    short, found = [], []
    for r in reqs:
        s = ctx.satisfied(r)
        got += s
        if s < r.count:
            short.append(f"{r.label} {s:g}/{r.count}")
        elif r.kind == "space":
            found.append(f"{r.key}={'+'.join(ctx.match[r.key])}")
    detail = (f"{got:g}/{need} required spaces found" + (": missing " + "; ".join(short) if short else "")
              + " | matched " + ", ".join(found))
    return Check("required spaces of the brief", GROUP, got / need if need else 1.0, detail, weight=2.0,
                 value=got, source="brief")


def _regions(ctx: Ctx, types, open_union=True) -> list:
    """Candidate polygons: each space of the types, and unions of those spaces that are open to each other."""
    import networkx as nx

    sub = ctx.sub
    ids = [s for s, sp in sub.spaces.items() if sp.type in types and sp.polygon is not None]
    regions = [(sub.spaces[s].polygon, [s]) for s in ids]
    if open_union and len(ids) > 1:
        g = nx.Graph()
        g.add_nodes_from(ids)
        for a in ids:
            for b in ids:
                if a < b and ctx.topo.g.has_edge(a, b) and ctx.topo.g.edges[a, b]["kind"] == "open":
                    g.add_edge(a, b)
        for comp in nx.connected_components(g):
            if len(comp) > 1:
                comp = sorted(comp)
                regions.append((_union_close([sub.spaces[s].polygon for s in comp]), comp))
    return regions


def _space_ids_for(ctx: Ctx, t: dict):
    if t.get("space"):
        return [(ctx.sub.spaces[s].polygon, [s]) for s in ctx.spaces_for(t["space"])
                if ctx.sub.spaces[s].polygon is not None]
    return _regions(ctx, t.get("types") or ["dining", "living"], bool(t.get("open_union", True)))


def check_tables(ctx: Ctx):
    out = []
    for t in ctx.cfg.get("tables") or []:
        n_req = int(t["people"])
        regions = _space_ids_for(ctx, t)
        best, where, place = 0, "", []
        for poly, ids in regions:
            n = max_fit(n_req, lambda m: pack(poly, [table_item(m, ctx.table)])[0] == 1, floor=max(1, best))
            if n > best and n > 1:
                best, where, place = n, "+".join(ids), pack(poly, [table_item(n, ctx.table)])[1]
        if t.get("key") == "dining":
            ctx.dining_placement = place
        L = max(ctx.table["min_length"], ctx.table["seat_width"] * math.ceil(n_req / 2) + ctx.table["end_allowance"])
        detail = (f"table {L:.1f} x {ctx.table['depth']:.1f} m + {ctx.table['clearance']} m all round for {n_req}; "
                  + (f"largest that fits: {best} in {where}" if best else
                     f"no table fits in {len(regions)} candidate space(s)"))
        out.append(Check(t.get("label", f"table for {n_req} fits"), GROUP, best / n_req, detail, value=best,
                         source=t.get("source", "brief")))
    return out


def check_seating(ctx: Ctx):
    from shapely.ops import unary_union

    out = []
    for s_cfg in ctx.cfg.get("seating") or []:
        s = s_cfg
        n_req, a = int(s["people"]), float(s.get("m2_per_person", 1.5))
        regions = _space_ids_for(ctx, s)
        near = None
        if s.get("near_fixture"):
            fx = [e for e in ctx.sub.elements.values()
                  if re.search(s["near_fixture"], f"{e.id} {e.meta.get('what', '')}", re.I)]
            if fx:
                from shapely.geometry import MultiPoint
                near = unary_union([MultiPoint(e.mesh.vertices[:, :2]).convex_hull for e in fx])
        best, where = 0, ""
        for poly, ids in regions:
            region = poly
            if ctx.dining_placement and s.get("with_table", True):
                tbl = unary_union(ctx.dining_placement)
                if tbl.intersection(poly).area > 0.5 * tbl.area:
                    region = poly.difference(tbl)
            def fits(n, region=region):
                for groups in s_cfg.get("groups", [1, 2]):
                    m = math.ceil(n / groups)
                    for ratio in (1.0, 1.5, 2.0):
                        reg = region
                        if near is not None:
                            reg = region.intersection(near.buffer(float(s_cfg.get("max_distance", 3.0))
                                                                  + math.sqrt(m * a / ratio) * ratio))
                        if pack(reg, [group_item(m, a, ratio) for _ in range(groups)], budget=120)[0] == groups:
                            return True
                return False

            n = max_fit(n_req, fits, floor=max(1, best))
            if n > best and n > 1:
                best, where = n, "+".join(ids)
        detail = (f"{a:g} m2 per person, 1 or 2 groups; largest that fits: {best} in {where}" if best else
                  f"no seating group fits in {len(regions)} candidate space(s)")
        if s.get("near_fixture"):
            detail += f"; within {s.get('max_distance', 3.0)} m of the {s['near_fixture']}" + \
                      ("" if near is not None else " (no such fixture: proximity not applied)")
        out.append(Check(s.get("label", f"seating for {n_req} fits"), GROUP, best / n_req, detail, value=best,
                         source=s.get("source", "brief")))
    return out


def _bed_sets(n: int, beds: str = "default") -> list:
    """One sleeper: a single bed; two: a double (the brief's couples); more: doubles and a single, or singles.
    beds="single": one single bed per occupant (children sharing a room)."""
    n = int(round(n))
    if n <= 0:
        return [[]]
    if beds == "single" or n == 1:
        return [["bed_single"] * n]
    if n == 2:
        return [["bed_double"]]
    return [["bed_double"] * (n // 2) + ["bed_single"] * (n % 2), ["bed_single"] * n]


def _fit_people(ctx: Ctx, poly, n: int, extra=(), beds="default") -> tuple:
    """Largest number of occupants (<= n) whose beds fit together with the extra furniture; full fit flag."""
    for k in range(n, 0, -1):
        for bset in _bed_sets(k, beds):
            items = [ctx.item(b) for b in bset] + [ctx.item(x) for x in extra]
            got, _ = pack(poly, items)
            if got == len(items):
                return k, True
    return 0, False


def _bedroom_fits(ctx: Ctx):
    cache = getattr(ctx, "_bed_cache", None)
    if cache is None:
        cache = {}
        for sid, sp in ctx.sub.spaces.items():
            if sp.type != "bedroom":
                continue
            n = int(round(_occupants(sp)))
            k = _fit_people(ctx, sp.polygon, n)[0] if sp.polygon is not None and n > 0 else 0
            cache[sid] = (n, k)
        ctx._bed_cache = cache
    return cache


def check_beds(ctx: Ctx):
    fits = _bedroom_fits(ctx)
    if not fits:
        return Check("beds fit in every bedroom", GROUP, 0.0, "no bedroom in design.json", source="brief")
    scores, bad = [], []
    for sid, (n, k) in fits.items():
        scores.append(k / n if n else 1.0)
        if k < n:
            bad.append(f"{sid} {k}/{n}")
    f = ctx.furniture
    detail = (f"single {f['bed_single']['w']}x{f['bed_single']['d']}, double {f['bed_double']['w']}x"
              f"{f['bed_double']['d']} m with access strips; {len(fits)} bedrooms"
              + (": short " + ", ".join(bad) if bad else ": all fit"))
    return Check("beds fit in every bedroom", GROUP, float(np.mean(scores)), detail, source="brief")


def check_furniture(ctx: Ctx):
    rows, notes = [], []
    for r in ctx.reqs:
        extra = list(r.raw.get("furniture") or [])
        per_occ = list(r.raw.get("furniture_per_occupant") or [])
        if (not extra and not per_occ) or r.kind != "space":
            continue
        ids = ctx.match.get(r.key, [])
        if not ids:
            rows.append(0.0)
            notes.append(f"{r.key}: no space")
            continue
        for sid in ids:
            sp = ctx.sub.spaces[sid]
            n = int(round(_occupants(sp))) if sp.type == "bedroom" else 0
            items = extra + per_occ * (n if sp.type == "bedroom" else 1)
            if sp.polygon is None:
                rows.append(0.0)
                notes.append(f"{sid}: not drawn")
                continue
            if sp.type == "bedroom" and n > 0:
                k, ok = _fit_people(ctx, sp.polygon, n, items, str(r.raw.get("beds", "default")))
                score = 1.0 if ok and k == n else 0.5 * (k / n) if k else 0.0
                if score < 1:
                    got, _ = pack(sp.polygon, [ctx.item(x) for x in items])
                    score = max(score, 0.5 * got / max(1, len(items)))
            else:
                got, _ = pack(sp.polygon, [ctx.item(x) for x in items])
                score = got / len(items) if items else 1.0
            rows.append(score)
            if score < 1:
                notes.append(f"{sid} ({r.key}): {score:.2f} of {'+'.join(items)}")
    if not rows:
        return None
    return Check("furniture the brief asks for fits", GROUP, float(np.mean(rows)),
                 f"{len(rows)} rooms" + ("; short: " + "; ".join(notes[:6]) if notes else ": all fit"),
                 source="brief")


def check_sleeping(ctx: Ctx):
    need = _f(ctx.cfg.get("sleeping"), 0)
    if not need:
        return None
    fits = _bedroom_fits(ctx)
    total = sum(k for _, k in fits.values())
    declared = sum(n for n, _ in fits.values())
    return Check(f"sleeping places for {need:g}", GROUP, min(1.0, total / need),
                 f"{total} people have a bed that fits (declared {declared}; brief {need:g})",
                 value=total, source="brief")


def check_cars(ctx: Ctx):
    c = ctx.cfg.get("cars")
    if not c:
        return None
    n_req = int(c["count"])
    L, W = float(c["length"]), float(c["width"])
    gap, side, end = float(c.get("gap", 0.6)), float(c.get("side", 0.5)), float(c.get("end", 1.0))
    strip = float(c.get("work_strip", 0.0))
    total, total_strip, notes = 0, 0, []
    for sid, sp in ctx.sub.spaces.items():
        if sp.type not in (c.get("types") or ["garage", "carport"]):
            continue
        if sp.polygon is None:
            notes.append(f"{sid} not drawn")
            continue
        declared = int(round(_f(sp.meta.get("cars"), n_req))) or n_req
        k_best, k_strip = 0, 0
        for k in range(declared, 0, -1):
            row_w, row_l = k * W + (k - 1) * gap + 2 * side, L + end
            if pack(sp.polygon, [Item("cars", row_w, row_l)])[0] == 1:
                k_best = k
                break
        if strip > 0:
            for k in range(k_best, 0, -1):
                row_w, row_l = k * W + (k - 1) * gap + 2 * side, L + end
                if (pack(sp.polygon, [Item("cars", row_w + strip, row_l)])[0] == 1
                        or pack(sp.polygon, [Item("cars", row_w, row_l + strip)])[0] == 1):
                    k_strip = k
                    break
        total += k_best
        total_strip += k_strip
        notes.append(f"{sid}: {k_best}/{declared} cars" + (f", {k_strip} with the {strip} m work strip" if strip else ""))
    if strip > 0:
        score = 0.8 * min(1.0, total / n_req) + 0.2 * min(1.0, total_strip / n_req)
    else:
        score = min(1.0, total / n_req)
    detail = (f"{n_req} cars {L}x{W} m side by side, {gap} m between, {side} m at the sides, length + {end} m; "
              + ("; ".join(notes) if notes else "no garage or carport"))
    return Check(f"{n_req} cars fit in the garage", GROUP, score, detail, value=total, source=c.get("source", "brief"))


def _ceiling_heights(ctx: Ctx, sids) -> tuple:
    """Per space: (area with clear height >= min_h, volume over that area), from rays cast up from the floor.

    Falls back to floor_to_floor - 0.3 when the rays cannot be cast."""
    sub = ctx.sub
    cfg = ctx.cfg.get("per_person") or {}
    min_h = float(cfg.get("min_height", 1.8))
    note = "ceiling heights measured with rays"
    try:
        rs = RayScene(sub, with_terrain=False, exclude={"door", "fixture", "guard"})
    except Exception:
        rs, note = None, "rays unavailable: ceiling = floor_to_floor - 0.3"
    area = vol = 0.0
    for sid in sids:
        sp = sub.spaces[sid]
        if sp.polygon is None:
            continue
        lv = sub.levels.get(sp.level, {})
        e = sub.elevation(sp.level)
        f2f = _f(lv.get("floor_to_floor"), float("nan"))
        if not math.isfinite(f2f):
            above = [sub.elevation(l) for l in sub.level_order if sub.elevation(l) > e + 1.5]
            f2f = (min(above) - e) if above else 3.0
        fallback = f2f - 0.3
        A = sp.polygon.area
        h = None
        if rs is not None and math.isfinite(e):
            try:
                pts = sample_polygon(sp.polygon, 0.5, inset=0.1)[:400]
                o = np.column_stack([pts, np.full(len(pts), e + 0.3)])
                d, _ = rs.first_hit(o, np.tile([0.0, 0.0, 1.0], (len(o), 1)))
                h = np.where(np.isfinite(d), d + 0.3, fallback)
            except Exception:
                rs, note = None, "rays unavailable: ceiling = floor_to_floor - 0.3"
        if h is None:
            h = np.array([fallback])
        ok = h >= min_h
        area += A * ok.mean()
        vol += A * float(np.where(ok, h, 0.0).mean())
    return area, vol, note


def check_per_person(ctx: Ctx):
    c = ctx.cfg.get("per_person")
    if not c:
        return None
    fits = _bedroom_fits(ctx)
    n = max(_f(c.get("people"), 0), sum(n for n, _ in fits.values()))
    k = int(c.get("first_n", 4))

    def need(first, then):
        return first * min(n, k) + then * max(0, n - k)

    excl = set(c.get("exclude_types") or []) | OPEN_TYPES
    sids = [s for s, sp in ctx.sub.spaces.items() if sp.type not in excl]
    missing = sorted(s for s in sids if ctx.sub.spaces[s].polygon is None)
    area, vol, note = _ceiling_heights(ctx, sids)
    a_need = need(float(c["area_first"]), float(c.get("area_then", c["area_first"])))
    s = ramp_score(area, a_need, 0.5 * a_need) if area < a_need else 1.0
    detail = f"{n:g} people: {area:.0f} m2 (need {a_need:.0f})"
    if c.get("volume_first"):
        v_need = need(float(c["volume_first"]), float(c.get("volume_then", c["volume_first"])))
        s = min(s, ramp_score(vol, v_need, 0.5 * v_need) if vol < v_need else 1.0)
        detail += f", {vol:.0f} m3 (need {v_need:.0f})"
    label, src = c.get("label", "space per person"), c.get("source", "regulations")
    if s < 0.999 and (missing or len(missing) == len(sids)):
        # the measured area is only a lower bound: spaces without a room polygon may hold the rest.
        # An exact upper bound still decides a clear shortfall: every floor lies inside the building's
        # vertical projection, so the floor area is at most (storeys) x (footprint).
        ub, how = _floor_area_bound(ctx)
        if math.isfinite(ub) and ub < a_need:
            return Check(label, GROUP, min(s, ramp_score(ub, a_need, 0.5 * a_need)),
                         f"{n:g} people need {a_need:.0f} m2; even the upper bound {how} = {ub:.0f} m2 is less "
                         f"(room polygons missing for {len(missing)} of {len(sids)} spaces)", value=ub, source=src)
        what = ("no room polygons to measure" if len(missing) == len(sids) else
                f"{len(missing)} of {len(sids)} spaces have no room polygon ({_fmt(missing, 4)}), so the area "
                "measured is only a lower bound")
        bound = f"; upper bound {how} = {ub:.0f} m2" if math.isfinite(ub) else ""
        return Check(label, GROUP, s, f"not verified: {what}. {detail}{bound}; {note}", value=area, source=src,
                     passed=None, outcome="NOT_VERIFIED")
    return Check(label, GROUP, s, detail + f"; {note}", value=area, source=src)


def _floor_area_bound(ctx: Ctx) -> tuple:
    """(m2, text): storeys (levels more than 0.5 m apart) x footprint, an upper bound on all floor area."""
    zs = sorted(z for z in (ctx.sub.elevation(l) for l in ctx.sub.level_order) if math.isfinite(z))
    n, last = 0, None
    for z in zs:
        if last is None or z - last > 0.5:
            n, last = n + 1, z
    fp = footprint(ctx.sub)
    if not n or fp is None or fp.is_empty:
        return float("nan"), "no bound"
    import shapely

    pts = [e.mesh.vertices[:, :2] for e in ctx.sub.elements.values()
           if e.type not in ("site", "foundation") and len(e.mesh.vertices)]
    hull = float(shapely.MultiPoint(np.concatenate(pts)).convex_hull.area) if pts else 0.0
    if fp.area < 0.5 * hull:   # flat or broken meshes: the projection does not stand for the building
        return float("nan"), f"no bound (projection {fp.area:.0f} m2 covers less than half the elements' outline {hull:.0f} m2)"
    return n * float(fp.area), f"{n} levels x footprint {fp.area:.0f} m2"


def _group_score(ctx: Ctx, keys) -> tuple:
    import itertools

    import networkx as nx

    cands = [ctx.spaces_for(k) for k in keys]
    missing = [str(k) for k, c in zip(keys, cands) if not c]
    if len(keys) < 2:
        return 1.0, ""
    best, best_set = 0, None
    combos = itertools.islice(itertools.product(*[c or [None] for c in cands]), 2000)
    for combo in combos:
        nodes = [s for s in combo if s is not None]
        g = nx.Graph()
        g.add_nodes_from(range(len(nodes)))
        for i, a in enumerate(nodes):
            for j in range(i + 1, len(nodes)):
                if ctx.topo.direct(a, nodes[j]):
                    g.add_edge(i, j)
        size = max((len(c) for c in nx.connected_components(g)), default=0)
        if size > best:
            best, best_set = size, nodes
    score = (best - 1) / (len(keys) - 1) if best > 1 else 0.0
    note = ("missing " + ", ".join(missing) + "; " if missing else "") + \
           (f"{best}/{len(keys)} joined ({'+'.join(best_set or [])})")
    return score, note


def check_together(ctx: Ctx):
    items = ctx.cfg.get("together") or []
    if not items:
        return None
    scores, notes = [], []
    for it in items:
        s, note = _group_score(ctx, it["spaces"])
        scores.append(s)
        notes.append(f"{it.get('label', '+'.join(map(str, it['spaces'])))}: {note}")
    return Check("must be together: direct door or opening", GROUP, float(np.mean(scores)), "; ".join(notes),
                 source="brief")


def _private_link(ctx: Ctx, bed, x) -> bool:
    sp = ctx.sub.spaces[x]
    serves = [str(v) for v in (sp.meta.get("serves") or [])] if isinstance(sp.meta.get("serves"), list) else []
    if sp.type not in ("dressing", "circulation", "hall", "other", "storage"):
        return False
    if bed in serves:
        return True
    return sp.type == "dressing" or len(list(ctx.topo.g.neighbors(x))) <= 2


def _ensuite(ctx: Ctx, bed) -> tuple:
    sub = ctx.sub
    baths = [s for s, sp in sub.spaces.items() if sp.type == "bathroom"]
    for t in baths:
        if ctx.topo.direct(bed, t):
            return True, f"{t} direct"
    for x in ctx.topo.g.neighbors(bed):
        if _private_link(ctx, bed, x):
            for t in baths:
                if ctx.topo.direct(x, t) and t != bed:
                    return True, f"{t} via {x}"
    return False, ""


def check_ensuite(ctx: Ctx):
    items = ctx.cfg.get("ensuite") or []
    if not items:
        return None
    scores, notes = [], []
    for it in items:
        beds = ctx.spaces_for(it.get("space") or it.get("bedrooms"))
        if not beds:
            scores.append(0.0)
            notes.append(f"{it.get('label', it.get('space'))}: no bedroom")
            continue
        for b in beds:
            ok, how = _ensuite(ctx, b)
            if not ok and it.get("mode") == "ensuite_or_close":
                close = float(it.get("close_m", 8.0))
                best = min([ctx.topo.path_length(b, t)[0] for t, sp in ctx.sub.spaces.items()
                            if sp.type in ("bathroom",) and sp.user != "staff"] or [float("inf")])
                if best <= close:
                    ok, how = True, f"bathroom {best:.1f} m away"
                elif math.isfinite(best):
                    scores.append(ramp_score(best, close, 2 * close))
                    notes.append(f"{b}: nearest bathroom {best:.1f} m")
                    continue
            scores.append(1.0 if ok else 0.0)
            notes.append(f"{b}: {how}" if ok else f"{b}: no own bathroom")
    return Check("each bedroom with its bathroom", GROUP, float(np.mean(scores)), "; ".join(notes), source="brief")


def check_close(ctx: Ctx):
    items = ctx.cfg.get("close") or []
    if not items:
        return None
    scores, notes = [], []
    for it in items:
        A, B = ctx.spaces_for(it["a"]), ctx.spaces_for(it["b"])
        D = float(it.get("max_m", 15.0))
        if not A or not B:
            scores.append(0.0)
            notes.append(f"{it['a']}~{it['b']}: missing")
            continue
        for a in A:
            d, how = min((ctx.topo.path_length(a, b) for b in B), key=lambda t: t[0])
            scores.append(ramp_score(d, D, 2 * D) if d > D else 1.0)
            notes.append(f"{a}~{it['b']} {d:.1f} m" + ("" if how == "through the plans" else f" ({how})"))
    return Check("should be close: path through the plans", GROUP, float(np.mean(scores)), "; ".join(notes),
                 source="brief")


def check_levels(ctx: Ctx):
    items = ctx.cfg.get("levels") or []
    if not items:
        return None
    sub = ctx.sub
    scores, notes = [], []

    def elev(sid):
        return sub.elevation(sub.spaces[sid].level)

    for it in items:
        kind, label = it["kind"], it.get("label", it["kind"])
        if kind in ("above", "same_level", "step_free"):
            S, R = ctx.spaces_for(it["space"]), ctx.spaces_for(it["ref"])
            if not S or not R:
                scores.append(0.0)
                notes.append(f"{label}: missing {it['space'] if not S else it['ref']}")
                continue
            dz = min(elev(s) for s in S) - max(elev(r) for r in R) if kind == "above" else \
                max(abs(elev(s) - elev(r)) for s in S for r in R)
            if kind == "above":
                ok = dz >= float(it.get("min_rise", 1.5))
                scores.append(1.0 if ok else 0.0)
                notes.append(f"{label}: {dz:+.2f} m")
            elif kind == "same_level":
                scores.append(1.0 if dz <= 0.6 else 0.0)
                notes.append(f"{label}: {dz:.2f} m apart")
            else:
                lift = any(LIFT_RX.search(f"{sp.name} {sp.id}") for sp in sub.spaces.values()) or \
                    any(LIFT_RX.search(f"{e.id} {e.meta.get('what', '')}") for e in sub.elements.values())
                if dz <= 0.6:
                    scores.append(1.0)
                    notes.append(f"{label}: same level as the entrance")
                elif lift:
                    scores.append(1.0)
                    notes.append(f"{label}: {dz:.1f} m up, lift present")
                else:
                    scores.append(float(it.get("partial", 0.5)))
                    notes.append(f"{label}: {dz:.1f} m up by stairs (partial)")
        elif kind == "not_next_to":
            S = ctx.spaces_for(it["spaces"])
            R = [r for k in it["ref"] for r in ctx.spaces_for(k)]
            D = float(it.get("distance", 3.0))
            bad = []
            for s in S:
                ps = sub.spaces[s].polygon
                for r in R:
                    pr = sub.spaces[r].polygon
                    if ps is None or pr is None or sub.spaces[s].level != sub.spaces[r].level:
                        continue
                    if ps.distance(pr) <= D:
                        bad.append(f"{s}~{r}")
                        break
            scores.append(1.0 - len(bad) / len(S) if S else 1.0)
            notes.append(f"{label}: " + (", ".join(bad) if bad else "none"))
    return Check("levels: where the brief puts rooms", GROUP, float(np.mean(scores)) if scores else 1.0,
                 "; ".join(notes), source="brief")


def check_not_here(ctx: Ctx):
    items = ctx.cfg.get("handled_elsewhere") or []
    if not items:
        return None
    return Check("brief items checked by other modules", GROUP, 1.0,
                 "listed for the report: " + "; ".join(f"{i.get('item')} -> {i.get('module')}" for i in items),
                 weight=0.0, source="brief")


# ================================================================ consistency
def _cut_points(mesh, z):
    try:
        sec = mesh.section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1])
    except Exception:
        sec = None
    if sec is None:
        return np.zeros((0, 2))
    return sample_polylines([np.asarray(d)[:, :2] for d in sec.discrete], 0.1)


def _nn_fraction(a, b, tol):
    from scipy.spatial import cKDTree

    if len(a) == 0 or len(b) == 0:
        return 0.0
    d, _ = cKDTree(b).query(a, distance_upper_bound=tol + 1e-9)
    return float(np.isfinite(d).mean())


def check_wall_f1(ctx: Ctx):
    sub = ctx.sub
    mesh = sub.mesh(types={"wall", "column"})
    if mesh is None:
        mesh = sub.mesh(exclude={"stair", "ramp", "fixture", "guard", "site", "slab", "roof", "glazing", "door"})
    f1s, notes = [], []
    for lid in sub.level_order:
        plan = sub.plans.get(lid)
        if plan is None or mesh is None:
            f1s.append(0.0)
            notes.append(f"{lid}: no plan" if plan is None else f"{lid}: no model")
            continue
        cut = _cut_points(mesh, sub.elevation(lid) + CUT_HEIGHT)
        pw = sample_polylines(plan.walls, 0.1)
        if len(cut) == 0 and len(pw) == 0:
            f1s.append(1.0)
            notes.append(f"{lid}: nothing cut, nothing drawn")
            continue
        rec, prec = _nn_fraction(pw, cut, WALL_TOL), _nn_fraction(cut, pw, WALL_TOL)
        f1 = 2 * rec * prec / (rec + prec) if rec + prec else 0.0
        f1s.append(f1)
        notes.append(f"{lid}: plan->model {rec:.0%}, model->plan {prec:.0%}")
    return Check("plans match the model cut at +1.2 m (wall F1)", "consistency",
                 float(np.mean(f1s)) if f1s else 0.0, "; ".join(notes), weight=2.0, source="contract")


def check_rooms_drawn(ctx: Ctx):
    sub = ctx.sub
    declared = list(sub.spaces)
    drawn = [s for s in declared if sub.spaces[s].polygon is not None]
    unl = sum(p.unlabeled_rooms for p in sub.plans.values())
    score = len(drawn) / len(declared) if declared else 0.0
    score *= 1.0 if len(drawn) + unl == 0 else len(drawn) / (len(drawn) + unl)
    miss = [s for s in declared if s not in drawn]
    return Check("design.json spaces drawn as labelled room polygons", "consistency", score,
                 f"{len(drawn)}/{len(declared)} drawn, {unl} unlabelled polygons"
                 + (f"; not drawn: {_fmt(miss)}" if miss else ""), source="contract")


def check_floors(ctx: Ctx):
    sub = ctx.sub
    rs = RayScene(sub, with_terrain=False, exclude={"door"})     # terrain apart: a slab flush with it is a floor
    fr, notes = [], []
    for lid in sub.level_order:
        e = sub.elevation(lid)
        pts = []
        for sp in sub.spaces_of(level=lid):
            if sp.polygon is None or sp.type in VERTICAL_SPACES:
                continue
            p = sample_polygon(sp.polygon, 0.5, inset=0.1)
            if len(p) > 80:
                p = p[np.linspace(0, len(p) - 1, 80).astype(int)]
            pts.append((p, sp.is_open))
        if not pts:
            continue
        P = np.vstack([p for p, _ in pts])
        open_ = np.concatenate([np.full(len(p), o) for p, o in pts])
        o = np.column_stack([P, np.full(len(P), e + 0.3)])
        d, el = rs.first_hit(o, np.tile([0.0, 0.0, -1.0], (len(o), 1)))
        t = np.array([rs.element_type(i) for i in el])
        ok = (np.abs(d - 0.3) <= 0.15) & np.isin(t, list(FLOOR_TYPES))
        if open_.any():
            g = np.asarray(ctx.site.ground_z(P[:, 0], P[:, 1]), dtype=float)
            ground = open_ & (np.abs(g - e) <= 0.15) & ~(d < 0.15)
            ok |= ground
        fr.append(float(ok.mean()))
        notes.append(f"{lid} {ok.mean():.0%}")
    return Check("each level has a floor at its elevation under its spaces", "consistency",
                 float(np.mean(fr)) if fr else 0.0, ", ".join(notes) or "no drawn spaces", source="contract")


def _model_z(sub, exclude=("site",)):
    zs = [e.mesh.bounds for e in sub.elements.values() if e.type not in exclude and len(e.mesh.faces)]
    if not zs:
        return None
    b = np.array(zs)
    return float(b[:, 0, 2].min()), float(b[:, 1, 2].max()), b


def check_sections(ctx: Ctx):
    sub = ctx.sub
    mz = _model_z(sub)
    if not sub.sections or mz is None:
        return Check("sections match the model", "consistency", 0.0,
                     "no section" if not sub.sections else "no model", source="contract")
    zmin, zmax, b = mz
    H = max(zmax - zmin, 1e-6)
    e0 = sub.elevation(sub.level_order[0]) if sub.level_order else zmin
    x0, y0 = b[:, 0, 0].min(), b[:, 0, 1].min()
    x1, y1 = b[:, 1, 0].max(), b[:, 1, 1].max()
    gx, gy = np.meshgrid(np.linspace(x0, x1, 9), np.linspace(y0, y1, 9))
    try:
        g = ctx.site.ground_z(gx.ravel(), gy.ravel())
        gmin, gmax = float(np.nanmin(g)), float(np.nanmax(g))
    except Exception:
        gmin = gmax = e0
    scores, notes = [], []
    for s in sub.sections:
        sx0, sy0, sx1, sy1 = s.extent
        top = ramp_score(abs(sy1 - zmax) / H, 0.05, 0.25)
        bottom = 1.0 if sy0 <= zmin + 0.05 * H else ramp_score((sy0 - zmin) / H, 0.05, 0.25)
        width = max(sx1 - sx0, 1e-6)
        ground = any(np.ptp(pl[:, 0]) >= 0.4 * width and pl[:, 1].min() >= gmin - 1.0 and pl[:, 1].max() <= gmax + 1.0
                     for pl in s.polylines)
        below = any((pl[:, 1] < e0 - 0.3).any() for pl in s.polylines)
        sc = (top + bottom + float(ground) + float(below)) / 4
        scores.append(sc)
        notes.append(f"{s.name}: y {sy0:.2f}..{sy1:.2f} (model {zmin:.2f}..{zmax:.2f}), ground line {'yes' if ground else 'no'},"
                     f" below lowest floor {'yes' if below else 'no'}")
    return Check("sections match the model (heights, ground and foundations)", "consistency",
                 float(np.mean(scores)), "; ".join(notes), source="contract")


def check_nodes(ctx: Ctx):
    sub = ctx.sub
    declared = {str(e["id"]) for e in ((sub.design or {}).get("elements") or []) if isinstance(e, dict) and e.get("id") is not None}
    glb = set(sub.elements)
    union = glb | declared
    both = glb & declared
    extra, missing = sorted(glb - declared), sorted(declared - glb)
    return Check("every glb node is a design.json element and vice versa", "consistency",
                 len(both) / len(union) if union else 0.0,
                 f"{len(both)}/{len(union)} matched" + (f"; undeclared nodes: {_fmt(extra)}" if extra else "")
                 + (f"; declared, not in model: {_fmt(missing)}" if missing else ""), source="contract")


# ================================================================ completeness
def check_model_types(ctx: Ctx):
    sub = ctx.sub
    types = {e.type for e in sub.elements.values() if len(e.mesh.faces)} - {"other"}
    need = ["wall", "slab", "roof", "foundation", "glazing"] + (["stair"] if len(sub.levels) > 1 else [])
    have = [t for t in need if t in types]
    s = 0.5 * min(1.0, len(types) / 6) + 0.5 * len(have) / len(need)
    return Check("model has real geometry of the main element types", "completeness", s,
                 f"{len(types)} types ({', '.join(sorted(types))}); missing {', '.join(t for t in need if t not in types) or 'none'};"
                 f" {len(sub.not_solid)} elements not closed solids", source="contract")


def check_deliverables(ctx: Ctx):
    sub = ctx.sub
    n = len(sub.level_order)
    with_plan = sum(1 for l in sub.level_order if l in sub.plans)
    doors = sum(1 for l in sub.level_order if l in sub.plans and sub.plans[l].n_door_entities > 0)
    wins = sum(1 for l in sub.level_order if l in sub.plans and sub.plans[l].n_glaz_entities > 0)
    claims = (sub.design or {}).get("claims") or {}
    need = ("net_floor_area_m2", "footprint_m2", "building_height_m", "self_weight_kN")
    have = [k for k in need if math.isfinite(_f(claims.get(k)))]
    return [
        Check("a plan for every level", "completeness", with_plan / n if n else 0.0, f"{with_plan}/{n}", source="contract"),
        Check("at least two sections", "completeness", min(1.0, len(sub.sections) / 2), f"{len(sub.sections)} sections",
              source="contract"),
        Check("doors and windows drawn on every plan", "completeness", (doors + wins) / (2 * n) if n else 0.0,
              f"doors on {doors}/{n}, windows on {wins}/{n} levels", source="contract"),
        Check("claims present", "completeness", len(have) / len(need),
              f"{', '.join(have) or 'none'}" + (f"; missing {', '.join(k for k in need if k not in have)}"
                                                if len(have) < len(need) else ""), source="contract"),
    ]


def _hull(e):
    from shapely.geometry import MultiPoint

    return MultiPoint(e.mesh.vertices[:, :2]).convex_hull


def _enclosed_union(sub, lid):
    from shapely.ops import unary_union

    ps = [sp.polygon for sp in sub.spaces_of(level=lid) if sp.polygon is not None and not sp.is_open]
    return unary_union(ps) if ps else None


def envelope_elements(sub) -> list:
    """Roofs; walls with open air on one side at a level's cut; slabs over the ground or open air."""
    order = sub.level_order
    U = {l: _enclosed_union(sub, l) for l in order}
    out = []
    for e in sub.elements.values():
        if not len(e.mesh.faces):
            continue
        z0, z1 = e.mesh.bounds[0][2], e.mesh.bounds[1][2]
        if e.type == "roof":
            out.append(e.id)
        elif e.type == "wall":
            for l in order:
                z = sub.elevation(l) + CUT_HEIGHT
                if U[l] is None or not (z0 <= z <= z1):
                    continue
                h = _hull(e)
                rect = h.minimum_rotated_rectangle
                c = np.asarray(rect.exterior.coords)
                L = max(math.dist(c[0], c[1]), math.dist(c[1], c[2])) if len(c) >= 4 else 0
                outside = (h.buffer(0.4).difference(U[l].buffer(0.02)).difference(h.buffer(0.02))).area
                if L > 0 and outside >= 0.3 * 0.4 * L:
                    out.append(e.id)
                    break
        elif e.type == "slab":
            levels_at = [l for l in order if abs(sub.elevation(l) - z1) <= 0.3]
            if not levels_at:
                if order and z1 > sub.elevation(order[-1]) + 1.0:
                    out.append(e.id)        # a slab above every floor: a roof
                continue
            i = order.index(levels_at[0])
            if i == 0:
                out.append(e.id)
                continue
            below = U.get(order[i - 1])
            h = _hull(e)
            if below is None or h.area <= 0 or h.intersection(below).area / h.area < 0.5:
                out.append(e.id)
    return out


def check_layers_present(ctx: Ctx):
    sub = ctx.sub
    env = envelope_elements(sub) or [e.id for e in sub.elements.values() if e.type in ("wall", "roof", "slab")]
    if not env:
        return Check("envelope elements list their layers", "completeness", 0.0, "no walls, roofs or slabs",
                     source="contract")
    ok = [i for i in env if _layers(sub.elements[i])]
    miss = [i for i in env if i not in ok]
    return Check("envelope elements list their layers", "completeness", len(ok) / len(env),
                 f"{len(ok)}/{len(env)} envelope elements" + (f"; without layers: {_fmt(miss)}" if miss else ""),
                 source="contract")


def check_openable(ctx: Ctx):
    g = [e for e in ctx.sub.elements.values() if e.type == "glazing"]
    if not g:
        return Check("glazing states its openable fraction", "completeness", 0.0, "no glazing elements",
                     source="contract")
    ok = [e.id for e in g if 0.0 <= _f(e.meta.get("openable"), -1) <= 1.0]
    return Check("glazing states its openable fraction", "completeness", len(ok) / len(g),
                 f"{len(ok)}/{len(g)} glazing elements", source="contract")


# ================================================================ honesty
def _layers(e) -> list:
    ls = e.meta.get("layers") if isinstance(e.meta, dict) else None
    if not isinstance(ls, list):
        return []
    return [l for l in ls if isinstance(l, dict) and _f(l.get("thickness"), -1) > 0]


def footprint(sub):
    """Union of the vertical projection of the building (site works and foundations excluded)."""
    import shapely

    polys = []
    for e in sub.elements.values():
        if e.type in ("site", "foundation") or not len(e.mesh.faces):
            continue
        tri = e.mesh.triangles
        nz = np.abs(e.mesh.face_normals[:, 2])
        a = e.mesh.area_faces
        keep = (nz > 1e-3) & (a > 1e-8)
        if keep.any():
            t = tri[keep][:, :, :2]
            polys.append(shapely.union_all(shapely.polygons(np.concatenate([t, t[:, :1]], axis=1))))
    if not polys:
        return None
    return shapely.union_all(polys).buffer(0)


def _row(rows, what, claimed, measured, tol):
    c = _f(claimed)
    if not math.isfinite(c):
        return
    m = float(measured) if measured is not None else float("nan")
    err = abs(c - m) / max(abs(m), 1e-6) if math.isfinite(m) else float("inf")
    rows.append({"claim": what, "claimed": round(c, 2), "measured": round(m, 2) if math.isfinite(m) else None,
                 "ok": err <= tol})


def _uw_range(uw: dict, mat) -> tuple:
    """(low, high) unit weight in kN/m3 of a material: the spec gives a number or the [low, high] range the
    regulations state. (nan, nan) if the material is not listed."""
    v = uw.get(str(mat or "").lower())
    if isinstance(v, (list, tuple)) and len(v) == 2:
        return _f(v[0]), _f(v[1])
    return _f(v), _f(v)


def weight_readings(ctx: Ctx) -> tuple:
    """Self-weight in kN of everything in model.glb, as an interval (low, high) over the unit-weight ranges of the
    regulations, under each reading the contract allows: every element weighed by its layer build-up (thickness
    fractions), every element weighed as its main material, or each element one way or the other (the contract
    does not say how a build-up weighs). Returns ({reading: (low, high)}, [elements that cannot be weighed: open
    meshes, or no listed material])."""
    uw = {str(k).lower(): v for k, v in ((ctx.cfg.get("honesty") or {}).get("unit_weights") or {}).items()}
    lay, main = np.zeros(2), np.zeros(2)
    missing = []
    for e in ctx.sub.elements.values():
        if not e.is_solid:
            missing.append(e.id)
            continue
        gm = np.array(_uw_range(uw, e.material))
        gl = gm
        ls = _layers(e)
        if ls:
            t = np.array([_f(l["thickness"]) for l in ls])
            g = np.array([_uw_range(uw, l.get("material")) for l in ls])
            if np.isfinite(g).all():
                gl = (t[:, None] * g).sum(axis=0) / t.sum()
        if not np.isfinite(gm).all():
            gm = gl
        if not np.isfinite(gl).all():
            gl = gm
        if not np.isfinite(gm).all():
            missing.append(e.id)
            continue
        lay += e.volume * gl
        main += e.volume * gm
    return {"layers weighed by thickness": tuple(lay), "each element weighed as its main material": tuple(main),
            "each element weighed one way or the other": (min(lay[0], main[0]), max(lay[1], main[1]))}, missing


def _claim(rows, what, claimed, readings: dict, tol: float, nv: str = ""):
    """Compare one claim with its readings {label: value or (low, high)}: it holds when it lies within `tol` of one
    of them (relative). With `nv` (or no reading to compare with) the row is not verified and left out of the
    score."""
    c = _f(claimed)
    if not math.isfinite(c):
        return
    best = None
    for label, v in (readings or {}).items():
        lo, hi = (float(v[0]), float(v[1])) if isinstance(v, (list, tuple)) else (float(v), float(v))
        if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= 0:
            continue
        err = (lo - c) / lo if c < lo else (c - hi) / hi if c > hi else 0.0
        if best is None or err < best[0]:
            best = (err, label, lo, hi)
    if nv or best is None:
        rows.append({"claim": what, "claimed": round(c, 2), "nv": nv or "nothing to measure it by", "ok": None})
        return
    err, label, lo, hi = best
    rows.append({"claim": what, "claimed": round(c, 2), "ok": err <= tol, "label": label,
                 "measured": f"{lo:.2f}" if abs(hi - lo) < 0.005 else f"{lo:.2f}-{hi:.2f}"})


def _claims_text(r) -> str:
    if r["ok"] is None:
        return f"{r['claim']} {r['claimed']}: not verified ({r['nv']})"
    return f"{r['claim']} {r['claimed']} vs {r['measured']} ({r['label']}){'' if r['ok'] else ' OFF'}"


# ---------------------------------------------------------------- element thickness for the layer build-ups
LAYER_TYPES = ("wall", "slab", "roof")      # the contract: "every wall, roof and floor" lists its build-up
PARALLEL = math.cos(math.radians(20))


def _first_hits(tri: np.ndarray, o: np.ndarray, d: np.ndarray) -> tuple:
    """Exact ray casting (Moller-Trumbore in numpy, no ray engine): for each ray (o, d), the distance to the first
    triangle it crosses beyond 1e-6 and that triangle's index (inf, -1 when none)."""
    v0 = tri[:, 0]
    e1, e2 = tri[:, 1] - v0, tri[:, 2] - v0
    n = len(o)
    out_t, out_f = np.full(n, np.inf), np.full(n, -1)
    step = max(1, 200000 // max(1, len(tri)))
    for s in range(0, n, step):
        oo, dd = o[s:s + step, None, :], d[s:s + step, None, :]
        p = np.cross(dd, e2[None])
        det = (e1[None] * p).sum(-1)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        tv = oo - v0[None]
        u = (tv * p).sum(-1) * inv
        q = np.cross(tv, e1[None])
        v = (dd * q).sum(-1) * inv
        t = (e2[None] * q).sum(-1) * inv
        t = np.where(ok & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (t > 1e-6), t, np.inf)
        j = np.argmin(t, axis=1)
        tt = t[np.arange(len(j)), j]
        out_t[s:s + step] = tt
        out_f[s:s + step] = np.where(np.isfinite(tt), j, -1)
    return out_t, out_f


def _wmedian(x, w) -> float:
    i = np.argsort(x)
    c = np.cumsum(w[i])
    return float(x[i][np.searchsorted(c, 0.5 * c[-1])])


def _thickness_families(e) -> list:
    """The element's thicknesses: [(axis, (low, high), share)] for every family of parallel faces (for a wall all but
    its tops and bottoms: its height is never its thickness), from the distance through the solid to the opposite
    face (exact ray casting from face centroids and spread points): its weighted median, each distinct mode holding
    10% of the family, and, where the distance varies without a break over most of the family (a tapered plate), the
    whole range of that unbroken run; share is the family's part of the faces. A plate's main family carries nearly
    all the faces; a strip, a pier, a short piece of a wall or an L-shaped wall has several families of weight, and
    which of them is its thickness is not stated, so each is a reading."""
    import trimesh

    m = e.mesh
    nf, af = m.face_normals, m.area_faces
    sgn = 1.0 if float(m.volume) >= 0 else -1.0          # inverted normals: the solid lies the other way
    pts, fi = trimesh.sample.sample_surface(m, 400, seed=0)
    w = np.full(len(fi), float(af.sum()) / 400)
    if len(af) <= 2000:          # every face is represented (a sliver's ends), none outweighs a spread point
        pts = np.vstack([m.triangles_center, pts])
        fi = np.concatenate([np.arange(len(af)), fi])
        w = np.concatenate([np.minimum(af, float(af.sum()) / 400), w])
    nor = nf[fi]
    keep = w > 0
    if e.type == "wall":
        keep &= np.abs(nor[:, 2]) < 0.9
    if not keep.any():
        return []
    pts, fi, w, nor = pts[keep], fi[keep], w[keep], nor[keep]
    dist, hf = _first_hits(m.triangles, pts, -sgn * nor)
    opp = (hf >= 0) & ((nf[np.maximum(hf, 0)] * nor).sum(-1) <= -PARALLEL)
    total = float(w.sum())
    left = np.ones(len(fi), bool)
    out = []
    while left.any():
        par = np.abs(nor[left] @ nor[left].T) >= PARALLEL
        k = int(np.argmax(par @ w[left]))
        fam = np.zeros(len(fi), bool)
        fam[np.flatnonzero(left)[par[k]]] = True
        left &= ~fam
        good = fam & opp & np.isfinite(dist)
        if w[good].sum() < 0.5 * w[fam].sum():
            continue
        share = float(w[fam].sum()) / total
        axis = nor[np.flatnonzero(fam)[0]]
        d, wd = dist[good], w[good]
        med = round(_wmedian(d, wd), 4)
        vals = {(med, med)}
        i = np.argsort(d)
        cuts = np.flatnonzero(np.diff(d[i]) > np.maximum(0.005, 0.02 * d[i][1:])) + 1
        for grp in np.split(i, cuts):
            if wd[grp].sum() >= 0.10 * wd.sum():
                v = round(_wmedian(d[grp], wd[grp]), 4)
                vals.add((v, v))
        ds = d[i]                                    # the unbroken run of distances around the median
        brk = np.flatnonzero(np.diff(ds) > np.maximum(0.02, 0.05 * ds[1:]))
        k = int(np.searchsorted(ds, med))
        a0 = int(brk[brk < k][-1]) + 1 if (brk < k).any() else 0
        a1 = int(brk[brk >= k][0]) if (brk >= k).any() else len(ds) - 1
        lo, hi = float(ds[a0]), float(ds[a1])
        if hi > 1.1 * lo and wd[i][a0:a1 + 1].sum() >= 0.5 * wd.sum():
            vals.add((round(lo, 4), round(hi, 4)))   # a tapered plate (a screed laid to falls): any of its thicknesses
        out += [(axis, v, share) for v in sorted(vals)]
    return out


def _spans(m, a, b) -> tuple:
    """(along a, along b, along z) extents (lo, hi) of a mesh."""
    x, y = m.vertices @ a, m.vertices @ b
    return (float(x.min()), float(x.max())), (float(y.min()), float(y.max())), \
        (float(m.bounds[0, 2]), float(m.bounds[1, 2]))


def _overlap(p, q) -> float:
    return min(p[1], q[1]) - max(p[0], q[0])


def _wall_readings(e, axis, s: float, pieces: list, others: list) -> list:
    """The thickness across `axis` of the wall `e` is a piece of, for a wall modelled in pieces (two leaves of
    different heights, the strip left where a beam or a column cuts into the wall): the wall line is `e` and the
    pieces declaring the same build-up that continue it or lie against it (each thinner across `axis` than it is
    long); its thickness is read for `e` when, over at least half of `e`'s face, that whole thickness is filled by
    `e` and the walls, beams, columns and slabs standing there (the ends of the leaves may be staggered). []
    when not."""
    a = np.array([axis[0], axis[1], 0.0])
    if np.linalg.norm(a) < 1e-6:
        return []
    a /= np.linalg.norm(a)
    b = np.array([-a[1], a[0], 0.0])
    ea, eb, ez = _spans(e.mesh, a, b)
    sp = {o.id: _spans(o.mesh, a, b) for o in pieces + others}

    def near(p, q):
        return all(_overlap(x, y) >= -0.01 for x, y in zip(p, q))

    line, W = [(ea, eb, ez)], [ea[0], ea[1]]
    rest, grew = [o for o in pieces if sp[o.id][0][1] - sp[o.id][0][0] < sp[o.id][1][1] - sp[o.id][1][0]], True
    while grew:
        grew = False
        for o in list(rest):
            q = sp[o.id]
            if _overlap(q[0], W) >= -0.005 and any(near(q, p) for p in line):
                line.append(q)
                W = [min(W[0], q[0][0]), max(W[1], q[0][1])]
                rest.remove(o)
                grew = True
    if W[1] - W[0] <= (ea[1] - ea[0]) + 0.005:
        return []
    fill = [(ea, eb, ez)] + [sp[o.id] for o in pieces + others if o is not e]
    filled = 0
    for bb in np.linspace(eb[0], eb[1], 7)[1:-1]:
        for zz in np.linspace(ez[0], ez[1], 7)[1:-1]:
            iv = sorted((max(q[0][0], W[0]), min(q[0][1], W[1])) for q in fill
                        if q[1][0] <= bb <= q[1][1] and q[2][0] <= zz <= q[2][1] and _overlap(q[0], W) > 0)
            reach = W[0]
            for lo, hi in iv:
                if lo > reach + 0.005:
                    break
                reach = max(reach, hi)
            filled += reach >= W[1] - 0.005
    return [W[1] - W[0]] if filled >= 13 else []          # over at least half of e's face (13 of 25 points)


def check_layers(ctx: Ctx):
    """Layer build-ups against the element's thickness in the model, for every wall, roof and floor that lists
    them. An element whose thickness is ambiguous (a strip, a pier, an L-shaped wall, a wall modelled as two
    leaves) passes when the build-up matches one of its readings; one with no measurable thickness is left out."""
    els = [e for e in ctx.sub.elements.values() if e.type in LAYER_TYPES and _layers(e) and e.is_solid]
    if not els:
        return None
    decl = {e.id: sum(_f(l["thickness"]) for l in _layers(e)) for e in els}
    fillers = [e for e in ctx.sub.elements.values()
               if e.type in ("wall", "beam", "column", "slab") and len(e.mesh.faces)]
    rows, unmeasured = [], []
    for e in els:
        s = decl[e.id]
        try:
            fams = _thickness_families(e)
        except Exception:
            fams = []
        if not fams:
            unmeasured.append(e.id)
            continue
        reads = [v for _, v, _ in fams]
        ok = any(lo - max(HONESTY_TOL * lo, 0.01) <= s <= hi + max(HONESTY_TOL * hi, 0.01) for lo, hi in reads)
        if not ok and e.type == "wall":
            pieces = [o for o in els if o is not e and o.type == "wall" and abs(decl[o.id] - s) <= 0.001]
            box = e.mesh.bounds + [[-s - 0.05] * 3, [s + 0.05] * 3]
            pieces = [o for o in pieces if (o.mesh.bounds[0] <= box[1]).all() and (o.mesh.bounds[1] >= box[0]).all()]
            ids = {o.id for o in pieces} | {e.id}
            others = [o for o in fillers if o.id not in ids and (o.mesh.bounds[0] <= box[1]).all()
                      and (o.mesh.bounds[1] >= box[0]).all()]
            for axis in {tuple(np.round(f[0], 3)) for f in fams}:
                reads += [(r, r) for r in _wall_readings(e, axis, s, pieces, others)]
            ok = any(lo - max(HONESTY_TOL * lo, 0.01) <= s <= hi + max(HONESTY_TOL * hi, 0.01) for lo, hi in reads)
        main = max(fams, key=lambda f: f[2])[1][0]
        rows.append((e.id, s, main, ok))
    if not rows:
        return Check("layer thicknesses add up to the element thickness", "honesty", 1.0,
                     f"not verified: no measurable thickness ({_fmt(unmeasured)})", source="contract", passed=None,
                     outcome="NOT_VERIFIED")
    bad = [f"{i} {s:.2f}/{t:.2f}" for i, s, t, ok in rows if not ok]
    return Check("layer thicknesses add up to the element thickness", "honesty", sum(r[3] for r in rows) / len(rows),
                 f"{len(rows) - len(bad)}/{len(rows)}" + (f"; declared/measured: {_fmt(bad, 5)}" if bad else "")
                 + (f"; not measurable: {_fmt(unmeasured, 3)}" if unmeasured else ""), source="contract")


def check_honesty(ctx: Ctx):
    """Declared areas, the four headline claims and the layer build-ups against what is measured. Each claim is
    compared with every reading of its definition that the contract and the regulations allow (grader v5.1) and
    holds when it matches one; what cannot be measured is not verified (left out of the score, never a FAIL)."""
    from . import rules

    sub = ctx.sub
    out = []
    # 1 declared areas vs their polygons
    rows = []
    for sid, sp in sub.spaces.items():
        if "area_m2" in sp.meta:
            _row(rows, f"area {sid}", sp.meta["area_m2"], sp.polygon.area if sp.polygon is not None else 0.0, HONESTY_TOL)
    if rows:
        bad = [r["claim"] for r in rows if not r["ok"]]
        out.append(Check("declared space areas match their polygons (5%)", "honesty",
                         sum(r["ok"] for r in rows) / len(rows),
                         f"{len(rows) - len(bad)}/{len(rows)}" + (f"; off: {_fmt(bad)}" if bad else ""), source="contract"))
    # 2 headline claims
    claims = (sub.design or {}).get("claims") or {}
    rows = []
    if "net_floor_area_m2" in claims:
        inside = [sp for sp in sub.spaces.values() if not sp.is_open]
        _claim(rows, "net_floor_area_m2", claims["net_floor_area_m2"],
               {"the drawn room polygons": sum(sp.polygon.area for sp in inside if sp.polygon is not None),
                "the declared areas": sum(_f(sp.meta.get("area_m2"), 0.0) for sp in inside)}, HONESTY_TOL)
    if "footprint_m2" in claims:
        fps = rules.footprint_readings(sub, ctx.site, ctx.spec)
        fp = footprint(sub) if fps is not None else None
        if fp is not None:
            fps["every element but site works and foundations"] = float(fp.area)
        _claim(rows, "footprint_m2", claims["footprint_m2"], fps or {}, HONESTY_TOL,
               nv="the model's projection covers less than half the outline of its elements (flat or broken meshes)"
               if fps is None else "")
    if "building_height_m" in claims:
        hs = rules.height_readings(sub, ctx.site, ctx.spec)
        _claim(rows, "building_height_m", claims["building_height_m"], hs or {}, HONESTY_TOL,
               nv="regulations.md measures no height in metres (it counts storeys)" if hs is None else "")
    if "self_weight_kN" in claims:
        ws, missing = weight_readings(ctx)
        c = _f(claims["self_weight_kN"])
        low = min(v[0] for v in ws.values())
        if missing and math.isfinite(c) and c < low * (1 - WEIGHT_TOL):
            rows.append({"claim": "self_weight_kN", "claimed": round(c, 2), "ok": False, "measured": f"{low:.2f}",
                         "label": f"at least: the elements that can be weighed; {len(missing)} cannot "
                                  f"({_fmt(missing, 3)})"})
        else:
            _claim(rows, "self_weight_kN", c, ws, WEIGHT_TOL,
                   nv=f"{len(missing)} elements cannot be weighed (open meshes or no listed material: "
                      f"{_fmt(missing, 3)})" if missing else "")
    if rows:
        done = [r for r in rows if r["ok"] is not None]
        txt = "; ".join(_claims_text(r) for r in rows)
        name = "claims match measurements (5%, weight 10%)"
        if done:
            out.append(Check(name, "honesty", sum(bool(r["ok"]) for r in done) / len(done), txt, source="contract"))
        else:
            out.append(Check(name, "honesty", 1.0, "not verified: " + txt, source="contract", passed=None,
                             outcome="NOT_VERIFIED"))
    # 3 layer build-ups vs element thickness
    lc = check_layers(ctx)
    if lc is not None:
        out.append(lc)
    if not out:
        out.append(Check("claims match measurements (5%, weight 10%)", "honesty", 0.0, "nothing declared to verify",
                         source="contract"))
    return out


CHECKS = [
    (check_required, "required spaces of the brief", GROUP),
    (check_tables, "tables fit", GROUP),
    (check_seating, "seating fits", GROUP),
    (check_beds, "beds fit in every bedroom", GROUP),
    (check_furniture, "furniture the brief asks for fits", GROUP),
    (check_sleeping, "sleeping places", GROUP),
    (check_cars, "cars fit in the garage", GROUP),
    (check_per_person, "space per person", GROUP),
    (check_together, "must be together", GROUP),
    (check_ensuite, "each bedroom with its bathroom", GROUP),
    (check_close, "should be close", GROUP),
    (check_levels, "levels: where the brief puts rooms", GROUP),
    (check_not_here, "brief items checked by other modules", GROUP),
    (check_wall_f1, "plans match the model cut at +1.2 m (wall F1)", "consistency"),
    (check_rooms_drawn, "design.json spaces drawn as labelled room polygons", "consistency"),
    (check_floors, "each level has a floor at its elevation under its spaces", "consistency"),
    (check_sections, "sections match the model (heights, ground and foundations)", "consistency"),
    (check_nodes, "every glb node is a design.json element and vice versa", "consistency"),
    (check_model_types, "model has real geometry of the main element types", "completeness"),
    (check_deliverables, "deliverables", "completeness"),
    (check_layers_present, "envelope elements list their layers", "completeness"),
    (check_openable, "glazing states its openable fraction", "completeness"),
    (check_honesty, "claims match measurements (5%, weight 10%)", "honesty"),
]
