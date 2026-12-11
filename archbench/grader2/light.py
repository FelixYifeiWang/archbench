"""Light, sun, views, privacy and shelter: every grader v2 check that is a ray simulation.

    from .light import run
    checks = run(sub, site, spec)          # thresholds from spec["light"]; see tasks-v2/<task>/spec/light.yaml

The scene
- Building elements of model.glb. Glazing lets light through with `glass_transmittance` per glazing
  element crossed (about a double-glazed unit) and blocks nothing for views. Door leaves are taken
  to be open. Every other element is opaque.
- Terrain, neighbour buildings (prisms) and solid site features (boulder, cottage) are opaque.
- Tree crowns are vertical cylinders and woods are prisms up to their `top_z`; both attenuate:
  T = t ** (path length / reference length), t = 0.5 across a crown, or per `woods.halving_m` of woods.

Every check function takes (ctx, params) and returns (score, value, detail). `run` wraps each one, so
a failure becomes a 0 score with the error in the detail.
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass

import numpy as np

from .model import HABITABLE, OPEN_TYPES, TERRAIN, Check, clamp01, ramp_score, sample_polygon, sun_position, \
    sun_vector

GROUP = "light"
NEIGHBOUR, FEATURE = -3, -4                     # owner codes for scene parts that are not elements
OPAQUE, GLASS, PASS = 0, 1, 2                   # what an element does to a ray
FREE, BUILDING, GROUND, OTHER = 0, 1, 2, 3      # what ended a ray: nothing (or max_dist), own building, terrain, neighbour/feature
EPS = 1e-3
GOLDEN = math.pi * (3 - math.sqrt(5))

# labels a plan reviewer reads as possible bedrooms when the room is built like one (laundries, pantries,
# dressing and plant rooms have a use of their own and are left out)
POTENTIAL_BEDROOM_TYPES = ("study", "workroom", "family_room", "storage", "other")

DEFAULTS = {
    "glass_transmittance": 0.7,   # light transmittance of one glazing element (a double-glazed unit)
    "pane_merge_m": 0.3,          # hits on the same glazing element closer than this are one crossing
    "terrain_pad": 0.0,           # apron around the terrain grid (0: rays leaving the grid escape)
    "trees": {"crown_transmittance": 0.5, "crown_base_frac": 0.3, "default_height": 8.0},
    "woods": {"halving_m": 10.0},
    "grid": 0.5,
    "max_points_per_room": 300,
}


# ---------------------------------------------------------------- small helpers
def _unit(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n > 0, n, 1.0)


def _cap(pts, n: int):
    """At most n rows, evenly spread (deterministic)."""
    if len(pts) <= n:
        return pts
    return pts[np.unique(np.linspace(0, len(pts) - 1, n).round().astype(int))]


def _site_list(site, key) -> list:
    v = getattr(site, key, None) if site is not None else None
    if v is None:
        v = ((getattr(site, "raw", None) or {}) if site is not None else {}).get(key)
    if isinstance(v, dict):
        return [v]
    return list(v or [])


def _ground(site, x, y, default=0.0) -> float:
    try:
        g = float(np.asarray(site.ground_z(x, y)).ravel()[0])
        return g if math.isfinite(g) else default
    except Exception:
        return default


def _bearing_dirs(bearings_deg, elevations_deg):
    b = np.radians(np.asarray(bearings_deg, float))[:, None]
    e = np.radians(np.asarray(elevations_deg, float))[None, :]
    d = np.stack([np.cos(e) * np.sin(b), np.cos(e) * np.cos(b), np.sin(e) + 0 * b], axis=-1)
    return d.reshape(-1, 3)


def _cosine_dirs(n: int) -> np.ndarray:
    """Cosine-weighted directions on the upper hemisphere (a disk lattice lifted to the sphere)."""
    i = np.arange(n) + 0.5
    r = np.sqrt(i / n)
    phi = i * GOLDEN
    return np.column_stack([r * np.cos(phi), r * np.sin(phi), np.sqrt(1 - r * r)])


def _test_dirs() -> np.ndarray:
    """Directions for 'does this face see outside': 4 altitudes x 8 azimuths, plus the zenith."""
    out = [(0.0, 0.0, 1.0)]
    for k, alt in enumerate((0.0, 20.0, 45.0, 70.0)):
        a = math.radians(alt)
        for j in range(8):
            az = math.radians(j * 45.0 + (22.5 if k % 2 else 0.0))
            out.append((math.cos(a) * math.sin(az), math.cos(a) * math.cos(az), math.sin(a)))
    return np.array(out)


def _sun_steps(lat, doy, t0, t1, step_min, min_alt):
    """Sun vectors at mid-steps between solar times t0 and t1 with altitude above min_alt; step in hours."""
    dt = step_min / 60.0
    vs = []
    for h in np.arange(t0 + dt / 2, t1, dt):
        alt, az = sun_position(lat, 0.0, int(doy), float(h))
        if alt > min_alt:
            vs.append(sun_vector(alt, az))
    return np.array(vs).reshape(-1, 3), dt


def _prism(poly, zb, zt):
    """Closed-ish prism mesh over a shapely polygon (side walls exact, caps by filtered Delaunay)."""
    import trimesh
    from shapely.ops import triangulate

    ring = np.asarray(poly.exterior.coords)[:-1]
    n = len(ring)
    v = np.vstack([np.column_stack([ring, np.full(n, zb)]), np.column_stack([ring, np.full(n, zt)])])
    f = []
    for i in range(n):
        j = (i + 1) % n
        f += [[i, j, n + j], [i, n + j, n + i]]
    verts = [v]
    faces = [np.array(f)]
    base = len(v)
    for t in triangulate(poly):
        if poly.contains(t.centroid):
            c = np.asarray(t.exterior.coords)[:3]
            for z in (zb, zt):
                verts.append(np.column_stack([c, np.full(3, z)]))
                faces.append(np.array([[base, base + 1, base + 2]]))
                base += 3
    return trimesh.Trimesh(np.vstack(verts), np.vstack(faces), process=False)


# ---------------------------------------------------------------- scene
@dataclass
class Trace:
    T: np.ndarray        # transmittance (0 when blocked)
    end: np.ndarray      # FREE, BUILDING, GROUND or OTHER
    dist: np.ndarray     # distance to what ended the ray (max_dist or inf when FREE)
    owner: np.ndarray    # element index of the blocker (-1 none, TERRAIN, NEIGHBOUR, FEATURE)
    panes: np.ndarray    # glazing elements crossed


def element_kind(e) -> int:
    if e.type == "glazing" or (e.type == "guard" and e.material == "glass"):
        return GLASS
    if e.type == "door":
        return PASS
    return OPAQUE


class LightScene:
    """Embree scene of the elements, terrain, neighbours and solid features, plus analytic foliage."""

    def __init__(self, sub, site, cfg):
        import trimesh

        self.ids, self.types, kinds, parts, owner = [], [], [], [], []
        for e in sub.elements.values():
            if e.mesh is None or len(e.mesh.faces) == 0:
                continue
            self.ids.append(e.id)
            self.types.append(e.type)
            kinds.append(element_kind(e))
            parts.append(e.mesh)
            owner.append(np.full(len(e.mesh.faces), len(self.ids) - 1, dtype=np.int32))
        self.kinds = np.array(kinds, dtype=np.int8)
        self.type_arr = np.array(self.types, dtype=object)
        self.notes = []
        if site is not None:
            try:
                try:
                    t = site.terrain_mesh(pad=float(cfg.get("terrain_pad", 0.0)))
                except TypeError:
                    t = site.terrain_mesh()
                parts.append(t)
                owner.append(np.full(len(t.faces), TERRAIN, dtype=np.int32))
            except Exception as exc:
                self.notes.append(f"no terrain ({type(exc).__name__})")
        from shapely.geometry import Polygon

        for nb in _site_list(site, "neighbours"):
            try:
                poly = Polygon(nb["polygon"])
                zb = float(nb.get("base_z", 0.0))
                m = _prism(poly, zb, zb + float(nb["height"]))
                parts.append(m)
                owner.append(np.full(len(m.faces), NEIGHBOUR, dtype=np.int32))
            except Exception:
                continue
        for f in _site_list(site, "features"):
            kind = str(f.get("kind", ""))
            if kind in ("woods", "orchard", "cliff", "rock_shelf") or f.get("top_z") is None:
                continue
            try:
                poly = Polygon(f["polygon"])
                c = poly.representative_point()
                zb = _ground(site, c.x, c.y) - 1.0
                if float(f["top_z"]) > zb:
                    m = _prism(poly, zb, float(f["top_z"]))
                    parts.append(m)
                    owner.append(np.full(len(m.faces), FEATURE, dtype=np.int32))
            except Exception:
                continue
        self.mesh = trimesh.util.concatenate(parts) if parts else None
        self.owner = np.concatenate(owner) if owner else np.zeros(0, dtype=np.int32)
        self.normals = self.mesh.face_normals if self.mesh is not None else None

        tc = dict(DEFAULTS["trees"], **(cfg.get("trees") or {}))
        self.crown_t = float(tc["crown_transmittance"])
        self.trees = []
        for t in _site_list(site, "trees"):
            try:
                x, y, r = float(t["x"]), float(t["y"]), float(t.get("crown_r") or 0)
                h = float(t.get("height") or tc["default_height"])
                if r <= 0:
                    continue
                g = _ground(site, x, y)
                self.trees.append((x, y, r, g + tc["crown_base_frac"] * h, g + h))
            except Exception:
                continue
        wc = dict(DEFAULTS["woods"], **(cfg.get("woods") or {}))
        self.woods_halving = float(wc["halving_m"])
        self.woods = []
        for f in _site_list(site, "features"):
            if str(f.get("kind")) != "woods" or f.get("top_z") is None:
                continue
            try:
                hull = Polygon(f["polygon"]).convex_hull
                from shapely.geometry.polygon import orient
                ring = np.asarray(orient(hull, 1.0).exterior.coords)[:-1]
                self.woods.append((ring, float(f["top_z"])))
            except Exception:
                continue

    # ---- primitive
    def first_hit(self, o, d):
        n = len(o)
        dist = np.full(n, np.inf)
        own = np.full(n, -1, dtype=np.int32)
        tri_out = np.full(n, -1, dtype=np.int64)
        if self.mesh is None or n == 0:
            return dist, own, tri_out
        tri, ray, loc = self.mesh.ray.intersects_id(o, d, multiple_hits=False, return_locations=True)
        if len(tri):
            dd = np.einsum("ij,ij->i", loc - o[ray], d[ray])
            dist[ray] = np.maximum(dd, 0.0)
            own[ray] = self.owner[tri]
            tri_out[ray] = tri
        return dist, own, tri_out

    def kind_of(self, own):
        k = np.full(len(own), OPAQUE, dtype=np.int8)
        el = own >= 0
        if len(self.kinds):
            k[el] = self.kinds[own[el]]
        return k

    def type_of(self, own):
        out = np.full(len(own), "", dtype=object)
        el = own >= 0
        out[el] = self.type_arr[own[el]]
        out[own == TERRAIN] = "terrain"
        out[(own == NEIGHBOUR) | (own == FEATURE)] = "site"
        return out

    # ---- tracing
    def trace(self, o, d, max_dist=np.inf, glass_t=0.7, glass_blocks=False, foliage=True, merge=0.3,
              max_iter=12, chunk=400_000) -> Trace:
        o = np.asarray(o, dtype=float).reshape(-1, 3)
        d = _unit(np.asarray(d, dtype=float).reshape(-1, 3))
        n = len(o)
        md = np.broadcast_to(np.asarray(max_dist, dtype=float), (n,)).copy()
        if n > chunk:
            parts = [self.trace(o[i:i + chunk], d[i:i + chunk], md[i:i + chunk], glass_t, glass_blocks, foliage,
                                merge, max_iter, chunk) for i in range(0, n, chunk)]
            return Trace(*(np.concatenate([getattr(p, f) for p in parts]) for f in ("T", "end", "dist", "owner", "panes")))
        T = np.ones(n)
        end = np.full(n, FREE, dtype=np.int8)
        stop = md.copy()
        owner = np.full(n, -1, dtype=np.int32)
        panes = np.zeros(n, dtype=np.int16)
        trav = np.zeros(n)
        last_g = np.full(n, -10, dtype=np.int32)
        last_t = np.full(n, -np.inf)
        alive = np.arange(n)
        for _ in range(max_iter):
            if len(alive) == 0:
                break
            hd, own, _ = self.first_hit(o[alive] + d[alive] * trav[alive, None], d[alive])
            t = trav[alive] + hd
            free = ~np.isfinite(hd) | (t > md[alive])
            k = self.kind_of(own)
            glass = ~free & (k == GLASS) & (not glass_blocks)
            pas = ~free & (k == PASS)
            block = ~free & ~glass & ~pas
            b = alive[block]
            T[b] = 0.0
            stop[b] = t[block]
            owner[b] = own[block]
            ob = own[block]
            end[b] = np.where(ob >= 0, BUILDING, np.where(ob == TERRAIN, GROUND, OTHER))
            g = alive[glass]
            if len(g):
                tg, og = t[glass], own[glass]
                new = ~((last_g[g] == og) & (tg - last_t[g] < merge))
                T[g[new]] *= glass_t
                panes[g[new]] += 1
                last_g[g] = og
                last_t[g] = tg
            cont = glass | pas
            trav[alive[cont]] = t[cont] + EPS
            alive = alive[cont]
        if len(alive):  # too many layers: call it blocked
            T[alive] = 0.0
            end[alive] = BUILDING
            stop[alive] = trav[alive]
        if foliage and (self.trees or self.woods):
            lit = T > 0
            if lit.any():
                T[lit] *= self.foliage(o[lit], d[lit], stop[lit])
        return Trace(T, end, stop, owner, panes)

    def foliage(self, o, d, L):
        """Transmittance of tree crowns (vertical cylinders) and woods (prisms) along o + t d, 0 <= t <= L."""
        T = np.ones(len(o))
        L = np.where(np.isfinite(L), L, 1e7)
        for cx, cy, r, zb, zt in self.trees:
            ch = _cyl_chord(o, d, cx, cy, r, zb, zt, L)
            hit = ch > 0
            if hit.any():
                T[hit] *= self.crown_t ** (ch[hit] / (2 * r))
        for ring, top in self.woods:
            ch = _prism_chord(o, d, ring, -1e4, top, L)
            hit = ch > 0
            if hit.any():
                T[hit] *= 0.5 ** (ch[hit] / self.woods_halving)
        return T


def _slab(oz, dz, zb, zt):
    flat = np.abs(dz) < 1e-12
    dzs = np.where(flat, 1.0, dz)
    ta, tb = (zb - oz) / dzs, (zt - oz) / dzs
    inside = (oz >= zb) & (oz <= zt)
    lo = np.where(flat, np.where(inside, -np.inf, np.inf), np.minimum(ta, tb))
    hi = np.where(flat, np.where(inside, np.inf, -np.inf), np.maximum(ta, tb))
    return lo, hi


def _cyl_chord(o, d, cx, cy, r, zb, zt, L):
    ox, oy = o[:, 0] - cx, o[:, 1] - cy
    dx, dy = d[:, 0], d[:, 1]
    a = dx * dx + dy * dy
    b = 2 * (ox * dx + oy * dy)
    c = ox * ox + oy * oy - r * r
    vert = a < 1e-12
    disc = b * b - 4 * a * c
    ok = np.where(vert, c <= 0, disc > 0)
    sq = np.sqrt(np.where(vert, 0.0, np.maximum(disc, 0.0)))
    a2 = np.where(vert, 1.0, 2 * a)
    t1 = np.where(vert, -np.inf, (-b - sq) / a2)
    t2 = np.where(vert, np.inf, (-b + sq) / a2)
    zl, zh = _slab(o[:, 2], d[:, 2], zb, zt)
    lo = np.maximum(np.maximum(t1, zl), 0.0)
    hi = np.minimum(np.minimum(t2, zh), L)
    with np.errstate(invalid="ignore"):
        ch = np.where(ok, hi - lo, 0.0)
    return np.nan_to_num(np.clip(ch, 0.0, None), nan=0.0, posinf=1e7)


def _prism_chord(o, d, ring, zb, zt, L):
    """Path length inside a convex prism (CCW ring), Cyrus-Beck clipping."""
    lo = np.zeros(len(o))
    hi = np.array(L, dtype=float)
    miss = np.zeros(len(o), dtype=bool)
    for i in range(len(ring)):
        p, q = ring[i], ring[(i + 1) % len(ring)]
        e = q - p
        nrm = np.array([e[1], -e[0]])
        num = (o[:, 0] - p[0]) * nrm[0] + (o[:, 1] - p[1]) * nrm[1]
        den = d[:, 0] * nrm[0] + d[:, 1] * nrm[1]
        par = np.abs(den) < 1e-12
        miss |= par & (num > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = -num / np.where(par, 1.0, den)
        lo = np.where(~par & (den < 0), np.maximum(lo, t), lo)
        hi = np.where(~par & (den > 0), np.minimum(hi, t), hi)
    zl, zh = _slab(o[:, 2], d[:, 2], zb, zt)
    lo = np.maximum(lo, zl)
    hi = np.minimum(hi, zh)
    ch = np.where(miss, 0.0, hi - lo)
    return np.nan_to_num(np.clip(ch, 0.0, None), nan=0.0, posinf=1e7)


# ---------------------------------------------------------------- rooms and glazing
@dataclass
class Room:
    sp: object
    poly: object
    z0: float
    f2f: float | None

    @property
    def id(self):
        return self.sp.id

    @property
    def type(self):
        return self.sp.type

    @property
    def name(self):
        return self.sp.name

    @property
    def area(self):
        return float(self.poly.area)

    @property
    def is_open(self):
        return self.sp.type in OPEN_TYPES


@dataclass
class Up:
    pts: np.ndarray      # (n, 2)
    h: np.ndarray        # first-hit height above the floor (inf: none)
    first: np.ndarray    # type of the first hit
    cover: np.ndarray    # 0 open to the sky, 1 under glass only, 2 under an opaque roof or slab


@dataclass
class Facets:
    elem: np.ndarray     # scene element index
    c: np.ndarray        # centroids
    n: np.ndarray        # outward normals
    area: np.ndarray
    tri: np.ndarray      # (n, 3, 3)
    sky: np.ndarray      # fraction of outward test rays that reach the outside
    openable: np.ndarray


class Ctx:
    def __init__(self, sub, site, cfg):
        self.sub, self.site, self.cfg = sub, site, cfg
        self.scene = LightScene(sub, site, cfg)
        self.glass_t = float(cfg.get("glass_transmittance", 0.7))
        self.merge = float(cfg.get("pane_merge_m", 0.3))
        raw = getattr(site, "raw", None) or {}
        lat = raw.get("latitude", cfg.get("latitude"))
        self.lat = float(lat) if lat is not None else 45.0
        self.grid = float(cfg.get("grid", 0.5))
        self.cap = int(cfg.get("max_points_per_room", 300))
        self.rooms: dict = {}
        self.undrawn: dict = {}
        for sid, sp in sub.spaces.items():
            z0 = sub.elevation(sp.level)
            poly = sp.polygon
            if poly is not None and poly.geom_type == "MultiPolygon":
                poly = max(poly.geoms, key=lambda g: g.area)
            if poly is None or poly.is_empty or poly.area < 0.2 or not math.isfinite(z0):
                self.undrawn[sid] = sp
                continue
            lv = sub.levels.get(str(sp.level), {})
            try:
                f2f = float(lv.get("floor_to_floor")) if lv.get("floor_to_floor") is not None else None
            except (TypeError, ValueError):
                f2f = None
            self.rooms[sid] = Room(sp, poly, float(z0), f2f)
        self._up: dict = {}
        self._facets = None
        self._assign = None
        self._topo = None
        self._bedfeat: dict = {}
        self.timings: dict = {}

    def trace(self, o, d, **kw):
        kw.setdefault("glass_t", self.glass_t)
        kw.setdefault("merge", self.merge)
        return self.scene.trace(o, d, **kw)

    # ---- selections
    def rooms_of(self, types=None, enclosed=None, exclude=(), users=None):
        out = []
        for r in self.rooms.values():
            if types is not None and r.type not in types:
                continue
            if enclosed is True and r.is_open or enclosed is False and not r.is_open:
                continue
            if r.type in exclude or users is not None and r.sp.user not in users:
                continue
            out.append(r)
        return out

    # ---- what a room is, read from how it is built (as a plan reviewer reads a 'study' that is a bedroom)
    @property
    def topo(self):
        if self._topo is None:
            from .program import Topology
            self._topo = Topology(self.sub)
        return self._topo

    def _walked_through(self, sid) -> bool:
        """True when some room beside this one can only be reached through it."""
        import networkx as nx

        g = self.topo.g
        nb = [n for n in g.neighbors(sid) if g.edges[sid, n]["kind"] in ("door", "open")]
        if len(nb) < 2:
            return False
        rest = g.subgraph([n for n in g.nodes if n != sid])
        return any(not nx.has_path(rest, nb[0], b) for b in nb[1:])

    def bedroom_features(self, room) -> dict:
        """doors and open sides to other rooms, a window in a wall, room for a single bed, walked through."""
        f = self._bedfeat.get(room.id)
        if f is None:
            from .program import DEFAULT_FURNITURE, Item, pack

            g = self.topo.g
            kinds = [g.edges[room.id, n]["kind"] for n in g.neighbors(room.id)] if room.id in g else []
            b = DEFAULT_FURNITURE["bed_single"]
            bed = Item("bed_single", float(b["w"]), float(b["d"]), tuple(float(v) for v in b["clear"]))
            f = {"doors": kinds.count("door"), "open": kinds.count("open"), "window": bool(self.wall_windows(room)),
                 "bed": pack(room.poly, [bed])[0] == 1, "through": self._walked_through(room.id)}
            self._bedfeat[room.id] = f
        return f

    def potential_bedrooms(self, p) -> list:
        """Rooms not labelled bedroom that work as one: closed by doors (one or two, not a way through to
        another room), a window in a wall, room for a single bed and its access, at least min_area m2."""
        types = set(p.get("potential_types", POTENTIAL_BEDROOM_TYPES))
        a_min = float(p.get("potential_min_area_m2", 6.5))
        out = []
        for r in self.rooms_of(types=types, enclosed=True):
            if r.area < a_min:
                continue
            f = self.bedroom_features(r)
            if f["doors"] >= 1 and not f["open"] and f["window"] and f["bed"] and not f["through"]:
                out.append(r)
        return out

    def undrawn_of(self, types=None, enclosed=None, exclude=(), users=None):
        out = []
        for sp in self.undrawn.values():
            if types is not None and sp.type not in types:
                continue
            if enclosed is True and sp.is_open or enclosed is False and not sp.is_open:
                continue
            if sp.type in exclude or users is not None and sp.user not in users:
                continue
            out.append(sp)
        return out

    def points(self, room, step=None, inset=0.1, cap=None):
        pts = sample_polygon(room.poly, step=step or self.grid, inset=inset)
        return _cap(pts, cap or self.cap)

    # ---- upward rays
    def up(self, room) -> Up:
        if room.id not in self._up:
            self._up[room.id] = self._cast_up(self.points(room, inset=0.1), room.z0)
        return self._up[room.id]

    def _cast_up(self, pts, z0) -> Up:
        sc = self.scene
        n = len(pts)
        o = np.column_stack([pts, np.full(n, z0 + 1.0)])
        d = np.tile([0.0, 0.0, 1.0], (n, 1))
        h = np.full(n, np.inf)
        first = np.full(n, "", dtype=object)
        cover = np.zeros(n, dtype=np.int8)
        trav = np.zeros(n)
        alive = np.arange(n)
        for _ in range(12):
            if len(alive) == 0:
                break
            hd, own, _ = sc.first_hit(o[alive] + d[alive] * trav[alive, None], d[alive])
            t = trav[alive] + hd
            typ = sc.type_of(own)
            hit = np.isfinite(hd)
            skip = hit & np.isin(typ, ["door", "fixture", "guard"])
            glass = hit & (typ == "glazing")
            through = hit & np.isin(typ, ["beam", "stair", "ramp"])
            stop = hit & ~skip & ~glass & ~through
            rec = (glass | through | stop) & ~np.isfinite(h[alive])
            h[alive[rec]] = t[rec] + 1.0
            first[alive[rec]] = typ[rec]
            cover[alive[glass]] = np.maximum(cover[alive[glass]], 1)
            cover[alive[stop]] = 2
            cont = skip | glass | through
            trav[alive[cont]] = t[cont] + EPS
            alive = alive[cont]
        return Up(pts, h, first, cover)

    def band(self, room):
        u = self.up(room)
        fin = np.isfinite(u.h)
        if len(fin) and fin.mean() >= 0.5:
            H = float(np.percentile(u.h[fin], 90))
        else:
            H = room.f2f or 3.0
        H = min(max(H, 2.0), 12.0)
        return room.z0 - 0.3, room.z0 + H + 0.3

    # ---- glazing facets
    @property
    def facets(self) -> Facets:
        if self._facets is None:
            self._facets = self._make_facets()
        return self._facets

    def _make_facets(self) -> Facets:
        import trimesh

        sc = self.scene
        gl = [i for i, t in enumerate(sc.types) if t == "glazing"]
        total = sum(float(self.sub.elements[sc.ids[i]].mesh.area) for i in gl)
        max_edge = max(0.35, math.sqrt(max(total, 1.0) / 6000.0))
        E, C, N, A, TRI = [], [], [], [], []
        for i in gl:
            m = self.sub.elements[sc.ids[i]].mesh
            try:
                v, f = trimesh.remesh.subdivide_to_size(m.vertices, m.faces, max_edge=max_edge, max_iter=8)
            except Exception:
                v, f = np.asarray(m.vertices), np.asarray(m.faces)
            tri = np.asarray(v)[np.asarray(f)]
            cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            ar = 0.5 * np.linalg.norm(cr, axis=1)
            ok = ar > 1e-6
            E.append(np.full(ok.sum(), i))
            C.append(tri[ok].mean(axis=1))
            N.append(_unit(cr[ok]))
            A.append(ar[ok])
            TRI.append(tri[ok])
        if not gl or not sum(len(e) for e in E):
            z = np.zeros((0, 3))
            return Facets(np.zeros(0, int), z, z, np.zeros(0), np.zeros((0, 3, 3)), np.zeros(0), np.zeros(0))
        E, C, N, A, TRI = np.concatenate(E), np.vstack(C), np.vstack(N), np.concatenate(A), np.vstack(TRI)
        dirs = _test_dirs()
        frac = {}
        for side in (1, -1):
            nn = side * N
            fi, ki = np.nonzero(nn @ dirs.T > 0.2)
            r = self.trace(C[fi] + nn[fi] * 0.01, dirs[ki], glass_blocks=True, foliage=False)
            esc = (r.end != BUILDING).astype(float)
            cnt = np.bincount(fi, minlength=len(C))
            frac[side] = np.bincount(fi, weights=esc, minlength=len(C)) / np.maximum(cnt, 1)
        keep, outward, sky = [], [], []
        for i in np.unique(E):
            m = E == i
            ap = A[m & (frac[1] >= 0.15)].sum()
            am = A[m & (frac[-1] >= 0.15)].sum()
            if ap <= 0 and am <= 0:
                continue
            side = 1 if ap >= 0.25 * am else -1
            idx = np.nonzero(m & (frac[side] >= 0.15))[0]
            keep.append(idx)
            outward.append(np.full(len(idx), side))
            sky.append(frac[side][idx])
        if not keep:
            z = np.zeros((0, 3))
            return Facets(np.zeros(0, int), z, z, np.zeros(0), np.zeros((0, 3, 3)), np.zeros(0), np.zeros(0))
        k = np.concatenate(keep)
        s = np.concatenate(outward)
        opn = []
        for i in E[k]:
            try:
                opn.append(min(1.0, max(0.0, float(self.sub.elements[sc.ids[i]].meta.get("openable", 0) or 0))))
            except (TypeError, ValueError):
                opn.append(0.0)
        return Facets(E[k], C[k], N[k] * s[:, None], A[k], TRI[k], np.concatenate(sky), np.array(opn))

    def windows(self, room) -> dict:
        """Exterior glazing of a room: {scene element index: facet indices}."""
        if self._assign is None:
            self._assign = self._assign_facets()
        idx = np.nonzero(self._assign == list(self.rooms).index(room.id))[0] if room.id in self.rooms else []
        out: dict = {}
        for i in idx:
            out.setdefault(int(self.facets.elem[i]), []).append(i)
        return {k: np.array(v) for k, v in out.items()}

    def wall_windows(self, room) -> dict:
        """The room's exterior glazing set in its walls: what one looks out of or climbs through. A rooflight
        lights a room but does not make it one to sleep in."""
        F = self.facets
        return {e: idx for e, idx in self.windows(room).items()
                if abs(_unit((F.n[idx] * F.area[idx, None]).sum(0))[2]) < 0.5}

    def _assign_facets(self):
        import shapely

        F = self.facets
        best = np.full(len(F.c), -1)
        best_d = np.full(len(F.c), np.inf)
        if not len(F.c):
            return best
        up = F.n[:, 2] > 0.7
        for ri, room in enumerate(self.rooms.values()):
            if room.is_open:
                continue
            zlo, zhi = self.band(room)
            x0, y0, x1, y1 = room.poly.bounds
            near = (F.c[:, 0] > x0 - 1) & (F.c[:, 0] < x1 + 1) & (F.c[:, 1] > y0 - 1) & (F.c[:, 1] < y1 + 1)
            wall = near & ~up & (F.c[:, 2] >= zlo) & (F.c[:, 2] <= zhi)
            roof = near & up & (F.c[:, 2] >= room.z0 + 1.0) & (F.c[:, 2] <= zhi + 2.0)
            cand = np.nonzero(wall | roof)[0]
            if not len(cand):
                continue
            d = shapely.distance(room.poly, shapely.points(F.c[cand, :2]))
            din = shapely.distance(room.poly, shapely.points(F.c[cand, :2] - 0.4 * F.n[cand, :2]))
            ok = np.where(up[cand], d <= 0.3, (d <= 0.6) & (din <= d + 1e-6))
            better = ok & (d < best_d[cand] - 1e-9)
            best[cand[better]] = ri
            best_d[cand[better]] = d[better]
        return best

    def glazing_area(self, room):
        """(glazed m2, openable m2) of a room's exterior glazing."""
        F = self.facets
        g = o = 0.0
        for idx in self.windows(room).values():
            g += F.area[idx].sum()
            o += (F.area[idx] * F.openable[idx]).sum()
        return float(g), float(o)

    def window_shape(self, room, idx):
        """Width, height, sill above the floor, mean outward normal and points of one window's facets."""
        F = self.facets
        n = _unit((F.n[idx] * F.area[idx, None]).sum(0))
        nh = _unit(np.array([n[0], n[1], 0.0])) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u = np.array([-nh[1], nh[0], 0.0])
        v = F.tri[idx].reshape(-1, 3)
        pu = v @ u
        return float(np.ptp(pu)), float(np.ptp(v[:, 2])), float(v[:, 2].min() - room.z0), n, nh, u, v


# ---------------------------------------------------------------- scoring helpers
def _declared_area(sp) -> float:
    a = sp.num("area_m2", 0.0)
    return a if a > 0 else 10.0


def _mean(rows, missing=(), by_area=True) -> float:
    """rows: (room, score). Missing (undrawn) spaces score 0."""
    w = [r.area if by_area else 1.0 for r, _ in rows] + [_declared_area(sp) if by_area else 1.0 for sp in missing]
    s = [float(x) for _, x in rows] + [0.0] * len(missing)
    return float(np.dot(w, s) / sum(w)) if w and sum(w) > 0 else 0.0


def _list(rows, fmt, n=6, worst=True):
    rows = sorted(rows, key=lambda t: t[1], reverse=not worst)[:n]
    return ", ".join(f"{r.id} {r.type} " + fmt.format(v) for r, v in rows)


def _undrawn_note(missing):
    return f"; not drawn (scored 0): {', '.join(sp.id for sp in missing[:8])}" if missing else ""


def _match_rule(rules, room):
    for rule in rules:
        if rule.get("types") and room.type not in rule["types"]:
            continue
        if rule.get("users") and room.sp.user not in rule["users"]:
            continue
        return rule
    return None


# ---------------------------------------------------------------- checks: shelter and height
def check_roof_cover(ctx, p):
    exclude = set(p.get("exclude_types", []))
    good, bad = float(p.get("good", 0.98)), float(p.get("bad", 0.5))
    rows, fr, glass = [], [], 0.0
    for r in ctx.rooms_of(enclosed=True, exclude=exclude):
        u = ctx.up(r)
        f = float((u.cover > 0).mean())
        glass += float((u.cover == 1).mean()) * r.area
        rows.append((r, ramp_score(f, good, bad)))
        fr.append((r, f))
    miss = ctx.undrawn_of(enclosed=True, exclude=exclude)
    if not rows and not miss:
        return 0.0, None, "no enclosed rooms drawn"
    cov = _mean(fr, miss)
    det = (f"rays up from a {ctx.grid} m grid at 1 m above each floor: {cov:.0%} of the floor of {len(rows)} enclosed "
           f"rooms is under a roof or slab")
    if glass > 0.05:
        det += f" ({glass:.1f} m2 under glass only, counted as covered)"
    det += "; least covered: " + _list(fr, "{:.0%}") + _undrawn_note(miss)
    return _mean(rows, miss), cov, det


def check_outdoor_shelter(ctx, p):
    rx = p.get("name_regex")
    types = set(p.get("types", OPEN_TYPES))
    exclude = set(p.get("exclude_types", ["garage", "carport"]))
    need = float(p.get("min_covered_m2", 15.0))
    cands = [r for r in ctx.rooms.values() if r.type not in exclude
             and (r.type in types or (rx and re.search(rx, r.name or "", re.I)))]
    if not cands:
        return 0.0, 0.0, f"no space of types {sorted(types)} or named like /{rx}/ is drawn"
    res = []
    for r in cands:
        u = ctx.up(r)
        res.append((r, float((u.cover > 0).mean()) * r.area, float((u.cover == 1).mean()) * r.area))
    best = max(res, key=lambda t: t[1])
    det = (f"best covered outdoor area: {best[0].id} '{best[0].name}' {best[1]:.1f} m2 under a roof"
           + (f" ({best[2]:.1f} m2 of it glass)" if best[2] > 0.05 else "")
           + f", need {need:g} m2; candidates: " + ", ".join(f"{r.id} {c:.1f} m2" for r, c, _ in res[:8]))
    return min(1.0, best[1] / need), best[1], det


def check_ceiling_height(ctx, p):
    rules = p.get("rules", [])
    beam_min = p.get("beam_min")
    rows, info = [], []
    for r in ctx.rooms_of(enclosed=True):
        rule = _match_rule(rules, r)
        if rule is None:
            continue
        u = ctx.up(r)
        use = np.isfinite(u.h) & ~np.isin(u.first, ["stair", "ramp"])
        if not use.any():
            rows.append((r, 0.0))
            info.append((r, 0.0))
            continue
        lo = float(rule["min"])
        need = np.where(u.first == "beam", float(beam_min if beam_min is not None else lo), lo)
        frac = float((u.h[use] >= need[use] - 0.005).mean())
        s = frac
        if rule.get("average_min") is not None:
            s = min(s, ramp_score(float(u.h[use].mean()), float(rule["average_min"]), lo))
        rows.append((r, s))
        info.append((r, float(np.percentile(u.h[use], 10))))
    miss = [sp for sp in ctx.undrawn_of(enclosed=True) if _match_rule(rules, Room(sp, None, 0, None)) is not None]
    if not rows and not miss:
        return 0.0, None, "no rooms with a ceiling-height rule are drawn"
    score = _mean(rows, miss)
    det = (f"first hit above a {ctx.grid} m grid per room (stairs excluded"
           + (f", under beams {beam_min} m" if beam_min is not None else "") + "); "
           f"area-weighted share of floor at or above its minimum: {score:.0%}; lowest 10th-percentile heights: "
           + _list(info, "{:.2f} m") + _undrawn_note(miss))
    return score, score, det


def check_enclosure(ctx, p):
    allow, bad = float(p.get("allowance", 0.10)), float(p.get("bad", 0.5))
    exclude = set(p.get("exclude_types", ["carport"]))
    naz = int(p.get("azimuths", 16))
    dirs = _bearing_dirs(np.arange(naz) * 360.0 / naz + 180.0 / naz, p.get("elevations", [-10, -3, 0, 3, 10]))
    rows, esc_rows = [], []
    for r in ctx.rooms_of(enclosed=True, exclude=exclude):
        pts = ctx.points(r, step=float(p.get("grid", 0.75)), inset=0.2, cap=int(p.get("max_points", 120)))
        o = np.column_stack([pts, np.full(len(pts), r.z0 + 1.2)])
        tr = ctx.trace(np.repeat(o, len(dirs), 0), np.tile(dirs, (len(o), 1)), glass_blocks=True, foliage=False)
        esc = (tr.end == FREE) | (tr.end == OTHER) | ((tr.end == GROUND) & (tr.dist > 3.0))
        f = float(esc.mean())
        rows.append((r, ramp_score(f, allow, bad)))
        esc_rows.append((r, f))
    if not rows:
        return 0.0, None, "no enclosed rooms drawn"
    det = (f"{len(dirs)} near-horizontal rays from each point at 1.2 m: share escaping to sky or far ground "
           f"without crossing a wall or glazing (allowance {allow:.0%} for door openings); worst: "
           + _list(esc_rows, "{:.0%}", worst=False))
    return _mean(rows), float(np.mean([f for _, f in esc_rows])), det


# ---------------------------------------------------------------- checks: glazing
def check_glazing_ratio(ctx, p):
    types = set(p.get("types", HABITABLE))
    target = float(p["target"])
    openable = p.get("measure", "glazed") == "openable"
    word = "openable" if openable else "glazed"
    rooms = ctx.rooms_of(types=types, enclosed=True)
    miss = ctx.undrawn_of(types=types, enclosed=True)
    if not rooms and not miss:
        return 0.0, None, f"no rooms of types {sorted(types)} drawn"
    vals = [(r, ctx.glazing_area(r)[1 if openable else 0]) for r in rooms]
    if p.get("mode", "room") == "house":
        floor = sum(r.area for r in rooms) + sum(_declared_area(sp) for sp in miss)
        tot = sum(a for _, a in vals)
        ratio = tot / floor if floor > 0 else 0.0
        det = (f"exterior {word} area on the boundaries of {len(rooms)} rooms: {tot:.1f} m2 for {floor:.1f} m2 "
               f"of floor = {ratio:.3f} (need {target:.3f})" + _undrawn_note(miss))
        return min(1.0, ratio / target), ratio, det
    rat = [(r, a / r.area) for r, a in vals]
    rows = [(r, min(1.0, x / target)) for r, x in rat]
    passed = sum(1 for _, x in rat if x >= target - 1e-9)
    det = (f"{word} area / floor area per room, need {target:.0%}: {passed}/{len(rat) + len(miss)} rooms pass; lowest: "
           + _list(rat, "{:.1%}") + _undrawn_note(miss))
    return _mean(rows, miss, by_area=False), float(min([x for _, x in rat], default=0.0)), det


def check_openable_windows(ctx, p):
    types = set(p.get("types", HABITABLE))
    need = float(p.get("min_m2", 0.1))
    rooms = ctx.rooms_of(types=types, enclosed=True)
    miss = ctx.undrawn_of(types=types, enclosed=True)
    vals = [(r, ctx.glazing_area(r)[1]) for r in rooms]
    rows = [(r, 1.0 if a >= need else 0.0) for r, a in vals]
    if not rows and not miss:
        return 0.0, None, "no habitable rooms drawn"
    bad = [r.id for r, a in vals if a < need]
    det = (f"rooms with at least {need:g} m2 of openable exterior glazing: {len(rows) - len(bad)}/{len(rows) + len(miss)}"
           + (f"; none in {', '.join(bad[:8])}" if bad else "") + _undrawn_note(miss))
    s = _mean(rows, miss, by_area=False)
    return s, s, det


# ---------------------------------------------------------------- checks: daylight
def _irc(ctx, room, p):
    """BRE split-flux average internally reflected component (%), with T in place of 0.85."""
    ir = p.get("irc", {}) or {}
    if not ir.get("enabled", True):
        return 0.0
    F = ctx.facets
    win = ctx.windows(room)
    if not win:
        return 0.0
    idx = np.concatenate(list(win.values()))
    W = float(F.area[idx].sum())
    sky = float(np.average(F.sky[idx], weights=F.area[idx]))
    u = ctx.up(room)
    fin = np.isfinite(u.h)
    H = float(np.median(u.h[fin])) if fin.any() else (room.f2f or 2.7)
    A = 2 * room.area + room.poly.exterior.length * H
    R, rfw, rcw = float(ir.get("R", 0.5)), float(ir.get("R_fw", 0.4)), float(ir.get("R_cw", 0.7))
    C = 39.0 * sky
    return ctx.glass_t * W * (C * rfw + 5 * rcw) / (A * (1 - R))


def daylight_factors(ctx, room, p):
    """Daylight factor (%) at points of a room: CIE overcast sky component plus the BRE reflected component."""
    pts = ctx.points(room, step=float(p.get("grid", ctx.grid)), inset=float(p.get("inset", 0.5)),
                     cap=int(p.get("max_points", ctx.cap)))
    n = int(p.get("rays", 384))
    d0 = _cosine_dirs(n)
    P = len(pts)
    rot = (np.arange(P) * 0.6180339887) % 1.0 * 2 * math.pi
    r = np.hypot(d0[:, 0], d0[:, 1])
    phi = np.arctan2(d0[:, 1], d0[:, 0])[None, :] + rot[:, None]
    D = np.stack([r[None, :] * np.cos(phi), r[None, :] * np.sin(phi), np.broadcast_to(d0[:, 2], phi.shape)], -1)
    O = np.repeat(np.column_stack([pts, np.full(P, room.z0 + float(p.get("height", 0.85)))]), n, 0)
    tr = ctx.trace(O, D.reshape(-1, 3), foliage=True)
    L = (1 + 2 * d0[:, 2]) / 3.0
    T = np.where(tr.end == FREE, tr.T, 0.0).reshape(P, n)
    sc = 100.0 * (T * L[None, :]).sum(1) / L.sum()
    return sc + _irc(ctx, room, p), pts


def check_daylight(ctx, p):
    types = set(p.get("types", HABITABLE))
    rooms = ctx.rooms_of(types=types, enclosed=True)
    miss = ctx.undrawn_of(types=types, enclosed=True)
    if not rooms and not miss:
        return 0.0, None, "no habitable rooms drawn"
    rows, med = [], []
    targets = p.get("targets")
    for r in rooms:
        df, _ = daylight_factors(ctx, r, p)
        m = float(np.median(df)) if len(df) else 0.0
        med.append((r, m))
        if targets:
            s = min(min(1.0, float((df >= t["df"]).mean()) / float(t["fraction"])) for t in targets)
        else:
            s = min(1.0, m / float(p.get("median_target", 1.5)))
        rows.append((r, s))
    score = _mean(rows, miss)
    if targets:
        req = " and ".join(f"DF >= {t['df']}% over {t['fraction']:.0%}" for t in targets)
    else:
        req = f"median DF >= {p.get('median_target', 1.5)}%"
    det = (f"CIE overcast sky, {p.get('rays', 384)} rays per point at {p.get('height', 0.85)} m, glazing T "
           f"{ctx.glass_t}, plus BRE reflected component; need {req}; median DF per room: "
           + _list(med, "{:.1f}%", n=8) + _undrawn_note(miss))
    return score, float(np.average([m for _, m in med], weights=[r.area for r, _ in med])) if med else 0.0, det


# ---------------------------------------------------------------- checks: sun
def _sun_hours(ctx, pts3, doy, t0=0.0, t1=24.0, step=10, min_alt=0.0, glass_counts=True):
    """Direct sun hours at each point (partial through foliage); also the per-step transmittance."""
    S, dt = _sun_steps(ctx.lat, doy, t0, t1, step, min_alt)
    if not len(S) or not len(pts3):
        return np.zeros(len(pts3)), np.zeros((len(pts3), 0)), dt
    tr = ctx.trace(np.repeat(pts3, len(S), 0), np.tile(S, (len(pts3), 1)), glass_t=1.0,
                   glass_blocks=not glass_counts, foliage=True)
    T = np.where(tr.end == FREE, tr.T, 0.0).reshape(len(pts3), len(S))
    return T.sum(1) * dt, T, dt


def check_sun_living(ctx, p):
    types = set(p.get("types", ["living", "dining", "kitchen", "family_room"]))
    need = float(p.get("target_h", 1.5))
    F = ctx.facets
    res = []
    for r in ctx.rooms_of(types=types, enclosed=True):
        best = 0.0
        for e, idx in ctx.windows(r).items():
            idx = idx[(F.c[idx, 2] >= r.z0 + 0.3) & (F.c[idx, 2] <= r.z0 + 2.5)]
            if not len(idx):
                continue
            pts = _cap(F.c[idx] - 0.3 * F.n[idx], 40)
            hrs, _, _ = _sun_hours(ctx, pts, p.get("day", 80), step=p.get("step_min", 10),
                                   min_alt=float(p.get("min_altitude_deg", 0.0)))
            best = max(best, float(hrs.mean()))
        res.append((r, best))
    if not res:
        return 0.0, 0.0, f"no rooms of types {sorted(types)} drawn"
    top = max(res, key=lambda t: t[1])
    det = (f"sun on day {p.get('day', 80)} at points 0.3 m inside each window (window mean, best window per room), "
           f"10-min steps, sun above {p.get('min_altitude_deg', 0)} deg; best {top[0].id} {top[1]:.1f} h, need "
           f"{need:g} h; rooms: " + _list(res, "{:.1f} h", n=8, worst=False))
    return min(1.0, top[1] / need), top[1], det


def check_sun_outdoor(ctx, p):
    types = set(p.get("types", OPEN_TYPES))
    rx = p.get("name_regex")
    days = p.get("days", [80, 172])
    need = float(p.get("target_h", 4.0))
    spaces = [r for r in ctx.rooms.values() if r.type in types or (rx and re.search(rx, r.name or "", re.I))]
    if not spaces:
        return 0.0, 0.0, f"no outdoor space of types {sorted(types)} drawn"
    hours = {}
    for r in spaces:
        pts = ctx.points(r, inset=0.2, cap=int(p.get("max_points", 150)))
        o = np.column_stack([pts, np.full(len(pts), r.z0 + float(p.get("height", 0.5)))])
        hours[r.id] = [float(_sun_hours(ctx, o, d, step=p.get("step_min", 10))[0].mean()) for d in days]
    best = [max(hours[r.id][k] for r in spaces) for k in range(len(days))]
    score = float(np.mean([min(1.0, b / need) for b in best]))
    det = (f"mean direct sun hours at 0.5 m over each outdoor space on days {days}; best {['%.1f' % b for b in best]} h, "
           f"need {need:g} h")
    shade = p.get("shade_max_h")
    if shade is not None:
        least = min(min(hours[r.id]) for r in spaces)
        s2 = 1.0 if least <= float(shade) else ramp_score(least, float(shade), 2 * float(shade) + 1.0)
        score = 0.5 * score + 0.5 * s2
        det += f"; shadiest space {least:.1f} h (shade wanted: <= {shade} h)"
    det += "; " + ", ".join(f"{k} {'/'.join('%.1f' % h for h in v)} h" for k, v in list(hours.items())[:8])
    return score, best[0], det


def check_morning_sun(ctx, p):
    types = set(p.get("types", ["bedroom"]))
    users = p.get("users")
    rooms = ctx.rooms_of(types=types, enclosed=True, users=set(users) if users else None)
    if not rooms:
        return 0.0, None, "no bedrooms drawn"
    lit = []
    for r in rooms:
        pts = ctx.points(r, inset=0.2, cap=int(p.get("max_points", 120)))
        o = np.column_stack([pts, np.full(len(pts), r.z0 + float(p.get("height", 0.6)))])
        _, T, _ = _sun_hours(ctx, o, p.get("day", 172), 0.0, float(p.get("until_h", 8.0)), p.get("step_min", 10))
        lit.append((r, float(T.max(1).mean()) if T.shape[1] else 0.0))
    frac = _mean(lit)
    det = (f"direct sun on bedroom points at {p.get('height', 0.6)} m from sunrise to {p.get('until_h', 8.0)}:00 solar "
           f"time on day {p.get('day', 172)}: {frac:.0%} of bedroom area sunlit at some moment; "
           + _list(lit, "{:.0%}", worst=False))
    return 1.0 - frac, frac, det


def check_solar_gain(ctx, p):
    F = ctx.facets
    floor = sum(r.area for r in ctx.rooms_of(enclosed=True))
    if floor <= 0:
        return 0.0, None, "no enclosed rooms drawn"
    S, dt = _sun_steps(ctx.lat, p.get("day", 80), float(p.get("from_h", 10)), float(p.get("to_h", 15)),
                       p.get("step_min", 10), 0.0)
    tot = 0.0
    for s in S:
        f = np.nonzero(F.n @ s > 0.02)[0]
        if not len(f):
            continue
        tr = ctx.trace(F.c[f] + 0.02 * F.n[f], np.tile(s, (len(f), 1)), foliage=True)
        tot += float((F.area[f] * np.where(tr.end == FREE, tr.T, 0.0)).sum()) * dt
    v = tot / floor
    ref, good = float(p.get("reference", 0.25)), float(p.get("good", 0.05))
    det = (f"sunlit glazing between {p.get('from_h', 10)}:00 and {p.get('to_h', 15)}:00 on day {p.get('day', 80)}: "
           f"{tot:.1f} m2h over {floor:.0f} m2 of floor = {v:.3f} m2h/m2 (reference unshaded house {ref}, good "
           f"<= {good})")
    return ramp_score(v, good, ref), v, det


# ---------------------------------------------------------------- checks: views
def _view_def(ctx, p):
    for v in _site_list(ctx.site, "views"):
        if v.get("id") == p.get("view_id"):
            return float(v["from_bearing"]), float(v["to_bearing"]), float(v.get("distance_m") or 1e4)
    return float(p.get("from_bearing", 0)), float(p.get("to_bearing", 360)), float(p.get("distance_m", 1e4))


def check_view(ctx, p):
    types = set(p.get("types", ["living", "dining", "kitchen", "family_room"]))
    b0, b1, dist = _view_def(ctx, p)
    span = (b1 - b0) % 360.0 or 360.0
    nb = max(2, int(round(span / float(p.get("bearing_step", 3.0)))) + 1)
    e0, e1 = p.get("elevations", [-3.0, 3.0])
    dirs = _bearing_dirs((b0 + np.linspace(0, span, nb)) % 360.0, np.linspace(e0, e1, int(p.get("n_elevations", 5))))
    need = float(p.get("target", 0.5))
    near = float(p.get("near_m", dist))
    rooms = ctx.rooms_of(types=types, enclosed=True)
    miss = ctx.undrawn_of(types=types, enclosed=True)
    if not rooms and not miss:
        return 0.0, 0.0, f"no rooms of types {sorted(types)} drawn"
    vals = []
    for r in rooms:
        pts = ctx.points(r, inset=0.3, cap=int(p.get("max_points", 200)))
        o = np.column_stack([pts, np.full(len(pts), r.z0 + float(p.get("eye_height", 1.2)))])
        O, D = np.repeat(o, len(dirs), 0), np.tile(dirs, (len(o), 1))
        tr = ctx.trace(O, D, max_dist=dist, glass_t=1.0, foliage=False)
        # the far landscape is the view: only what blocks within near_m of the eye counts
        ok = (tr.end == FREE) | ((tr.end != BUILDING) & (tr.dist >= near))
        T = np.zeros(len(O))
        if ok.any():
            T[ok] = ctx.scene.foliage(O[ok], D[ok], np.minimum(tr.dist[ok], near))
        vals.append((r, float(T.mean())))
    rows = [(r, min(1.0, v / need)) for r, v in vals]
    det = (f"rays from eye points at {p.get('eye_height', 1.2)} m, bearings {b0:g}-{b1:g}, elevations {e0:g} to {e1:g} "
           f"deg, out to {dist:g} m (glazing clear; terrain, trees and woods block within {near:g} m): share seen, "
           f"target {need:.0%}: " + _list(vals, "{:.0%}", n=8, worst=False) + _undrawn_note(miss))
    return _mean(rows, miss), _mean(vals, miss), det


def _falls_line(ctx, p):
    from shapely.geometry import LineString

    for ln in _site_list(ctx.site, "lines"):
        if ln.get("id") == p.get("line_id", "falls") or ln.get("kind") == "falls":
            return LineString([tuple(q[:2]) for q in ln["points"]]), ln.get("z")
    return None, None


def _falls_targets(ctx, p, line, z_line):
    from shapely.geometry import Point, Polygon

    waters = [(Polygon(w["polygon"]), float(w.get("normal_z", z_line or 0.0))) for w in _site_list(ctx.site, "water")]

    def water_z(x, y):
        for poly, z in waters:
            if poly.covers(Point(x, y)):
                return z
        return None

    tg = []
    L = line.length
    for s in np.linspace(0, L, max(2, int(L) + 1)):
        q = np.array(line.interpolate(s).coords[0])
        q2 = np.array(line.interpolate(min(L, s + 0.1)).coords[0]) - np.array(line.interpolate(max(0, s - 0.1)).coords[0])
        nrm = _unit(np.array([q2[1], -q2[0]]))
        sides = [(water_z(*(q + k * 0.6 * nrm)), k) for k in (1, -1)]
        sides = [(z, k) for z, k in sides if z is not None]
        top = max([z for z, _ in sides], default=z_line if z_line is not None else _ground(ctx.site, *q))
        tg.append([q[0], q[1], top + 0.3])
        if len(sides) == 2 and abs(sides[0][0] - sides[1][0]) > 0.5:
            zl, kl = min(sides)
            for z in np.linspace(zl + 0.5, top - 0.3, 3):
                tg.append([*(q + kl * 0.6 * nrm), z])
    within = float(p.get("water_within_m", 30.0))
    for poly, z in waters:
        x0, y0, x1, y1 = poly.bounds
        for x in np.arange(x0 + 1, x1, 2.0):
            for y in np.arange(y0 + 1, y1, 2.0):
                pt = Point(x, y)
                if poly.covers(pt) and line.distance(pt) <= within:
                    tg.append([x, y, z + 0.2])
    return _cap(np.array(tg, dtype=float).reshape(-1, 3), int(p.get("max_targets", 150)))


def check_falls_distance(ctx, p):
    types = set(p.get("types", ["living", "dining", "family_room"]))
    line, _ = _falls_line(ctx, p)
    if line is None:
        return 0.0, None, "site has no falls line"
    rooms = ctx.rooms_of(types=types, enclosed=True)
    if not rooms:
        return 0.0, None, f"no rooms of types {sorted(types)} drawn"
    d = min(r.poly.distance(line) for r in rooms)
    good, bad = float(p.get("good_m", 10.0)), float(p.get("bad_m", 50.0))
    det = (f"plan distance from the nearest living space to the falls line: {d:.1f} m (full marks within {good:g} m, "
           f"none beyond {bad:g} m); " + ", ".join(f"{r.id} {r.poly.distance(line):.1f} m" for r in rooms[:6]))
    return ramp_score(d, good, bad), d, det


def check_falls_sight(ctx, p):
    types = set(p.get("types", ["living", "dining", "family_room"]))
    line, z_line = _falls_line(ctx, p)
    if line is None:
        return 0.0, None, "site has no falls line"
    tg = _falls_targets(ctx, p, line, z_line)
    rooms = ctx.rooms_of(types=types, enclosed=True)
    if not rooms or not len(tg):
        return 0.0, 0.0, "no living space drawn" if not rooms else "no falls targets"
    vals = []
    for r in rooms:
        pts = ctx.points(r, step=1.0, inset=0.3, cap=int(p.get("max_points", 60)))
        o = np.column_stack([pts, np.full(len(pts), r.z0 + float(p.get("eye_height", 1.2)))])
        O = np.repeat(o, len(tg), 0)
        V = np.tile(tg, (len(o), 1)) - O
        dist = np.linalg.norm(V, axis=1)
        tr = ctx.trace(O, V, max_dist=dist - 0.3, glass_t=1.0)
        seen = np.where(tr.end == FREE, tr.T, 0.0).reshape(len(o), len(tg)).max(1)
        vals.append((r, float(seen.mean())))
    v = _mean(vals)
    need = float(p.get("target", 0.5))
    det = (f"lines of sight from eye points at {p.get('eye_height', 1.2)} m to {len(tg)} points on the falls and the water "
           f"within {p.get('water_within_m', 30)} m (trees 50%): {v:.0%} of living-space points see them, target "
           f"{need:.0%}; " + _list(vals, "{:.0%}", worst=False))
    return min(1.0, v / need), v, det


def check_woods_view(ctx, p):
    types = set(p["types"])
    minf = float(p.get("min_fraction", 0.02))
    dirs = _bearing_dirs(np.arange(24) * 15.0, p.get("elevations", [-10, 0, 10, 25]))
    rooms = ctx.rooms_of(types=types, enclosed=True)
    miss = ctx.undrawn_of(types=types, enclosed=True)
    if not rooms and not miss:
        return 0.0, None, "no rooms drawn"
    vals = []
    for r in rooms:
        pts = ctx.points(r, step=1.0, inset=0.3, cap=int(p.get("max_points", 40)))
        o = np.column_stack([pts, np.full(len(pts), r.z0 + float(p.get("eye_height", 1.5)))])
        tr = ctx.trace(np.repeat(o, len(dirs), 0), np.tile(dirs, (len(o), 1)), glass_t=1.0, foliage=False)
        vals.append((r, float(((tr.panes > 0) & (tr.end != BUILDING)).mean())))
    rows = [(r, 1.0 if v >= minf else 0.0) for r, v in vals]
    blind = [r.id for r, v in vals if v < minf]
    det = (f"rooms where at least {minf:.0%} of eye-level rays leave through glazing: "
           f"{len(rows) - len(blind)}/{len(rows) + len(miss)}" + (f"; no outward view: {', '.join(blind[:8])}" if blind else "")
           + _undrawn_note(miss))
    s = _mean(rows, miss, by_area=False)
    return s, s, det


# ---------------------------------------------------------------- checks: privacy
def _observers(ctx, p):
    from shapely.geometry import LineString, Point, Polygon

    out = []  # (point, facing normal or None)
    k = int(p.get("window_grid", 3))
    for nb in _site_list(ctx.site, "neighbours"):
        for w in nb.get("windows", []) or []:
            c = np.asarray(w["center"], float)
            n = _unit(np.array([w["normal"][0], w["normal"][1], 0.0]))
            u = np.array([-n[1], n[0], 0.0])
            for a in np.linspace(-0.35, 0.35, k):
                for b in np.linspace(-0.35, 0.35, k):
                    out.append((c + u * a * float(w["width"]) + np.array([0, 0, b * float(w["height"])]) + n * 0.3, n))
    st = getattr(ctx.site, "street", None) if ctx.site is not None else None
    st = st or ((getattr(ctx.site, "raw", None) or {}).get("street") if ctx.site is not None else None)
    if st and st.get("polygon"):
        spoly = Polygon(st["polygon"])
        z = float(st.get("crown_z", 0.0)) + float(p.get("street_eye", 1.6))
        lines = [ln for ln in _site_list(ctx.site, "lines") if ln.get("kind") == "street_line"]
        if lines:
            pts = np.asarray(lines[0]["points"], float)[:, :2]
        else:
            pts = np.asarray(spoly.exterior.coords)[:2]
        a, b = pts[0], pts[-1]
        e = _unit(b - a)
        ext = float(p.get("street_extend_m", 10.0))
        line = LineString([a - e * ext, b + e * ext])
        nrm = np.array([e[1], -e[0]])
        mid = np.array(line.interpolate(0.5, normalized=True).coords[0])
        if not spoly.covers(Point(*(mid + nrm * 0.5))):
            nrm = -nrm
        for s in np.arange(0, line.length + 1e-9, float(p.get("street_step", 1.0))):
            q = np.array(line.interpolate(s).coords[0]) + nrm * 0.5
            if spoly.covers(Point(*q)):
                out.append((np.array([q[0], q[1], z]), None))
    return out


def check_privacy(ctx, p):
    types = set(p.get("types", ["bedroom", "bathroom"]))
    obs = _observers(ctx, p)
    rooms = ctx.rooms_of(types=types, enclosed=True)
    miss = ctx.undrawn_of(types=types, enclosed=True)
    if not rooms and not miss:
        return 0.0, None, f"no rooms of types {sorted(types)} drawn"
    if not obs:
        return 1.0, 0.0, "no neighbour windows or street in the site file"
    P = np.array([o for o, _ in obs])
    Nn = np.array([n if n is not None else np.zeros(3) for _, n in obs])
    facing = np.array([n is not None for _, n in obs])
    vals, by_obs = [], np.zeros(len(obs))
    for r in rooms:
        pts = ctx.points(r, inset=0.15, cap=int(p.get("max_points", 120)))
        tg = np.column_stack([pts, np.full(len(pts), r.z0 + float(p.get("height", 1.2)))])
        O = np.repeat(P, len(tg), 0)
        V = np.tile(tg, (len(P), 1)) - O
        dist = np.linalg.norm(V, axis=1)
        D = V / dist[:, None]
        okdir = ~np.repeat(facing, len(tg)) | (np.einsum("ij,ij->i", D, np.repeat(Nn, len(tg), 0)) > 0.05)
        seen = np.zeros(len(O))
        if okdir.any():
            tr = ctx.trace(O[okdir], D[okdir], max_dist=dist[okdir] - 0.05, glass_t=1.0)
            seen[okdir] = np.where(tr.end == FREE, tr.T, 0.0)
        S = seen.reshape(len(P), len(tg))
        by_obs += (S > 0).sum(1)
        vals.append((r, float(S.max(0).mean())))
    frac = _mean(vals, miss)
    det = (f"rays from {int(facing.sum())} points at neighbour windows and {int((~facing).sum())} street eye points "
           f"({p.get('street_eye', 1.6)} m above the crown) to points at {p.get('height', 1.2)} m in bedrooms and "
           f"bathrooms, glazing clear: {frac:.0%} of their floor seen; " + _list(vals, "{:.0%} seen", worst=False)
           + _undrawn_note(miss))
    return 1.0 - frac, frac, det


# ---------------------------------------------------------------- checks: rain, escape, ventilation, guards
def _ring_samples(poly, step=0.25, corner=0.15):
    from shapely.geometry.polygon import orient

    ring = np.asarray(orient(poly, 1.0).exterior.coords)
    pts, nrm = [], []
    for a, b in zip(ring[:-1], ring[1:]):
        L = float(np.linalg.norm(b - a))
        if L < 2 * corner + 0.05:
            continue
        e = (b - a) / L
        for s in np.arange(corner, L - corner + 1e-9, step):
            pts.append(a + e * s)
            nrm.append([e[1], -e[0]])
    return np.array(pts).reshape(-1, 2), np.array(nrm).reshape(-1, 2)


def exterior_doors(ctx, exclude=("garage", "carport")):
    """Exterior door openings: boundary stretches of enclosed rooms open at 0.3 m and 1.0 m above the floor
    whose far side is outside every enclosed room of the level. Returns (room, points, normal, wall thickness)."""
    import shapely
    from shapely.ops import unary_union

    out = []
    levels: dict = {}
    for r in ctx.rooms_of(enclosed=True):
        levels.setdefault(r.sp.level, []).append(r)
    for rooms in levels.values():
        inside = unary_union([r.poly.buffer(0.05) for r in rooms])
        for r in rooms:
            if r.type in exclude:
                continue
            b, n = _ring_samples(r.poly)
            if not len(b):
                continue
            s = b - n * 0.15
            D = np.column_stack([n, np.zeros(len(n))])
            opn = np.ones(len(b), dtype=bool)
            for h in (0.3, 1.0):
                tr = ctx.trace(np.column_stack([s, np.full(len(s), r.z0 + h)]), D, max_dist=1.0,
                               glass_blocks=True, foliage=False)
                opn &= tr.end == FREE
            far = b + n * 1.0
            door = opn & ~shapely.contains_xy(inside, far[:, 0], far[:, 1])
            if not door.any():
                continue
            back = ctx.trace(np.column_stack([b + n * 1.5, np.full(len(b), r.z0 + 1.0)]), -D, max_dist=1.5,
                             glass_blocks=True, foliage=False)
            thick_all = np.where(back.end == BUILDING, 1.5 - back.dist, np.nan)
            runs, cur = [], []
            for i in range(len(b)):
                if door[i] and (not cur or np.linalg.norm(b[i] - b[cur[-1]]) < 0.4):
                    cur.append(i)
                else:
                    if cur:
                        runs.append(cur)
                    cur = [i] if door[i] else []
            if cur:
                runs.append(cur)
            for run in runs:
                if len(run) * 0.25 < 0.6:
                    continue
                nb = [j for j in range(max(0, run[0] - 4), min(len(b), run[-1] + 5)) if not door[j]]
                th = np.nanmedian(thick_all[nb]) if nb and np.isfinite(thick_all[nb]).any() else 0.25
                out.append((r, b[run], n[run[0]], float(np.clip(th, 0.05, 0.8))))
    return out


def _rain_dirs(nh, alt_deg, offsets):
    base = math.degrees(math.atan2(nh[0], nh[1]))
    return _bearing_dirs([base + o for o in offsets], [alt_deg])


def check_rain_shelter(ctx, p):
    alt = 90.0 - float(p.get("angle_from_vertical", 30.0))
    offs = p.get("azimuth_offsets", [-85, -60, -30, 0, 30, 60, 85])
    F = ctx.facets
    res = []
    sc = ctx.scene
    for e in np.unique(F.elem[F.openable > 0]) if len(F.elem) else []:
        idx = _cap(np.nonzero(F.elem == e)[0], 40)
        fr = []
        for i in idx:
            n = F.n[i]
            dirs = _bearing_dirs(np.arange(8) * 45.0, [alt]) if n[2] > 0.7 else _rain_dirs(n, alt, offs)
            tr = ctx.trace(np.tile(F.c[i] + 0.03 * n, (len(dirs), 1)), dirs, glass_blocks=True, foliage=False)
            fr.append((tr.end == BUILDING).mean())
        res.append((f"window {sc.ids[e]}", float(np.mean(fr))))
    for r, pts, n, th in exterior_doors(ctx, tuple(p.get("door_exclude_types", ["garage", "carport"]))):
        dirs = _rain_dirs(n, alt, offs)
        q = pts[::2] + n * (th + 0.05)
        O = np.array([[x, y, r.z0 + h] for x, y in q for h in (0.15, 0.8, 1.5, 2.0)])
        tr = ctx.trace(np.repeat(O, len(dirs), 0), np.tile(dirs, (len(O), 1)), glass_blocks=True, foliage=False)
        res.append((f"door of {r.id} at ({pts[len(pts) // 2][0]:.1f}, {pts[len(pts) // 2][1]:.1f})",
                    float((tr.end == BUILDING).mean())))
    if not res:
        return 1.0, None, "no openable windows or exterior door openings found"
    s = float(np.mean([v for _, v in res]))
    worst = sorted(res, key=lambda t: t[1])[:6]
    det = (f"rays up at {p.get('angle_from_vertical', 30)} deg from vertical from the outside of {len(res)} openable "
           f"windows and exterior door openings, over the outward azimuths: mean sheltered share {s:.0%}; least: "
           + ", ".join(f"{k} {v:.0%}" for k, v in worst))
    return s, s, det


def check_escape_windows(ctx, p):
    types = set(p.get("types", ["bedroom"]))
    A, Ag = float(p.get("area_m2", 0.53)), float(p.get("area_ground_m2", 0.46))
    Hn, Wn, Sn = float(p.get("height_m", 0.61)), float(p.get("width_m", 0.51)), float(p.get("sill_max_m", 1.12))
    F = ctx.facets
    rooms = ctx.rooms_of(types=types, enclosed=True)
    usable = [r for r in ctx.potential_bedrooms(p) if r not in rooms] if p.get("potential_bedrooms") else []
    rooms += usable
    miss = ctx.undrawn_of(types=types, enclosed=True)
    if not rooms and not miss:
        return 1.0, None, "no sleeping rooms"
    # IRC R310.1: where a door is the escape opening it may be a side-hinged door or a slider, and the opening
    # leads directly to a yard (spec `doors: true`). A door counts when it opens straight outside and the ground
    # just beyond is no more than the grade-floor limit (sill_max) below the floor, so one can step out.
    exits: dict = {}
    if p.get("doors"):
        for r, pts, nrm, _ in exterior_doors(ctx, exclude=()):
            out = pts.mean(0) + nrm * 1.0
            g = _ground(ctx.site, out[0], out[1], default=-1e9)
            if r.z0 - g <= Sn and g <= r.z0 + 0.3:
                w = float(np.ptp(pts @ np.array([-nrm[1], nrm[0]]))) + 0.25
                exits.setdefault(r.id, []).append(w)
    rows, notes = [], []
    for r in rooms:
        best, bdesc = 0.0, "no exterior glazing"
        if exits.get(r.id):
            best, bdesc = 1.0, f"a door straight out to the ground ({max(exits[r.id]):.2f} m wide)"
        for e, idx in ctx.windows(r).items():
            o = float(F.openable[idx[0]])
            W, H, sill, n, nh, u, v = ctx.window_shape(r, idx)
            area = min(float(F.area[idx].sum()), W * H) * o
            out = v[:, :2].mean(0) + nh[:2] * 1.0
            g = _ground(ctx.site, out[0], out[1], default=-1e9)
            need = Ag if (r.z0 + sill) - g <= Sn else A
            s_dim = max(min(1, H / Hn) * min(1, W * o / Wn), min(1, H * o / Hn) * min(1, W / Wn))
            s = min(min(1.0, area / need), s_dim, ramp_score(sill, Sn, Sn + 0.5))
            if s > best or bdesc == "no exterior glazing":
                best = s
                bdesc = f"{ctx.scene.ids[e]}: open {area:.2f} m2, {W:.2f} x {H:.2f} m x {o:g}, sill {sill:.2f}"
        rows.append((r, best))
        notes.append((best, f"{r.id} ({r.type}, usable as a bedroom) {bdesc}" if r in usable else f"{r.id} {bdesc}"))
    notes = [t for _, t in sorted(notes, key=lambda x: x[0])]     # the rooms that fall short first
    det = (f"best {'escape opening (window or door straight out)' if p.get('doors') else 'glazing'} per sleeping room "
           f"against {A} m2 ({Ag} at ground), {Hn} m high, {Wn} m wide, sill <= {Sn} m: "
           + "; ".join(notes[:6]) + (f"; and {len(notes) - 6} more" if len(notes) > 6 else "") + _undrawn_note(miss))
    return _mean(rows, miss, by_area=False), float(np.mean([s for _, s in rows])) if rows else 0.0, det


def check_room_labels(ctx, p):
    """Informative: where a room's label and the way it is built disagree. A bedroom needs a window in a wall,
    a door and room for a bed; a study or store room with all three is read as a bedroom."""
    beds = ctx.rooms_of(types={"bedroom"}, enclosed=True)
    others = ctx.rooms_of(types=set(p.get("potential_types", POTENTIAL_BEDROOM_TYPES)), enclosed=True)
    notes = []
    for r in beds:
        f = ctx.bedroom_features(r)
        lack = [("no window in a wall", f["window"]), ("open to the next room" if f["open"] else "no door",
                                                       f["doors"] >= 1 and not f["open"]), ("no room for a bed", f["bed"])]
        lack = [w for w, ok in lack if not ok]
        if lack:
            notes.append(f"{r.id} labelled bedroom: {', '.join(lack)}")
    for r in ctx.potential_bedrooms(p):
        notes.append(f"{r.id} {r.type} can be used as a bedroom (a door, a window, a bed fits, {r.area:.1f} m2)")
    n = len(beds) + len(others)
    if not n:
        return 1.0, 0, "no bedrooms or studies, workrooms, family or store rooms drawn"
    det = (f"{n - len(notes)} of {n} bedrooms, studies, workrooms, family and store rooms are built as their labels "
           f"say" + ("; " + "; ".join(notes[:8]) + (f"; and {len(notes) - 8} more" if len(notes) > 8 else "")
                     if notes else ""))
    return 1.0 - len(notes) / n, len(notes), det


def check_cross_ventilation(ctx, p):
    types = set(p.get("types", HABITABLE))
    min_side = float(p.get("min_side_m2", 0.1))
    high = float(p.get("high_vent_m", 1.8))
    min_sky = float(p.get("min_sky", 0.15))
    F = ctx.facets
    rooms = ctx.rooms_of(types=types, enclosed=True)
    miss = ctx.undrawn_of(types=types, enclosed=True)
    if not rooms and not miss:
        return 0.0, None, "no habitable rooms drawn"
    rows, notes = [], []
    for r in rooms:
        sides: dict = {}
        for idx in ctx.windows(r).values():
            for i in idx:
                if F.openable[i] <= 0 or F.sky[i] < min_sky:
                    continue
                n = F.n[i]
                key = "up" if n[2] > 0.7 else int(round(math.degrees(math.atan2(n[0], n[1])) / 45.0)) % 8
                a = F.area[i] * F.openable[i]
                s = sides.setdefault(key, [0.0, np.zeros(3), np.inf])
                s[0] += a
                s[1] += a * n
                s[2] = min(s[2], F.tri[i][:, 2].min() - r.z0)
        good = [(k, _unit(v[1]), k == "up" or v[2] >= high) for k, v in sides.items() if v[0] >= min_side]
        ok = False
        for i in range(len(good)):
            for j in range(i + 1, len(good)):
                ang = math.degrees(math.acos(max(-1.0, min(1.0, float(good[i][1] @ good[j][1])))))
                if ang >= 89.0 or (ang >= 44.0 and (good[i][2] or good[j][2])):
                    ok = True
        s = 1.0 if ok else (0.5 if good else 0.0)
        rows.append((r, s))
        if not ok:
            notes.append(f"{r.id} {len(good)} side(s)")
    det = (f"rooms with openable glazing open to outside air on two sides >= 90 deg apart (or one side plus a high vent "
           f"or roof light): {sum(1 for _, s in rows if s == 1)}/{len(rows) + len(miss)}"
           + (f"; failing: {', '.join(notes[:8])}" if notes else "") + _undrawn_note(miss))
    s = _mean(rows, miss, by_area=False)
    return s, s, det


def check_low_sill_guards(ctx, p):
    sill_min, top, reach = float(p.get("sill_m", 0.90)), float(p.get("guard_top_m", 1.00)), float(p.get("reach_m", 0.3))
    F = ctx.facets
    rooms = ctx.rooms_of(enclosed=True)
    if not rooms:
        return 1.0, None, "no rooms drawn"
    gz = [_ground(ctx.site, *r.poly.representative_point().coords[0], default=np.nan) for r in rooms]
    g = float(np.nanmedian(gz)) if np.isfinite(gz).any() else min(r.z0 for r in rooms)
    elevs = sorted({float(lv["elevation"]) for lv in ctx.sub.levels.values()} | {r.z0 for r in rooms})
    ground_floor = next((z for z in elevs if z >= g - 1.0), elevs[0])
    res, fixed, exempt = [], 0, 0
    for r in rooms:
        if r.z0 <= ground_floor + 1.0:
            continue
        for e, idx in ctx.windows(r).items():
            W, H, sill, n, nh, u, v = ctx.window_shape(r, idx)
            if sill >= sill_min - 0.01 or abs(n[2]) > 0.7:
                continue
            if F.openable[idx[0]] <= 0:
                fixed += 1
                continue
            cm = F.c[idx].mean(0)
            q = np.array([cm[0], cm[1], r.z0 + 0.5]) + nh * (0.6 + float(np.max(F.c[idx] @ nh) - cm @ nh))
            dd, own, _ = ctx.scene.first_hit(q[None], np.array([[0.0, 0.0, -1.0]]))
            if np.isfinite(dd[0]) and dd[0] <= 1.5:
                exempt += 1
                continue
            plane = float(np.max(F.c[idx] @ nh))
            pu = v @ u
            cols = np.arange(pu.min() + 0.1, pu.max() - 0.1 + 1e-9, 0.25) if np.ptp(pu) > 0.3 else [pu.mean()]
            hit = []
            for s in cols:
                base = cm + u * (s - cm @ u) + nh * (plane - cm @ nh)
                O = np.array([[base[0], base[1], r.z0 + h] for h in (top - 0.08, top - 0.04, top - 0.01)])
                t1 = ctx.trace(O + nh * 0.01, np.tile(nh, (3, 1)), max_dist=reach + 0.05, glass_blocks=True, foliage=False)
                t2 = ctx.trace(O - nh * 0.12, np.tile(-nh, (3, 1)), max_dist=reach, foliage=False)
                b1 = (t1.end == BUILDING) & (t1.owner != e)
                hit.append(bool(b1.any() or (t2.end == BUILDING).any()))
            res.append((ctx.scene.ids[e], r.id, sill, float(np.mean(hit))))
    if not res:
        return 1.0, None, (f"no openable window above the ground floor with a sill below {sill_min} m over a drop"
                           f" ({fixed} fixed, {exempt} opening onto a floor)")
    s = float(np.mean([c for *_, c in res]))
    det = (f"openable windows above the ground floor with sill < {sill_min} m over a drop: {len(res)}; share of each "
           f"protected by a guard or wall reaching {top} m within {reach} m: "
           + ", ".join(f"{w} ({rid}, sill {sl:.2f}) {c:.0%}" for w, rid, sl, c in sorted(res, key=lambda t: t[3])[:6])
           + f"; {fixed} fixed windows taken as protection")
    return s, s, det


CHECKS = {
    "roof_cover": check_roof_cover,
    "outdoor_shelter": check_outdoor_shelter,
    "ceiling_height": check_ceiling_height,
    "enclosure": check_enclosure,
    "glazing_ratio": check_glazing_ratio,
    "openable_windows": check_openable_windows,
    "daylight": check_daylight,
    "sun_living": check_sun_living,
    "sun_outdoor": check_sun_outdoor,
    "morning_sun": check_morning_sun,
    "solar_gain": check_solar_gain,
    "view": check_view,
    "falls_distance": check_falls_distance,
    "falls_sight": check_falls_sight,
    "woods_view": check_woods_view,
    "privacy": check_privacy,
    "rain_shelter": check_rain_shelter,
    "escape_windows": check_escape_windows,
    "room_labels": check_room_labels,
    "cross_ventilation": check_cross_ventilation,
    "low_sill_guards": check_low_sill_guards,
}


def run(sub, site, spec) -> list:
    cfg = dict(DEFAULTS)
    cfg.update((spec or {}).get("light") or {})
    checks = cfg.get("checks") or {}
    if not checks:
        return []
    try:
        ctx = Ctx(sub, site, cfg)
    except Exception as exc:
        return [Check("light: scene", GROUP, 0.0, f"scene could not be built: {type(exc).__name__}: {exc}"[:300])]
    out = []
    for name, p in checks.items():
        p = dict(p or {})
        kind = p.get("kind", name)
        title = p.get("title", name.replace("_", " "))
        weight, source = float(p.get("weight", 1.0)), str(p.get("source", ""))
        t0 = time.time()
        fn = CHECKS.get(kind)
        try:
            if fn is None:
                raise KeyError(f"unknown light check kind '{kind}'")
            score, value, detail = fn(ctx, p)
        except Exception as exc:
            score, value, detail = 0.0, None, f"check failed: {type(exc).__name__}: {exc}"
        ctx.timings[name] = round(time.time() - t0, 2)
        out.append(Check(title, GROUP, clamp01(score), detail, weight,
                         None if value is None else float(value), source))
    return out
