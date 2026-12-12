"""Light, sun, views, privacy and shelter: every grader v2 check that is a ray simulation.

    from .light import run
    checks = run(sub, site, spec)          # thresholds from spec["light"]; see tasks-v2/<task>/spec/light.yaml

The scene
- Building elements of model.glb. Glazing lets light through with `glass_transmittance` per glazing
  element crossed (about a double-glazed unit) and blocks nothing for views. Door leaves are taken
  to be open (closed for privacy). Thin declared 'other' elements (louvres, slats, frames, gutters) are
  screens: opaque for views, rain and privacy, `screen_transmittance` for daylight and sun, and
  transparent when deciding whether a pane faces outside. Guards and fixtures are opaque except in that
  test. Every other element is opaque.
- Terrain, neighbour buildings (prisms) and solid site features (boulder, cottage) are opaque.
- Tree crowns are vertical cylinders and woods are prisms up to their `top_z`; both attenuate:
  T = t ** (path length / reference length), t = 0.5 across a crown, or per `woods.halving_m` of woods.

Every check function takes (ctx, params) and returns (score, value, detail) or, when the grader cannot
decide, (score, value, "not verified: <reason>...", "NOT_VERIFIED") (see `_nv`). `run` wraps each one, so
an exception becomes NOT_VERIFIED with the error in the detail.

What cannot be verified (grader v5.0): a check that would fail only because of rooms the plan does not
draw, a model whose nodes are not named by element id (untyped 'other' geometry may be the glazing or the
ceiling), or a result inside the measurement tolerance of its limit reports NOT_VERIFIED instead of FAIL.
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
OPAQUE, GLASS, PASS, SCREEN, RAIL = 0, 1, 2, 3, 4   # what an element does to a ray (see the module docstring)
FREE, BUILDING, GROUND, OTHER = 0, 1, 2, 3      # what ended a ray: nothing (or max_dist), own building, terrain, neighbour/feature
EPS = 1e-3
GOLDEN = math.pi * (3 - math.sqrt(5))
NV = "NOT_VERIFIED"
PANE_MAX_THICK = 0.6     # a glazing part this thin (and plate-like) is a pane: one face is its glazed area
SCREEN_MAX_THICK = 0.35   # a declared 'other' element no thicker than this is a screen, slat, frame or gutter
UNTYPED_SHARE = 0.05      # share of the model's surface in untyped nodes above which glazing and ceilings are unknown
# glass a neighbour cannot see through (names, materials and metadata)
OBSCURE_RX = re.compile(r"obscur|frost|translucen|opal|etched|acid[ -]?etch|sand[ -]?blast|fritt|satin|patterned|reeded",
                        re.I)
# metadata that says a low window is protected (a guard, a restrictor or a fixed lower pane)
GUARD_META = ("guard", "guarded", "restrictor", "opening_restrictor", "fixed_lower_pane", "fixed_lower_m",
              "fixed_below_m", "guard_height_m")

# labels a plan reviewer reads as possible bedrooms when the room is built like one (laundries, pantries,
# dressing and plant rooms have a use of their own and are left out)
POTENTIAL_BEDROOM_TYPES = ("study", "workroom", "family_room", "storage", "other")

DEFAULTS = {
    "glass_transmittance": 0.7,   # light transmittance of one glazing element (a double-glazed unit)
    "screen_transmittance": 0.5,  # daylight and sun through one louvre slat or screen (inter-reflection)
    "pane_merge_m": 0.3,          # hits on the same glazing element closer than this are one crossing
    "escape_rays": 192,           # directions on the sphere for 'does this pane face outside' (about half are outward)
    "exterior_min": 0.05,         # area-weighted share of those rays that must escape for an exterior pane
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


def _fib_sphere(n: int) -> np.ndarray:
    """n directions spread evenly over the whole sphere (Fibonacci lattice, deterministic)."""
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    r = np.sqrt(np.maximum(0.0, 1 - z * z))
    phi = i * GOLDEN
    return np.column_stack([r * np.cos(phi), r * np.sin(phi), z])


def _nv(score, value, reason: str, detail: str = ""):
    """A check result the grader cannot verify: outcome NOT_VERIFIED, the reason first in the detail."""
    return score, value, f"not verified: {reason}" + (f"; {detail}" if detail else ""), NV


def _principal(vertices) -> tuple:
    """(axes as rows, extents along them) of a point cloud's principal directions, thinnest first."""
    v = np.asarray(vertices, dtype=float)
    if len(v) < 4:
        return np.eye(3), np.ptp(v, axis=0) if len(v) else np.zeros(3)
    _, vec = np.linalg.eigh(np.cov((v - v.mean(0)).T))
    ax = vec.T
    ext = np.ptp(v @ ax.T, axis=0)
    o = np.argsort(ext)
    return ax[o], ext[o]


def _thin(mesh) -> bool:
    try:
        return float(_principal(mesh.vertices)[1][0]) <= SCREEN_MAX_THICK
    except Exception:
        return False


def is_obscure(e) -> bool:
    """Glazing a neighbour cannot see through: metadata `obscure: true`, or obscure, frosted, etched, fritted...
    in its id, material or a metadata value (its name, its glass)."""
    meta = e.meta if isinstance(e.meta, dict) else {}
    if "obscure" in meta:
        return str(meta["obscure"]).lower() in ("true", "1", "yes")
    text = " ".join([str(e.id), str(e.material or "")] + [str(v) for v in meta.values() if isinstance(v, str)])
    return bool(OBSCURE_RX.search(text))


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
    if e.type == "other" and getattr(e, "declared", True) and _thin(e.mesh):
        return SCREEN     # declared louvres, slats, frames, gutters; an untyped node may be a wall: opaque
    if e.type in ("guard", "fixture"):
        return RAIL
    return OPAQUE


class LightScene:
    """Embree scene of the elements, terrain, neighbours and solid features, plus analytic foliage."""

    def __init__(self, sub, site, cfg):
        import trimesh

        self.ids, self.types, kinds, parts, owner = [], [], [], [], []
        self.elems = []
        for e in sub.elements.values():
            if e.mesh is None or len(e.mesh.faces) == 0:
                continue
            self.elems.append(e)
            self.ids.append(e.id)
            self.types.append(e.type)
            kinds.append(element_kind(e))
            parts.append(e.mesh)
            owner.append(np.full(len(e.mesh.faces), len(self.ids) - 1, dtype=np.int32))
        self.kinds = np.array(kinds, dtype=np.int8)
        self.type_arr = np.array(self.types, dtype=object)
        self.index = {eid: i for i, eid in enumerate(self.ids)}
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
              max_iter=None, chunk=400_000, screens="block", screen_t=0.5, rails="block", block_mask=None,
              pass_mask=None) -> Trace:
        """screens: 'block' (views, rain, privacy), 'partial' (screen_t per screen crossed: daylight, sun) or
        'pass'; rails ('block' or 'pass') for guards and fixtures; block_mask / pass_mask: per-element overrides
        (e.g. doors closed and obscure glass for privacy). Glass, open doors and passing elements continue the
        ray for up to max_iter layers (12, or 40 when screens let rays on: a louvre bank has many slats)."""
        if max_iter is None:
            max_iter = 12 if screens == "block" else 40
        o = np.asarray(o, dtype=float).reshape(-1, 3)
        d = _unit(np.asarray(d, dtype=float).reshape(-1, 3))
        n = len(o)
        md = np.broadcast_to(np.asarray(max_dist, dtype=float), (n,)).copy()
        kw = dict(screens=screens, screen_t=screen_t, rails=rails, block_mask=block_mask, pass_mask=pass_mask)
        if n > chunk:
            parts = [self.trace(o[i:i + chunk], d[i:i + chunk], md[i:i + chunk], glass_t, glass_blocks, foliage,
                                merge, max_iter, chunk, **kw) for i in range(0, n, chunk)]
            return Trace(*(np.concatenate([getattr(p, f) for p in parts]) for f in ("T", "end", "dist", "owner", "panes")))
        kinds = self.kinds.copy()
        if screens == "pass":
            kinds[kinds == SCREEN] = PASS
        elif screens != "partial":
            kinds[kinds == SCREEN] = OPAQUE
        kinds[kinds == RAIL] = PASS if rails == "pass" else OPAQUE
        if pass_mask is not None and len(kinds):
            kinds[np.asarray(pass_mask, bool)] = PASS
        if block_mask is not None and len(kinds):
            kinds[np.asarray(block_mask, bool)] = OPAQUE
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
            k = np.full(len(own), OPAQUE, dtype=np.int8)
            el = own >= 0
            if len(kinds):
                k[el] = kinds[own[el]]
            glass = ~free & (k == GLASS) & (not glass_blocks)
            scr = ~free & (k == SCREEN)
            pas = ~free & (k == PASS)
            block = ~free & ~glass & ~pas & ~scr
            b = alive[block]
            T[b] = 0.0
            stop[b] = t[block]
            owner[b] = own[block]
            ob = own[block]
            end[b] = np.where(ob >= 0, BUILDING, np.where(ob == TERRAIN, GROUND, OTHER))
            for sel, tf, is_glass in ((glass, glass_t, True), (scr, screen_t, False)):
                g = alive[sel]
                if len(g):
                    tg, og = t[sel], own[sel]
                    new = ~((last_g[g] == og) & (tg - last_t[g] < merge))
                    T[g[new]] *= tf
                    if is_glass:
                        panes[g[new]] += 1
                    last_g[g] = og
                    last_t[g] = tg
            cont = glass | pas | scr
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
    sky: np.ndarray      # upward outward test rays reaching the outside, screens partly transmitting (daylight)
    openable: np.ndarray
    air: np.ndarray = None   # all outward test rays reaching the outside air, screens and rails passing
    depth: np.ndarray = None  # thickness of the pane behind the facet (0 for a glass volume): the room side lies past it


def _empty_facets() -> Facets:
    z = np.zeros((0, 3))
    return Facets(np.zeros(0, int), z, z, np.zeros(0), np.zeros((0, 3, 3)), np.zeros(0), np.zeros(0), np.zeros(0),
                  np.zeros(0))


def _tri_areas(tri) -> np.ndarray:
    tri = np.asarray(tri, dtype=float).reshape(-1, 3, 3)
    return 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)


def _subdivide(tri, nrm, max_edge):
    """Split triangles until no edge is longer than max_edge: (triangles, normals oriented as their parent's,
    areas), slivers dropped."""
    import trimesh

    tri = np.asarray(tri, dtype=float).reshape(-1, 3, 3)
    v = tri.reshape(-1, 3)
    f = np.arange(len(v)).reshape(-1, 3)
    try:
        v2, f2, idx = trimesh.remesh.subdivide_to_size(v, f, max_edge=max_edge, max_iter=8, return_index=True)
        t2, par = np.asarray(v2)[np.asarray(f2)], np.asarray(nrm)[np.asarray(idx)]
    except Exception:
        t2, par = tri, np.asarray(nrm)
    n2 = _unit(np.cross(t2[:, 1] - t2[:, 0], t2[:, 2] - t2[:, 0]))
    n2 = np.where((np.einsum("ij,ij->i", n2, par) < 0)[:, None], -n2, n2)
    a2 = _tri_areas(t2)
    ok = a2 > 1e-6
    return t2[ok], n2[ok], a2[ok]


def pane_surfaces(mesh) -> list:
    """The glass surfaces of one glazing mesh, per connected part: [(part, label, triangles, unit normals, depth)].

    A plate (a pane, or a window modelled as a box with its frame depth: no thicker than PANE_MAX_THICK nor
    than half its smaller width) gives its two broad faces as
    labels +1 and -1 along its thickness axis, normals pointing away from the glass; a single-sheet pane gives
    its sheet for both. Edge faces are dropped, so the glazed area is the pane area (one face), not the faces
    of the whole solid; depth is the plate's thickness. A thick part (a glass volume) gives each face on its own
    (label 0, normal outward, depth 0)."""
    try:
        comps = mesh.split(only_watertight=False) or [mesh]
    except Exception:
        comps = [mesh]
    out = []
    for ci, c in enumerate(comps):
        tri = np.asarray(c.triangles, dtype=float)
        if not len(tri):
            continue
        cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nrm = _unit(cr)
        try:
            if c.is_watertight and float(c.volume) < 0:
                nrm = -nrm
        except Exception:
            pass
        ax, ext = _principal(np.asarray(c.vertices))
        a0 = ax[0]
        if ext[0] <= min(PANE_MAX_THICK, 0.5 * ext[1]):
            dots = nrm @ a0
            for s in (1, -1):
                m = s * dots >= 0.5
                if not m.any():
                    m = -s * dots >= 0.5        # a single sheet: the same triangles face both ways
                if m.any():
                    n = nrm[m] * np.sign(s * dots[m])[:, None]
                    out.append((ci, s, tri[m], n, float(ext[0])))
        else:
            out.append((ci, 0, tri, nrm, 0.0))
    return out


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
        self.screen_t = float(cfg.get("screen_transmittance", DEFAULTS["screen_transmittance"]))
        # nodes not named by element id are typed by their name or left 'other': the glazing, walls and ceilings
        # among them are unknown, so a failure that missing glass or ceilings could explain is not verified
        tot = unt = 0.0
        for e in self.scene.elems:
            a = float(e.mesh.area)
            tot += a
            if not getattr(e, "declared", True) and e.type == "other":
                unt += a
        self.untyped_share = unt / tot if tot > 0 else 0.0
        self.untyped = self.untyped_share >= float(cfg.get("untyped_share", UNTYPED_SHARE))
        self.pane_log: dict = {"exterior": 0, "interior": [], "backed": []}
        self._up: dict = {}
        self._ceil: dict = {}
        self._vscenes: dict = {}
        self._facets = None
        self._assign = None
        self._topo = None
        self._groups = None
        self._bedfeat: dict = {}
        self.timings: dict = {}

    def trace(self, o, d, **kw):
        kw.setdefault("glass_t", self.glass_t)
        kw.setdefault("merge", self.merge)
        kw.setdefault("screen_t", self.screen_t)
        return self.scene.trace(o, d, **kw)

    def untyped_note(self) -> str:
        return (f"{self.untyped_share:.0%} of the model's surface is in nodes not named by element id (typed "
                f"'other'): glazing or ceilings among them cannot be told apart")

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

    # ---- floor-to-ceiling heights
    @property
    def ceil_types(self) -> np.ndarray:
        """Element types as the ceiling survey reads them: a glazing element lying flat (area-weighted |n_z| > 0.7,
        a rooflight or glass roof) is 'glass_roof'; a vertical pane stays 'glazing'."""
        if getattr(self, "_ceil_types", None) is None:
            out = np.array(self.scene.types, dtype=object)
            for i, e in enumerate(self.scene.elems):
                if e.type == "glazing":
                    a = e.mesh.area_faces
                    if a.sum() > 0 and float(np.average(np.abs(e.mesh.face_normals[:, 2]), weights=a)) > 0.7:
                        out[i] = "glass_roof"
            self._ceil_types = out
        return self._ceil_types

    def _vcast(self, o, sign, stop, max_dist=np.inf):
        """First hit straight up (sign 1) or down (-1) from o on an element whose ceiling type is in stop (or the
        terrain, 'terrain' in stop): (distance, type, element id, entering: the ray meets that face from outside).
        It casts against a scene of those elements only, so a fixture or panel whose face coincides with a floor
        or ceiling cannot hide it."""
        key = tuple(sorted(stop))
        if key not in self._vscenes:
            import trimesh

            sc, ct = self.scene, self.ceil_types
            parts, own = [], []
            for i, e in enumerate(sc.elems):
                if ct[i] in stop:
                    parts.append(e.mesh)
                    own.append(np.full(len(e.mesh.faces), i, dtype=np.int32))
            if "terrain" in stop and sc.mesh is not None:
                m = sc.owner == TERRAIN
                if m.any():
                    parts.append(trimesh.Trimesh(sc.mesh.vertices, sc.mesh.faces[m], process=False))
                    own.append(np.full(int(m.sum()), TERRAIN, dtype=np.int32))
            mesh = trimesh.util.concatenate(parts) if parts else None
            self._vscenes[key] = (mesh, np.concatenate(own) if own else np.zeros(0, np.int32))
        mesh, owner = self._vscenes[key]
        n = len(o)
        dist = np.full(n, np.inf)
        typ = np.full(n, "", dtype=object)
        eid = np.full(n, "", dtype=object)
        enter = np.ones(n, dtype=bool)
        if mesh is None or not n:
            return dist, typ, eid, enter
        d = np.tile([0.0, 0.0, float(sign)], (n, 1))
        # all hits, nearest one at or past the start kept: a first-hit query can return a face the start point sits
        # on (t a hair below zero) and then drop the real hit behind it
        tri, ray, loc = mesh.ray.intersects_id(o, d, multiple_hits=True, return_locations=True)
        if len(tri):
            t = (loc[:, 2] - o[ray, 2]) * sign
            ok = (t >= 0) & (t <= max_dist)
            tri, ray, t = tri[ok], ray[ok], t[ok]
            srt = np.lexsort((t, ray))
            tri, ray, t = tri[srt], ray[srt], t[srt]
            first = np.r_[True, ray[1:] != ray[:-1]] if len(ray) else np.zeros(0, bool)
            tri, ray, t = tri[first], ray[first], t[first]
            ow = owner[tri]
            dist[ray] = t
            typ[ray] = np.where(ow >= 0, self.ceil_types[np.maximum(ow, 0)], "terrain")
            eid[ray] = [self.scene.ids[k] if k >= 0 else "terrain" for k in ow]
            enter[ray] = mesh.face_normals[tri, 2] * sign < 0
        return dist, typ, eid, enter

    def _in_wall_line(self, start, ceid, ctyp, base) -> np.ndarray:
        """Per point whose ceiling hit is a wall: True when that wall stands on the floor below the point (the
        point is under the head of an opening in it), or when it is a header flanked at both ends of its long
        side by walls in line with it (running the same way, across the same strip) that stand on that floor
        (bounding boxes, 5 cm slack). A downstand from wall to wall across a room meets its end walls square
        on, so it stays a beam."""
        if not hasattr(self, "_wbox"):
            self._wbox = {e.id: e.mesh.bounds for e in self.scene.elems
                          if e.mesh is not None and len(e.mesh.faces) and self.ceil_types[self.scene.index[e.id]] == "wall"}
        out = np.zeros(len(ceid), bool)
        for k, (eid, t) in enumerate(zip(ceid, ctyp)):
            if t != "wall" or eid not in self._wbox:
                continue
            b = self._wbox[eid]
            if b[0, 2] <= base[k] + 0.1:
                out[k] = True
                continue
            ax = 0 if b[1, 0] - b[0, 0] >= b[1, 1] - b[0, 1] else 1
            cx = 1 - ax
            ends = 0
            for side in (0, 1):
                lo, hi = b[0].copy(), b[1].copy()
                lo[ax], hi[ax] = (b[0, ax] - 0.05, b[0, ax] + 0.05) if side == 0 else (b[1, ax] - 0.05, b[1, ax] + 0.05)
                for oid, ob in self._wbox.items():
                    oax = 0 if ob[1, 0] - ob[0, 0] >= ob[1, 1] - ob[0, 1] else 1
                    ov = min(ob[1, cx], b[1, cx]) - max(ob[0, cx], b[0, cx])
                    inline = oax == ax and ov >= 0.5 * min(ob[1, cx] - ob[0, cx], b[1, cx] - b[0, cx])
                    if oid != eid and inline and ob[0, 2] <= base[k] + 0.1 and ob[1, 2] >= b[0, 2] - 0.05 and \
                            np.all(ob[0, :2] <= hi[:2]) and np.all(ob[1, :2] >= lo[:2]):
                        ends += 1
                        break
            out[k] = ends == 2
        return out

    def ceiling(self, room) -> dict:
        """Clear height at each grid point: from the floor below the point (the first slab, foundation, roof,
        ramp, stair or site surface met going down from 1 m above the level, at most 1 m below the level, else
        the terrain) to the first ceiling above it. A slab, roof or glass roof is a ceiling ('min'); a beam or
        the underside of a wall standing clear of the floor is a beam ('beam'); the head of an opening in a wall
        line is a door head ('door'). 'other' elements, fixtures, guards, doors, vertical glass, columns' sides
        and the terrain are not ceilings. A stair soffit is the ceiling of a room that lies wholly under it.
        Not measured: points whose floor is a stair or ramp or lies more than FLOOR_OFF off the level, points
        under a stair in a room that holds one, inside a wall or column, or open to the sky. With no floor
        drawn the point is measured from the room level (state 'datum')."""
        if room.id in self._ceil:
            return self._ceil[room.id]
        pts = self.points(room, inset=0.1)
        n = len(pts)
        z1 = room.z0 + 1.0
        o = np.column_stack([pts, np.full(n, z1)])
        # face orientation is not trusted for floors (exported slabs often have flipped or open faces)
        # two rays a few millimetres apart: a ray along a triangle edge of the floor slab can slip through it, and a
        # missed floor would read the slab itself as a ceiling; the higher floor found wins
        stop = ("slab", "foundation", "roof", "ramp", "stair", "site", "wall", "column")
        fds = [self._vcast(o + np.array([dx, dy, 0.0]), -1, stop, max_dist=2.0)[:2]
               for dx, dy in ((0.0021, 0.0013), (-0.0017, 0.0029))]
        fd = np.fmin(fds[0][0], fds[1][0])
        ftyp = np.where(fds[0][0] <= fds[1][0], fds[0][1], fds[1][1])
        td, _, _, _ = self._vcast(o + np.array([0.0021, 0.0013, 0.0]), -1, ("terrain",), max_dist=2.0)
        inside = np.isin(ftyp, ["wall", "column"])      # a wall or column stands here: the point is in its footprint
        has_f = np.isfinite(fd) & ~inside
        has_t = ~has_f & ~inside & np.isfinite(td)
        floor = np.where(has_f, z1 - fd, np.where(has_t, z1 - td, np.nan))
        # "datum": no floor drawn under the point; it is measured from the room's level, and a shortfall found only
        # at such points is not verified (the check reads them as uncertain)
        state = np.full(n, "ok", dtype=object)
        state[~(has_f | has_t)] = "datum"
        state[inside] = "inside an element"
        # a stair or ramp tread is not the room floor (its headroom is a stair rule), nor is a floor more than
        # 0.5 m off the room's level (a platform, or a level datum that does not match the model)
        state[has_f & np.isin(ftyp, ["stair", "ramp"])] = "on a stair"
        state[(state == "ok") & (np.abs(floor - room.z0) > FLOOR_OFF)] = "floor off the level"
        start = np.column_stack([pts + np.array([0.0021, 0.0013]), np.where(np.isfinite(floor), floor, room.z0) + 0.05])
        cd, ctyp, ceid, cen = self._vcast(start, 1, ("slab", "roof", "glass_roof", "beam", "wall", "column",
                                                      "stair", "ramp"), max_dist=40.0)
        ceil = start[:, 2] + cd
        kind = np.where(np.isin(ctyp, ["beam", "wall"]), "beam", "min").astype(object)
        meas = np.isin(state, ["ok", "datum"])
        state[meas & ~np.isfinite(cd)] = "open to the sky"
        # in a room that holds a stair, the floor under the flight is not measured; a room that lies (almost)
        # wholly under a stair, such as a cupboard, has the stair soffit as its ceiling
        under = meas & np.isin(ctyp, ["stair", "ramp"])
        if not (n and under.mean() >= STAIR_ROOM):
            state[under] = "under a stair"
        # met from inside: the point lies within a wall or column footprint (slab and roof faces are not judged)
        meas = np.isin(state, ["ok", "datum"])
        state[meas & np.isfinite(cd) & ((~cen & np.isin(ctyp, ["wall", "beam"])) | (ctyp == "column"))] = \
            "inside an element"
        # the head of an opening in a wall that stands on this floor, or a header between two such walls: the
        # point is in a doorway through a wall line ('door', held to door headroom); a wall element that stops
        # above the floor with no wall below it on either side is a downstand and keeps the beam rule
        base = np.where(np.isfinite(floor), floor, room.z0)
        meas = np.isin(state, ["ok", "datum"])
        kind[meas & (ctyp == "wall") & self._in_wall_line(start, ceid, ctyp, base)] = "door"
        h = np.where(meas, ceil - base, np.nan)
        out = {"pts": pts, "h": h, "kind": kind, "state": state, "elem": ceid, "floor": floor}
        self._ceil[room.id] = out
        return out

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
        """Exterior glazing as small facets on the outer face of each pane (see `pane_surfaces`).

        Each face of a pane is tested with rays over its full outward hemisphere (about half of
        `escape_rays`), starting 0.02 m off the glass: a ray reaching the sky, the ground or a neighbour is
        outside. Screens, guards and fixtures let rays pass; other glazing and every other element stop them,
        so glass set inside an uncut wall stays inside. The face with the larger area-weighted escape is the
        outer face, and the pane is exterior when at least `exterior_min` of its rays escape; then every facet
        of that face is kept (glass shaded by a louvre is still glass). A pane whose inner face lies against an
        opaque element over most of its area (glass in front of an uncut wall, a spandrel) lights nothing and is
        dropped. A glass volume (a thick part) is judged face by face."""
        sc = self.scene
        surf = []
        for i in [i for i, t in enumerate(sc.types) if t == "glazing"]:
            try:
                for part, lab, tri, n, dep in pane_surfaces(sc.elems[i].mesh):
                    surf.append((i, part, lab, tri, n, dep))
            except Exception as exc:
                sc.notes.append(f"glazing {sc.ids[i]} could not be read ({type(exc).__name__})")
        if not surf:
            return _empty_facets()
        one_side = sum(float(_tri_areas(t).sum()) * (0.5 if lab else 1.0) for _, _, lab, t, _, _ in surf)
        max_edge = max(0.35, math.sqrt(max(one_side, 1.0) / 5000.0))
        groups: dict = {}
        E, G, L, C, N, A, TRI, DEP = [], [], [], [], [], [], [], []
        for i, part, lab, tri, n, dep in surf:
            t2, n2, a2 = _subdivide(tri, n, max_edge)
            g = groups.setdefault((i, part), len(groups))
            E.append(np.full(len(t2), i))
            G.append(np.full(len(t2), g))
            L.append(np.full(len(t2), lab))
            C.append(t2.mean(axis=1))
            N.append(n2)
            A.append(a2)
            TRI.append(t2)
            DEP.append(np.full(len(t2), dep))
        E, G, L, DEP = np.concatenate(E), np.concatenate(G), np.concatenate(L), np.concatenate(DEP)
        C, N, A, TRI = np.vstack(C), np.vstack(N), np.concatenate(A), np.vstack(TRI)
        if not len(C):
            return _empty_facets()
        guards = np.array([t == "guard" for t in sc.types], dtype=bool)
        dirs = _fib_sphere(int(self.cfg.get("escape_rays", DEFAULTS["escape_rays"])))
        fi, ki = np.nonzero(N @ dirs.T > 0.02)
        tr = self.trace(C[fi] + N[fi] * 0.02, dirs[ki], glass_blocks=True, foliage=False, screens="partial",
                        rails="pass", pass_mask=guards)
        esc = (tr.end != BUILDING).astype(float)
        up = dirs[ki, 2] >= 0
        cnt = np.maximum(np.bincount(fi, minlength=len(C)), 1)
        air = np.bincount(fi, weights=esc, minlength=len(C)) / cnt
        sky = (np.bincount(fi, weights=esc * tr.T * up, minlength=len(C))
               / np.maximum(np.bincount(fi, weights=up.astype(float), minlength=len(C)), 1))
        # inner face against an opaque element: short rays from the face opposite each candidate outer face
        bk = sc.trace(C + N * 0.02, N, max_dist=0.25, glass_t=1.0, foliage=False, screens="pass", rails="pass")
        backed = bk.end == BUILDING
        thr = float(self.cfg.get("exterior_min", DEFAULTS["exterior_min"]))
        keep = np.zeros(len(C), dtype=bool)
        self.pane_log = {"exterior": 0, "interior": [], "backed": []}
        for (i, part), g in groups.items():
            m = G == g
            if (L[m] == 0).all():
                keep |= m & (air >= thr)
                self.pane_log["exterior"] += int((m & (air >= thr)).any())
                continue
            esc_side = {s: float(np.average(air[m & (L == s)], weights=A[m & (L == s)])) if (m & (L == s)).any()
                        else -1.0 for s in (1, -1)}
            s = 1 if esc_side[1] >= esc_side[-1] else -1
            if esc_side[s] < thr:
                # glass with opaque material against both faces sits inside an uncut wall: logged with the backed
                # panes (a window the model may not have cut); otherwise it is internal glazing
                both = all((m & (L == t)).any() and float(np.average(backed[m & (L == t)], weights=A[m & (L == t)]))
                           >= 0.6 for t in (1, -1))
                self.pane_log["backed" if both else "interior"].append(sc.ids[i])
                continue
            inner = m & (L == -s)
            if inner.any() and float(np.average(backed[inner], weights=A[inner])) >= 0.6:
                self.pane_log["backed"].append(sc.ids[i])
                continue
            keep |= m & (L == s)
            self.pane_log["exterior"] += 1
        k = np.nonzero(keep)[0]
        if not len(k):
            return _empty_facets()
        opn = np.zeros(len(k))
        for j, i in enumerate(E[k]):
            try:
                opn[j] = min(1.0, max(0.0, float(sc.elems[i].meta.get("openable", 0) or 0)))
            except (TypeError, ValueError, AttributeError):
                opn[j] = 0.0
        return Facets(E[k], C[k], N[k], A[k], TRI[k], sky[k], opn, air[k], DEP[k])

    def backed_near(self, room) -> list:
        """Glazing dropped as set against or inside an uncut wall (`pane_log['backed']`) within 0.6 m of the
        room in plan and overlapping its height band: windows the model may not have cut, so a room short of
        glazing with such panes is not verified."""
        ids = self.facets is not None and self.pane_log.get("backed") or []
        if not ids:
            return []
        import shapely

        lo, hi = self.band(room)
        out = []
        for eid in ids:
            b = self.scene.elems[self.scene.index[eid]].mesh.bounds
            if b[1, 2] < lo or b[0, 2] > hi:
                continue
            if room.poly.distance(shapely.box(b[0, 0], b[0, 1], b[1, 0], b[1, 1])) <= 0.6:
                out.append(eid)
        return out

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
            dep = F.depth[cand, None] if F.depth is not None else 0.0
            din = shapely.distance(room.poly, shapely.points(F.c[cand, :2] - (0.4 + dep) * F.n[cand, :2]))
            ok = np.where(up[cand], d <= 0.3, (d <= 0.6) & (din <= d + 1e-6))
            # glass at the outer face of a thick wall (0.6 to 1.0 m from the room line): it is the room's when
            # a level ray from it inwards reaches the room line without meeting a solid element
            deep = ~up[cand] & (d > 0.6) & (d <= 1.0) & (din < d)
            if deep.any():
                j = cand[deep]
                nh = _unit(np.column_stack([-F.n[j, :2], np.zeros(len(j))]))
                tr = self.trace(F.c[j] + nh * 0.01, nh, max_dist=d[deep] + 0.05, glass_t=1.0, foliage=False,
                                screens="pass", rails="pass")
                ok[np.nonzero(deep)[0]] = tr.end == FREE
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

    # ---- adjoining rooms (IRC R303.2): a room open to its neighbour is lit and aired as part of it
    @property
    def door_mask(self) -> np.ndarray:
        return np.array([t == "door" for t in self.scene.types], dtype=bool)

    def openness(self, A, B) -> tuple:
        """Along the side of room A that faces room B (A's outline within 0.35 m of B): (shared length m, length
        with no element at 1.2 m, length with no element at 0.3, 1.2 and 2.0 m). Level rays start 0.3 m inside A
        and run 0.9 m outwards; door leaves count as closed, furniture and rails as open."""
        import shapely

        bs, ns = _ring_samples(A.poly, step=0.1, corner=0.05)
        if not len(bs):
            return 0.0, 0.0, 0.0
        # the common side: A's outline within 0.35 m of B whose outward side lies in B (0.1, 0.35 or 0.6 m out),
        # so that where one polygon overlaps the other, A's exterior walls are not counted as shared
        near = shapely.distance(shapely.points(bs), B.poly) <= 0.35
        out = np.zeros(len(bs), bool)
        for off in (0.1, 0.35, 0.6):
            q = bs + ns * off
            out |= shapely.contains_xy(B.poly, q[:, 0], q[:, 1])
        near &= out
        if not near.any():
            return 0.0, 0.0, 0.0
        s, n = bs[near] - ns[near] * 0.3, ns[near]
        D = np.column_stack([n, np.zeros(len(n))])
        free = {}
        for h in (0.3, 1.2, 2.0):
            tr = self.trace(np.column_stack([s, np.full(len(s), A.z0 + h)]), D, max_dist=0.9, glass_blocks=True,
                            foliage=False, rails="pass", block_mask=self.door_mask)
            free[h] = tr.end == FREE
        full = free[0.3] & free[1.2] & free[2.0]
        return float(near.sum()) * 0.1, float(free[1.2].sum()) * 0.1, float(full.sum()) * 0.1

    @property
    def groups(self) -> dict:
        """room id -> the ids of the enclosed rooms it is open to, itself included (IRC R303.2: a room is part of
        an adjoining room when at least half the common wall is open and the opening is at least a tenth of the
        smaller floor and 2.32 m2). It takes both a plan 'open' edge (no wall line, no door) and the model: no
        element at 1.2 m over half the shared side, and a clear opening (0.3 to 2.0 m) of that area."""
        if self._groups is None:
            import networkx as nx

            rooms = {r.id: r for r in self.rooms_of(enclosed=True)}
            g = nx.Graph()
            g.add_nodes_from(rooms)
            self.open_log = []
            try:
                tg = self.topo.g
                edges = [(a, b) for a, b, d in tg.edges(data=True) if d.get("kind") == "open"]
            except Exception as exc:
                edges = []
                self.scene.notes.append(f"no room topology ({type(exc).__name__})")
            for a, b in edges:
                if a not in rooms or b not in rooms or abs(rooms[a].z0 - rooms[b].z0) > 0.3:
                    continue
                A, B = rooms[a], rooms[b]
                cands = [r for r in (self.openness(A, B), self.openness(B, A)) if r[0] > 0]
                if not cands:
                    continue
                sh, op, full = min(cands, key=lambda r: r[0])
                ok = op >= 0.5 * sh - 1e-9 and full * 2.0 >= max(2.32, 0.1 * min(A.area, B.area))
                self.open_log.append((a, b, round(sh, 1), round(op, 1), round(full, 1), ok))
                if ok:
                    g.add_edge(a, b)
            self._groups = {}
            for comp in nx.connected_components(g):
                fs = frozenset(comp)
                for k in comp:
                    self._groups[k] = fs
        return self._groups

    def group_of(self, room) -> list:
        """The enclosed rooms room is open to (itself first)."""
        ids = self.groups.get(room.id, frozenset([room.id]))
        return [room] + [self.rooms[k] for k in sorted(ids) if k != room.id]


# ---------------------------------------------------------------- scoring helpers
def _declared_area(sp) -> float:
    a = sp.num("area_m2", 0.0)
    return a if a > 0 else 10.0


def _mean(rows, missing=(), by_area=True) -> float:
    """rows: (room, score) over the drawn rooms. Rooms the plan does not draw are not scored (`missing` is
    accepted for the callers' symmetry and ignored): a check that would need them reports NOT_VERIFIED."""
    w = [r.area if by_area else 1.0 for r, _ in rows]
    s = [float(x) for _, x in rows]
    return float(np.dot(w, s) / sum(w)) if w and sum(w) > 0 else 0.0


def _list(rows, fmt, n=6, worst=True):
    rows = sorted(rows, key=lambda t: t[1], reverse=not worst)[:n]
    return ", ".join(f"{r.id} {r.type} " + fmt.format(v) for r, v in rows)


def _undrawn_note(missing):
    return f"; not drawn, so not measured: {', '.join(sp.id for sp in missing[:8])}" if missing else ""


def _ids(rooms, n=8) -> str:
    rooms = list(rooms)
    return ", ".join(getattr(r, "id", str(r)) for r in rooms[:n]) + (f" and {len(rooms) - n} more" if len(rooms) > n else "")


def _uncut(ctx, rooms) -> tuple:
    """(rooms, rooms with glazing against or inside an uncut wall nearby, those panes' ids): see `backed_near`."""
    keep, unc, ids = [], [], set()
    for r in rooms:
        b = ctx.backed_near(r) if isinstance(r, Room) else []
        (unc if b else keep).append(r)
        ids.update(b)
    return keep, unc, sorted(ids)


def _result(score, value, det, bad=(), border=(), miss=(), untyped_note=None, tol="", uncut=None):
    """The outcome of a room-by-room check. bad: drawn rooms that verifiably fail; border: rooms that fail only
    inside the measurement tolerance (`tol` says which); miss: rooms the plan does not draw; untyped_note: set
    when untyped model nodes could hold the missing glazing or ceilings; uncut: (rooms, pane ids) from `_uncut`.
    FAIL stands only on a verified bad room
    in a typed model; otherwise a shortfall, or rooms not drawn, are NOT_VERIFIED."""
    if bad:
        if untyped_note:
            return _nv(score, value, f"{untyped_note}; failing rooms {_ids(bad)}", det)
        return min(score, 0.998), value, det, "FAIL"     # one short point in a big room is still a failure
    if uncut and uncut[0]:
        return _nv(score, value, f"{_ids(uncut[0])} short, with glazing set against or inside an uncut wall nearby "
                                 f"({', '.join(uncut[1][:6])}): windows the model may not have cut", det)
    if border:
        if tol.startswith("("):         # a reason, not a tolerance
            return _nv(score, value, f"{_ids(border)} short {tol}", det)
        return _nv(score, value, f"{_ids(border)} within {tol} of the limit", det)
    if miss:
        return _nv(score, value, f"rooms not drawn on the plan: {_ids(miss)}", det)
    return score, value, det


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
        return _nv(0.0, None, "no enclosed rooms drawn")
    cov = _mean(fr, miss)
    det = (f"rays up from a {ctx.grid} m grid at 1 m above each floor: {cov:.0%} of the floor of {len(rows)} enclosed "
           f"rooms is under a roof or slab")
    if glass > 0.05:
        det += f" ({glass:.1f} m2 under glass only, counted as covered)"
    det += "; least covered: " + _list(fr, "{:.0%}") + _undrawn_note(miss)
    return _result(_mean(rows, miss), cov, det, bad=[r for r, s in rows if s < 0.999], miss=miss)


def check_outdoor_shelter(ctx, p):
    rx = p.get("name_regex")
    types = set(p.get("types", OPEN_TYPES))
    exclude = set(p.get("exclude_types", ["garage", "carport"]))
    need = float(p.get("min_covered_m2", 15.0))
    cands = [r for r in ctx.rooms.values() if r.type not in exclude
             and (r.type in types or (rx and re.search(rx, r.name or "", re.I)))]
    if not cands:
        miss = [sp for sp in ctx.undrawn.values() if sp.type not in exclude
                and (sp.type in types or (rx and re.search(rx, sp.name or "", re.I)))]
        if miss:
            return _nv(0.0, 0.0, f"outdoor spaces not drawn on the plan: {_ids(miss)}")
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


CEIL_ROUND = 0.005   # heights are read to the centimetre: 2.395 m meets 2.40 m
CEIL_TOL = 0.01      # a shortfall up to 1 cm beyond that is inside the measurement tolerance: NOT_VERIFIED
UNDRAWN_SHELTERED = 0.9   # rain: an opening with no door drawn this sheltered fails only as NOT_VERIFIED
FLOOR_OFF = 0.5      # a floor found more than this above or below the room level is not the room floor: not measured
STAIR_ROOM = 0.8     # a room with at least this share of its points under a stair is a cupboard under it: the soffit is its ceiling
DOOR_HEAD = 1.98     # door headroom (IRC R311.2 78 in; NCC 1980 mm): an opening head in a wall line inside a room is held to this



def check_ceiling_height(ctx, p):
    """Clear height per room from `Ctx.ceiling`: every measured point at or above its minimum (beams and wall
    downstands against `beam_min`), and the room's mean at or above `average_min` where the rule has one."""
    rules = p.get("rules", [])
    beam_min = p.get("beam_min")
    min_share = float(p.get("min_measured_share", 0.5))
    door_min = float(p.get("door_head_min", DOOR_HEAD))
    rows, info, bad, border, unmeasured, why, datum = [], [], [], [], [], [], []
    for r in ctx.rooms_of(enclosed=True):
        rule = _match_rule(rules, r)
        if rule is None:
            continue
        cs = ctx.ceiling(r)
        ok = np.isin(cs["state"], ["ok", "datum"])
        if not len(ok) or ok.mean() < min_share:
            states = {s: int((cs["state"] == s).sum()) for s in set(cs["state"]) if s not in ("ok", "datum")}
            unmeasured.append(r)
            why.append(f"{r.id} only {ok.mean() if len(ok) else 0:.0%} of its floor measurable ("
                       + ", ".join(f"{k} {v}" for k, v in sorted(states.items())) + ")")
            continue
        lo = float(rule["min"])
        bm = float(beam_min if beam_min is not None else lo)
        need = np.where(cs["kind"] == "beam", bm, np.where(cs["kind"] == "door", min(bm, door_min), lo))
        h = cs["h"][ok]
        nd = need[ok]
        drawn = cs["state"][ok] == "ok"          # the floor below the point is drawn (else measured from the level)
        short = h < nd - CEIL_ROUND
        far = h < nd - CEIL_ROUND - CEIL_TOL
        if (far & ~drawn).any() and not (far & drawn).any():
            datum.append(r)
            far = far & drawn
        s = 1.0 - float(short.mean())
        avg_short = avg_far = False
        if rule.get("average_min") is not None:
            am = float(rule["average_min"])
            room_pt = cs["kind"][ok] != "door"            # door heads are not part of the room's mean
            m = float(h[room_pt].mean()) if room_pt.any() else am
            s = min(s, ramp_score(m, am, lo))
            avg_short, avg_far = m < am - CEIL_ROUND, m < am - CEIL_ROUND - CEIL_TOL
            dr = drawn & room_pt
            if avg_far and (~drawn).any() and (not dr.any() or h[dr].mean() >= am - CEIL_ROUND - CEIL_TOL):
                avg_far = False                  # the mean fails only with points where no floor is drawn
                if r not in datum:
                    datum.append(r)
        rows.append((r, s))
        info.append((r, float(np.percentile(h, 10))))
        if far.any() or avg_far:
            j = int(np.argmin(np.where(far, h - nd, np.inf))) if far.any() else int(np.argmin(h - nd))
            q = cs["pts"][ok][j]
            bad.append(r)
            what = {"door": "door head", "beam": "beam or downstand"}.get(cs["kind"][ok][j], "ceiling")
            why.append(f"{r.id} {r.type}: {h[j]:.2f} m < {nd[j]:.2f} m at ({q[0]:.1f}, {q[1]:.1f}) under {what} "
                       f"{cs['elem'][ok][j]}" + (f", mean {m:.2f} m < {rule['average_min']} m" if avg_far else ""))
        elif (short.any() or avg_short) and r not in datum:
            border.append(r)
    miss = [sp for sp in ctx.undrawn_of(enclosed=True) if _match_rule(rules, Room(sp, None, 0, None)) is not None]
    if not rows and not miss and not unmeasured:
        return _nv(0.0, None, "no rooms with a ceiling-height rule are drawn")
    score = _mean(rows)
    det = (f"clear height from the floor below each point of a {ctx.grid} m grid to the first slab, roof or glass roof "
           f"above (beams and wall downstands: {beam_min if beam_min is not None else 'room minimum'} m; opening heads "
           f"in a wall line: {door_min:g} m door headroom; 'other', "
           f"fixtures, guards, vertical glass and terrain are not ceilings; points on stairs, under a stair in a room "
           f"that holds one, inside walls or open to the sky not measured); share of measured floor at its minimum: {score:.0%}"
           + (f"; {'; '.join(why[:6])}" if why else "") + "; lowest 10th-percentile heights: " + _list(info, "{:.2f} m")
           + _undrawn_note(miss))
    if bad:
        return _result(score, score, det, bad=bad, untyped_note=ctx.untyped_note() if ctx.untyped else None)
    if datum:
        return _nv(score, score, f"{_ids(datum)} short of the limit only where no floor is drawn below (measured from "
                                 f"the room level)", det)
    if border:
        return _nv(score, score, f"{_ids(border)} short of the limit by no more than the {CEIL_TOL:g} m measurement "
                                 f"tolerance", det)
    if unmeasured or miss:
        return _nv(score, score, "ceilings not measurable in " + _ids(list(unmeasured) + list(miss))
                   + (" (rooms not drawn on the plan, unroofed, or under stairs)"), det)
    return 1.0, 1.0, det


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
        return _nv(0.0, None, "no enclosed rooms drawn")
    det = (f"{len(dirs)} near-horizontal rays from each point at 1.2 m: share escaping to sky or far ground "
           f"without crossing a wall or glazing (allowance {allow:.0%} for door openings); worst: "
           + _list(esc_rows, "{:.0%}", worst=False))
    return _mean(rows), float(np.mean([f for _, f in esc_rows])), det


# ---------------------------------------------------------------- checks: glazing
def _adjoined(ctx, r, measure, need, by_ratio=True):
    """(value, group) for room r under the adjoining-room rule: r alone, or r with the rooms it is open to
    (`Ctx.groups`) when alone it falls short. measure(room) -> m2; by_ratio: compare m2 / floor m2."""
    a = measure(r)
    x = a / r.area if by_ratio else a
    if x >= need - 1e-9:
        return x, [r]
    grp = ctx.group_of(r)
    if len(grp) > 1:
        ga = sum(measure(q) for q in grp)
        gx = ga / sum(q.area for q in grp) if by_ratio else ga
        if gx > x:
            return gx, grp
    return x, [r]


def check_glazing_ratio(ctx, p):
    types = set(p.get("types", HABITABLE))
    target = float(p["target"])
    openable = p.get("measure", "glazed") == "openable"
    word = "openable" if openable else "glazed"
    k = 1 if openable else 0
    rooms = ctx.rooms_of(types=types, enclosed=True)
    miss = ctx.undrawn_of(types=types, enclosed=True)
    unt = ctx.untyped_note() if ctx.untyped else None
    if not rooms and not miss:
        return _nv(0.0, None, f"no rooms of types {sorted(types)} drawn")
    cache: dict = {}

    def measure(q):
        if q.id not in cache:
            cache[q.id] = ctx.glazing_area(q)[k]
        return cache[q.id]

    F = ctx.facets
    if p.get("mode", "room") == "house":
        # every glazed opening of the dwelling (not garages or carports) over the habitable floor of `types`
        excl = set(p.get("glazing_exclude_types", ["garage", "carport"]))
        tot = sum(measure(q) for q in ctx.rooms_of(enclosed=True) if q.type not in excl)
        drawn = sum(r.area for r in rooms)
        declared = [sp.num("area_m2", 0.0) for sp in miss]
        floor = drawn + sum(a if a > 0 else 10.0 for a in declared)
        ratio = tot / floor if floor > 0 else 0.0
        det = (f"exterior {word} area of the dwelling's enclosed rooms (not {', '.join(sorted(excl))}): {tot:.1f} m2 for "
               f"{floor:.1f} m2 of floor of {len(rooms)} rooms = {ratio:.3f} (need {target:.3f})" + _undrawn_note(miss))
        score = min(1.0, ratio / target)
        unc = _uncut(ctx, rooms)
        uncut = (unc[1], unc[2]) if unc[1] else None
        if not miss:
            if ratio >= target - 1e-9:
                return 1.0, ratio, det
            return _result(score, ratio, det, bad=[] if uncut else (rooms or ["house"]), untyped_note=unt,
                           uncut=uncut)
        if ratio >= target - 1e-9 and all(a > 0 for a in declared):
            return 1.0, ratio, det
        allg = float((F.area * (F.openable if openable else 1.0)).sum())
        ub = allg / drawn if drawn > 0 else np.inf
        det += f"; every exterior pane in the model over the drawn floor only: {allg:.1f} / {drawn:.1f} = {ub:.3f}"
        if ub < target - 1e-9:
            return _result(score, ratio, det, bad=[] if uncut else (rooms or ["house"]), untyped_note=unt,
                           uncut=uncut)
        return _nv(score, ratio, f"rooms not drawn on the plan: {_ids(miss)}", det)
    adj = p.get("adjoining", True)
    rat, notes, bad = [], [], []
    for r in rooms:
        x, grp = _adjoined(ctx, r, measure, target) if adj else (measure(r) / r.area, [r])
        rat.append((r, x))
        if len(grp) > 1:
            notes.append(f"{r.id} {measure(r) / r.area:.1%} alone, {x:.1%} with the open room(s) "
                         + "+".join(q.id for q in grp[1:]))
        if x < target - 1e-9:
            bad.append(r)
    rows = [(r, min(1.0, x / target)) for r, x in rat]
    det = (f"{word} area / floor area per room, need {target:.0%}: {len(rat) - len(bad)}/{len(rat)} drawn rooms pass"
           + ("; a room open to its neighbour is counted with it (IRC R303.2)" if adj else "")
           + (f"; lowest: {_list(rat, '{:.1%}')}" if rat else "")
           + (f"; {'; '.join(notes[:4])}" if notes else "") + _undrawn_note(miss))
    s = _mean(rows, by_area=False)
    bad, unc, uids = _uncut(ctx, bad)
    return _result(s if not (bad or unc) else min(s, 0.999), float(min([x for _, x in rat], default=0.0)), det,
                   bad=bad, miss=miss, untyped_note=unt, uncut=(unc, uids))


def check_openable_windows(ctx, p):
    types = set(p.get("types", HABITABLE))
    need = float(p.get("min_m2", 0.1))
    rooms = ctx.rooms_of(types=types, enclosed=True)
    miss = ctx.undrawn_of(types=types, enclosed=True)
    if not rooms and not miss:
        return _nv(0.0, None, "no habitable rooms drawn")
    measure = lambda q: ctx.glazing_area(q)[1]   # noqa: E731
    adj = p.get("adjoining", False)
    vals = [(r, _adjoined(ctx, r, measure, need, by_ratio=False)[0] if adj else measure(r)) for r in rooms]
    rows = [(r, 1.0 if a >= need else 0.0) for r, a in vals]
    bad = [r for r, a in vals if a < need]
    det = (f"rooms with at least {need:g} m2 of openable exterior glazing: {len(rows) - len(bad)}/{len(rows)} drawn"
           + (f"; none in {_ids(bad)}" if bad else "") + _undrawn_note(miss))
    s = _mean(rows, by_area=False)
    bad, unc, uids = _uncut(ctx, bad)
    return _result(s, s, det, bad=bad, miss=miss, untyped_note=ctx.untyped_note() if ctx.untyped else None,
                   uncut=(unc, uids))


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
    """Daylight factor (%) at points of a room: CIE overcast sky component plus the BRE reflected component.
    Louvres and screens pass `screen_transmittance` of the light that meets them."""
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
    tr = ctx.trace(O, D.reshape(-1, 3), foliage=True, screens="partial")
    L = (1 + 2 * d0[:, 2]) / 3.0
    T = np.where(tr.end == FREE, tr.T, 0.0).reshape(P, n)
    sc = 100.0 * (T * L[None, :]).sum(1) / L.sum()
    return sc + _irc(ctx, room, p), pts


DAYLIGHT_BAND = 0.10   # the external reflected component is left out: a room within 10% of its target is borderline


def check_daylight(ctx, p):
    types = set(p.get("types", HABITABLE))
    rooms = ctx.rooms_of(types=types, enclosed=True)
    miss = ctx.undrawn_of(types=types, enclosed=True)
    if not rooms and not miss:
        return _nv(0.0, None, "no habitable rooms drawn")
    rows, med, bad, border = [], [], [], []
    targets = p.get("targets")
    band = float(p.get("borderline", DAYLIGHT_BAND))
    for r in rooms:
        df, _ = daylight_factors(ctx, r, p)
        m = float(np.median(df)) if len(df) else 0.0
        med.append((r, m))
        if targets:
            s = min(min(1.0, float((df >= t["df"]).mean()) / float(t["fraction"])) for t in targets) if len(df) else 0.0
            # "DF >= x over a share f of the floor" is "the (1 - f) quantile of DF >= x" (read between grid
            # points); within the band when that quantile is within `band` of x
            near = len(df) and all(float(np.percentile(df, 100.0 * (1.0 - float(t["fraction"]))))
                                   >= (1 - band) * float(t["df"]) for t in targets)
        else:
            tgt = float(p.get("median_target", 1.5))
            s = min(1.0, m / tgt)
            near = m >= (1 - band) * tgt
        rows.append((r, s))
        if s < 0.999:
            (border if near else bad).append(r)
    score = _mean(rows, miss)
    if targets:
        req = " and ".join(f"DF >= {t['df']}% over {t['fraction']:.0%}" for t in targets)
    else:
        req = f"median DF >= {p.get('median_target', 1.5)}%"
    det = (f"CIE overcast sky, {p.get('rays', 384)} rays per point at {p.get('height', 0.85)} m, glazing T "
           f"{ctx.glass_t}, louvres {ctx.screen_t}, plus BRE reflected component (no external reflected component); "
           f"need {req}; median DF per room: " + _list(med, "{:.1f}%", n=8)
           + (f"; failing: {_ids(bad)}" if bad else "") + (f"; within {band:.0%} of the target: {_ids(border)}" if border else "")
           + _undrawn_note(miss))
    value = float(np.average([m for _, m in med], weights=[r.area for r, _ in med])) if med else 0.0
    bad, unc, uids = _uncut(ctx, bad)
    return _result(score, value, det, bad=bad, border=border, miss=miss, uncut=(unc, uids),
                   untyped_note=ctx.untyped_note() if ctx.untyped else None,
                   tol=f"{band:.0%} (the external reflected component is not modelled)")


# ---------------------------------------------------------------- checks: sun
def _sun_hours(ctx, pts3, doy, t0=0.0, t1=24.0, step=10, min_alt=0.0, glass_counts=True, screens="block"):
    """Direct sun hours at each point (partial through foliage); also the per-step transmittance."""
    S, dt = _sun_steps(ctx.lat, doy, t0, t1, step, min_alt)
    if not len(S) or not len(pts3):
        return np.zeros(len(pts3)), np.zeros((len(pts3), 0)), dt
    tr = ctx.trace(np.repeat(pts3, len(S), 0), np.tile(S, (len(pts3), 1)), glass_t=1.0,
                   glass_blocks=not glass_counts, foliage=True, screens=screens)
    T = np.where(tr.end == FREE, tr.T, 0.0).reshape(len(pts3), len(S))
    return T.sum(1) * dt, T, dt


def check_sun_living(ctx, p):
    types = set(p.get("types", ["living", "dining", "kitchen", "family_room"]))
    need = float(p.get("target_h", 1.5))
    step = float(p.get("step_min", 10))
    F = ctx.facets
    res = []
    for r in ctx.rooms_of(types=types, enclosed=True):
        best = 0.0
        for e, idx in ctx.windows(r).items():
            idx = idx[(F.c[idx, 2] >= r.z0 + 0.3) & (F.c[idx, 2] <= r.z0 + 2.5)]
            if not len(idx):
                continue
            dep = F.depth[idx, None] if F.depth is not None else 0.0
            pts = _cap(F.c[idx] - (0.3 + dep) * F.n[idx], 40)       # 0.3 m into the room past the pane
            hrs, _, _ = _sun_hours(ctx, pts, p.get("day", 80), step=step,
                                   min_alt=float(p.get("min_altitude_deg", 0.0)), screens="partial")
            best = max(best, float(hrs.mean()))
        res.append((r, best))
    miss = ctx.undrawn_of(types=types, enclosed=True)
    if not res:
        return _nv(0.0, 0.0, f"no rooms of types {sorted(types)} drawn" + _undrawn_note(miss))
    top = max(res, key=lambda t: t[1])
    det = (f"sun on day {p.get('day', 80)} at points 0.3 m inside each window (window mean, best window per room, "
           f"louvres {ctx.screen_t}), {step:g}-min steps, sun above {p.get('min_altitude_deg', 0)} deg; best {top[0].id} "
           f"{top[1]:.1f} h, need {need:g} h; rooms: " + _list(res, "{:.1f} h", n=8, worst=False) + _undrawn_note(miss))
    s = min(1.0, top[1] / need)
    if top[1] >= need - 1e-9:
        return 1.0, top[1], det
    if top[1] >= need - step / 60.0:
        return _nv(s, top[1], f"best room {top[0].id} within one {step:g}-minute time step of {need:g} h", det)
    if miss:   # the best room only has to be one of them: an undrawn one may be it
        return _nv(s, top[1], f"rooms not drawn on the plan: {_ids(miss)}", det)
    bad, unc, uids = _uncut(ctx, [r for r, _ in res])
    uncut = (unc, uids) if unc else None      # the best room only has to be one: any room with uncut glass may be it
    return _result(s, top[1], det, bad=[] if uncut else bad, uncut=uncut,
                   untyped_note=ctx.untyped_note() if ctx.untyped else None)


def check_sun_outdoor(ctx, p):
    types = set(p.get("types", OPEN_TYPES))
    rx = p.get("name_regex")
    days = p.get("days", [80, 172])
    need = float(p.get("target_h", 4.0))
    spaces = [r for r in ctx.rooms.values() if r.type in types or (rx and re.search(rx, r.name or "", re.I))]
    if not spaces:
        msg = f"no outdoor space of types {sorted(types)} drawn"
        return _nv(0.0, 0.0, msg) if ctx.undrawn_of(types=types) else (0.0, 0.0, msg)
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
        return _nv(0.0, None, "no bedrooms drawn")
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
        return _nv(0.0, None, "no enclosed rooms drawn")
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
        return _nv(0.0, 0.0, f"no rooms of types {sorted(types)} drawn")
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
    return _result(_mean(rows, miss), _mean(vals, miss), det, bad=[r for r, s in rows if s < 0.999], miss=miss)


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
        return _nv(0.0, None, f"no rooms of types {sorted(types)} drawn")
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
        return _nv(0.0, 0.0, "no living space drawn" if not rooms else "no falls targets")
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
        return _nv(0.0, None, "no rooms drawn")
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
    return _result(s, s, det, bad=[r for r, v in vals if v < minf], miss=miss,
                   untyped_note=ctx.untyped_note() if ctx.untyped else None)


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


def doorways(ctx, room) -> list:
    """Openings that reach the floor in the outline of room and of the rooms it is open to: stretches clear of
    every element at 0.3 m and 1.0 m that lead outside or into a room it is not open to, no wider than a pair of
    doors, with door linework drawn on the plan within 0.5 m. A plan reviewer reads them as doors, whether or not
    the model has a leaf in them; a gap with no door drawn stays an open passage. Returns [(p0, p1, z_lo, z_hi)]
    along the outline, each a little longer than the stretch found."""
    import shapely
    from shapely.geometry import LineString
    from shapely.ops import unary_union

    grp = ctx.group_of(room)
    union = unary_union([q.poly.buffer(0.05) for q in grp])
    out = []
    for q in grp:
        b, n = _ring_samples(q.poly)
        if not len(b):
            continue
        s = b - n * 0.15
        D = np.column_stack([n, np.zeros(len(n))])
        opn = np.ones(len(b), dtype=bool)
        for h in (0.3, 1.0):
            tr = ctx.trace(np.column_stack([s, np.full(len(s), q.z0 + h)]), D, max_dist=1.0, glass_blocks=True,
                           foliage=False, rails="pass")
            opn &= tr.end == FREE
        far = b + n * 0.6
        opn &= ~shapely.contains_xy(union, far[:, 0], far[:, 1])
        if not opn.any():
            continue
        top = ctx.band(q)[1]
        runs, cur = [], []
        for i in range(len(b)):
            if opn[i] and (not cur or (np.linalg.norm(b[i] - b[cur[-1]]) < 0.4 and n[i] @ n[cur[-1]] > 0.99)):
                cur.append(i)
            else:
                if cur:
                    runs.append(cur)
                cur = [i] if opn[i] else []
        if cur:
            runs.append(cur)
        try:
            dg = ctx.topo.door_geom.get(q.sp.level)
        except Exception:
            dg = None
        for run in runs:
            if float(np.linalg.norm(b[run[-1]] - b[run[0]])) > 2.6:
                continue        # wider than a pair of doors: an open side, which no door closes
            seg = LineString([b[run[0]], b[run[-1]] + (1e-3 if len(run) == 1 else 0.0)])
            if dg is None or seg.distance(dg) > 0.5:
                continue        # no door drawn here on the plan: an open passage
            e = np.array([-n[run[0]][1], n[run[0]][0]])
            out.append((b[run[0]] - e * 0.2, b[run[-1]] + e * 0.2, q.z0 - 0.3, top))
    return out


def _crosses(O, D, L, quads) -> np.ndarray:
    """Rays O + t D (0 < t < L) that pass through any vertical quad (p0, p1, z_lo, z_hi)."""
    hit = np.zeros(len(O), dtype=bool)
    for p0, p1, zl, zh in quads:
        e = np.asarray(p1, float) - np.asarray(p0, float)
        ln = float(np.linalg.norm(e))
        if ln < 1e-6:
            continue
        e = e / ln
        m = np.array([-e[1], e[0]])
        den = D[:, :2] @ m
        ok = np.abs(den) > 1e-9
        t = np.where(ok, ((np.asarray(p0) - O[:, :2]) @ m) / np.where(ok, den, 1.0), -1.0)
        X = O + t[:, None] * D
        u = (X[:, :2] - p0) @ e
        hit |= ok & (t > 0) & (t < L) & (u >= 0) & (u <= ln) & (X[:, 2] >= zl) & (X[:, 2] <= zh)
    return hit


def check_privacy(ctx, p):
    """Lines of sight from neighbours' windows and the street into bedrooms and bathrooms. Clear glass is
    transparent; obscure glass (`is_obscure`), door leaves and doorways in the rooms' own walls (a door the model
    leaves out is still a door, and it is shut) are not."""
    types = set(p.get("types", ["bedroom", "bathroom"]))
    obs = _observers(ctx, p)
    rooms = ctx.rooms_of(types=types, enclosed=True)
    miss = ctx.undrawn_of(types=types, enclosed=True)
    if not rooms and not miss:
        return _nv(0.0, None, f"no rooms of types {sorted(types)} drawn")
    if not obs:
        return 1.0, 0.0, "no neighbour windows or street in the site file"
    sc = ctx.scene
    obscure = np.array([e.type == "glazing" and is_obscure(e) for e in sc.elems], dtype=bool)
    shut = ctx.door_mask | obscure
    P = np.array([o for o, _ in obs])
    Nn = np.array([n if n is not None else np.zeros(3) for _, n in obs])
    facing = np.array([n is not None for _, n in obs])
    vals, by_obs, ndoor = [], np.zeros(len(obs)), 0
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
            tr = ctx.trace(O[okdir], D[okdir], max_dist=dist[okdir] - 0.05, glass_t=1.0, block_mask=shut)
            sv = np.where(tr.end == FREE, tr.T, 0.0)
            quads = doorways(ctx, r) if (sv > 0).any() else []
            ndoor += len(quads)
            if quads:
                sv[_crosses(O[okdir], D[okdir], dist[okdir] - 0.05, quads)] = 0.0
            seen[okdir] = sv
        S = seen.reshape(len(P), len(tg))
        by_obs += (S > 0).sum(1)
        vals.append((r, float(S.max(0).mean())))
    frac = _mean(vals, miss)
    det = (f"rays from {int(facing.sum())} points at neighbour windows and {int((~facing).sum())} street eye points "
           f"({p.get('street_eye', 1.6)} m above the crown) to points at {p.get('height', 1.2)} m in bedrooms and "
           f"bathrooms; clear glass transparent; door leaves, {int(obscure.sum())} obscure panes and {ndoor} doorways "
           f"in the rooms' walls closed: {frac:.0%} of their floor seen; " + _list(vals, "{:.0%} seen", worst=False)
           + _undrawn_note(miss))
    return _result(1.0 - frac, frac, det, bad=[r for r, v in vals if v > 0], miss=miss)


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
    # every exterior openable pane, whichever room it serves (louvres and screens shelter: they are opaque here)
    for e in np.unique(F.elem[F.openable > 0]) if len(F.elem) else []:
        idx = _cap(np.nonzero(F.elem == e)[0], 40)
        fr = []
        for i in idx:
            n = F.n[i]
            dirs = _bearing_dirs(np.arange(8) * 45.0, [alt]) if n[2] > 0.7 else _rain_dirs(n, alt, offs)
            tr = ctx.trace(np.tile(F.c[i] + 0.03 * n, (len(dirs), 1)), dirs, glass_blocks=True, foliage=False)
            fr.append((tr.end == BUILDING).mean())
        res.append((f"window {sc.ids[e]}", float(np.mean(fr))))
    undrawn = set()
    for r, pts, n, th in exterior_doors(ctx, tuple(p.get("door_exclude_types", ["garage", "carport"]))):
        dirs = _rain_dirs(n, alt, offs)
        q = pts[::2] + n * (th + 0.05)
        O = np.array([[x, y, r.z0 + h] for x, y in q for h in (0.15, 0.8, 1.5, 2.0)])
        tr = ctx.trace(np.repeat(O, len(dirs), 0), np.tile(dirs, (len(O), 1)), glass_blocks=True, foliage=False)
        key = f"door of {r.id} at ({pts[len(pts) // 2][0]:.1f}, {pts[len(pts) // 2][1]:.1f})"
        if not _door_drawn(ctx, r, pts):
            key = key.replace("door of", "opening (no door drawn) of")
            undrawn.add(key)
        res.append((key, float((tr.end == BUILDING).mean())))
    if not res:
        if ctx.untyped:
            return _nv(1.0, None, ctx.untyped_note(), "no openable windows or exterior door openings found")
        return 1.0, None, "no openable windows or exterior door openings found"
    s = float(np.mean([v for _, v in res]))
    worst = sorted(res, key=lambda t: t[1])[:6]
    det = (f"rays up at {p.get('angle_from_vertical', 30)} deg from vertical from the outside of {len(res)} openable "
           f"windows and exterior door openings, over the outward azimuths: mean sheltered share {s:.0%}; least: "
           + ", ".join(f"{k} {v:.0%}" for k, v in worst))
    # a gap to the outside with no door on the plan and no door element, mostly sheltered, may be a passage or an
    # artefact of the outline rather than a door: not verified; one largely open to the rain fails whatever it is
    unsure = [k for k, v in res if k in undrawn and UNDRAWN_SHELTERED <= v < 0.999]
    return _result(s, s, det, bad=[k for k, v in res if v < 0.999 and k not in unsure], border=unsure,
                   tol=f"(openings with no door drawn, at least {UNDRAWN_SHELTERED:.0%} sheltered)",
                   untyped_note=ctx.untyped_note() if ctx.untyped else None)


def _door_drawn(ctx, room, pts) -> bool:
    """A door is drawn at an opening (points along a room outline): door linework on the plan of the room's
    level, or a door element, within 0.5 m."""
    import shapely
    from shapely.geometry import LineString

    seg = LineString([pts[0], pts[-1] + (1e-3 if len(pts) == 1 else 0.0)])
    try:
        dg = ctx.topo.door_geom.get(room.sp.level)
    except Exception:
        dg = None
    if dg is not None and seg.distance(dg) <= 0.5:
        return True
    for e in ctx.scene.elems:
        if e.type == "door" and e.mesh is not None and len(e.mesh.faces):
            lo, hi = e.mesh.bounds
            if hi[2] >= room.z0 and lo[2] <= room.z0 + 2.0 and \
                    seg.distance(shapely.box(lo[0], lo[1], hi[0], hi[1])) <= 0.5:
                return True
    return False


def _glass_near(ctx, room, within=3.0) -> str:
    """Evidence for a room with no exterior glazing: the nearest glazing element at its level and why it does not
    count (inside the building, against a solid wall, or another room's)."""
    import shapely

    best = None
    for i, e in enumerate(ctx.scene.elems):
        if e.type != "glazing":
            continue
        lo, hi = e.mesh.bounds
        if hi[2] < room.z0 + 0.1 or lo[2] > room.z0 + 3.0:
            continue
        d = float(room.poly.distance(shapely.box(lo[0], lo[1], hi[0], hi[1])))
        if d <= within and (best is None or d < best[0]):
            best = (d, e.id, i)
    if best is None:
        return f"no glazing within {within:g} m"
    d, eid, i = best
    if eid in ctx.pane_log["interior"]:
        why = "enclosed on both sides (internal glass)"
    elif eid in ctx.pane_log["backed"]:
        why = "backed by a solid element (glass on an uncut wall)"
    else:
        why = "exterior but nearer another room or out of reach"
        F = ctx.facets
        k = np.nonzero(F.elem == i)[0] if len(F.elem) else []
        if len(k):
            import shapely

            j = k[np.argmin(shapely.distance(room.poly, shapely.points(F.c[k, :2])))]
            if shapely.distance(room.poly, shapely.Point(*(F.c[j, :2] + 0.4 * F.n[j, :2]))) < \
                    shapely.distance(room.poly, shapely.Point(*F.c[j, :2])):
                why = (f"its open face points into the building, toward this room: the other face is shut by "
                       f"a solid element (glass behind an uncut wall), open {F.air[k].mean():.0%} of directions")
    return f"nearest glazing {eid} at {d:.2f} m: {why}"


def check_escape_windows(ctx, p):
    types = set(p.get("types", ["bedroom"]))
    A, Ag = float(p.get("area_m2", 0.53)), float(p.get("area_ground_m2", 0.46))
    Hn, Wn, Sn = float(p.get("height_m", 0.61)), float(p.get("width_m", 0.51)), float(p.get("sill_max_m", 1.12))
    tol_l, tol_a = 0.01, 0.005      # glass edges and areas are read from the mesh; 1 cm / 50 cm2 is the margin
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
    rows, notes, bad, border = [], [], [], []
    for r in rooms:
        best, near, bdesc = 0.0, False, "no exterior glazing"
        if exits.get(r.id):
            best, near, bdesc = 1.0, True, f"a door straight out to the ground ({max(exits[r.id]):.2f} m wide)"
        for e, idx in ctx.windows(r).items():
            o = float(F.openable[idx[0]])
            W, H, sill, n, nh, u, v = ctx.window_shape(r, idx)
            area = min(float(F.area[idx].sum()), W * H) * o
            out = v[:, :2].mean(0) + nh[:2] * 1.0
            g = _ground(ctx.site, out[0], out[1], default=-1e9)
            need = Ag if (r.z0 + sill) - g <= Sn else A

            def grade(W, H, sill, area):
                s_dim = max(min(1, H / Hn) * min(1, W * o / Wn), min(1, H * o / Hn) * min(1, W / Wn))
                return min(min(1.0, area / need), s_dim, ramp_score(sill, Sn, Sn + 0.5))

            s = grade(W, H, sill, area)
            s_tol = grade(W + tol_l, H + tol_l, sill - tol_l, area + tol_a)
            near = near or s_tol >= 0.999
            if s > best or bdesc == "no exterior glazing":
                best = s
                bdesc = (f"{ctx.scene.ids[e]}: open {area:.2f} m2 (need {need}), {W:.2f} x {H:.2f} m x openable {o:g}, "
                         f"sill {sill:.2f} m")
        if bdesc == "no exterior glazing":
            bdesc += f" ({_glass_near(ctx, r)})"
        rows.append((r, best))
        if best < 0.999:
            (border if near else bad).append(r)
        notes.append((best, f"{r.id} ({r.type}, usable as a bedroom) {bdesc}" if r in usable else f"{r.id} {bdesc}"))
    notes = [t for _, t in sorted(notes, key=lambda x: x[0])]     # the rooms that fall short first
    det = (f"best {'escape opening (window or door straight out)' if p.get('doors') else 'glazing'} per sleeping room "
           f"against {A} m2 ({Ag} at ground), {Hn} m high, {Wn} m wide, sill <= {Sn} m: "
           + "; ".join(notes[:6]) + (f"; and {len(notes) - 6} more" if len(notes) > 6 else "") + _undrawn_note(miss))
    bad, unc, uids = _uncut(ctx, bad)
    return _result(_mean(rows, miss, by_area=False), float(np.mean([s for _, s in rows])) if rows else 0.0, det,
                   bad=bad, border=border, miss=miss, untyped_note=ctx.untyped_note() if ctx.untyped else None,
                   tol=f"{tol_l:g} m / {tol_a:g} m2", uncut=(unc, uids))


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


def _vent_sides(ctx, r, min_sky) -> dict:
    """Openable exterior glazing of a room open to outside air, by facing (8 compass sectors or 'up'):
    {key: [openable m2, area-weighted normal, lowest point above the floor]}."""
    F = ctx.facets
    air = F.air if F.air is not None else F.sky
    sides: dict = {}
    for idx in ctx.windows(r).values():
        for i in idx:
            if F.openable[i] <= 0 or air[i] < min_sky:
                continue
            n = F.n[i]
            key = "up" if n[2] > 0.7 else int(round(math.degrees(math.atan2(n[0], n[1])) / 45.0)) % 8
            a = F.area[i] * F.openable[i]
            s = sides.setdefault(key, [0.0, np.zeros(3), np.inf])
            s[0] += a
            s[1] += a * n
            s[2] = min(s[2], F.tri[i][:, 2].min() - r.z0)
    return sides


def check_cross_ventilation(ctx, p):
    """Openable glass open to outside air (a facet whose rays over its outward hemisphere reach the outside in at
    least `min_sky` of directions, louvres and screens letting air through) on two sides 90 deg apart, or one side
    plus a high vent or roof light. A room open to its neighbour (`Ctx.groups`, IRC R303.2) shares its sides.
    A room that passes only when glass reaching the outside in fewer than `min_sky` (but at least `exterior_min`)
    of directions counts, such as a window behind a deep covered balcony, is not verified."""
    types = set(p.get("types", HABITABLE))
    min_side = float(p.get("min_side_m2", 0.1))
    high = float(p.get("high_vent_m", 1.8))
    min_sky = float(p.get("min_sky", 0.15))
    lo_sky = min(min_sky, float(ctx.cfg.get("exterior_min", DEFAULTS["exterior_min"])))
    adj = p.get("adjoining", True)
    rooms = ctx.rooms_of(types=types, enclosed=True)
    miss = ctx.undrawn_of(types=types, enclosed=True)
    if not rooms and not miss:
        return _nv(0.0, None, "no habitable rooms drawn")

    def verdict(sides):
        good = [(k, _unit(v[1]), k == "up" or v[2] >= high) for k, v in sides.items() if v[0] >= min_side]
        for i in range(len(good)):
            for j in range(i + 1, len(good)):
                ang = math.degrees(math.acos(max(-1.0, min(1.0, float(good[i][1] @ good[j][1])))))
                if ang >= 89.0 or (ang >= 44.0 and (good[i][2] or good[j][2])):
                    return True, len(good)
        return False, len(good)

    def judge(r, sky):
        ok, ng = verdict(_vent_sides(ctx, r, sky))
        if not ok and adj:
            grp = ctx.group_of(r)
            if len(grp) > 1:
                U: dict = {}
                for q in grp:
                    for k, v in _vent_sides(ctx, q, sky).items():
                        s = U.setdefault(k, [0.0, np.zeros(3), np.inf])
                        s[0] += v[0]
                        s[1] = s[1] + v[1]
                        s[2] = min(s[2], v[2])
                ok, _ = verdict(U)
                if ok and sky == min_sky:
                    joined.append(f"{r.id} with " + "+".join(q.id for q in grp[1:]))
        return ok, ng

    rows, notes, bad, border, joined = [], [], [], [], []
    for r in rooms:
        ok, ng = judge(r, min_sky)
        s = 1.0 if ok else (0.5 if ng else 0.0)
        rows.append((r, s))
        if not ok:
            if lo_sky < min_sky and judge(r, lo_sky)[0]:
                border.append(r)
                notes.append(f"{r.id} {ng} side(s), two with glass reaching outside in {lo_sky:.0%}-{min_sky:.0%} "
                             f"of directions")
            else:
                bad.append(r)
                notes.append(f"{r.id} {ng} side(s)")
    det = (f"rooms with openable glazing open to outside air on two sides >= 90 deg apart (or one side plus a high vent "
           f"or roof light): {sum(1 for _, s in rows if s == 1)}/{len(rows)} drawn"
           + (f"; through the open room next door: {', '.join(joined[:4])}" if joined else "")
           + (f"; failing: {', '.join(notes[:8])}" if notes else "") + _undrawn_note(miss))
    s = _mean(rows, miss, by_area=False)
    bad, unc, uids = _uncut(ctx, bad)
    return _result(s, s, det, bad=bad, border=border, miss=miss, uncut=(unc, uids), tol=f"the outside-air band ({lo_sky:.0%} to "
                   f"{min_sky:.0%} of directions)", untyped_note=ctx.untyped_note() if ctx.untyped else None)


def _guard_meta(e) -> bool:
    meta = e.meta if isinstance(e.meta, dict) else {}
    return any(meta.get(k) not in (None, False, 0, "", "false", "no") for k in GUARD_META)


def check_low_sill_guards(ctx, p):
    """Above the ground floor, every openable wall window with a sill below `sill_m` over a drop needs a guard or
    wall up to `guard_top_m` within `reach_m` of the glass (a fixed window is taken as protection, and so is
    metadata naming a guard, a restrictor or a fixed lower pane). Exterior windows no room claims are tested
    against the nearest room within 1.5 m."""
    import shapely

    sill_min, top, reach = float(p.get("sill_m", 0.90)), float(p.get("guard_top_m", 1.00)), float(p.get("reach_m", 0.3))
    F = ctx.facets
    rooms = ctx.rooms_of(enclosed=True)
    if not rooms:
        return _nv(1.0, None, "no rooms drawn")
    gz = [_ground(ctx.site, *r.poly.representative_point().coords[0], default=np.nan) for r in rooms]
    g = float(np.nanmedian(gz)) if np.isfinite(gz).any() else min(r.z0 for r in rooms)
    elevs = sorted({float(lv["elevation"]) for lv in ctx.sub.levels.values()} | {r.z0 for r in rooms})
    ground_floor = next((z for z in elevs if z >= g - 1.0), elevs[0])
    upper = [r for r in rooms if r.z0 > ground_floor + 1.0]
    todo = [(r, e, idx) for r in upper for e, idx in ctx.windows(r).items()]
    # exterior openable panes no room claimed (glass beyond the 0.6 m assignment reach): nearest upper room
    if ctx._assign is not None and len(F.c) and upper:
        free = np.nonzero((ctx._assign < 0) & (F.openable > 0) & (np.abs(F.n[:, 2]) <= 0.7))[0]
        for e in np.unique(F.elem[free]):
            idx = free[F.elem[free] == e]
            c = F.c[idx].mean(0)
            cand = [(float(r.poly.distance(shapely.Point(c[0], c[1]))), r) for r in upper
                    if r.z0 - 0.3 <= c[2] <= ctx.band(r)[1]]
            cand = [t for t in cand if t[0] <= 1.5]
            if cand:
                todo.append((min(cand, key=lambda t: t[0])[1], int(e), idx))
    res, fixed, exempt, meta_ok = [], 0, 0, 0
    for r, e, idx in todo:
        W, H, sill, n, nh, u, v = ctx.window_shape(r, idx)
        if sill >= sill_min - 0.01 or abs(n[2]) > 0.7:
            continue
        if F.openable[idx[0]] <= 0:
            fixed += 1
            continue
        if _guard_meta(ctx.scene.elems[e]):
            meta_ok += 1
            continue
        cm = F.c[idx].mean(0)
        q = np.array([cm[0], cm[1], r.z0 + 0.5]) + nh * (0.6 + float(np.max(F.c[idx] @ nh) - cm @ nh))
        dd, own, _ = ctx.scene.first_hit(q[None], np.array([[0.0, 0.0, -1.0]]))
        if np.isfinite(dd[0]) and dd[0] <= 1.5:
            exempt += 1
            continue
        drop = float(dd[0]) + 0.5 if np.isfinite(dd[0]) else float("inf")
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
        res.append((ctx.scene.ids[e], r.id, sill, float(np.mean(hit)), float(F.openable[idx[0]]), drop, cm))
    tail = f" ({fixed} fixed, {exempt} opening onto a floor, {meta_ok} with guard or fixed-pane metadata)"
    if not res:
        return 1.0, None, f"no openable window above the ground floor with a sill below {sill_min} m over a drop" + tail
    s = float(np.mean([c for _, _, _, c, *_ in res]))
    det = (f"openable windows above the ground floor with sill < {sill_min} m over a drop: {len(res)}; share of each "
           f"protected by a guard or wall reaching {top} m within {reach} m: "
           + ", ".join(f"{w} ({rid}, sill {sl:.2f} m, openable {o:g}, drop {dr:.1f} m, at ({cm[0]:.1f}, {cm[1]:.1f}, "
                       f"{cm[2]:.1f})) {c:.0%}" for w, rid, sl, c, o, dr, cm in sorted(res, key=lambda t: t[3])[:6])
           + tail)
    if s < 0.999 and ctx.untyped:     # a guard may be among the untyped nodes
        return _nv(s, s, ctx.untyped_note(), det)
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
        return [Check("light: scene", GROUP, 0.0, f"not verified: scene could not be built: {type(exc).__name__}: "
                      f"{exc}"[:300], outcome=NV)]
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
            res = fn(ctx, p)
            score, value, detail = res[:3]
            outcome = res[3] if len(res) > 3 else ""
        except Exception as exc:
            score, value, outcome = 0.0, None, NV
            detail = f"not verified: check raised {type(exc).__name__}: {exc}"
        ctx.timings[name] = round(time.time() - t0, 2)
        c = Check(title, GROUP, clamp01(score), detail, weight, None if value is None else float(value), source)
        if outcome == NV:
            c.outcome, c.passed = NV, None
        elif outcome == "FAIL":      # a verified failure: say so, whatever the score rounds to
            c.passed = False
        out.append(c)
    return out
