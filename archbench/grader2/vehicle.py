"""Vehicle module of grader v2: can the design car get from the site access to each parking space and out.

    checks = vehicle.run(sub, site, spec)          # reads spec["vehicle"] only

1. Free space on a grid (spec cell, 0.25 m): the drive area (survey area, or the lot plus the street),
   with its surface from the terrain or from the top of built slabs and site works, found by casting
   rays down from 1.5 m above the ground. A cell is blocked where it is inside a solid, where something
   lies less than 2.2 m above the surface (rays cast up: cars may pass under a building on columns),
   on water, on a tree trunk (+0.3 m), on a neighbour or an obstacle feature, where the surface is
   steeper than spec.max_slope over a 2 m baseline, or where it steps by more than spec.max_step.
2. A configuration space per heading bin: the obstacle grid convolved with the car footprint swept over
   the bin (FFT), so a pose collides iff one lookup is set.
3. Hybrid A* over (x, y, heading): continuous positions, 72 heading bins, arcs of the minimum turning
   radius and gentler ones, forward only or forward and reverse with a penalty, a 2D geodesic heuristic,
   collision checked every 0.3 m along each arc. Searches have a time cap and report "search
   exhausted" (cap hit) apart from "no path" (every reachable state tried).
4. Grader v5.0: a search that ends without a path is not a proof (the planner is not complete). A bay
   fails only when a relaxation that can only be more permissive than the real car cannot reach it
   either: a disc of the car's half-width, free to move sideways and turn on the spot, through cells
   that keep a step <= 0.20 m, a slope <= 25% and a clear height >= 2.0 m, with the garage doors
   the plans draw open (World.relaxed), or when the space cannot hold the cars at all (area, and
   the car in the space's minimum rotated rectangle). Otherwise an unfound path is NOT_VERIFIED.
   The cars are counted over all garage and carport spaces together.
"""
from __future__ import annotations

import heapq
import math
import re
import time
from types import SimpleNamespace

import numpy as np

from .model import OPEN_TYPES, Check, RayScene, clamp01

GROUP = "vehicle"
PARKING = "cars reach every parking space and leave"
ARRIVAL = "drop-off at the entrance under cover, then on to the garage"
NOT_PROOF = "the planner found no path, but its search is not a proof"
STEP_TOL = 1e-3     # m: a step exactly at the limit passes (surface levels come from float32 ray hits)
SURFACE_TYPES = {"slab", "site", "ramp", "foundation"}
CUT_TYPES = {"slab", "site", "ramp"}        # may lie below the ground (dug out); a buried footing top may not
# why a drive-grid cell is blocked (World.why), for the review comment
WHY_FREE, WHY_OUTSIDE, WHY_INSIDE, WHY_OBSTACLE, WHY_LOW, WHY_SITE, WHY_STEEP = range(7)
WHY_TEXT = {WHY_OUTSIDE: "outside the drive area", WHY_INSIDE: "inside a solid element",
            WHY_OBSTACLE: "an element in the way", WHY_LOW: "less than the clear height under an element",
            WHY_SITE: "water, a tree, a neighbour or a site feature", WHY_STEEP: "steep or stepped ground"}


def _section(spec, key):
    cfg = (spec or {}).get(key) or {}
    if isinstance(cfg, dict) and set(cfg) == {key}:
        cfg = cfg[key] or {}
    return cfg if isinstance(cfg, dict) else {}


def rear_axle_radius(turning_circle: float, wheelbase: float, width: float) -> float:
    """Minimum turning radius of the rear-axle centre from the kerb-to-kerb turning circle.

    The outer front wheel runs on the turning circle: (TC / 2)^2 = wheelbase^2 + (R + track / 2)^2. The
    car's width stands in for the track (a little wider), which gives a slightly smaller R, never a larger
    one: R = sqrt((TC / 2)^2 - wheelbase^2) - width / 2."""
    rk = float(turning_circle) / 2
    L = float(wheelbase)
    if not rk > L > 0:
        raise ValueError(f"turning circle {turning_circle} m too small for a {wheelbase} m wheelbase")
    return math.sqrt(rk * rk - L * L) - float(width) / 2


class Car:
    """The design car. The reference point is the centre of the rear axle.

    Minimum radius of the rear-axle centre: rear_axle_radius() from the documents' turning circle and the
    spec wheelbase (the documents do not give one: spec says 0.6 x length). The body sweep is checked
    separately with the full rectangle. The rear overhang is spec rear_overhang x length (0.22: a saloon's
    rear axle sits about 1.1-1.2 m from the rear bumper)."""

    def __init__(self, c: dict):
        self.length = float(c["length"])
        self.width = float(c["width"])
        self.turning_circle = float(c["turning_circle"])
        self.rear = float(c.get("rear_overhang", 0.22)) * self.length
        self.margin = float(c.get("margin", 0.0))
        self.wheelbase = float(c.get("wheelbase") or 0.6 * self.length)
        self.R = rear_axle_radius(self.turning_circle, self.wheelbase, self.width)

    def rect(self, margin=0.0):
        """Footprint in the car frame (x forward from the rear axle, y left): x0, y0, x1, y1."""
        m = margin
        return (-self.rear - m, -self.width / 2 - m, self.length - self.rear + m, self.width / 2 + m)

    def polygon(self, x, y, th, margin=0.0):
        from shapely import affinity
        from shapely.geometry import box

        return affinity.translate(affinity.rotate(box(*self.rect(margin)), th, origin=(0, 0), use_radians=True), x, y)


_LEAF_RE = re.compile(r"(?<![a-z])(door|gate)")   # "garage door", "FENCE-GATE-STEEL"; not "outdoor"
LEAF_TYPES = ("site", "other", "wall", "glazing", "guard", "fixture")


def open_for_cars(e) -> str:
    """Why an element is a door or gate leaf, taken to be open for cars (as the walk module takes doors to be
    open), or "". Typed `door`; or site works, other, walls, glazing, guards or fixtures whose id, name or
    description says door or gate and that are thin (at most 0.30 m in plan), e.g. a steel gate across the
    frontage drawn as site works (the city regulations allow a gate in front of the building line). A wall or
    glass pane named after a door is a leaf only up to 6 m long: a longer one is a wall with a door in it."""
    if e.type == "door":
        return "door"
    if e.type not in LEAF_TYPES or not len(e.mesh.faces):
        return ""
    meta = e.meta or {}
    text = " ".join(str(v) for v in (e.id, meta.get("name", ""), meta.get("what", ""))).lower()
    if not (_LEAF_RE.search(text) or meta.get("door")):
        return ""
    v = np.asarray(e.mesh.vertices)[:, :2]
    if len(v) < 3:
        return ""
    c = v - v.mean(axis=0)
    span = np.ptp(c @ np.linalg.eigh(c.T @ c)[1], axis=0)
    if float(span.min()) > 0.30 or (e.type in ("wall", "glazing") and float(span.max()) > 6.0):
        return ""
    return "named " + ("gate" if "gate" in text else "door")


def _rect_fits(p, q, a, b) -> bool:
    """Whether a p x q rectangle fits in an a x b rectangle at any angle (Carver 1956)."""
    p, q = max(p, q), min(p, q)
    a, b = max(a, b), min(a, b)
    tol = 1e-6
    if p <= a + tol and q <= b + tol:
        return True
    if q > b + tol or p - q < tol:
        return False
    return ((a + b) / (p + q)) ** 2 + ((a - b) / (p - q)) ** 2 >= 2 - tol


def _mrr_sides(poly):
    c = np.asarray(poly.minimum_rotated_rectangle.exterior.coords)
    if len(c) < 4:
        return 0.0, 0.0
    return float(np.linalg.norm(c[1] - c[0])), float(np.linalg.norm(c[2] - c[1]))


def fit_bound(poly, car) -> int:
    """At most how many cars a space can hold whatever the arrangement (necessary conditions only): none if
    the car does not fit, at any angle, in the polygon's minimum rotated rectangle (which contains it);
    otherwise area / (length x width), the cars being disjoint rectangles inside the polygon."""
    if poly is None or poly.is_empty:
        return 0
    if not _rect_fits(car.length, car.width, *_mrr_sides(poly)):
        return 0
    return int(math.floor(poly.area / (car.length * car.width) + 1e-9))


def _clean(poly):
    """A space outline without zero-width slits or spikes (a column notch drawn as a slit across the space
    otherwise counts as an edge the cars cannot cross)."""
    if poly is None or poly.is_empty:
        return poly
    p = poly.buffer(0.02, join_style=2).buffer(-0.02, join_style=2)
    return p if not p.is_empty and p.area >= 0.5 * poly.area else poly


def _outward_wound(e):
    """The element with its mesh's faces wound consistently outward. The ray tests tell a top from a bottom
    by the face normal, and some models flip part of a slab's faces (the ground under it then reads as inside
    the slab)."""
    m = e.mesh
    if m.is_winding_consistent and not (m.is_watertight and m.volume < 0):
        return e
    import trimesh

    m = m.copy()
    trimesh.repair.fix_normals(m, multibody=True)
    return SimpleNamespace(id=e.id, type=e.type, mesh=m, meta=getattr(e, "meta", None))


def _vec_contains(poly, X, Y):
    from shapely import contains_xy

    if poly is None or poly.is_empty:
        return np.zeros(X.shape, dtype=bool)
    return contains_xy(poly, X, Y)


def _poly(pts):
    from shapely.geometry import Polygon

    p = Polygon(pts)
    return p if p.is_valid else p.buffer(0)


# ================================================================ the world: grid, obstacles, c-space
class World:
    def __init__(self, sub, site, cfg: dict):
        from shapely.geometry import Point, box
        from shapely.ops import unary_union

        self.sub, self.site, self.cfg = sub, site, cfg
        self.car = Car(cfg["car"])
        self.res = float(cfg.get("cell", 0.25))
        self.K = int(cfg.get("headings", 72))
        self.notes = []
        car = self.car

        # ---- drive area, street, access corridors
        # the edge the accesses sit on (lot or survey area); the drive area may reach past the survey area
        # where the land is the client's and its levels are known (drive_area: terrain)
        edge = site.lot if cfg.get("drive_area") == "lot" and getattr(site, "lot", None) is not None else site.survey_area
        area = site.terrain_extent() if cfg.get("drive_area") == "terrain" else edge
        self.street = None
        if cfg.get("street") and isinstance(getattr(site, "street", None), dict) and site.street.get("polygon"):
            self.street = _poly(site.street["polygon"])
        kinds = cfg.get("access") or [a.get("kind") for a in site.access]
        self.access = [a for a in site.access if a.get("kind") in kinds or a.get("id") in kinds]
        self.corridors = {}
        for a in self.access:
            if a.get("kind") == "street_frontage" and self.street is not None:
                continue
            p = np.asarray(a["point"][:2], dtype=float)
            n = self._outward(edge, p)
            w = max(float(a.get("width") or 0), car.width + 1.0)
            t = np.array([-n[1], n[0]])
            L = float(cfg.get("corridor_m", 12.0))
            c = [p - t * w / 2 - n * 0.5, p + t * w / 2 - n * 0.5, p + t * w / 2 + n * L, p - t * w / 2 + n * L]
            self.corridors[a["id"]] = (_poly(c), p, n)
        self.area = area
        drive = unary_union([area] + ([self.street] if self.street is not None else [])
                            + [c[0] for c in self.corridors.values()])
        x0, y0, x1, y1 = drive.bounds
        r = self.res
        self.x0, self.y0 = x0 - 1.0, y0 - 1.0
        self.nx = int(math.ceil((x1 + 1.0 - self.x0) / r))
        self.ny = int(math.ceil((y1 + 1.0 - self.y0) / r))
        xs = self.x0 + (np.arange(self.nx) + 0.5) * r
        ys = self.y0 + (np.arange(self.ny) + 0.5) * r
        self.X, self.Y = np.meshgrid(xs, ys)
        X, Y = self.X, self.Y
        inside = _vec_contains(drive, X, Y)
        corr = np.zeros_like(inside)
        for c in self.corridors.values():
            corr |= _vec_contains(c[0], X, Y)
        self.corr = corr
        self.street_cells = _vec_contains(self.street, X, Y) if self.street is not None else np.zeros_like(inside)

        # ---- door and gate leaves are open for cars
        self.open_leaves = {eid: why for eid, e in sub.elements.items() if (why := open_for_cars(e))}
        named = sorted(eid for eid, why in self.open_leaves.items() if why != "door")
        if named:
            self.notes.append("taken open for cars: " + ", ".join(named[:6]) + (" ..." if len(named) > 6 else ""))

        # ---- surface: terrain, or the top of slabs and site works
        zt = np.asarray(site.ground_z(X, Y), dtype=float)
        if self.street is not None:
            zt = np.where(np.isnan(zt) & self.street_cells, float(site.street.get("crown_z", 0.0)), zt)
        self.z = zt.copy()
        self.why = np.zeros(zt.shape, dtype=np.int8)
        self.built = np.zeros(zt.shape, dtype=bool)       # surface from the model, not the terrain
        self.near = np.zeros(zt.shape, dtype=bool)        # within 0.3 m of an element's plan box
        # each reason a cell is blocked, kept apart for the relaxed model (World.relaxed)
        self.m_inside = np.zeros(zt.shape, dtype=bool)
        self.m_obstacle = np.zeros(zt.shape, dtype=bool)
        self.m_low = np.zeros(zt.shape, dtype=bool)
        self.head = np.full(zt.shape, np.inf)             # free height above the surface (rays up)
        self.obst_h = np.full(zt.shape, np.inf)           # height of an obstacle's top above the ground
        self._rs = None
        blocked = ~inside | np.isnan(zt)
        self.m_outside = blocked.copy()
        self.why[blocked] = WHY_OUTSIDE
        blocked |= self._element_obstacles(zt)
        site_blk = np.zeros_like(blocked)

        # ---- site obstacles
        for w in getattr(site, "water", []) or []:
            site_blk |= _vec_contains(_poly(w["polygon"]), X, Y)
        self.m_water = site_blk.copy()
        for t in getattr(site, "trees", []) or []:
            rr = float(t.get("trunk_d", 0.5)) / 2 + float(cfg.get("tree_clearance", 0.3))
            site_blk |= (X - float(t["x"])) ** 2 + (Y - float(t["y"])) ** 2 <= rr * rr
        fk = set(cfg.get("obstacle_features") or ["cottage", "boulder", "woods"])
        for f in getattr(site, "features", []) or []:
            if f.get("kind") in fk and f.get("polygon"):
                site_blk |= _vec_contains(_poly(f["polygon"]), X, Y)
        for nb in getattr(site, "neighbours", []) or []:
            if nb.get("polygon"):
                site_blk |= _vec_contains(_poly(nb["polygon"]), X, Y)
        self.why[site_blk & ~blocked] = WHY_SITE
        self.m_site = site_blk
        blocked |= site_blk

        # ---- slope and steps of the surface; a deck or bridge more than the clear height above steep
        # ground is the drive there, not the slope under it
        steep = self._steep(self.z)
        rs = getattr(self, "_rs", None)
        if rs is not None:
            jj, ii = np.nonzero(steep & ~blocked & ~self.built & self.near)
            if len(jj):
                zb = self._built_top(rs, self._types, self._wt, np.column_stack([X[jj, ii], Y[jj, ii]]), self.z[jj, ii],
                                     float(cfg.get("clear_height", 2.2)))
                ok = np.isfinite(zb)
                if ok.any():
                    self.z[jj[ok], ii[ok]] = zb[ok]
                    self.built[jj[ok], ii[ok]] = True
                    steep = self._steep(self.z)
        self.why[steep & ~blocked] = WHY_STEEP
        blocked |= steep
        blocked &= ~corr
        self.why[~blocked] = WHY_FREE
        self.occ = blocked
        self._cs = {}
        self._relax = {}
        self._plan_open = None

    @staticmethod
    def _outward(area, p):
        from shapely.geometry import Point

        ring = area.exterior
        d = ring.project(Point(p))
        a = np.asarray(ring.interpolate(max(0.0, d - 0.5)).coords[0])
        b = np.asarray(ring.interpolate(min(ring.length, d + 0.5)).coords[0])
        t = (b - a) / (np.linalg.norm(b - a) + 1e-12)
        n = np.array([t[1], -t[0]])
        c = np.asarray(area.centroid.coords[0])
        if np.dot(n, p - c) < 0:
            n = -n
        if area.exterior.distance(Point(p)) > 2.0:
            n = (p - c) / (np.linalg.norm(p - c) + 1e-12)
        return n

    def _element_obstacles(self, zt):
        """Blocked cells from the model, and the surface z of slabs and site works (rays down then up)."""
        sub, r = self.sub, self.res
        blocked = np.zeros(zt.shape, dtype=bool)
        els = [e for e in sub.elements.values() if e.id not in self.open_leaves and len(e.mesh.faces)]
        if not els:
            return blocked
        near = np.zeros(zt.shape, dtype=bool)
        for e in els:
            (bx0, by0, _), (bx1, by1, _) = e.mesh.bounds
            i0 = max(0, int((bx0 - 0.3 - self.x0) / r))
            i1 = min(self.nx, int((bx1 + 0.3 - self.x0) / r) + 1)
            j0 = max(0, int((by0 - 0.3 - self.y0) / r))
            j1 = min(self.ny, int((by1 + 0.3 - self.y0) / r) + 1)
            if i1 > i0 and j1 > j0:
                near[j0:j1, i0:i1] = True
        near &= np.isfinite(zt)
        self.near = near
        jj, ii = np.nonzero(near)
        if not len(jj):
            return blocked
        clear = float(self.cfg.get("clear_height", 2.2))
        try:
            # the scene without the open leaves (RayScene excludes by type only), faces wound outward
            rs = RayScene(SimpleNamespace(elements={e.id: _outward_wound(e) for e in els}, site=None),
                          with_terrain=False)
            types = np.array([rs.types.get(i, "other") for i in range(len(rs.ids))] + ["none"])
            self._types = types
            # closed solids only: an upward face met from below means the point is inside one
            wt = np.array([bool(sub.elements[eid].mesh.is_watertight) for eid in rs.ids] + [False])
            self._wt = wt
            g = zt[jj, ii]
            o = np.column_stack([self.X[jj, ii], self.Y[jj, ii], g + 1.5])
            d, el, nz = _hits(rs, o, np.array([0.0, 0.0, -1.0]))
            hz = o[:, 2] - d
            t = types[np.where(el >= 0, el, len(types) - 1)]
            hit = np.isfinite(d) & (hz >= g - 0.3)
            # a drive, pad or floor drawn below the ground: the design digs it out
            hit |= (np.isfinite(d) & (hz >= g - float(self.cfg.get("max_cut_m", 3.5))) & (nz > 0.5)
                    & np.isin(t, list(CUT_TYPES)))
            inside = hit & (nz < -0.1)
            surface = hit & (nz > 0.5) & np.isin(t, list(SURFACE_TYPES))
            obstacle = hit & ~inside & ~surface
            zs = np.where(surface, hz, g)
            du, elu, nzu = _hits(rs, np.column_stack([o[:, :2], zs + 0.05]), np.array([0.0, 0.0, 1.0]))
            head = du + 0.05
            low = head < clear
            # a column or wall standing on the slab: the ray down may meet the slab's top rather than the
            # element's coincident bottom face, but the ray up then leaves through the element's top
            up_in = np.isfinite(du) & (nzu > 0.1) & wt[np.where(elu >= 0, elu, len(wt) - 1)]
            # the top of what blocks the cell above the ground (for the relaxed model: a low one can be mounted)
            top_h = np.where(up_in, zs + 0.05 + du - g, np.where(obstacle, hz - g, np.inf))
            inside |= up_in
            # a deck or fill higher than the first ray's start (1.5 m up): its top, where a car fits on it
            bad = np.nonzero(inside | obstacle | low)[0]
            if len(bad):
                zb = self._built_top(rs, types, wt, o[bad, :2], g[bad], clear)
                ok = np.isfinite(zb)
                k = bad[ok]
                zs[k] = zb[ok]
                inside[k] = obstacle[k] = low[k] = False
                surface[k] = True
                head[k] = np.inf            # a deck top with the clear height free above it
                top_h[k] = np.inf
            self.built[jj, ii] = surface
            blocked[jj, ii] = inside | obstacle | low
            self.m_inside[jj, ii] = inside
            self.m_obstacle[jj, ii] = obstacle & ~inside
            self.m_low[jj, ii] = low & ~inside & ~obstacle
            self.head[jj, ii] = head
            self.obst_h[jj, ii] = np.where(inside | obstacle, top_h, np.inf)
            self.why[jj[inside], ii[inside]] = WHY_INSIDE
            self.why[jj[obstacle], ii[obstacle]] = WHY_OBSTACLE
            self.why[jj[low & ~inside & ~obstacle], ii[low & ~inside & ~obstacle]] = WHY_LOW
            self.z[jj, ii] = zs
            self._rs = rs
        except Exception as exc:  # no ray engine: block every element's bounding box below 2.2 m
            self.notes.append(f"rays unavailable ({type(exc).__name__}): element boxes blocked")
            self._rs = None
            for e in els:
                (bx0, by0, bz0), (bx1, by1, _) = e.mesh.bounds
                if e.type in ("slab", "site") and bz0 <= np.nanmax(zt) + 0.3:
                    continue
                m = (self.X >= bx0) & (self.X <= bx1) & (self.Y >= by0) & (self.Y <= by1)
                low = bz0 < zt + clear
                blocked |= m & low
            self.m_obstacle |= blocked
        return blocked

    def _built_top(self, rs, types, wt, xy, g, clear):
        """Per point: the lowest top of a slab, site work, ramp or foundation between max_cut_m below and
        max_fill_m above the ground with clear_height free above it (a deck, a fill, a cut pad); nan if none.
        Rays come down from high above; crossings of closed solids are counted, so a top inside another
        solid, or under a column or wall standing flush on it, does not count."""
        fill = float(self.cfg.get("max_fill_m", 6.0))
        cut = float(self.cfg.get("max_cut_m", 3.5))
        top = g + fill + clear + 0.1
        out = np.full(len(g), np.nan)
        hits = rs.all_hits(np.column_stack([xy, top]), np.array([[0.0, 0.0, -1.0]]).repeat(len(g), axis=0))
        for n, hs in enumerate(hits):
            zh = [(top[n] - dd, e, nz) for dd, e, nz in hs]
            for m, (z, e, nz) in enumerate(zh):
                ty = types[e] if e >= 0 else "none"
                if nz <= 0.5 or ty not in SURFACE_TYPES or not (g[n] - cut <= z <= g[n] + fill):
                    continue
                above = [(za, ea, nza) for za, ea, nza in zh[:m] if za > z + 0.02]
                depth = sum((1 if nza > 0.1 else -1 if nza < -0.1 else 0) for _, ea, nza in above
                            if ea >= 0 and wt[ea])
                flush_under = any(abs(za - z) <= 0.02 and nza < -0.1 for za, _, nza in zh)
                room = min((za for za, _, _ in above), default=np.inf) - z
                if depth <= 0 and not flush_under and room >= clear:
                    out[n] = z          # keep going: the lowest valid top wins
        return out

    def _steep(self, z, max_slope=None, max_step=None, step_span=0.0):
        """Cells on ground steeper than max_slope over a 2 m baseline, or beside a step higher than max_step
        (between neighbouring cells; with step_span > 0 also over any run up to that length, where a car can rise
        at most one step plus max_slope times the run: a kerb sampled over two cells is still a kerb).
        The slope is measured on continuous ground only: a baseline that crosses a step uses its clean half
        (one-sided), so the 1 m beside a deck edge or a kerb is not taken for a slope."""
        r = self.res
        b = max(1, int(round(1.0 / r)))
        lim = float(self.cfg.get("max_step", 0.15) if max_step is None else max_step)
        slope = float(self.cfg.get("max_slope", 0.15) if max_slope is None else max_slope)

        def grad(zz):
            """d z / d (axis 1) per cell, from clean baselines; zz is (rows, cols)."""
            n = zz.shape[1]
            d = np.diff(zz, axis=1)
            stepped = ~(np.abs(d) <= lim + STEP_TOL)                    # a step or a gap (nan) between cells i and i+1
            cs = np.concatenate([np.zeros((zz.shape[0], 1)), np.cumsum(stepped, axis=1)], axis=1)

            def clean(i0, i1):                               # no step on edges i0 .. i1-1 (i0 < i1)
                return (cs[:, i1] - cs[:, i0]) == 0

            g = np.zeros(zz.shape)
            idx = np.arange(n)
            lo, hi = np.clip(idx - b, 0, n - 1), np.clip(idx + b, 0, n - 1)
            for i in range(n):
                c = clean(lo[i], hi[i]) & (hi[i] > lo[i])
                f = clean(i, hi[i]) & (hi[i] > i)
                k = clean(lo[i], i) & (i > lo[i])
                gc = (zz[:, hi[i]] - zz[:, lo[i]]) / max(1e-9, (hi[i] - lo[i]) * r)
                gf = (zz[:, hi[i]] - zz[:, i]) / max(1e-9, (hi[i] - i) * r)
                gb = (zz[:, i] - zz[:, lo[i]]) / max(1e-9, (i - lo[i]) * r)
                g[:, i] = np.where(c, gc, np.where(f, gf, np.where(k, gb, 0.0)))
            return np.nan_to_num(g, nan=0.0)

        gx = grad(z)
        gy = grad(z.T).T
        steep = np.hypot(gx, gy) > slope
        dx = np.abs(np.diff(z, axis=1)) > lim + STEP_TOL
        dy = np.abs(np.diff(z, axis=0)) > lim + STEP_TOL
        steep[:, :-1] |= dx
        steep[:, 1:] |= dx
        steep[:-1, :] |= dy
        steep[1:, :] |= dy
        for k in range(2, int(round(step_span / r)) + 1):     # over k cells: one step and the slope at most
            thr = lim + slope * k * r + STEP_TOL
            ex = np.abs(z[:, k:] - z[:, :-k]) > thr
            ey = np.abs(z[k:, :] - z[:-k, :]) > thr
            for o in range(k + 1):
                steep[:, o:o + ex.shape[1]] |= ex
                steep[o:o + ey.shape[0], :] |= ey
        return steep

    # ---- the relaxed model: what no real car can do
    def plan_openings(self):
        """Cells of the doors the plans draw on a garage's or carport's outline (1.2 m across the wall). The 3D
        walls are sometimes drawn solid across them; the relaxed model takes them open."""
        if self._plan_open is not None:
            return self._plan_open
        from shapely.geometry import LineString

        op = np.zeros(self.occ.shape, dtype=bool)
        types = self.cfg.get("types") or ["garage", "carport"]
        for sp in self.sub.spaces.values():
            plan = self.sub.plans.get(sp.level)
            if sp.type not in types or sp.polygon is None or plan is None:
                continue
            ring = sp.polygon.boundary
            for pl in plan.doors:
                pts = np.asarray([p[:2] for p in pl], dtype=float)
                if len(pts) < 2 or LineString(pts).distance(ring) > 0.6:
                    continue
                d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
                i, j = np.unravel_index(int(np.argmax(d)), d.shape)
                if d[i, j] < 0.3:
                    continue
                op |= self.rasterize(LineString([pts[i], pts[j]]).buffer(0.6, cap_style=2))
        self._plan_open = op
        return op

    def relaxed(self, strict=False, plan_doors=True):
        """Cells a relaxed car can reach from the access: a disc of the car's half-width (less half a cell's
        diagonal for the grid), moving sideways and turning on the spot, its centre on ground that keeps the step, slope and
        clear-height limits. Every pose of the real car holds such a disc inside its body and over its axles,
        so a cell this model cannot reach, the car cannot reach either. Not strict: the limits are relaxed
        past the grader's norms (relax_max_step 0.20 m, relax_max_slope 25%, relax_clear_height 2.0 m) and
        the doors the plans draw on a garage are open; strict: the norms themselves (to say which one
        decides)."""
        key = (bool(strict), bool(plan_doors))
        if key in self._relax:
            return self._relax[key]
        from scipy import ndimage

        cfg = self.cfg
        if strict:
            step, slope = float(cfg.get("max_step", 0.15)), float(cfg.get("max_slope", 0.15))
            clear = float(cfg.get("clear_height", 2.2))
        else:
            step, slope = float(cfg.get("relax_max_step", 0.20)), float(cfg.get("relax_max_slope", 0.25))
            clear = float(cfg.get("relax_clear_height", 2.0))
        op = self.plan_openings() if plan_doors else np.zeros(self.occ.shape, dtype=bool)
        z = self.z
        if op.any():
            # an opened door takes the level of the nearest open floor or ground on either side, so a raised
            # floor behind it still makes its step (the cells inside the wall hold the ground under it)
            src = ~op & ~self.m_inside & ~self.m_obstacle & np.isfinite(self.z)
            if src.any():
                _, (jj, ii) = ndimage.distance_transform_edt(~src, return_indices=True)
                z = np.where(op, self.z[jj, ii], self.z)
        steep = self._steep(z, slope, step, step_span=float(cfg.get("relax_step_span", 0.5)))
        # an obstacle whose top is no higher than the step (a plate, a kerb drawn as `other`) can be mounted
        tall = (self.m_inside | self.m_obstacle) & ~(self.obst_h <= step + 1e-9)
        solid = (tall | (self.m_low & (self.head < clear - 1e-9))) & ~op
        # water under a slab, deck or bridge drawn over it is not in the way (the surface is the drive)
        site_blk = self.m_site & ~(self.m_water & self.built)
        ground = ((self.m_outside | site_blk | self._site_solids()) & ~op) | steep
        dist = ndimage.distance_transform_edt(~solid) * self.res
        passable = (~ground & (dist >= self.car.width / 2 - self.slack)) | self.corr
        lab, _ = ndimage.label(passable, structure=np.ones((3, 3), dtype=bool))
        ids = np.unique(lab[passable & (self.corr | self.street_cells)])
        reach = np.isin(lab, ids[ids > 0])
        self._relax[key] = reach
        return reach

    @property
    def slack(self):
        """How far a cell centre may lie from the true point it stands for (half a cell's diagonal)."""
        return 0.71 * self.res

    def _site_solids(self):
        """Cells where the centre of a relaxed car cannot be because of the site's own solids, taken from their
        exact outlines: within half the car's width of a tree trunk (site.json trunk_d), an obstacle feature or a
        neighbour's land. (Water stays a point test: a car may straddle a narrow channel.)"""
        hw = self.car.width / 2 - self.slack
        out = np.zeros(self.occ.shape, dtype=bool)
        for t in getattr(self.site, "trees", []) or []:
            rr = float(t.get("trunk_d", 0.5)) / 2 + hw
            out |= (self.X - float(t["x"])) ** 2 + (self.Y - float(t["y"])) ** 2 <= rr * rr
        fk = set(self.cfg.get("obstacle_features") or ["cottage", "boulder", "woods"])
        polys = [f["polygon"] for f in getattr(self.site, "features", []) or [] if f.get("kind") in fk and f.get("polygon")]
        polys += [nb["polygon"] for nb in getattr(self.site, "neighbours", []) or [] if nb.get("polygon")]
        for p in polys:
            out |= self.rasterize(_poly(p).buffer(hw))
        return out

    def space_capacity(self, poly, reach):
        """At most how many cars can park in a space given the relaxed reachable cells: each parked car holds
        a stadium (its half-width disc swept along its length) inside the space, centred on reachable cells,
        so k stadiums must fit in the space within half a width of the reachable centres. The cell counts
        are taken generously (two cells of slack), so the bound never falls below the truth."""
        from scipy import ndimage

        car, r = self.car, self.res
        core = poly.buffer(-(car.width / 2 - self.slack))
        if core.is_empty:
            return 0
        centres = reach & self.rasterize(core)
        if not centres.any():
            return 0
        near = ndimage.distance_transform_edt(~centres) * r <= car.width / 2 + 2 * r
        area = float((near & self.rasterize(poly.buffer(r))).sum()) * r * r
        stadium = (car.length - car.width) * car.width + math.pi * car.width ** 2 / 4
        return int(math.floor(area / stadium + 1e-9))

    # ---- grids
    def cell(self, x, y):
        return ((np.asarray(y) - self.y0) / self.res).astype(int), ((np.asarray(x) - self.x0) / self.res).astype(int)

    def rasterize(self, poly):
        return _vec_contains(poly, self.X, self.Y)

    def theta(self, k):
        return 2 * math.pi * (k % self.K) / self.K

    def kbin(self, th):
        return int(round(th / (2 * math.pi / self.K))) % self.K

    def kernel(self, th_list, margin):
        car, r = self.car, self.res
        x0, y0, x1, y1 = car.rect(margin)
        M = int(math.ceil((math.hypot(max(abs(x0), x1), y1) + r) / r))
        u = np.arange(-M, M + 1) * r
        UX, UY = np.meshgrid(u, u)
        K = np.zeros(UX.shape, dtype=bool)
        for th in th_list:
            c, s = math.cos(th), math.sin(th)
            lx = UX * c + UY * s
            ly = -UX * s + UY * c
            K |= (lx >= x0) & (lx <= x1) & (ly >= y0) & (ly <= y1)
        return K, M

    def cspace(self, extra=()):
        """(K, ny, nx) bool: a pose with its rear axle in a cell and heading in a bin collides."""
        # keyed by each obstacle's outline: bays side by side can share a centroid x (or y)
        key = tuple(sorted(tuple(np.round(np.asarray(p.exterior.coords), 2).ravel()) for p in extra))
        if key in self._cs:
            return self._cs[key]
        from scipy.signal import fftconvolve

        occ = self.occ.copy()
        for p in extra:
            occ |= self.rasterize(p)
        occ_f = occ.astype(np.float32)
        half = math.pi / self.K
        cs = np.empty((self.K, self.ny, self.nx), dtype=bool)
        for k in range(self.K):
            th = self.theta(k)
            Kk, _ = self.kernel((th - half, th, th + half), self.car.margin)
            cs[k] = fftconvolve(occ_f, Kk[::-1, ::-1].astype(np.float32), mode="same") > 0.5
        self._cs = {key: cs}        # keep one: they are large
        self.occ_cur = occ
        return cs

    def covered(self, mask):
        """Cells of mask with something overhead (a ray up from 1 m above the surface hits the model within 30 m)."""
        cov = np.zeros(self.occ.shape, dtype=bool)
        rs = getattr(self, "_rs", None)
        jj, ii = np.nonzero(mask & np.isfinite(self.z))
        if rs is not None and rs.mesh is not None and len(jj):
            o = np.column_stack([self.X[jj, ii], self.Y[jj, ii], self.z[jj, ii] + 1.0])
            d, _, _ = _hits(rs, o, np.array([0.0, 0.0, 1.0]))
            cov[jj, ii] = d <= 30.0
        return cov

    # ---- goals
    def goal_in_polygon(self, poly):
        """(K, ny, nx): rear-axle cells where the car at that heading lies fully inside poly."""
        from shapely import affinity
        from shapely import contains_xy

        from .program import erode

        G = np.zeros((self.K, self.ny, self.nx), dtype=bool)
        o = poly.centroid
        x0, y0, x1, y1 = self.car.rect()
        for k in range(self.K):
            deg = math.degrees(self.theta(k))
            E = erode(affinity.rotate(poly, -deg, origin=o), x0, y0, x1, y1)
            if E.is_empty or E.area < 1e-9:
                continue
            E = affinity.rotate(E, deg, origin=o).buffer(self.res * 0.3)
            bx0, by0, bx1, by1 = E.bounds
            j0, i0 = self.cell(bx0, by0)
            j1, i1 = self.cell(bx1, by1)
            j0, i0 = max(0, int(j0)), max(0, int(i0))
            j1, i1 = min(self.ny, int(j1) + 1), min(self.nx, int(i1) + 1)
            if j1 > j0 and i1 > i0:
                G[k, j0:j1, i0:i1] = contains_xy(E, self.X[j0:j1, i0:i1], self.Y[j0:j1, i0:i1])
        return G

    def goal_heading_mask(self, cells, ok_heading):
        G = np.zeros((self.K, self.ny, self.nx), dtype=bool)
        for k in range(self.K):
            if ok_heading(self.theta(k)):
                G[k] = cells
        return G

    def shifted(self, A, offset_xy):
        """B[j, i] = A at the cell displaced by offset (m): the reference cell whose offset point is in A."""
        di = int(round(offset_xy[0] / self.res))
        dj = int(round(offset_xy[1] / self.res))
        B = np.zeros_like(A)
        ys = slice(max(0, -dj), min(self.ny, self.ny - dj))
        xs = slice(max(0, -di), min(self.nx, self.nx - di))
        B[ys, xs] = A[ys.start + dj:ys.stop + dj, xs.start + di:xs.stop + di]
        return B


def _hits(rs, o, d):
    n = len(o)
    dist = np.full(n, np.inf)
    elem = np.full(n, -1, dtype=np.int64)
    nz = np.zeros(n)
    if rs is None or rs.mesh is None or n == 0:
        return dist, elem, nz
    D = np.tile(d, (n, 1))
    tri, ray, loc = rs.mesh.ray.intersects_id(o, D, multiple_hits=False, return_locations=True)
    if len(tri):
        dd = np.einsum("ij,ij->i", loc - o[ray], D[ray])
        ok = dd >= -1e-6
        dist[ray[ok]] = np.maximum(dd[ok], 0.0)
        elem[ray[ok]] = rs.owner[tri[ok]]
        nz[ray[ok]] = rs.mesh.face_normals[tri[ok], 2]
    return dist, elem, nz


# ================================================================ Hybrid A*
class Planner:
    def __init__(self, world: World, reverse: bool, cfg: dict):
        self.w = world
        self.reverse = reverse
        car, K = world.car, world.K
        dth = 2 * math.pi / K
        steps = int(cfg.get("max_bins_per_step", 3))
        self.ds = car.R * steps * dth          # arc length of one primitive (the full lock turns `steps` bins)
        n_sub = max(2, int(math.ceil(self.ds / 0.3)))
        prims = [(db, dr) for dr in ((1, -1) if reverse else (1,)) for db in range(-steps, steps + 1)]
        self.prims = prims
        P = len(prims)
        s = np.arange(1, n_sub + 1) / n_sub
        self.DX = np.zeros((K, P, n_sub))
        self.DY = np.zeros((K, P, n_sub))
        self.KB = np.zeros((K, P, n_sub), dtype=np.int64)
        self.KE = np.zeros((K, P), dtype=np.int64)
        for k in range(K):
            th0 = k * dth
            for p, (db, dr) in enumerate(prims):
                arc = dr * self.ds * s
                if db == 0:
                    th = np.full(n_sub, th0)
                    dx, dy = arc * math.cos(th0), arc * math.sin(th0)
                else:
                    kap = db * dth / self.ds
                    th = th0 + kap * arc
                    dx = (np.sin(th) - math.sin(th0)) / kap
                    dy = -(np.cos(th) - math.cos(th0)) / kap
                self.DX[k, p], self.DY[k, p] = dx, dy
                self.KB[k, p] = np.round(th / dth).astype(np.int64) % K
                self.KE[k, p] = (k + dr * db) % K
        rp = float(cfg.get("reverse_penalty", 2.0))
        self.cost = np.array([self.ds * (1.0 if dr > 0 else rp) * (1 + 0.02 * abs(db)) for db, dr in prims])
        self.switch = float(cfg.get("switch_penalty", 3.0))
        self.hw = float(cfg.get("heuristic_weight", 1.3))

    def heuristic(self, goal, cs):
        """2D geodesic distance (m) from every coarse cell to the goal, through cells a disc of half the
        car's width fits in. An admissible-ish lower bound; inf where the goal cannot be reached at all."""
        from scipy import ndimage
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import dijkstra

        w = self.w
        f = max(1, int(round(0.5 / w.res)))
        hr = w.res * f
        occ = getattr(w, "occ_cur", w.occ)
        dist = ndimage.distance_transform_edt(~occ) * w.res
        free = dist >= max(0.0, w.car.width / 2 - 0.2)
        gcells = goal.any(axis=0)
        ny, nx = w.ny // f, w.nx // f
        free_c = free[:ny * f, :nx * f].reshape(ny, f, nx, f).any(axis=(1, 3))
        goal_c = gcells[:ny * f, :nx * f].reshape(ny, f, nx, f).any(axis=(1, 3)) & free_c
        idx = np.arange(ny * nx).reshape(ny, nx)
        rows, cols, wts = [], [], []
        for dj, di in ((0, 1), (1, 0), (1, 1), (1, -1)):
            i0, i1 = max(0, -di), nx - max(0, di)
            A = (slice(0, ny - dj), slice(i0, i1))
            B = (slice(dj, ny), slice(i0 + di, i1 + di))
            m = free_c[A] & free_c[B]
            rows.append(idx[A][m])
            cols.append(idx[B][m])
            wts.append(np.full(int(m.sum()), hr * math.hypot(di, dj)))
        rows, cols, wts = np.concatenate(rows), np.concatenate(cols), np.concatenate(wts)
        G = coo_matrix((wts, (rows, cols)), shape=(ny * nx, ny * nx)).tocsr()
        src = idx[goal_c]
        if len(src) == 0:
            return None, f
        H = dijkstra(G, directed=False, indices=src, min_only=True).reshape(ny, nx)
        return H, f

    def search(self, starts, goal, cs, time_cap=20.0, max_nodes=400000):
        """starts: [(x, y, k)]; goal (K, ny, nx) bool. Returns a result dict."""
        w = self.w
        t0 = time.time()
        res = {"found": False, "reason": "no path", "length": float("nan"), "reversals": 0, "expanded": 0,
               "poses": [], "final": None}
        H, f = self.heuristic(goal, cs)
        if H is None:
            res["reason"] = "no path (goal unreachable or blocked)"
            return res
        hr = w.res * f
        Hny, Hnx = H.shape

        def h(x, y):
            j, i = int((y - w.y0) / hr), int((x - w.x0) / hr)
            if 0 <= j < Hny and 0 <= i < Hnx:
                return H[j, i]
            return np.inf

        def blocked_at(x, y, k):
            j, i = int((y - w.y0) / w.res), int((x - w.x0) / w.res)
            return not (0 <= j < w.ny and 0 <= i < w.nx) or cs[k, j, i]

        X, Y, KK, G, PAR, DIR, PRIM = [], [], [], [], [], [], []
        heap, best = [], {}
        tie = 0
        n_blocked = n_cut = 0
        for (x, y, k) in starts:
            if blocked_at(x, y, k):
                n_blocked += 1
                continue
            j, i = int((y - w.y0) / w.res), int((x - w.x0) / w.res)
            if goal[k, j, i]:
                res.update(found=True, reason="found", length=0.0, final=(x, y, k), poses=[(x, y, k)])
                return res
            hv = h(x, y)
            if not np.isfinite(hv):
                n_cut += 1
                continue
            X.append(x), Y.append(y), KK.append(k), G.append(0.0), PAR.append(-1), DIR.append(0), PRIM.append(-1)
            heapq.heappush(heap, (self.hw * hv, tie, len(X) - 1))
            tie += 1
        if not heap:
            res["reason"] = ("no path (start pose blocked)" if n_blocked and not n_cut else
                             "no path (no way through: blocked, steep or stepped ground between start and goal)")
            return res
        closed = set()
        q = 0.5
        P = len(self.prims)
        dirs = np.array([dr for _, dr in self.prims])
        expanded = 0
        while heap:
            if expanded % 256 == 0 and (time.time() - t0 > time_cap or len(X) > max_nodes):
                res["reason"] = "search exhausted"
                res["expanded"] = expanded
                return res
            _, _, n = heapq.heappop(heap)
            x, y, k = X[n], Y[n], KK[n]
            key = (int(round(x / q)), int(round(y / q)), k)
            if key in closed:
                continue
            closed.add(key)
            expanded += 1
            xs = x + self.DX[k]
            ys = y + self.DY[k]
            kb = self.KB[k]
            jj = ((ys - w.y0) / w.res).astype(np.int64)
            ii = ((xs - w.x0) / w.res).astype(np.int64)
            inb = (jj >= 0) & (jj < w.ny) & (ii >= 0) & (ii < w.nx)
            jc, ic = np.clip(jj, 0, w.ny - 1), np.clip(ii, 0, w.nx - 1)
            bl = ~inb | cs[kb, jc, ic]
            okp = np.cumsum(bl, axis=1) == 0
            gl = goal[kb, jc, ic] & okp
            if gl.any():
                p, s_i = min(((p, int(np.argmax(gl[p]))) for p in range(P) if gl[p].any()),
                             key=lambda t: (t[1], self.cost[t[0]]))
                frac = (s_i + 1) / self.DX.shape[2]
                path = self._path(n, X, Y, KK, PAR, DIR, PRIM)
                last_dir = DIR[n]
                rev = sum(1 for a, b in zip(path["dirs"][:-1], path["dirs"][1:]) if a and b and a != b)
                if last_dir and self.prims[p][1] != last_dir:
                    rev += 1
                poses = path["poses"] + [(float(xs[p, j]), float(ys[p, j]), int(kb[p, j])) for j in range(s_i + 1)]
                res.update(found=True, reason="found", length=path["length"] + frac * self.ds,
                           reversals=rev, expanded=expanded, final=(float(xs[p, s_i]), float(ys[p, s_i]), int(kb[p, s_i])),
                           poses=poses)
                return res
            valid = okp[:, -1]
            for p in np.nonzero(valid)[0]:
                xe, ye, ke = float(xs[p, -1]), float(ys[p, -1]), int(self.KE[k, p])
                kk = (int(round(xe / q)), int(round(ye / q)), ke)
                if kk in closed:
                    continue
                dr = int(dirs[p])
                g = G[n] + self.cost[p] + (self.switch if DIR[n] and dr != DIR[n] else 0.0)
                if g >= best.get(kk, np.inf):
                    continue
                hv = h(xe, ye)
                if not np.isfinite(hv):
                    continue
                best[kk] = g
                X.append(xe), Y.append(ye), KK.append(ke), G.append(g), PAR.append(n), DIR.append(dr), PRIM.append(int(p))
                heapq.heappush(heap, (g + self.hw * hv, tie, len(X) - 1))
                tie += 1
        res["expanded"] = expanded
        return res

    def _path(self, n, X, Y, KK, PAR, DIR, PRIM):
        chain = []
        while n >= 0:
            chain.append(n)
            n = PAR[n]
        chain.reverse()
        poses, dirs = [], []
        for m in chain:
            if PAR[m] >= 0:
                pk, p = KK[PAR[m]], PRIM[m]
                px, py = X[PAR[m]], Y[PAR[m]]
                poses += [(px + float(self.DX[pk, p, j]), py + float(self.DY[pk, p, j]), int(self.KB[pk, p, j]))
                          for j in range(self.DX.shape[2] - 1)]
            poses.append((X[m], Y[m], KK[m]))
            dirs.append(DIR[m])
        return {"poses": poses, "dirs": dirs, "length": self.ds * (len(chain) - 1)}


# ================================================================ scenario: accesses, bays, goals
def _declared_cars(sp):
    """The number of cars a space declares (0 is a real answer: a drop-off porch), or None."""
    v = (sp.meta or {}).get("cars")
    if v is None or isinstance(v, bool):
        return None
    try:
        return max(0, int(round(float(v))))
    except (TypeError, ValueError):
        return None


def _drawn_solid(world: World, sid, poly):
    """The closed convex solid (a massing box) that holds most of a space from 1 m above its floor to the clear
    height, or None. Such a model does not hollow the garage out, so it says nothing about whether cars fit in
    it. A slab or site work is not one: its top is a floor (a plinth the cars must climb)."""
    sp = world.sub.spaces[sid]
    try:
        floor = float(world.sub.elevation(sp.level))
    except Exception:
        return None
    z, top = floor + 1.0, floor + float(world.cfg.get("relax_clear_height", 2.0))
    m = world.rasterize(poly)
    if not m.any():
        return None
    P = np.column_stack([world.X[m], world.Y[m], np.full(int(m.sum()), z)])
    for e in world.sub.elements.values():
        if (e.id in world.open_leaves or e.type in SURFACE_TYPES or not len(e.mesh.faces)
                or not e.mesh.is_watertight):
            continue
        (x0, y0, z0), (x1, y1, z1) = e.mesh.bounds
        if not (z0 <= z and top <= z1) or x1 - x0 < 1.0 or y1 - y0 < 1.0:
            continue
        box = (P[:, 0] >= x0) & (P[:, 0] <= x1) & (P[:, 1] >= y0) & (P[:, 1] <= y1)
        if box.mean() < 0.5 or not e.mesh.is_convex:
            continue
        n, v0 = e.mesh.face_normals, e.mesh.triangles[:, 0, :]
        inside = (np.einsum("fk,pfk->pf", n, P[:, None, :] - v0[None]) <= 1e-6).all(axis=1)
        if inside.mean() >= 0.5:
            return e.id
    return None


def _spaces(world: World, cfg: dict):
    """Garage and carport spaces with their bays, and the number of cars needed over all of them together.

    Needed: spec cars (the brief's), or the sum the design declares if that is more. A space holds its declared
    number of cars (0 for a drop-off porch); one without a declared number holds as many as fit, up to the
    number needed. Bays are side by side with the brief's clearances, else standard stalls (the fallback)."""
    from .program import Item, pack

    car = world.car
    full = (float(cfg.get("gap", 0.6)), float(cfg.get("side", 0.5)), float(cfg.get("end", 1.0)))
    # The code asks only that the car is kept on the lot; the generous clearances above are the brief's
    # (doors open, unloading). A standard stall (about 2.5 x 5.0 m for a 4.7 x 1.8 m car) is the fallback.
    tight = (float(cfg.get("min_gap", 0.7)), float(cfg.get("min_side", 0.35)), float(cfg.get("min_end", 0.3)))
    spaces = []
    for sid, sp in world.sub.spaces.items():
        if sp.type not in (cfg.get("types") or ["garage", "carport"]):
            continue
        poly = _clean(sp.polygon)
        spaces.append({"id": sid, "poly": poly, "declared": _declared_cars(sp), "bays": [], "tight": False,
                       "bound": fit_bound(poly, car),
                       "solid": _drawn_solid(world, sid, poly) if poly is not None else None})
    need = max(int(cfg.get("cars", 1)), sum(s["declared"] or 0 for s in spaces))
    for s in spaces:
        s["want"] = s["declared"] if s["declared"] is not None else min(need, s["bound"])
        if s["poly"] is None or s["want"] <= 0:
            continue
        placed = None
        for k in range(s["want"], 0, -1):
            for clear in (full, tight):
                gap, side, end = clear
                got, pl = pack(s["poly"], [Item("cars", k * car.width + (k - 1) * gap + 2 * side, car.length + end)])
                if got:
                    placed = (k, pl[0], clear)
                    break
            if placed:
                break
        if placed is None:
            continue
        k, row, (gap, side, end) = placed
        s["tight"] = (gap, side, end) == tight
        c = np.asarray(row.exterior.coords)[:4]
        e1, e2 = c[1] - c[0], c[3] - c[0]
        row_w = k * car.width + (k - 1) * gap + 2 * side
        wide, other = (e1, e2) if abs(np.linalg.norm(e1) - row_w) <= abs(np.linalg.norm(e2) - row_w) else (e2, e1)
        for b in range(k):
            p0, p1 = c[0] + wide * b / k, c[0] + wide * (b + 1) / k
            bay = _poly([p0, p1, p1 + other, p0 + other])
            s["bays"].append((b + 1, bay.buffer(0.3, join_style=2).intersection(s["poly"])))
    world.tight_bays = [s["id"] for s in spaces if s["tight"]]
    return spaces, need


def _space_notes(spaces) -> list:
    notes = []
    for s in spaces:
        if s["poly"] is None:
            notes.append(f"{s['id']} not drawn")
        elif s["want"] == 0 and s["declared"] == 0:
            notes.append(f"{s['id']} declares no cars")
        elif not s["bays"] and s["want"] > 0:
            notes.append(f"{s['id']}: no car fits with standard stalls")
        elif len(s["bays"]) < s["want"] and s["declared"] is not None:
            notes.append(f"{s['id']}: only {len(s['bays'])}/{s['want']} standard stalls fit")
        if s["tight"]:
            notes.append(f"{s['id']}: standard stalls only, no room to open the doors and unload (brief)")
    return notes


def _starts_and_exit(world: World, a: dict):
    """Start poses entering from access a, and the exit goal (K, ny, nx)."""
    car, K = world.car, world.K
    if a.get("kind") == "street_frontage" and world.street is not None:
        st = world.street
        c = np.asarray(st.minimum_rotated_rectangle.exterior.coords)[:4]
        e = max((c[1] - c[0], c[2] - c[1]), key=np.linalg.norm)
        ax = e / np.linalg.norm(e)
        mid = np.asarray(st.centroid.coords[0])
        p = np.asarray(a["point"][:2], dtype=float)
        p_ax = mid + ax * np.dot(p - mid, ax)
        off = float(a.get("width") or 6.0) / 2 + car.length
        starts = []
        for sgn in (1, -1):
            q = p_ax - sgn * ax * off
            th = math.atan2(sgn * ax[1], sgn * ax[0])
            starts.append((float(q[0]), float(q[1]), world.kbin(th)))
        G = world.goal_in_polygon(st)
        axis_th = math.atan2(ax[1], ax[0])
        for k in range(K):
            d = abs((world.theta(k) - axis_th + math.pi / 2) % math.pi - math.pi / 2)
            if d > math.radians(20):
                G[k] = False
        return starts, G
    poly, p, n = world.corridors[a["id"]]
    q = p + n * (car.length - car.rear + 0.5)
    starts = [(float(q[0]), float(q[1]), world.kbin(math.atan2(-n[1], -n[0])))]
    proj = (world.X - p[0]) * n[0] + (world.Y - p[1]) * n[1]
    cells = world.corr & (proj >= 3.0)
    out_th = math.atan2(n[1], n[0])
    G = world.goal_heading_mask(cells, lambda th: abs((th - out_th + math.pi) % (2 * math.pi) - math.pi) <= math.radians(45))
    return starts, G


_PORCH_RE = re.compile(r"porch|veranda|verandah|loggia|portico|canopy|drop|arrival|forecourt|court|covered|outdoor")


def _outdoor(sp) -> bool:
    """An outdoor space a door can open onto: a terrace (or other open type), a carport, or an `other` space
    named like a porch."""
    if sp.type in OPEN_TYPES or sp.type == "carport":
        return True
    return sp.type == "other" and bool(_PORCH_RE.search(str((sp.meta or {}).get("name", "")).lower()))


def _edge_targets(sub, sp, ext):
    """Points on an exterior edge: at the door marks on it, else every 0.5 m along it."""
    from shapely.geometry import LineString

    from .model import sample_polylines

    plan = sub.plans.get(sp.level)
    doors = [LineString(pl) for pl in (plan.doors if plan else []) if len(pl) >= 2]
    dpts = []
    for d in doors:
        if d.distance(ext) <= 0.6:
            c = ext.interpolate(ext.project(d.centroid))
            dpts.append((c.x, c.y))
    if dpts:
        return dpts, f"{len(dpts)} exterior door marks"
    lines = [np.asarray(g.coords) for g in getattr(ext, "geoms", [ext]) if len(g.coords) >= 2]
    return [tuple(v) for v in sample_polylines(lines, 0.5)], "exterior edge (no door drawn)"


def _entrance_targets(world: World, cfg: dict):
    """Points at the main entrance's exterior doors, or along its exterior edge. An entrance with no exterior
    edge (it opens onto a porch, a terrace or a carport) takes the exterior edges of the outdoor spaces beside it.
    Returns (points, how); no points: how says why (never empty)."""
    from shapely.ops import unary_union

    sub = world.sub
    types = cfg.get("types") or ["entrance", "hall"]
    ents = [sp for sp in sub.spaces.values() if sp.type in types and sp.polygon is not None and sp.user != "staff"]
    if not ents:
        return np.zeros((0, 2)), "no entrance space drawn"
    pts, how = [], []
    for sp in ents:
        same = [o for o in sub.spaces_of(level=sp.level) if o.id != sp.id and o.polygon is not None]
        ring = sp.polygon.boundary
        ext = ring.difference(unary_union([o.polygon for o in same]).buffer(0.7)) if same else ring
        if not ext.is_empty:
            p, h = _edge_targets(sub, sp, ext)
            pts += p
            how.append(f"{sp.id}: {h}")
            continue
        porches = [o for o in same if _outdoor(o) and o.polygon.distance(sp.polygon) <= 0.7]
        got = []
        for o in porches:
            indoor = [q.polygon for q in same if q.id != o.id and not _outdoor(q)]
            ext_o = o.polygon.boundary.difference(unary_union(indoor).buffer(0.7)) if indoor else o.polygon.boundary
            if ext_o.is_empty:
                continue
            p, h = _edge_targets(sub, o, ext_o)
            pts += p
            got.append(f"{o.id} {o.type}")
        how.append(f"{sp.id}: no exterior edge, opens onto " + ", ".join(got) if got else
                   f"{sp.id}: no exterior edge and no porch, terrace or carport drawn beside it")
    return np.asarray(pts, dtype=float).reshape(-1, 2), "; ".join(how)


def _stop_goal(world: World, targets, within, covered=True):
    from scipy.spatial import cKDTree

    car = world.car
    if len(targets) == 0:
        return np.zeros((world.K, world.ny, world.nx), dtype=bool)
    d, _ = cKDTree(targets).query(np.column_stack([world.X.ravel(), world.Y.ravel()]), distance_upper_bound=within)
    A = np.isfinite(d).reshape(world.X.shape) & ~world.occ
    if covered:
        A &= world.covered(A)
    G = np.zeros((world.K, world.ny, world.nx), dtype=bool)
    a = car.length / 2 - car.rear
    for k in range(world.K):
        th = world.theta(k)
        c, s = math.cos(th), math.sin(th)
        for side in (1, -1):
            lat = side * (car.width / 2 + 0.3)
            G[k] |= world.shifted(A, (a * c - lat * s, a * s + lat * c))
    return G


# ================================================================ checks
def _nv(name, detail, source, score=0.0, **kw):
    """A NOT_VERIFIED check (never blocks, left out of the score); the detail starts with the reason."""
    if not detail.startswith("not verified"):
        detail = "not verified: " + detail
    return Check(name, GROUP, score, detail, passed=None, outcome="NOT_VERIFIED", source=source, **kw)


def run(sub, site, spec) -> list:
    cfg = _section(spec, "vehicle")
    if not cfg or not cfg.get("car"):
        return []
    t0 = time.time()
    checks = [(check_parking, PARKING, cfg.get("source", "regulations B"), 2.0)]
    if cfg.get("arrival"):
        checks.append((check_arrival, ARRIVAL, (cfg.get("arrival") or {}).get("source", "brief"), 1.0))
    try:
        world = World(sub, site, cfg)
    except Exception as exc:
        why = f"check raised {type(exc).__name__} building the drive grid: {exc}"[:400]
        return [_nv(name, why, src, weight=wt) for _, name, src, wt in checks]
    budget = float(cfg.get("time_budget_s", 100.0))
    state = {"t0": t0, "budget": budget, "routes": [], "searches_left": 0}
    out = []
    for fn, name, src, wt in checks:
        try:
            c = fn(world, cfg, state)
            if c is not None:
                out.append(c)
        except Exception as exc:
            out.append(_nv(name, f"check raised {type(exc).__name__}: {exc}"[:400], src, weight=wt))
    try:
        out.append(report_routes(world, cfg, state))
    except Exception as exc:
        out.append(Check("route length and paved area (report only)", GROUP, 1.0, f"not measured: {exc}", weight=0.0))
    return out


def _cap(state, cfg, n_left):
    left = state["budget"] - (time.time() - state["t0"])
    return max(2.0, min(float(cfg.get("search_cap_s", 25.0)), left / max(1, n_left)))


def _search(planner, starts, goal, cs, state, cfg, n_left):
    """One search; if it hits its time cap, one retry with a longer cap from a separate retry budget.
    A search that ends without a path proves nothing by itself (the relaxed model decides)."""
    r = planner.search(starts, goal, cs, time_cap=_cap(state, cfg, n_left))
    if r["found"] or r["reason"] != "search exhausted":
        return r
    left = state.setdefault("retry_left", float(cfg.get("retry_budget_s", 90.0)))
    cap = min(float(cfg.get("retry_cap_s", 60.0)), left)
    if cap < 5.0:
        return r
    t = time.time()
    r = planner.search(starts, goal, cs, time_cap=cap, max_nodes=int(cfg.get("retry_max_nodes", 1500000)))
    state["retry_left"] = left - (time.time() - t)
    return r


def _inconclusive(results, score):
    """Legacy (grader v3 severity, still exercised by tests/test_review_v3.py): 'inconclusive' when a check falls
    short only through legs the search gave up on. The v5.0 checks no longer use it: they set outcome
    NOT_VERIFIED whenever the relaxed model does not prove the failure, whatever the search's reason."""
    if score >= 0.999:
        return ""
    proven = any(not r["found"] and r.get("reason") not in ("search exhausted", "not tried") for r in results)
    exhausted = any(r.get("reason") == "search exhausted" for r in results)
    return "inconclusive" if exhausted and not proven else ""


def _why_not(world: World, bay, starts) -> str:
    """Why a bay cannot be reached, in a reviewer's words: what blocks the bay, or what cuts it off."""
    from scipy import ndimage

    m = world.rasterize(bay)
    if not m.any():
        return ""
    free = ~world.occ
    if (m & free).sum() < 0.5 * m.sum():
        codes = world.why[m & world.occ]
        top = int(np.bincount(codes, minlength=7)[1:].argmax()) + 1
        return f"the bay is {WHY_TEXT[top]}"
    comp, _ = ndimage.label(free)
    ids = np.bincount(comp[m & free]).argmax()
    reach = set()
    for x, y, _ in starts:
        j, i = world.cell(x, y)
        if 0 <= j < world.ny and 0 <= i < world.nx and comp[j, i]:
            reach.add(int(comp[j, i]))
    if ids in reach:
        return ""                     # joined for a point: too tight for the car to pass or turn
    own = comp == ids
    ring = ndimage.binary_dilation(own, iterations=2) & ~own & world.occ
    if not ring.any():
        return ""
    codes = world.why[ring]
    top = int(np.bincount(codes, minlength=7)[1:].argmax()) + 1
    if top == WHY_STEEP:
        # the steep band spans about 1 m each side of a step: compare the floor with the ground 1.5-2.5 m out
        far = int(round(2.5 / world.res))
        near = int(round(1.5 / world.res))
        beyond = (ndimage.binary_dilation(own, iterations=far) & ~ndimage.binary_dilation(own, iterations=near)
                  & np.isfinite(world.z) & (world.why != WHY_OUTSIDE))
        if beyond.any():
            inner = float(np.nanmedian(world.z[own]))
            outer = float(np.nanmedian(world.z[beyond]))
            dz = inner - outer
            lim = float(world.cfg.get("max_step", 0.15))
            relax = float(world.cfg.get("relax_max_step", 0.20))
            if abs(dz) > lim:
                return (f"its floor is {abs(dz):.2f} m {'above' if dz > 0 else 'below'} the ground around it, "
                        f"more than a car can mount ({lim:.2f} m; {relax:.2f} m relaxed), and no ramp is drawn")
    return f"cut off by {WHY_TEXT[top]}"


def _fmt_res(r):
    if r["found"]:
        return (f"{r['length']:.0f} m" + (f", {r['reversals']} reversal(s)" if r["reversals"] else "")
                + (f", {r['via']}" if r.get("via") else ""))
    return r["reason"]


def _slot_goal(world: World, bay, shelter):
    """Poses near one of the grader's bays: the car straight along the bay (nose in or out), in the bay's slot
    widened by half a bay on each side and kept inside the shelter."""
    if bay is None or bay.is_empty:
        return None
    c = np.asarray(bay.minimum_rotated_rectangle.exterior.coords)[:4]
    e1, e2 = c[1] - c[0], c[3] - c[0]
    u, v = (e1, e2) if np.linalg.norm(e1) <= np.linalg.norm(e2) else (e2, e1)   # u across the bay, v along it
    slot = _poly([c[0] - u / 2, c[0] + 1.5 * u, c[0] + 1.5 * u + v, c[0] - u / 2 + v]).intersection(shelter)
    if slot.is_empty or slot.area < 1e-6:
        return None
    G = world.goal_in_polygon(slot)
    ax = math.atan2(v[1], v[0])
    for k in range(world.K):
        if abs((world.theta(k) - ax + math.pi / 2) % math.pi - math.pi / 2) > math.radians(20):
            G[k] = False
    return G


def _back_out(planner, r_in, r_out, starts, exit_goal, cs, state, cfg, n_left):
    """With reversing allowed every move can be undone, so a parked car can always back out along its way in.
    It gets away if the exit can be reached from where it came in, with the other cars where they are. The
    search from the parked pose can miss this (it prunes poses on a grid), so it is checked this way too."""
    cache = state.setdefault("back_out", {})
    key = (tuple(starts), id(cs))
    if key not in cache:
        cache[key] = _search(planner, starts, exit_goal, cs, state, cfg, n_left)
    r_back = cache[key]
    if not r_back["found"]:
        # a search that ran out of time proves nothing either way
        if r_back["reason"] == "search exhausted":
            return dict(r_out, reason="search exhausted")
        return dict(r_out, reason="no path: no room to turn round and drive out forwards, even backing out the way it came in")
    return dict(r_back, length=r_in["length"] + r_back["length"], reversals=r_in["reversals"] + r_back["reversals"] + 1,
                via="back along its way in")


def _route_bay(world, planner, a, starts, exit_goal, sid, bay, cs, state, cfg, n_left):
    """Hybrid A* into one bay from access a and back out to the exit. Returns (r_in, r_out, note)."""
    reverse = planner.reverse
    goal = world.goal_in_polygon(bay)
    r_in = _search(planner, starts, goal, cs, state, cfg, n_left)
    why = _why_not(world, bay, starts) if r_in["reason"].startswith("no path") else ""
    moved = ""
    space = world.sub.spaces.get(sid)
    if r_in["reason"].startswith("no path") and space is not None and space.polygon is not None:
        # The grader's bay grid need not match the design's columns: the car may park straight near its
        # bay instead, shifted up to half a bay either way (each bay is still tried on its own, as above).
        slot = _slot_goal(world, bay, _clean(space.polygon))
        if slot is not None and slot.any():
            r2 = _search(planner, starts, slot, cs, state, cfg, n_left)
            if r2["found"]:
                r_in, moved = r2, " (parked off the bay grid)"
        if not r_in["found"] and not why:
            anywhere = _search(planner, starts, world.goal_in_polygon(_clean(space.polygon)), cs, state, cfg, n_left)
            if anywhere["found"]:
                r_in = dict(r_in, reason="no path")
                why = f"a car gets into {sid} but cannot turn into this bay"
    r_out = {"found": False, "reason": "not tried"}
    if r_in["found"]:
        r_out = _search(planner, [r_in["final"]], exit_goal, cs, state, cfg, n_left)
        if not r_out["found"] and reverse:
            r_out = _back_out(planner, r_in, r_out, starts, exit_goal, cs, state, cfg, n_left)
        state["routes"].append((r_in, r_out))
    note = moved + (f" ({why})" if why and not r_in["found"] else "")
    return r_in, r_out, note


def _relaxed_reason(world, s, cap):
    """Which relaxation lets a relaxed car reach the cars of space s that the planner did not: the garage doors
    the plans draw, the margin past the grader's norms, or neither (the search is simply not a proof)."""
    if world.space_capacity(s["poly"], world.relaxed(plan_doors=False)) < cap:
        return "a relaxed car gets in only through the doors the plans draw where the 3D walls are solid"
    cfg = world.cfg
    if world.space_capacity(s["poly"], world.relaxed(strict=True)) < cap:
        return (f"reached only past the grader's norms (a step over {float(cfg.get('max_step', 0.15)):.2f} m, a slope "
                f"over {100 * float(cfg.get('max_slope', 0.15)):.0f}% or less than {float(cfg.get('clear_height', 2.2)):.1f} m"
                f" clear height), within {float(cfg.get('relax_max_step', 0.20)):.2f} m, "
                f"{100 * float(cfg.get('relax_max_slope', 0.25)):.0f}% and {float(cfg.get('relax_clear_height', 2.0)):.1f} m")
    return "a relaxed car reaches it"


def check_parking(world: World, cfg, state):
    src = cfg.get("source", "regulations B")
    car = world.car
    spaces, need = _spaces(world, cfg)
    state["spaces"] = spaces
    notes = _space_notes(spaces)
    tail = ("; " + "; ".join(notes) if notes else "") + ("; " + "; ".join(world.notes) if world.notes else "")
    if not any(s["poly"] is not None for s in spaces):
        return _nv(PARKING, "no garage or carport drawn" + tail, src, weight=2.0)
    if not world.access:
        return _nv(PARKING, "no drive access in the site", src, weight=2.0)
    reverse = bool(cfg.get("reverse", False))
    planner = Planner(world, reverse, cfg)
    others_parked = bool(cfg.get("others_parked", False))
    real = [(s["id"], no, bay) for s in spaces for no, bay in s["bays"] if bay is not None and not bay.is_empty]
    n_left = 2 * len(world.access) * max(1, len(real))
    lines, ok, score = [], {}, {}
    for a in world.access:
        starts, exit_goal = _starts_and_exit(world, a)
        for sid, bay_no, bay in real:
            extra = [car.polygon(*_bay_pose(world, b)) for _, _, b in real if b is not bay] if others_parked else []
            cs = world.cspace(extra)
            r_in, r_out, note = _route_bay(world, planner, a, starts, exit_goal, sid, bay, cs, state, cfg, n_left)
            n_left -= 2
            key = (sid, bay_no)
            ok[key] = ok.get(key, True) and bool(r_in["found"] and r_out["found"])
            score[key] = min(score.get(key, 1.0), 0.5 * r_in["found"] + 0.5 * r_out["found"])
            lines.append(f"{a['id']}->{sid} bay {bay_no}: in {_fmt_res(r_in)}{note}; out {_fmt_res(r_out)}")

    # how many cars each space can hold at most (proof), against the bays the planner confirmed
    reach = world.relaxed()
    proven, unproven = [], []
    n_ok = possible = 0
    for s in spaces:
        n_s = sum(1 for (sid, _), v in ok.items() if sid == s["id"] and v)
        n_ok += n_s
        if s["poly"] is None:
            possible += s["want"] if s["declared"] is not None else need
            if s["want"] > 0:
                unproven.append(f"{s['id']} is not drawn")
            continue
        if s.get("solid") and n_s < s["want"]:
            possible += s["want"]
            unproven.append(f"{s['id']} is drawn inside the closed solid {s['solid']}: the 3D model does not hollow it out")
            continue
        cap = min(s["want"], s["bound"], world.space_capacity(s["poly"], reach))
        cap = max(cap, n_s)
        possible += cap
        if cap < s["want"]:
            if s["bound"] < s["want"]:
                a_, b_ = sorted(_mrr_sides(s["poly"]))
                proven.append(f"{s['id']} ({a_:.2f} x {b_:.2f} m, {s['poly'].area:.1f} m2) holds at most {s['bound']} of "
                              f"its {s['want']} cars at any angle")
            else:
                bay = s["bays"][0][1] if s["bays"] else s["poly"]
                why = _why_not(world, bay, _starts_and_exit(world, world.access[0])[0]) or "blocked"
                proven.append(f"{s['id']}: a relaxed car (no turning circle, step {float(cfg.get('relax_max_step', 0.20)):.2f}"
                              f" m, slope {100 * float(cfg.get('relax_max_slope', 0.25)):.0f}%, clear height "
                              f"{float(cfg.get('relax_clear_height', 2.0)):.1f} m) parks at most {cap} of its {s['want']} "
                              f"cars: {why}")
        if n_s < cap:
            short = cap - n_s
            if len(s["bays"]) < cap:
                unproven.append(f"{s['id']}: {short} car(s) without a standard stall, but the space is large enough")
            else:
                unproven.append(f"{s['id']}: {short} bay(s) not reached; {_relaxed_reason(world, s, cap)}")

    detail = (f"car {car.length}x{car.width} m, turning circle {car.turning_circle} m (rear axle R {car.R:.2f} m from the "
              f"turning circle and an assumed {car.wheelbase:.2f} m wheelbase), "
              f"{'reversing allowed' if reverse else 'forward only'}" + ("; others parked" if others_parked else "")
              + ": " + "; ".join(lines) + tail)
    lens = [r["length"] for r, _ in state["routes"]]
    best = sorted(score.values(), reverse=True)[:need]
    sc = float(np.mean(best + [0.0] * (need - len(best)))) if need else 1.0
    sc *= 0.9 if getattr(world, "tight_bays", None) else 1.0
    value = float(np.mean(lens)) if lens else None
    head = f"{need} car(s) needed over all garage and carport spaces, {n_ok} reached and driven out"
    if n_ok >= need:
        return Check(PARKING, GROUP, sc, head + "; " + detail, passed=True, value=value, weight=2.0, source=src)
    if possible >= need:
        return _nv(PARKING, f"{head}; {NOT_PROOF} ({'; '.join(unproven)}); " + detail, src, score=sc, value=value,
                   weight=2.0)
    if not proven:
        proven.append(f"the garage and carport spaces drawn hold at most {possible} cars at any angle")
    return Check(PARKING, GROUP, min(sc, 0.99), f"{head}, at most {possible} can be: " + "; ".join(proven)
                 + "; " + detail, passed=False, value=value, weight=2.0, source=src)


def _bay_pose(world: World, bay):
    """A car centred in its bay, along the bay's long axis (for 'the other car parked')."""
    car = world.car
    c = np.asarray(bay.minimum_rotated_rectangle.exterior.coords)[:4]
    e = max((c[1] - c[0], c[2] - c[1]), key=np.linalg.norm)
    th = math.atan2(e[1], e[0])
    m = np.asarray(bay.centroid.coords[0])
    a = car.length / 2 - car.rear
    return float(m[0] - a * math.cos(th)), float(m[1] - a * math.sin(th)), th


def _relaxed_stop(world: World, targets, within, covered, reach):
    """Whether a relaxed car (World.relaxed) can stop with its door within `within` of the entrance targets (and
    the door point under cover): the middle of the car, a reachable centre, stands half a width and 0.3 m from
    the door point (as in _stop_goal)."""
    from scipy import ndimage
    from scipy.spatial import cKDTree

    r = world.res
    d, _ = cKDTree(targets).query(np.column_stack([world.X.ravel(), world.Y.ravel()]), distance_upper_bound=within + r)
    A = np.isfinite(d).reshape(world.X.shape)
    if covered:
        A &= world.covered(A)
    if not A.any():
        return False
    dA = ndimage.distance_transform_edt(~A) * r
    return bool((reach & (dA <= world.car.width / 2 + 0.3 + 2 * r)).any())


def check_arrival(world: World, cfg, state):
    arr = cfg.get("arrival")
    if not arr:
        return None
    src = arr.get("source", "brief")
    targets, how = _entrance_targets(world, arr)
    if len(targets) == 0:
        return _nv(ARRIVAL, how or "no entrance to stop at", src)
    if not world.access:
        return _nv(ARRIVAL, "no drive access in the site", src)
    reverse = bool(arr.get("reverse", cfg.get("reverse", False)))
    planner = Planner(world, reverse, cfg)
    cs = world.cspace()
    a = world.access[0]
    starts, _ = _starts_and_exit(world, a)
    within = float(arr.get("within_m", 3.0))
    stop = _search(planner, starts, _stop_goal(world, targets, within, covered=True), cs, state, cfg, 3)
    covered = True
    if not stop["found"] and stop["reason"] != "search exhausted":
        r2 = _search(planner, starts, _stop_goal(world, targets, within, covered=False), cs, state, cfg, 2)
        if r2["found"]:
            stop, covered = r2, False
    spaces = state.get("spaces")
    if spaces is None:
        spaces, _ = _spaces(world, cfg)
    drawn = [s for s in spaces if s["poly"] is not None and s["want"] > 0]
    garage = np.zeros((world.K, world.ny, world.nx), dtype=bool)
    for s in drawn:
        for _, bay in (s["bays"] or [(0, s["poly"])]):
            if bay is not None and not bay.is_empty:
                garage |= world.goal_in_polygon(bay)
    on = {"found": False, "reason": "not tried"}
    if stop["found"] and garage.any():
        on = _search(planner, [stop["final"]], garage, cs, state, cfg, 1)
    score = (0.5 if stop["found"] and covered else 0.25 if stop["found"] else 0.0) + (0.5 if on["found"] else 0.0)
    detail = (f"{'forward only' if not reverse else 'reversing allowed'}; stop within {within} m of the entrance"
              f" ({how}): {_fmt_res(stop)}" + (f", {'under cover' if covered else 'NOT under cover'}" if stop["found"] else "")
              + f"; then to the garage: {_fmt_res(on) if drawn else 'no garage or carport drawn'}")
    if stop["found"] and covered and on["found"]:
        return Check(ARRIVAL, GROUP, 1.0, detail, passed=True, source=src)
    # what a relaxed car (no turning circle, relaxed limits) cannot do is proven; the rest is not verified
    reach = world.relaxed()
    proven = []
    if not _relaxed_stop(world, targets, within, False, reach):
        proven.append(f"no stop within {within} m of the entrance can be reached even by a relaxed car")
    elif not _relaxed_stop(world, targets, within, True, reach):
        proven.append(f"no covered stop within {within} m of the entrance can be reached even by a relaxed car")
    parked = any(r_in.get("found") for r_in, _ in state["routes"])
    if (drawn and not on["found"] and not parked and not any(s.get("solid") for s in drawn)
            and max(world.space_capacity(s["poly"], reach) for s in drawn) == 0):
        why = _why_not(world, drawn[0]["poly"], starts)
        proven.append("the garage cannot be reached even by a relaxed car" + (f" ({why})" if why else ""))
    if proven:
        return Check(ARRIVAL, GROUP, min(score, 0.99), "; ".join(proven) + "; " + detail, passed=False, source=src)
    if not drawn:
        return _nv(ARRIVAL, "no garage or carport drawn to drive on to; " + detail, src, score=score)
    return _nv(ARRIVAL, f"{NOT_PROOF} (a relaxed car can stop under cover and reach the garage); " + detail, src,
               score=score)


def report_routes(world: World, cfg, state):
    car, r = world.car, world.res
    swept = np.zeros(world.occ.shape, dtype=bool)
    for r_in, r_out in state["routes"]:
        for res in (r_in, r_out):
            if not res.get("found"):
                continue
            for (x, y, k) in res["poses"]:
                K, M = world.kernel((world.theta(k),), 0.0)
                j, i = world.cell(x, y)
                j, i = int(j), int(i)
                j0, j1, i0, i1 = j - M, j + M + 1, i - M, i + M + 1
                if j0 < 0 or i0 < 0 or j1 > world.ny or i1 > world.nx:
                    continue
                swept[j0:j1, i0:i1] |= K
    paved = 0.0
    try:
        import shapely

        polys = []
        for e in world.sub.elements.values():
            if e.type != "site" or not len(e.mesh.faces):
                continue
            up = e.mesh.face_normals[:, 2] > 0.5
            t = e.mesh.triangles[up][:, :, :2]
            if len(t):
                polys.append(shapely.union_all(shapely.polygons(np.concatenate([t, t[:, :1]], axis=1))))
        paved = float(shapely.union_all(polys).area) if polys else 0.0
    except Exception:
        pass
    lens = [r_in["length"] for r_in, _ in state["routes"] if r_in.get("found")]
    L = min(lens) if lens else float("nan")
    return Check("route length and paved area (report only)", GROUP, 1.0,
                 f"shortest access-to-parking route {L:.0f} m; area swept by the car on the routes found "
                 f"{swept.sum() * r * r:.0f} m2; paved site works in the model {paved:.0f} m2 (scored by the rules module)",
                 weight=0.0, value=L if math.isfinite(L) else None, source=cfg.get("source", "regulations B"))
