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
"""
from __future__ import annotations

import heapq
import math
import time

import numpy as np

from .model import Check, RayScene, clamp01

GROUP = "vehicle"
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


class Car:
    """The design car. The reference point is the centre of the rear axle.

    Minimum radius of the rear-axle centre: R = kerb-to-kerb turning circle / 2 - width / 2. The exact
    value is sqrt(R_kerb^2 - wheelbase^2) - track / 2, a little smaller (about 4.2 m instead of 5.05 m for
    the meadow car with a 3.1 m wheelbase), so this approximation errs on the safe side. The body sweep is
    checked separately with the full rectangle. The rear overhang is spec rear_overhang x length (0.22:
    a saloon's rear axle sits about 1.1-1.2 m from the rear bumper)."""

    def __init__(self, c: dict):
        self.length = float(c["length"])
        self.width = float(c["width"])
        self.turning_circle = float(c["turning_circle"])
        self.rear = float(c.get("rear_overhang", 0.22)) * self.length
        self.margin = float(c.get("margin", 0.10))
        self.R = self.turning_circle / 2 - self.width / 2

    def rect(self, margin=0.0):
        """Footprint in the car frame (x forward from the rear axle, y left): x0, y0, x1, y1."""
        m = margin
        return (-self.rear - m, -self.width / 2 - m, self.length - self.rear + m, self.width / 2 + m)

    def polygon(self, x, y, th, margin=0.0):
        from shapely import affinity
        from shapely.geometry import box

        return affinity.translate(affinity.rotate(box(*self.rect(margin)), th, origin=(0, 0), use_radians=True), x, y)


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

        # ---- surface: terrain, or the top of slabs and site works
        zt = np.asarray(site.ground_z(X, Y), dtype=float)
        if self.street is not None:
            zt = np.where(np.isnan(zt) & _vec_contains(self.street, X, Y), float(site.street.get("crown_z", 0.0)), zt)
        self.z = zt.copy()
        self.why = np.zeros(zt.shape, dtype=np.int8)
        self.built = np.zeros(zt.shape, dtype=bool)       # surface from the model, not the terrain
        self.near = np.zeros(zt.shape, dtype=bool)        # within 0.3 m of an element's plan box
        self._rs = None
        blocked = ~inside | np.isnan(zt)
        self.why[blocked] = WHY_OUTSIDE
        blocked |= self._element_obstacles(zt)
        site_blk = np.zeros_like(blocked)

        # ---- site obstacles
        for w in getattr(site, "water", []) or []:
            site_blk |= _vec_contains(_poly(w["polygon"]), X, Y)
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
        els = [e for e in sub.elements.values() if e.type != "door" and len(e.mesh.faces)]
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
            rs = RayScene(sub, with_terrain=False, exclude={"door"})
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
            low = du + 0.05 < clear
            # a column or wall standing on the slab: the ray down may meet the slab's top rather than the
            # element's coincident bottom face, but the ray up then leaves through the element's top
            inside |= np.isfinite(du) & (nzu > 0.1) & wt[np.where(elu >= 0, elu, len(wt) - 1)]
            # a deck or fill higher than the first ray's start (1.5 m up): its top, where a car fits on it
            bad = np.nonzero(inside | obstacle | low)[0]
            if len(bad):
                zb = self._built_top(rs, types, wt, o[bad, :2], g[bad], clear)
                ok = np.isfinite(zb)
                k = bad[ok]
                zs[k] = zb[ok]
                inside[k] = obstacle[k] = low[k] = False
                surface[k] = True
            self.built[jj, ii] = surface
            blocked[jj, ii] = inside | obstacle | low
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

    def _steep(self, z):
        """Cells on ground steeper than max_slope over a 2 m baseline, or beside a step higher than max_step.
        The slope is measured on continuous ground only: a baseline that crosses a step uses its clean half
        (one-sided), so the 1 m beside a deck edge or a kerb is not taken for a slope."""
        r = self.res
        b = max(1, int(round(1.0 / r)))
        lim = float(self.cfg.get("max_step", 0.15))

        def grad(zz):
            """d z / d (axis 1) per cell, from clean baselines; zz is (rows, cols)."""
            n = zz.shape[1]
            d = np.diff(zz, axis=1)
            stepped = ~(np.abs(d) <= lim)                    # a step or a gap (nan) between cells i and i+1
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
        steep = np.hypot(gx, gy) > float(self.cfg.get("max_slope", 0.15))
        dx = np.abs(np.diff(z, axis=1)) > lim
        dy = np.abs(np.diff(z, axis=0)) > lim
        steep[:, :-1] |= dx
        steep[:, 1:] |= dx
        steep[:-1, :] |= dy
        steep[1:, :] |= dy
        return steep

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
def _bays(world: World, cfg: dict):
    """Car spaces: each garage or carport polygon split into its declared number of side-by-side bays."""
    from shapely import affinity
    from shapely.geometry import box

    from .program import Item, pack

    car = world.car
    full = (float(cfg.get("gap", 0.6)), float(cfg.get("side", 0.5)), float(cfg.get("end", 1.0)))
    # The code asks only that the car is kept on the lot; the generous clearances above are the brief's
    # (doors open, unloading). A standard stall (about 2.5 x 5.0 m for a 4.7 x 1.8 m car) is the fallback.
    tight = (float(cfg.get("min_gap", 0.7)), float(cfg.get("min_side", 0.35)), float(cfg.get("min_end", 0.3)))
    out, notes = [], []
    world.tight_bays = []
    for sid, sp in world.sub.spaces.items():
        if sp.type not in (cfg.get("types") or ["garage", "carport"]):
            continue
        if sp.polygon is None:
            notes.append(f"{sid} not drawn")
            continue
        try:
            n = int(round(float(sp.meta.get("cars") or cfg.get("cars", 1))))
        except (TypeError, ValueError):
            n = int(cfg.get("cars", 1))
        n = max(1, n)
        placed = None
        for k in range(n, 0, -1):
            for gap, side, end in (full, tight):
                got, pl = pack(sp.polygon, [Item("cars", k * car.width + (k - 1) * gap + 2 * side, car.length + end)])
                if got:
                    placed = (k, pl[0])
                    break
            if placed:
                break
        if placed is None:
            out.append((sid, 0, sp.polygon))
            notes.append(f"{sid}: no car fits")
            continue
        k, row = placed
        if (gap, side, end) == tight:
            world.tight_bays.append(sid)
            notes.append(f"{sid}: standard stalls only, no room to open the doors and unload (brief)")
        c = np.asarray(row.exterior.coords)[:4]
        e1, e2 = c[1] - c[0], c[3] - c[0]
        row_w = k * car.width + (k - 1) * gap + 2 * side
        wide, other = (e1, e2) if abs(np.linalg.norm(e1) - row_w) <= abs(np.linalg.norm(e2) - row_w) else (e2, e1)
        for b in range(k):
            p0, p1 = c[0] + wide * b / k, c[0] + wide * (b + 1) / k
            bay = _poly([p0, p1, p1 + other, p0 + other])
            out.append((sid, b + 1, bay.buffer(0.3, join_style=2).intersection(sp.polygon)))
        if k < n:
            notes.append(f"{sid}: only {k}/{n} bays fit")
            out += [(sid, -(b + 1), None) for b in range(k, n)]
    return out, notes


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


def _entrance_targets(world: World, cfg: dict):
    """Points at the main entrance's exterior doors, or along its exterior edge."""
    from shapely.geometry import LineString
    from shapely.ops import unary_union

    from .model import sample_polylines

    sub = world.sub
    types = cfg.get("types") or ["entrance", "hall"]
    ents = [sp for sp in sub.spaces.values() if sp.type in types and sp.polygon is not None and sp.user != "staff"]
    if not ents:
        return np.zeros((0, 2)), "no entrance space drawn"
    pts, how = [], []
    for sp in ents:
        others = [o.polygon for o in sub.spaces_of(level=sp.level) if o.id != sp.id and o.polygon is not None]
        ring = sp.polygon.boundary
        ext = ring.difference(unary_union(others).buffer(0.7)) if others else ring
        if ext.is_empty:
            continue
        plan = sub.plans.get(sp.level)
        doors = [LineString(pl) for pl in (plan.doors if plan else []) if len(pl) >= 2]
        dpts = []
        for d in doors:
            if d.distance(ext) <= 0.6:
                c = ext.interpolate(ext.project(d.centroid))
                dpts.append((c.x, c.y))
        if dpts:
            pts += dpts
            how.append(f"{sp.id}: {len(dpts)} exterior door marks")
        else:
            lines = [np.asarray(g.coords) for g in getattr(ext, "geoms", [ext]) if len(g.coords) >= 2]
            pts += [tuple(v) for v in sample_polylines(lines, 0.5)]
            how.append(f"{sp.id}: exterior edge (no door drawn)")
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
def run(sub, site, spec) -> list:
    cfg = _section(spec, "vehicle")
    if not cfg or not cfg.get("car"):
        return []
    t0 = time.time()
    try:
        world = World(sub, site, cfg)
    except Exception as exc:
        return [Check("cars reach every parking space and leave", GROUP, 0.0,
                      f"could not build the drive grid: {type(exc).__name__}: {exc}"[:400], source="regulations B")]
    budget = float(cfg.get("time_budget_s", 100.0))
    state = {"t0": t0, "budget": budget, "routes": [], "searches_left": 0}
    out = []
    for fn, name in ((check_parking, "cars reach every parking space and leave"),
                     (check_arrival, "drop-off at the entrance under cover, then on to the garage")):
        try:
            c = fn(world, cfg, state)
            if c is not None:
                out.append(c)
        except Exception as exc:
            out.append(Check(name, GROUP, 0.0, f"check failed to evaluate: {type(exc).__name__}: {exc}"[:400],
                             source=cfg.get("source", "regulations B")))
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
    A search still exhausted after that proves nothing either way (see _inconclusive)."""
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
    """Severity for a vehicle check: a leg the search gave up on (time cap) is neither shown possible nor
    impossible, so a check that falls short only through such legs is 'inconclusive', not a code failure."""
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
            if abs(dz) > lim:
                return (f"its floor is {abs(dz):.2f} m {'above' if dz > 0 else 'below'} the ground around it, "
                        f"more than a car can mount ({lim:.2f} m), and no ramp is drawn")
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
        # a search that ran out of time proves nothing either way (see _inconclusive)
        if r_back["reason"] == "search exhausted":
            return dict(r_out, reason="search exhausted")
        return dict(r_out, reason="no path: no room to turn round and drive out forwards, even backing out the way it came in")
    return dict(r_back, length=r_in["length"] + r_back["length"], reversals=r_in["reversals"] + r_back["reversals"] + 1,
                via="back along its way in")


def check_parking(world: World, cfg, state):
    bays, notes = _bays(world, cfg)
    reverse = bool(cfg.get("reverse", False))
    planner = Planner(world, reverse, cfg)
    if not bays:
        return Check("cars reach every parking space and leave", GROUP, 0.0,
                     "no garage or carport drawn" + ("; " + "; ".join(notes) if notes else ""),
                     source=cfg.get("source", "regulations B"))
    if not world.access:
        return Check("cars reach every parking space and leave", GROUP, 0.0, "no drive access in the site",
                     source=cfg.get("source", "regulations B"))
    others_parked = bool(cfg.get("others_parked", False))
    real = [b for b in bays if b[2] is not None and b[1] > 0]
    pairs = [(a, b) for a in world.access for b in bays]
    scores, lines, legs = [], [], []
    n_left = 2 * len(pairs)
    for a, (sid, bay_no, bay) in pairs:
        label = f"{a['id']}->{sid}" + (f" bay {bay_no}" if bay_no > 0 else "")
        if bay is None or bay_no <= 0:
            scores.append(0.0)
            legs.append({"found": False, "reason": "no room"})
            lines.append(f"{label}: no room for this car")
            n_left -= 2
            continue
        extra = [world.car.polygon(*_bay_pose(world, b[2])) for b in real if b[2] is not bay] if others_parked else []
        cs = world.cspace(extra)
        starts, exit_goal = _starts_and_exit(world, a)
        goal = world.goal_in_polygon(bay)
        r_in = _search(planner, starts, goal, cs, state, cfg, n_left)
        why = _why_not(world, bay, starts) if r_in["reason"].startswith("no path") else ""
        moved = ""
        space = world.sub.spaces.get(sid)
        if r_in["reason"].startswith("no path") and space is not None and space.polygon is not None:
            # The grader's bay grid need not match the design's columns: the car may park straight near its
            # bay instead, shifted up to half a bay either way (each bay is still tried on its own, as above).
            slot = _slot_goal(world, bay, space.polygon)
            if slot is not None and slot.any():
                r2 = _search(planner, starts, slot, cs, state, cfg, n_left)
                if r2["found"]:
                    r_in, moved = r2, " (parked off the bay grid)"
            if not r_in["found"] and not why:
                anywhere = _search(planner, starts, world.goal_in_polygon(space.polygon), cs, state, cfg, n_left)
                if anywhere["found"]:
                    r_in = dict(r_in, reason="no path")
                    why = f"a car gets into {sid} but cannot turn into this bay"
        n_left -= 1
        r_out = {"found": False, "reason": "not tried"}
        if r_in["found"]:
            r_out = _search(planner, [r_in["final"]], exit_goal, cs, state, cfg, n_left)
            if not r_out["found"] and reverse:
                r_out = _back_out(planner, r_in, r_out, starts, exit_goal, cs, state, cfg, n_left)
            state["routes"].append((r_in, r_out))
        legs += [r_in, r_out]
        n_left -= 1
        scores.append(0.5 * r_in["found"] + 0.5 * r_out["found"])
        why = "" if r_in["found"] else why
        lines.append(f"{label}: in {_fmt_res(r_in)}{moved}" + (f" ({why})" if why else "") + f"; out {_fmt_res(r_out)}")
    car = world.car
    detail = (f"car {car.length}x{car.width} m, turning circle {car.turning_circle} m (rear axle R {car.R:.2f} m), "
              f"{'reversing allowed' if reverse else 'forward only'}"
              + ("; others parked" if others_parked else "") + ": " + "; ".join(lines)
              + ("; " + "; ".join(notes) if notes else "") + ("; " + "; ".join(world.notes) if world.notes else ""))
    lens = [r["length"] for r, _ in state["routes"]]
    ok = bool(scores) and min(scores) >= 0.999
    sc = float(np.mean(scores)) * (0.9 if getattr(world, "tight_bays", None) else 1.0)
    return Check("cars reach every parking space and leave", GROUP, sc, detail, passed=ok,
                 value=float(np.mean(lens)) if lens else None, weight=2.0, source=cfg.get("source", "regulations B"),
                 severity=_inconclusive(legs, sc))


def _bay_pose(world: World, bay):
    """A car centred in its bay, along the bay's long axis (for 'the other car parked')."""
    car = world.car
    c = np.asarray(bay.minimum_rotated_rectangle.exterior.coords)[:4]
    e = max((c[1] - c[0], c[2] - c[1]), key=np.linalg.norm)
    th = math.atan2(e[1], e[0])
    m = np.asarray(bay.centroid.coords[0])
    a = car.length / 2 - car.rear
    return float(m[0] - a * math.cos(th)), float(m[1] - a * math.sin(th)), th


def check_arrival(world: World, cfg, state):
    arr = cfg.get("arrival")
    if not arr:
        return None
    name = "drop-off at the entrance under cover, then on to the garage"
    src = arr.get("source", "brief")
    targets, how = _entrance_targets(world, arr)
    if len(targets) == 0:
        return Check(name, GROUP, 0.0, how, source=src)
    reverse = bool(arr.get("reverse", cfg.get("reverse", False)))
    planner = Planner(world, reverse, cfg)
    cs = world.cspace()
    a = world.access[0]
    starts, _ = _starts_and_exit(world, a)
    within = float(arr.get("within_m", 3.0))
    stop = _search(planner, starts, _stop_goal(world, targets, within, covered=True), cs, state, cfg, 3)
    covered = True
    if not stop["found"] and stop["reason"] != "search exhausted":
        stop = _search(planner, starts, _stop_goal(world, targets, within, covered=False), cs, state, cfg, 2)
        covered = False
    if not stop["found"]:
        return Check(name, GROUP, 0.0, f"no stop within {within} m of the entrance ({how}): {stop['reason']}",
                     source=src, severity=_inconclusive([stop], 0.0))
    bays, _ = _bays(world, cfg)
    garage = np.zeros((world.K, world.ny, world.nx), dtype=bool)
    for _, n, bay in bays:
        if bay is not None and n > 0:
            garage |= world.goal_in_polygon(bay)
    on = _search(planner, [stop["final"]], garage, cs, state, cfg, 1) if garage.any() else \
        {"found": False, "reason": "no parking space"}
    score = (0.5 if covered else 0.25) + (0.5 if on["found"] else 0.0)
    detail = (f"{'forward only' if not reverse else 'reversing allowed'}; stop within {within} m of the entrance"
              f" ({how}): {_fmt_res(stop)}, {'under cover' if covered else 'NOT under cover'}; then to the garage: "
              f"{_fmt_res(on)}")
    legs = [on] if covered else [{"found": False, "reason": "not under cover"}, on]
    return Check(name, GROUP, score, detail, source=src, severity=_inconclusive(legs, score))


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
