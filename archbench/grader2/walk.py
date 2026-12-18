"""Walking through the house on its real geometry (grader v2, group "walk").

A 2.5D multi-layer height field, like a game navmesh. Downward multi-hit rays on a grid of about
0.1 m over the building and the site around it find every walkable surface (upward faces of slabs,
stairs, ramps, site works, foundations, flat roofs, and the terrain out of the water) and the clear
height above it. A body is a cylinder `body_height` tall and `body_radius` wide that climbs steps
up to `max_step`. Doors are taken to be open (door elements are ignored); glazing blocks bodies.

    nav = build_navgraph(sub, site, spec)               # cached on the submission (sub._nav)
    nav.space_nodes("S01")                              # nav node indices in a space
    nav.path(a_nodes, b_nodes, avoid_spaces=("S02",))   # (metres, node indices) or (inf, [])
    nav.reachable_spaces()                              # space ids reachable on foot from the site access

Nodes: every walkable surface point with at least `raw_clear_min` above it ("raw" nodes, used for
rooms, doors, drops). "Nav" nodes also have `body_height` above them and `body_radius` of clearance
to obstacles, drops and steps too high to climb (graph distance from the edge of the walkable area).

`run(sub, site, spec)` returns the walk checks; every threshold comes from `spec["walk"]`.
"""
from __future__ import annotations

import math
import re
from types import SimpleNamespace

import numpy as np

from .model import ELEMENT_TYPES, OPEN_TYPES, TERRAIN, Check, RayScene, ramp_score

GROUP = "walk"
TYPES = tuple(ELEMENT_TYPES) + ("terrain",)
T = {t: i for i, t in enumerate(TYPES)}
WALK_TYPES = ("slab", "stair", "ramp", "site", "foundation", "roof", "terrain")
WALK_CODES = np.array([T[t] for t in WALK_TYPES])
GROUND_CODES = np.array([T["terrain"], T["site"]])
SLIVER = 0.20       # a "doorway" narrower than this, jamb to jamb, is a strip under a wall's edge, not a door
DOOR_TOL = 0.005    # a door (or egress opening) this little under the width or height needed passes
HEAD_CODES = np.array([T["wall"], T["glazing"]])
NONE, OUT = -1, -2

DEFAULTS = {
    "cell": 0.10,            # grid spacing (m); coarsened when the area would exceed max_columns
    "margin": 3.0,           # sampled around the building, the spaces and the access points (m)
    "max_columns": 1_600_000,
    "body_height": 1.95,
    "body_radius": 0.30,
    "lenient_height": 1.50,  # "can it be reached at all": stooping under a beam or a stair soffit...
    "lenient_radius": 0.20,  # ...and sidling through an opening of about 0.45 m (at this grid); else not verified
    "max_step": 0.22,
    "lenient_step": 0.05,    # ...or by a step this much higher than max_step, or over a slot up to two cells
                             # wide in the floor (a gap between slabs under a threshold); else not verified
    "lenient_slot_cells": 2,  # the widest slot stepped over, in missing grid cells
    "max_slope_deg": 40.0,   # steepest walkable surface
    "roof_max_slope_deg": 10.0,  # roofs walked on are terraces: flat
    "raw_clear_min": 1.20,   # a floor point counts for rooms, doors and drops with this much above it
    "space_z_tol": 0.40,     # a node belongs to a space within this of its level's elevation
    "open_space_below": 1.20,  # terraces and gardens may lie this far below their level
    "snap_radius": 5.0,      # access point to the nearest walkable ground or site node
    "door_head_max": 2.80,   # a wall above a floor point lower than this is a door head
    "avoid_buffer": 0.25,    # spaces to avoid are widened by this to close gaps along their walls
    "water_reach": 1.0,      # a node is at the water within this horizontal distance of it...
    "water_step": 0.60,      # ...and at most this above its normal level
}


def _cfg(spec) -> dict:
    w = (spec or {}).get("walk") or {}
    cfg = dict(DEFAULTS)
    cfg.update({k: v for k, v in w.items() if k in DEFAULTS and v is not None})
    return cfg


def _section(w: dict, key: str):
    s = w.get(key)
    return s if isinstance(s, dict) else None


def _is_door_glass(e) -> bool:
    """Glass typed `glazing` that belongs to a door leaf (open, like any door)."""
    text = " ".join(str(v) for v in (e.id, e.meta.get("name", ""), e.meta.get("what", ""))).lower()
    return bool(re.search(r"door", text)) or bool(e.meta.get("door"))


_LEAF_RE = re.compile(r"(?<![a-z])(door|gate)")   # "garage door", "FENCE-GATE-STEEL"; not "outdoor"
_GLASS_DOOR_RE = re.compile(r"\bdoors?\b")
FLOOR_TYPES = ("slab", "stair", "site", "foundation", "roof", "ramp")


def _floor_below(e, floors, elevations) -> float:
    """Top of the highest floor under an element (floor elements overlapping it in plan, else level elevations)."""
    b = e.mesh.bounds
    fz = -np.inf
    for f in floors:
        c = f.mesh.bounds
        if c[1, 0] < b[0, 0] - 0.3 or c[0, 0] > b[1, 0] + 0.3 or c[1, 1] < b[0, 1] - 0.3 or c[0, 1] > b[1, 1] + 0.3:
            continue
        if c[1, 2] <= b[0, 2] + 0.05:
            fz = max(fz, float(c[1, 2]))
    if not np.isfinite(fz):
        fz = max((el for el in elevations if el <= b[0, 2] + 0.05), default=-np.inf)
    return fz


def _leaf_reason(e, elevations, max_step, floors=()) -> str:
    """Why an element is an open door or gate leaf (contract: "Door leaves ... are taken to be open"), or "".

    - typed `door`;
    - glazing marked `door`, or called a door with its bottom within 0.3 m of the floor below (window glass in a
      wall named "...door..." is not a leaf);
    - site works, guards, fixtures, other (and thin walls) whose id, name or description says door or gate,
      e.g. a steel gate drawn as site works; the city regulations allow a front gate;
    - glazing with `openable` >= 0.5 from floor level (sill within a step of a level) to at least 1.9 m above it:
      a glazed sliding or French door, whatever it is called.
    """
    if e.type == "door":
        return "door"
    if len(e.mesh.faces) == 0:
        return ""
    b = e.mesh.bounds
    zlo, zhi = float(b[0, 2]), float(b[1, 2])
    text = " ".join(str(v) for v in (e.id, e.meta.get("name", ""), e.meta.get("what", ""))).lower()
    if e.type == "glazing":
        if e.meta.get("door"):
            return "marked door"
        if _GLASS_DOOR_RE.search(text) and zlo - _floor_below(e, floors, elevations) <= 0.3 + 1e-6:
            return "named door"
    elif e.type in ("site", "guard", "fixture", "other", "wall") and (_LEAF_RE.search(text) or e.meta.get("door")):
        v = np.asarray(e.mesh.vertices)[:, :2]
        if len(v) >= 3:   # a leaf is thin: its narrow plan dimension is a gate or door thickness
            c = v - v.mean(axis=0)
            ev = np.linalg.eigh(c.T @ c)[1]
            span = np.ptp(c @ ev, axis=0)
            if float(span.min()) <= 0.30 and zhi - zlo >= 0.8 and zhi - zlo <= 3.5:
                return "named " + ("gate" if "gate" in text else "door")
    if e.type == "glazing":
        try:
            op = float(e.meta.get("openable") or 0.0)
        except (TypeError, ValueError):
            op = 0.0
        if op >= 0.5 and any(zlo <= el + max_step + 1e-6 and zhi >= el + 1.9 for el in elevations):
            return f"openable {op:g} from the floor"
    return ""


def _cast(scene, origins, dirs, multiple=False, chunk=400_000):
    """Hits of rays: (ray, distance, element index, face normal z). First hit only unless multiple."""
    rr, dd, ee, nn = [], [], [], []
    if scene.mesh is None or len(origins) == 0:
        z = np.zeros(0)
        return z.astype(int), z, z.astype(int), z
    for s in range(0, len(origins), chunk):
        o, d = origins[s:s + chunk], dirs[s:s + chunk]
        tri, ray, loc = scene.mesh.ray.intersects_id(o, d, multiple_hits=multiple, return_locations=True)
        if len(tri) == 0:
            continue
        dist = np.einsum("ij,ij->i", loc - o[ray], d[ray] / np.linalg.norm(d[ray], axis=1, keepdims=True))
        rr.append(ray + s)
        dd.append(dist)
        ee.append(scene.owner[tri])
        nn.append(scene.mesh.face_normals[tri][:, 2])
    if not rr:
        z = np.zeros(0)
        return z.astype(int), z, z.astype(int), z
    return np.concatenate(rr), np.concatenate(dd), np.concatenate(ee), np.concatenate(nn)


def _first_dist(scene, origins, dirs, maxd=np.inf):
    """Distance to the first hit per ray (inf if none or beyond maxd)."""
    out = np.full(len(origins), np.inf)
    ray, dist, _, _ = _cast(scene, origins, dirs)
    ok = dist >= -1e-9
    out[ray[ok]] = np.maximum(dist[ok], 0.0)
    out[out > maxd] = np.inf
    return out


def _water(site):
    from shapely.geometry import Polygon

    out = []
    for w in (getattr(site, "water", None) or []):
        try:
            out.append((Polygon(w["polygon"]), w))
        except Exception:
            pass
    return out


def _space_label(sub, sid) -> str:
    sp = sub.spaces.get(sid)
    return f"{sid} {sp.name}".strip() if sp is not None else str(sid)


# ===================================================================== navigation graph
class NavGraph:
    """The walkable height field of a submission as a graph (see module docstring)."""

    COVER_DEPTH = 0.3   # the ground over a walkable built top this close under it is not stood on: the top is (a
                        # paving or slab set a little into the ground)

    def __init__(self, sub, site, spec):
        self.sub, self.site, self.cfg = sub, site, _cfg(spec)
        self.notes: list[str] = []
        self._cache: dict = {}
        self._build_scene()
        self._build_grid()
        self._build_nodes()
        self._build_edges()
        self._build_clearance()
        self._build_spaces()
        self._build_doors_outside()
        self._build_reach()

    # ------------------------------------------------------------ scene and grid
    def _build_scene(self):
        keep = {}
        self.door_glass = []      # leaves other than typed doors that are taken as open, with the reason
        self.leaves = {}          # every open leaf: id -> reason
        elev = [float(self.sub.elevation(l)) for l in self.sub.level_order]
        elev = [v for v in elev if np.isfinite(v)]
        floors = [f for f in self.sub.elements.values() if f.type in FLOOR_TYPES and len(f.mesh.faces)]
        for k, e in self.sub.elements.items():
            why = _leaf_reason(e, elev, float(self.cfg["max_step"]), floors)
            if why:
                self.leaves[k] = why
                if e.type != "door":
                    self.door_glass.append(k)
                continue
            keep[k] = e
        if self.door_glass:
            self.notes.append("taken as open door or gate leaves: "
                              + ", ".join(f"{k} ({self.leaves[k]})" for k in self.door_glass[:5]))
        self.elements = keep
        self.scene = RayScene(SimpleNamespace(elements=keep, site=self.site), with_terrain=self.site is not None)
        if self.scene.mesh is None:
            raise ValueError("nothing to walk on: no elements and no terrain")
        # the built elements alone: the terrain is not modelled by the design (contract: "Leave out the terrain"),
        # so it is cut away wherever the design builds below it; sideways probes and headroom rays ignore it
        self.scene_b = RayScene(SimpleNamespace(elements=keep, site=None), with_terrain=False) \
            if self.site is not None else self.scene
        if self.scene_b.mesh is None:
            self.scene_b = self.scene
        n = len(self.scene.ids)
        self.el_code = np.array([T.get(self.scene.types[i], T["other"]) for i in range(n)] or [0], dtype=np.int16)
        self.el_wt = np.array([bool(keep[i].mesh.is_watertight) for i in self.scene.ids] or [False])
        self.el_index = {eid: i for i, eid in enumerate(self.scene.ids)}

    def code_of(self, el):
        el = np.asarray(el)
        return np.where(el == TERRAIN, T["terrain"], self.el_code[np.clip(el, 0, None)])

    def wt_of(self, el):
        el = np.asarray(el)
        return np.where(el == TERRAIN, False, self.el_wt[np.clip(el, 0, None)])

    def _build_grid(self):
        cfg, sub, site = self.cfg, self.sub, self.site
        boxes = [e.mesh.bounds[:, :2] for e in self.elements.values() if len(e.mesh.faces)]
        for s in sub.spaces.values():
            if s.polygon is not None and not s.polygon.is_empty:
                boxes.append(np.array(s.polygon.bounds, dtype=float).reshape(2, 2))
        for a in (getattr(site, "access", None) or []):
            p = np.asarray(a.get("point", [np.nan, np.nan])[:2], dtype=float)
            if np.all(np.isfinite(p)):
                boxes.append(np.vstack([p, p]))
        if not boxes:
            raise ValueError("no elements, spaces or access points to sample")
        allp = np.vstack(boxes)
        lo, hi = allp.min(axis=0) - cfg["margin"], allp.max(axis=0) + cfg["margin"]
        sa = getattr(site, "survey_area", None)
        if sa is not None:  # stray geometry far away must not blow up the grid
            b = np.array(sa.bounds, dtype=float)
            lo = np.maximum(lo, b[:2] - 15.0)
            hi = np.minimum(hi, b[2:] + 15.0)
        if np.any(hi <= lo):
            raise ValueError("the building lies outside the survey area")
        area = float(np.prod(hi - lo))
        h = max(float(cfg["cell"]), math.sqrt(area / float(cfg["max_columns"])))
        if h > cfg["cell"] + 1e-9:
            self.notes.append(f"grid coarsened to {h:.3f} m for {area:.0f} m2")
        self.h = h
        self.nx, self.ny = int(math.ceil((hi[0] - lo[0]) / h)), int(math.ceil((hi[1] - lo[1]) / h))
        self.x0, self.y0 = float(lo[0]), float(lo[1])

    def cell_xy(self, ix, iy):
        return self.x0 + (np.asarray(ix) + 0.5) * self.h, self.y0 + (np.asarray(iy) + 0.5) * self.h

    # ------------------------------------------------------------ columns -> nodes
    def _build_nodes(self):
        cfg, nx, ny = self.cfg, self.nx, self.ny
        iy, ix = np.divmod(np.arange(nx * ny), nx)
        xs, ys = self.cell_xy(ix, iy)
        ztop = float(self.scene.mesh.bounds[1, 2]) + 1.0
        o = np.column_stack([xs, ys, np.full(len(xs), ztop)])
        d = np.tile([0.0, 0.0, -1.0], (len(xs), 1))
        # walkable elements, the other elements and the terrain cast apart: in one scene a multi-hit ray returns only
        # one of two coplanar faces, so a floor flush with the ground, a fixture or a wall's foot lost its top at
        # random (6pWwMbB: a terrace flush with the terrain; UoGSL6j: a threshold fixture flush with the slab)
        view = SimpleNamespace(elements=self.elements, site=None)
        scenes = [RayScene(view, with_terrain=False, types=WALK_TYPES), RayScene(view, with_terrain=False,
                                                                                 exclude=WALK_TYPES)]
        if self.site is not None:
            scenes.append(RayScene(SimpleNamespace(elements={}, site=self.site), with_terrain=True))
        parts = []
        for k, sc in enumerate(scenes):
            if sc.mesh is None:
                continue
            r, dd, e, nz = _cast(sc, o, d, multiple=k < 2)
            if k < 2:
                e = np.array([self.el_index[i] for i in sc.ids], dtype=int)[e]
            parts.append((r, dd, e, nz))
        hc, dist, he, hnz = (np.concatenate([p[j] for p in parts]) for j in range(4))
        hz = ztop - dist
        # coplanar faces in the order a ray going down meets them: the terrain, then the underside of what rests on
        # a face, then a walkable top before any other top (0.1 mm counts as coplanar)
        rank = np.where(he == TERRAIN, 3, np.where(hnz < 0, 2, np.isin(self.code_of(he), WALK_CODES).astype(int)))
        order = np.lexsort((-(hz + 1e-4 * rank), hc))
        hc, hz, he, hnz = hc[order], hz[order], he[order], hnz[order]
        if len(hc) > 1:  # the same face reported twice
            dup = (hc[1:] == hc[:-1]) & (he[1:] == he[:-1]) & (np.abs(hz[1:] - hz[:-1]) < 2e-4) \
                & (np.sign(hnz[1:]) == np.sign(hnz[:-1]))
            k = np.r_[True, ~dup]
            hc, hz, he, hnz = hc[k], hz[k], he[k], hnz[k]
        code = self.code_of(he)
        wt = self.wt_of(he)
        n = len(hc)
        self.hit_any_elem = np.zeros(nx * ny, dtype=bool)
        self.hit_any_elem[hc[code != T["terrain"]]] = True
        # built hits per column, ascending z, to ask "is this column inside an element at height z?"
        self._hits = (hc[code != T["terrain"]], hz[code != T["terrain"]], hnz[code != T["terrain"]])

        # floor-like surfaces for drops: upward faces of walkable types, and the terrain (water bed too)
        fl = np.isin(code, WALK_CODES) & ((hnz > 0.5) | (~wt & (np.abs(hnz) > 0.5)))
        self.zmin = float(hz.min()) - 1.0 if n else -1.0
        self.KZ = (float(hz.max()) - self.zmin + 10.0) if n else 10.0
        fo = np.lexsort((hz[fl], hc[fl]))
        self.f_col, self.f_z = hc[fl][fo], hz[fl][fo]
        self.f_key = self.f_col * self.KZ + (self.f_z - self.zmin)

        idx = np.arange(n)
        nonterr = code != T["terrain"]
        P = np.maximum.accumulate(np.where(nonterr, idx, -1)) if n else idx
        prev = np.r_[-1, P[:-1]] if n else idx
        prev_ok = prev >= 0
        prev_ok[prev_ok] &= hc[prev[prev_ok]] == hc[prev_ok]
        Q = np.minimum.accumulate(np.where(nonterr, idx, n)[::-1])[::-1] if n else idx
        nxt = np.r_[Q[1:], n] if n else idx
        nxt_ok = nxt < n
        nxt_ok[nxt_ok] &= hc[nxt[nxt_ok]] == hc[nxt_ok]

        # terrain directly over a surface (the hit just above it in its column): how deep it is buried
        up = np.r_[-1, idx[:-1]] if n else idx
        up_ok = (up >= 0)
        up_ok[up_ok] &= hc[up[up_ok]] == hc[up_ok]
        upi = np.where(up_ok, up, 0)
        terr_over = np.where(up_ok & (code[upi] == T["terrain"]), hz[upi] - hz, 0.0)

        pv = np.where(prev_ok, prev, 0)
        clear = np.where(prev_ok, hz[pv] - hz, np.inf)
        inside = prev_ok & (hnz[pv] > 0.2) & wt[pv]          # under an upward face of a closed solid: inside it
        clear[inside] = 0.0
        ceil_code = np.where(prev_ok, code[pv], -1)

        cos_w = math.cos(math.radians(cfg["max_slope_deg"]))
        cos_r = math.cos(math.radians(cfg["roof_max_slope_deg"]))
        nzu = np.where(wt, hnz, np.abs(hnz))                  # open meshes: orientation unknown
        cand = np.isin(code, WALK_CODES) & (nzu >= cos_w)
        cand &= ~((code == T["roof"]) & (nzu < cos_r))
        ter = cand & (code == T["terrain"])
        if ter.any():
            ti = np.nonzero(ter)[0]
            tx, ty = self.cell_xy(hc[ti] % nx, hc[ti] // nx)
            wet = np.zeros(len(ti), dtype=bool)
            import shapely
            for poly, _ in _water(self.site):
                wet |= shapely.contains_xy(poly, tx, ty)
            lot = getattr(self.site, "lot", None)
            if lot is not None:   # a city lot: the ground of the lot and the street, not the neighbours' gardens
                allowed = lot.buffer(0.3)
                street = getattr(self.site, "street", None) or {}
                if street.get("polygon"):
                    from shapely.geometry import Polygon
                    allowed = allowed.union(Polygon(street["polygon"]).buffer(0.3))
                wet |= ~shapely.contains_xy(allowed, tx, ty)
            nv = np.where(nxt_ok[ti], nxt[ti], 0)
            # a walkable built surface just below (or flush): stand on that; over anything else the ground stays
            covered = nxt_ok[ti] & (hz[ti] - hz[nv] < self.COVER_DEPTH) & cand[nv]
            cand[ti[wet | covered]] = False
        keep = cand & (clear >= cfg["raw_clear_min"])
        o = np.lexsort((hz[keep], hc[keep]))
        sel = np.nonzero(keep)[0][o]
        self.col = hc[sel]
        self.iy, self.ix = np.divmod(self.col, nx)
        self.x, self.y = self.cell_xy(self.ix, self.iy)
        self.z = hz[sel]
        self.el = he[sel]
        self.code = code[sel]
        self.clear = clear[sel]
        self.terr_over = terr_over[sel]
        self.ceil_code = ceil_code[sel]
        self.N = len(sel)
        self.key = self.col * self.KZ + (self.z - self.zmin)
        if self.N == 0:
            raise ValueError("no walkable surface found")
        bc, bz, bn = self._hits
        o = np.lexsort((bz, bc))
        self.b_col, self.b_z, self.b_nz = bc[o], bz[o], bn[o]
        self.b_key = self.b_col * self.KZ + (self.b_z - self.zmin)
        del self._hits

    def occupied(self, tcol, tz):
        """True where the point (column, height) lies inside or under the top of a built element: the first built
        surface above it faces up (a wall, a column, a counter, a guard seen from inside). Terrain is ignored."""
        tcol = np.asarray(tcol)
        key = tcol * self.KZ + (np.asarray(tz, dtype=float) - self.zmin)
        i = np.searchsorted(self.b_key, key, side="right")
        ic = np.clip(i, 0, max(len(self.b_key) - 1, 0))
        if len(self.b_key) == 0:
            return np.zeros(len(tcol), dtype=bool)
        out = (i < len(self.b_key)) & (self.b_col[ic] == tcol) & (self.b_nz[ic] > 0.2)
        # a wall's top flush with a ceiling's underside: two faces at one height, either may sort first
        j = np.clip(ic + 1, 0, len(self.b_key) - 1)
        out |= (i < len(self.b_key)) & (j > ic) & (self.b_col[j] == tcol) & (self.b_nz[j] > 0.2) \
            & (self.b_key[j] - self.b_key[ic] < 1e-3)
        return out

    def find(self, tcol, tz, tol, valid=None):
        """Index of the node in column tcol within tol of tz (closest), or -1. A step exactly at the limit is within
        it: 1 mm of float error is allowed (0.45 - 0.15 > 0.30 in floating point; rivRWAZ)."""
        tcol = np.asarray(tcol)
        tz = np.asarray(tz, dtype=float)
        valid = np.ones(len(tcol), dtype=bool) if valid is None else valid
        key = np.where(valid, tcol, 0) * self.KZ + (tz - self.zmin)
        i = np.searchsorted(self.key, key)
        best = np.full(len(tcol), -1)
        bestd = np.full(len(tcol), np.inf)
        for c in (i - 1, i):
            cc = np.clip(c, 0, self.N - 1)
            dz = np.abs(self.z[cc] - tz)
            ok = valid & (c >= 0) & (c < self.N) & (self.col[cc] == tcol) & (dz <= tol + 1e-3) & (dz < bestd)
            best[ok], bestd[ok] = cc[ok], dz[ok]
        return best

    def neighbour(self, dx, dy, tol=None, nodes=None):
        nodes = np.arange(self.N) if nodes is None else nodes
        jx, jy = self.ix[nodes] + dx, self.iy[nodes] + dy
        ok = (jx >= 0) & (jx < self.nx) & (jy >= 0) & (jy < self.ny)
        return self.find(jy * self.nx + jx, self.z[nodes], self.cfg["max_step"] if tol is None else tol, ok)

    # ------------------------------------------------------------ edges
    def _build_edges(self):
        cfg = self.cfg
        nb = {}

        def nbr(dx, dy):
            if (dx, dy) not in nb:
                nb[(dx, dy)] = self.neighbour(dx, dy)
            return nb[(dx, dy)]

        us, vs = [], []
        for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
            j = nbr(dx, dy)
            ok = j >= 0
            if dx and dy:
                ok &= (nbr(dx, 0) >= 0) & (nbr(0, dy) >= 0)   # no cutting corners
            us.append(np.nonzero(ok)[0])
            vs.append(j[ok])
        n_std = sum(len(u) for u in us)
        # steps a little higher than max_step, for the lenient body only (straight across, never diagonal)
        hi = float(cfg["max_step"]) + float(cfg.get("lenient_step", 0.0))
        for dx, dy in ((1, 0), (0, 1), (-1, 0), (0, -1)):
            j = self.neighbour(dx, dy, tol=hi)
            ok = (j >= 0) & (nbr(dx, dy) < 0)
            ok &= np.where(ok, self.z[np.maximum(j, 0)] > self.z, False)   # each high step once, from below
            us.append(np.nonzero(ok)[0])
            vs.append(j[ok])
        # a slot up to two cells wide in the floor (a gap between two slabs under a threshold, about 0.3 m at most)
        # is stepped over: lenient body only
        for k in range(2, 2 + int(cfg.get("lenient_slot_cells", 2))):
            for dx, dy in ((1, 0), (0, 1), (-1, 0), (0, -1)):
                j = self.neighbour(k * dx, k * dy)
                ok = j >= 0
                for m in range(1, k):
                    ok &= nbr(m * dx, m * dy) < 0
                zj = self.z[np.maximum(j, 0)]
                ok &= (zj > self.z) | ((zj == self.z) & (dx + dy > 0))     # each slot once
                us.append(np.nonzero(ok)[0])
                vs.append(j[ok])
        eu, ev = np.concatenate(us), np.concatenate(vs)
        is_std = np.arange(len(eu)) < n_std
        # thin obstacles (glass, balustrades) can fall between the columns: probe each edge sideways
        from scipy.ndimage import binary_dilation
        near = binary_dilation(self.hit_any_elem.reshape(self.ny, self.nx), iterations=2).ravel()
        probe = np.nonzero(near[self.col[eu]] | near[self.col[ev]])[0]
        blocked = np.zeros(len(eu), dtype=bool)
        high = np.zeros(len(eu), dtype=bool)      # blocked at body height (1.1 m): a hard obstacle for the body
        if len(probe):
            u, v = eu[probe], ev[probe]
            zb = np.maximum(self.z[u], self.z[v])
            dxy = np.column_stack([self.x[v] - self.x[u], self.y[v] - self.y[u], np.zeros(len(u))])
            L = np.linalg.norm(dxy, axis=1)
            for hh in (0.5, 1.1):
                o = np.column_stack([self.x[u], self.y[u], zb + hh])
                dd = _first_dist(self.scene_b, o, dxy)    # built elements only: terrain is cut away
                hit = dd <= L + 1e-6
                blocked[probe] |= hit
                if hh > 1.0:
                    high[probe] |= hit
        # nodes beside a thin obstacle at body height (glass, a balustrade, a slender post between the columns)
        self.thin_hard = np.zeros(self.N, dtype=bool)
        self.thin_hard[eu[high & is_std]] = True
        self.thin_hard[ev[high & is_std]] = True
        k = ~blocked & is_std
        self.eu, self.ev = eu[k], ev[k]
        self.ew = self._weights(self.eu, self.ev)
        k = ~blocked & ~is_std
        self.eu_hi, self.ev_hi = eu[k], ev[k]
        self.ew_hi = self._weights(self.eu_hi, self.ev_hi)
        self.n_blocked_edges = int((blocked & is_std).sum())

    def _weights(self, u, v):
        dz = self.z[v] - self.z[u]
        dxy = self.h * np.hypot(self.ix[v] - self.ix[u], self.iy[v] - self.iy[u])
        return np.sqrt(dxy ** 2 + dz ** 2)

    def graph(self, mask=None, high_steps=False):
        """Walking graph over `mask`; with high_steps, also the steps up to max_step + lenient_step."""
        from scipy.sparse import csr_matrix

        k = slice(None) if mask is None else (mask[self.eu] & mask[self.ev])
        u, v, w = self.eu[k], self.ev[k], self.ew[k]
        if high_steps and len(self.eu_hi):
            k = slice(None) if mask is None else (mask[self.eu_hi] & mask[self.ev_hi])
            u, v, w = np.r_[u, self.eu_hi[k]], np.r_[v, self.ev_hi[k]], np.r_[w, self.ew_hi[k]]
        return csr_matrix((np.r_[w, w], (np.r_[u, v], np.r_[v, u])), shape=(self.N, self.N))

    def _degree(self, mask):
        k = mask[self.eu] & mask[self.ev]
        return np.bincount(self.eu[k], minlength=self.N) + np.bincount(self.ev[k], minlength=self.N)

    def _dist(self, A, sources, limit=np.inf):
        from scipy.sparse.csgraph import dijkstra

        src = np.unique(np.asarray(sources, dtype=int))
        if len(src) == 0:
            return np.full(self.N, np.inf)
        return dijkstra(A, directed=True, indices=src, min_only=True, limit=limit)

    # ------------------------------------------------------------ clearance and nav nodes
    def _build_clearance(self):
        cfg, h = self.cfg, self.h
        allm = np.ones(self.N, dtype=bool)
        self.A_raw = self.graph()
        lim = 2.0
        braw = np.nonzero(self._degree(allm) < 8)[0]
        d = self._dist(self.A_raw, braw, lim)
        self.clear_raw = np.where(np.isfinite(d), d, lim) + h / 2
        self.navh = self.clear >= cfg["body_height"]
        # the body's width is kept clear of hard obstacles only (walls, columns, glazing, solids at body height),
        # not of steps, drops, low ceilings or low objects: those stop a step across, not a body walking beside them
        self.clear_nav = self._hard_clearance(self.navh, lim)
        self.nav = self.navh & (self.clear_nav >= cfg["body_radius"] - 1e-6)
        self.A_nav = self.graph(self.nav)
        # a lenient body for "can it be reached at all": stooping (1.50 m) and sidling (0.20 m half-width,
        # openings of about 0.45 m at this grid). A space reached only this way is not verified, never failed.
        self.navh_r = self.clear >= cfg["lenient_height"]
        self.clear_nav_r = self._hard_clearance(self.navh_r, lim)
        self.nav_r = self.navh_r & (self.clear_nav_r >= cfg["lenient_radius"] - 1e-6)
        self.A_nav_r = self.graph(self.nav_r, high_steps=True)

    def _hard_clearance(self, mask, lim):
        """Distance along the floor from each node of `mask` to the nearest node beside a hard obstacle: a column
        inside or under a built element at 1.0 or 1.6 m, or a thin element met by the 1.1 m probe. Drops, steps and
        holes in the floor (under a counter top, say) are not obstacles to the body."""
        h = self.h
        b = np.nonzero(mask & (self._degree(mask) < 8))[0]
        hard = self.thin_hard[b].copy()
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == dy == 0:
                    continue
                jx, jy = self.ix[b] + dx, self.iy[b] + dy
                ok = (jx >= 0) & (jx < self.nx) & (jy >= 0) & (jy < self.ny)
                col = np.where(ok, jy * self.nx + jx, 0)
                for hh in (1.0, 1.6):
                    hard |= ok & self.occupied(col, self.z[b] + hh)
        # the column test misses a wall whose top is flush with the ceiling (one face hides the other): probe the
        # neighbour columns sideways at body height too
        rest = np.nonzero(~hard)[0]
        if len(rest):
            th = np.arange(8) * math.pi / 4
            dirs = np.column_stack([np.cos(th), np.sin(th), np.zeros(8)])
            reach = np.where(np.arange(8) % 2 == 1, h * math.sqrt(2), h)
            bb = b[rest]
            for hh in (1.0, 1.6):
                O = np.repeat(np.column_stack([self.x[bb], self.y[bb], self.z[bb] + hh]), 8, axis=0)
                dd = _first_dist(self.scene_b, O, np.tile(dirs, (len(bb), 1))).reshape(len(bb), 8)
                hard[rest] |= (dd <= reach[None, :] + 1e-6).any(axis=1)
        d = self._dist(self.graph(mask), b[hard], lim)
        return np.where(mask, np.where(np.isfinite(d), d, lim) + h / 2, 0.0)

    # ------------------------------------------------------------ spaces
    def _next_elev(self, e):
        el = sorted(self.sub.elevation(l) for l in self.sub.level_order)
        up = [v for v in el if np.isfinite(v) and v > e + 0.5]
        return up[0] if up else e + 4.0

    def space_raw(self, sid, buffer=0.0):
        """Raw node indices inside a space (its polygon, at its level; stairs and ramps between levels)."""
        key = ("raw", sid, buffer)
        if key in self._cache:
            return self._cache[key]
        import shapely

        cfg = self.cfg
        sp = self.sub.spaces.get(sid)
        out = np.zeros(0, dtype=int)
        if sp is not None and sp.polygon is not None and not sp.polygon.is_empty:
            poly = sp.polygon.buffer(buffer) if buffer else sp.polygon
            x0, y0, x1, y1 = poly.bounds
            c = np.nonzero((self.x >= x0) & (self.x <= x1) & (self.y >= y0) & (self.y <= y1))[0]
            c = c[shapely.contains_xy(poly, self.x[c], self.y[c])]
            zc = self.z[c]
            e, tol = self.sub.elevation(sp.level), cfg["space_z_tol"]
            if not np.isfinite(e) and len(zc):
                e = float(np.median(zc))
            if sp.type in ("stair", "ramp"):
                vert = np.isin(self.code[c], [T["stair"], T["ramp"]])
                m = (zc >= e - tol) & (zc <= self._next_elev(e) + tol) & (vert | (np.abs(zc - e) <= tol))
            elif sp.type in OPEN_TYPES:
                m = (zc >= e - cfg["open_space_below"]) & (zc <= e + tol)
            else:
                m = np.abs(zc - e) <= tol
            if not m.any() and len(zc):
                z0 = zc[np.argmin(np.abs(zc - e))]
                if abs(z0 - e) <= 1.5:
                    m = np.abs(zc - z0) <= tol
                    self.notes.append(f"{sid}: floor found at z {z0:.2f}, level says {e:.2f}")
            out = c[m]
        self._cache[key] = out
        return out

    def _build_spaces(self):
        sub = self.sub
        self.space_ids = list(sub.spaces)
        self.sidx = {s: i for i, s in enumerate(self.space_ids)}
        self.space_types = np.array([sub.spaces[s].type for s in self.space_ids] + ["none"])
        lab = np.full(self.N, NONE)
        area = {s: (sub.spaces[s].polygon.area if sub.spaces[s].polygon is not None else 0.0) for s in self.space_ids}
        for sid in sorted(self.space_ids, key=lambda s: -area[s]):  # smaller spaces win overlaps
            lab[self.space_raw(sid)] = self.sidx[sid]
        self.label = lab
        self.interior = (lab >= 0) & ~np.isin(self.space_types[np.where(lab >= 0, lab, -1)], list(OPEN_TYPES))

    # ------------------------------------------------------------ doors and the outside
    def _build_doors_outside(self):
        from scipy.sparse.csgraph import connected_components

        cfg = self.cfg
        self.is_door = np.isin(self.ceil_code, HEAD_CODES) & (self.clear <= cfg["door_head_max"])
        self.ground = np.isin(self.code, GROUND_CODES)
        m = ~self.interior & ~self.is_door
        _, comp = connected_components(self.graph(m), directed=False)
        good = np.unique(comp[m & self.ground])
        self.outdoor = m & np.isin(comp, good)
        lab = np.where(self.label >= 0, self.label, np.where(self.outdoor, OUT, NONE))
        self.label_ext = lab

        door_id = np.full(self.N, -1)
        doors = []
        if self.is_door.any():
            _, dc = connected_components(self.graph(self.is_door), directed=False)
            dn = np.nonzero(self.is_door)[0]
            door_id[dn] = dc[dn]
            # labels next to each door component, and its own space labels
            a = np.r_[self.eu, self.ev]
            b = np.r_[self.ev, self.eu]
            k = (door_id[a] >= 0) & (door_id[b] < 0)
            pairs = np.unique(np.column_stack([door_id[a[k]], lab[b[k]], self.outdoor[b[k]]]), axis=0)
            own = dn[self.label[dn] >= 0]
            pairs2 = np.unique(np.column_stack([door_id[own], self.label[own], np.zeros(len(own), int)]), axis=0)
            allp = np.vstack([pairs, pairs2]) if len(pairs2) else pairs
            labs: dict = {}
            outs: dict = {}
            for c, l, o in allp:
                labs.setdefault(int(c), set()).add(int(l))
                outs[int(c)] = outs.get(int(c), False) or bool(o) or int(l) == OUT
            order = np.argsort(dc[dn])
            sdn, sdc = dn[order], dc[dn][order]
            starts = np.searchsorted(sdc, np.unique(sdc))
            for s, e in zip(starts, np.r_[starts[1:], len(sdc)]):
                c = int(sdc[s])
                nodes = sdn[s:e]
                ls = labs.get(c, set())
                if len(nodes) < 2 or len(ls) < 2:
                    continue
                spaces = sorted(self.space_ids[l] for l in ls if l >= 0)
                interior = [s_ for s_ in spaces if self.sub.spaces[s_].type not in OPEN_TYPES]
                outside = outs.get(c, False) or any(self.sub.spaces[s_].type in OPEN_TYPES for s_ in spaces)
                ctr = nodes[np.argmax(self.clear_raw[nodes])]
                doors.append({"id": len(doors), "nodes": nodes, "center": int(ctr), "spaces": spaces,
                              "interior": interior, "exterior": bool(outside and interior),
                              "to_ground": bool(outs.get(c, False) and interior),
                              "head": float(np.median(self.clear[nodes])), "z": float(np.median(self.z[nodes])),
                              "grid_width": float(2 * self.clear_raw[ctr])})
        self.door_id = door_id
        self.doors = doors
        if doors:
            self._measure_door_widths()

    def min_chord(self, pts, heights, ndir=8, maxd=4.0):
        """Narrowest horizontal chord through each point (floor points (n,3)), over directions and heights."""
        pts = np.asarray(pts, dtype=float).reshape(-1, 3)
        th = np.arange(ndir) * math.pi / ndir
        dirs = np.column_stack([np.cos(th), np.sin(th), np.zeros(ndir)])
        hs = np.asarray(heights, dtype=float).reshape(len(pts), -1) if np.ndim(heights) == 2 else \
            np.tile(np.asarray(heights, dtype=float), (len(pts), 1))
        nh = hs.shape[1]
        P = np.repeat(pts, nh * ndir, axis=0)
        P[:, 2] += np.repeat(hs.ravel(), ndir)
        D = np.tile(dirs, (len(pts) * nh, 1))
        f = np.minimum(_first_dist(self.scene, P, D), maxd)
        b = np.minimum(_first_dist(self.scene, P, -D), maxd)
        return (f + b).reshape(len(pts), nh * ndir).min(axis=1)

    def jamb_widths(self, pts, heads, maxd=3.0, ndir=16):
        """Clear width of openings, jamb to jamb along the wall: horizontal rays from each floor point (n,3) at
        1.0 m in `ndir` directions; the wall's axis is the direction of the shortest chord (the jambs); the width is
        the shortest chord along that axis at 0.3 m, 1.0 m and just under the head. Returns (width, two_jambs):
        two_jambs is False where no jamb lies within `maxd` on one side at 1.0 m (an open side, not a gap)."""
        pts = np.asarray(pts, dtype=float).reshape(-1, 3)
        n = len(pts)
        th = np.arange(ndir) * math.pi / ndir
        dirs = np.column_stack([np.cos(th), np.sin(th), np.zeros(ndir)])
        P = np.repeat(pts, ndir, axis=0) + [0.0, 0.0, 1.0]
        D = np.tile(dirs, (n, 1))
        f = np.minimum(_first_dist(self.scene, P, D), maxd).reshape(n, ndir)
        b = np.minimum(_first_dist(self.scene, P, -D), maxd).reshape(n, ndir)
        k = np.argmin(f + b, axis=1)
        ax = dirs[k]
        two = (f[np.arange(n), k] < maxd - 1e-6) & (b[np.arange(n), k] < maxd - 1e-6)
        width = (f + b)[np.arange(n), k]
        for hh in (0.3, None):
            z = np.full(n, hh) if hh is not None else np.clip(np.asarray(heads, dtype=float) - 0.1, 0.3, 1.9)
            Q = pts + np.column_stack([np.zeros(n), np.zeros(n), z])
            width = np.minimum(width, np.minimum(_first_dist(self.scene, Q, ax), maxd)
                               + np.minimum(_first_dist(self.scene, Q, -ax), maxd))
        return width, two

    def _measure_door_widths(self):
        """Doorway widths jamb to jamb (`jamb_widths`). Components narrower than SLIVER are slivers (a strip under
        a wall's edge or in a reveal), not doorways, and are dropped."""
        c = np.array([d["center"] for d in self.doors])
        pts = np.column_stack([self.x[c], self.y[c], self.z[c]])
        w, two = self.jamb_widths(pts, [d["head"] for d in self.doors])
        for d, wr, tj in zip(self.doors, w, two):
            d["width"], d["two_jambs"] = float(wr), bool(tj)
        self.doors = [d for d in self.doors if d["width"] >= SLIVER]
        for i, d in enumerate(self.doors):
            d["id"] = i

    # ------------------------------------------------------------ reach from the access
    def _build_reach(self):
        from scipy.sparse.csgraph import connected_components

        cfg = self.cfg
        self.n_comp, self.comp = connected_components(self.A_nav, directed=False)
        self.access_nodes = {}
        srcs = []
        cand = np.nonzero(self.nav & self.ground)[0]
        cand_raw = np.nonzero(self.ground)[0]
        for a in (getattr(self.site, "access", None) or []):
            p = np.asarray(a.get("point", [np.nan, np.nan])[:2], dtype=float)
            if not np.all(np.isfinite(p)):
                continue
            for pool in (cand, cand_raw):
                if len(pool) == 0:
                    continue
                dxy = np.hypot(self.x[pool] - p[0], self.y[pool] - p[1])
                cost = dxy + (2.0 * np.abs(self.z[pool] - float(a["z"])) if a.get("z") is not None else 0.0)
                ok = dxy <= cfg["snap_radius"]
                if ok.any():
                    i = pool[ok][np.argmin(cost[ok])]
                    self.access_nodes[str(a.get("id", len(self.access_nodes)))] = (int(i), float(dxy[ok].min()))
                    srcs += [int(i)] if self.nav[i] else self.touching_nav([i]).tolist()
                    break
        self.sources = np.array(sorted(set(srcs)), dtype=int)
        self.reach_nav = np.isin(self.comp, np.unique(self.comp[self.sources])) & self.nav \
            if len(self.sources) else np.zeros(self.N, dtype=bool)
        d = self._dist(self.A_raw, np.nonzero(self.reach_nav)[0], cfg["body_radius"] + self.h)
        self.reach_raw = np.isfinite(d)
        # the lenient body, from the same access points (snapped to its own walkable ground)
        _, comp_r = connected_components(self.A_nav_r, directed=False)
        src_r = []
        for i, _dd in self.access_nodes.values():
            if self.nav_r[i]:
                src_r.append(int(i))
            else:
                dd = self._dist(self.A_raw, [i], cfg["snap_radius"])
                ok = np.nonzero(np.isfinite(dd) & self.nav_r & self.ground)[0]
                if len(ok):
                    src_r.append(int(ok[np.argmin(dd[ok])]))
        src_r += self.sources.tolist()
        src_r = np.array(sorted(set(src_r)), dtype=int)
        self.sources_r = src_r
        self.reach_nav_r = np.isin(comp_r, np.unique(comp_r[src_r])) & self.nav_r if len(src_r) \
            else np.zeros(self.N, dtype=bool)
        d = self._dist(self.A_raw, np.nonzero(self.reach_nav_r | self.reach_nav)[0], cfg["body_radius"] + self.h)
        self.reach_raw_r = np.isfinite(d)

    # ------------------------------------------------------------ public API
    def touching_nav(self, raw_nodes):
        """Nav nodes whose body touches any of these raw nodes (within body_radius along the floor)."""
        raw_nodes = np.asarray(raw_nodes, dtype=int)
        if len(raw_nodes) == 0:
            return raw_nodes
        d = self._dist(self.A_raw, raw_nodes, self.cfg["body_radius"] + self.h)
        return np.nonzero(np.isfinite(d) & self.nav)[0]

    def space_nodes(self, space_id) -> np.ndarray:
        """Nav node indices of a space; for a space too small to stand in, the nav nodes touching it."""
        key = ("nav", space_id)
        if key not in self._cache:
            i = self.sidx.get(space_id)
            nodes = np.nonzero(self.nav & (self.label == i))[0] if i is not None else np.zeros(0, int)
            if len(nodes) == 0 and i is not None:
                nodes = self.touching_nav(np.nonzero(self.label == i)[0])
            self._cache[key] = nodes
        return self._cache[key]

    def avoid_mask(self, avoid_spaces, keep=()):
        m = np.zeros(self.N, dtype=bool)
        for sid in avoid_spaces:
            m[self.space_raw(sid, self.cfg["avoid_buffer"])] = True
            m[self.space_nodes(sid)] = True
        for k in keep:
            m[np.asarray(k, dtype=int)] = False
        return m

    def distances(self, sources, avoid_spaces=(), keep=(), lenient=False):
        """Walking distance (m) from the nearest source to every node, on the nav graph minus avoided spaces; with
        lenient, for the lenient body (stooping, sidling, a step a little over max_step)."""
        sources = np.asarray(sources, dtype=int)
        if not avoid_spaces:
            return self._dist(self.A_nav_r if lenient else self.A_nav, sources)
        base = self.nav_r if lenient else self.nav
        mask = base & ~self.avoid_mask(avoid_spaces, keep=(sources,) + tuple(keep))
        return self._dist(self.graph(mask, high_steps=lenient), sources)

    def path(self, a_nodes, b_nodes, avoid_spaces=()):
        """Shortest walk from any a node to any b node: (metres, node indices along it); (inf, []) if none."""
        from scipy.sparse.csgraph import dijkstra

        a = np.unique(np.asarray(a_nodes, dtype=int))
        b = np.unique(np.asarray(b_nodes, dtype=int))
        if len(a) == 0 or len(b) == 0:
            return math.inf, []
        mask = self.nav & ~self.avoid_mask(avoid_spaces, keep=(a, b))
        mask[a] = mask[b] = True
        dist, pred, _ = dijkstra(self.graph(mask), directed=True, indices=a, min_only=True,
                                 return_predecessors=True)
        j = b[np.argmin(dist[b])]
        if not np.isfinite(dist[j]):
            return math.inf, []
        out = [int(j)]
        while pred[out[-1]] >= 0:
            out.append(int(pred[out[-1]]))
        return float(dist[j]), out[::-1]

    def reachable_spaces(self, lenient=False) -> list:
        """Space ids with a floor point that a body walking from the site access can touch (a point labelled to the
        space, or any floor point inside its polygon at its level: overlapping spaces share their floor)."""
        rr = self.reach_raw_r if lenient else self.reach_raw
        return [s for s in self.space_ids if rr[self.label == self.sidx[s]].any() or rr[self.space_raw(s)].any()]

    def level_nodes(self, level_id) -> np.ndarray:
        """Nav nodes of the (non-open) spaces of a level, or building nodes at its elevation if it has none."""
        ids = [s for s in self.space_ids if self.sub.spaces[s].level == level_id
               and self.sub.spaces[s].type not in OPEN_TYPES | {"stair", "ramp"}]
        nodes = np.concatenate([self.space_nodes(s) for s in ids]) if ids else np.zeros(0, int)
        if len(nodes) == 0:
            e = self.sub.elevation(level_id)
            nodes = np.nonzero(self.nav & ~self.ground & (np.abs(self.z - e) <= self.cfg["space_z_tol"]))[0]
        return nodes


def build_navgraph(sub, site, spec) -> NavGraph:
    nav = getattr(sub, "_nav", None)
    if nav is None:
        nav = NavGraph(sub, site, spec)
        sub._nav = nav
    return nav


# ===================================================================== the relaxed re-run (a FAIL must be certain)
RELAX_STEP = 0.60      # a single step up to this (about seat height) does not prove a space unreachable (the Stairs
                       # check judges risers; Egress takes a step down outside a door up to 0.76 m as not verified)
RELAX_SLOT = 0.50      # a gap in the floor up to this wide, at one level (between slabs under a threshold)
RELAX_PASSAGE = 0.45   # a passage this wide, wall to wall, is passed (the grid quantises the lenient body width)
RELAX_PEN = 1000.0     # the cost of one relaxation on the way in: the way found uses as few as it can
CUT_TYPES = ("slab", "roof", "beam", "foundation", "site")


class _SubView:
    """A submission with its elements replaced (the relaxed scene); everything else is the submission's."""

    def __init__(self, sub, elements):
        self._sub, self.elements = sub, elements

    def __getattr__(self, k):
        return getattr(self._sub, k)


def _cut_boxes(mesh, boxes):
    """(mesh minus the boxes (trimesh boxes, maybe rotated), whether anything was removed). Closed meshes: an exact
    boolean; open ones: the faces inside a box are dropped after splitting the big ones."""
    import trimesh

    if mesh.is_volume:
        try:
            out = trimesh.boolean.difference([mesh] + list(boxes), engine="manifold")
            return out, abs(float(out.volume) - float(mesh.volume)) > 1e-6
        except Exception:
            pass
    if float(mesh.area) > 4000.0:   # too big to split finely: left whole
        return mesh, False
    try:
        v, f = trimesh.remesh.subdivide_to_size(mesh.vertices, mesh.faces, max_edge=0.2, max_iter=12)
    except Exception:
        return mesh, False
    m = trimesh.Trimesh(v, f, process=False)
    inside = np.zeros(len(m.faces), dtype=bool)
    for b in boxes:
        inside |= b.contains(m.triangles_center)
    if not inside.any():
        return mesh, False
    m.update_faces(~inside)
    m.remove_unreferenced_vertices()
    return m, True


def _zone(lo, hi, z0, z1, u=(1.0, 0.0)):
    """A plan rectangle (centre, axis u, half lengths along u and its normal) and a height range for node tags."""
    u = np.asarray(u, dtype=float)
    n = np.array([-u[1], u[0]])
    c = (np.asarray(lo, dtype=float) + np.asarray(hi, dtype=float)) / 2
    return (c, u, n, abs(float(np.dot(np.asarray(hi) - lo, u))) / 2, abs(float(np.dot(np.asarray(hi) - lo, n))) / 2,
            float(z0), float(z1))


def _relaxed_scene(nav):
    """The elements of the relaxed re-run and what it changed, [(text, zone or element id)]:
    - a stair or ramp running into an unopened slab, roof, beam, foundation or site plate: a box over each tread
      (its plan +-0.05 m, +-0.35 m for a single step; from just under it to 2.3 m above) is cut from them;
    - a single step's tread is cleared of walls, columns, fixtures and guards standing on it;
    - an element typed "other" is taken as a floor (a landing typed other);
    - door-like glazing (bottom within 0.30 m of a floor, top at least 1.9 m over it, openable > 0 or not given) is
      taken as an open leaf;
    - a wall or glazing across a door leaf (its host left uncut) is cut through along the leaf (0.9 m deep); across
      a door drawn as a block (up to 3.5 m wide, at least 1.8 m high), along the wall where the block crosses it; a
      0.04 m threshold is laid in the cut, at the leaf's bottom."""
    import dataclasses
    import trimesh

    els = dict(nav.sub.elements)
    mods = []
    elev = [float(nav.sub.elevation(l)) for l in nav.sub.level_order]
    elev = [v for v in elev if np.isfinite(v)]
    floors = [f for f in nav.sub.elements.values() if f.type in FLOOR_TYPES and len(f.mesh.faces)]
    ups = [e for e in nav.elements.values() if e.type in ("stair", "ramp") and len(e.mesh.faces)]
    # door-like glazing
    for k, e in nav.elements.items():
        if e.type != "glazing" or not len(e.mesh.faces):
            continue
        op = e.meta.get("openable")
        try:
            opv = None if op is None else float(op)
        except (TypeError, ValueError):
            opv = None
        if opv is not None and opv <= 0:
            continue
        b = e.mesh.bounds
        fl = [f for f in elev + [_floor_below(e, floors, elev)]
              if np.isfinite(f) and b[0, 2] <= f + 0.30 + 1e-6 and b[1, 2] >= f + 1.9]
        if fl:
            els[k] = dataclasses.replace(e, meta=dict(e.meta, door=True))
            mods.append((f"the door-like glazing {k} opened (sill {b[0, 2] - max(fl):.2f} m over the floor, "
                         f"openable {'not given' if opv is None else f'{opv:g}'})",
                         _zone(b[0, :2] - 0.15, b[1, :2] + 0.15, max(fl) - 0.35, max(fl) + 0.35)))
    # "other": a floor (a landing typed other)
    for k, e in nav.elements.items():
        if e.type == "other" and len(e.mesh.faces):
            els[k] = dataclasses.replace(e, type="slab")
            mods.append((f"the element {k} typed other were a floor", k))
    # stairwells: boxes over the treads
    cuts = {}
    taken = {m_[1] for m_ in mods if isinstance(m_[1], str)}   # "other" taken as floors: not cut
    cands = [(k, e, e.mesh.bounds) for k, e in els.items() if len(e.mesh.faces) and k not in taken
             and e.type in CUT_TYPES + ("wall", "column", "fixture", "guard")]
    for s in ups:
        m = s.mesh
        up = m.face_normals[:, 2] > 0.5
        if not up.any():
            continue
        tri = m.triangles[up]
        zt = tri[:, :, 2].max(axis=1)
        lev = np.round(zt / 0.02)
        if len(np.unique(lev)) > 80:
            lev = np.round(zt / 0.15)
        groups = np.unique(lev)
        for g in groups:
            t = tri[lev == g].reshape(-1, 3)
            lo, hi = t.min(axis=0), t.max(axis=0)
            z = float(hi[2])
            bb = np.array([[lo[0] - 0.05, lo[1] - 0.05, z - 0.02], [hi[0] + 0.05, hi[1] + 0.05, z + 2.3]])
            # a single step: headroom over a wider plan too, above any floor it may lead onto (up to RELAX_STEP)
            wide = np.array([[lo[0] - 0.35, lo[1] - 0.35, z + RELAX_STEP + 0.05],
                             [hi[0] + 0.35, hi[1] + 0.35, z + 2.3]])
            on = np.array([[lo[0] + 0.02, lo[1] + 0.02, z + 0.05], [hi[0] - 0.02, hi[1] - 0.02, z + 2.3]])
            for k, e, eb in cands:
                if not (np.all(eb[0] < bb[1] + 0.3) and np.all(eb[1] > bb[0] - 0.3)):
                    continue
                if e.type in CUT_TYPES:
                    box, what = bb, f"{k} over {s.id} were cut (a stairwell)"
                    if len(groups) == 1 and np.all(eb[0] < wide[1]) and np.all(eb[1] > wide[0]):
                        cuts.setdefault(k, []).append((trimesh.creation.box(bounds=wide),
                                                       (what, _zone(wide[0, :2], wide[1, :2], z - 0.1, z + 0.25))))
                elif e.type in ("wall", "column", "fixture", "guard") and len(groups) == 1 and np.all(on[1] > on[0]):
                    box, what = on, f"{k} standing on the step {s.id} were cut"
                else:
                    continue
                if np.all(eb[0] < box[1]) and np.all(eb[1] > box[0]):
                    cuts.setdefault(k, []).append((trimesh.creation.box(bounds=box),
                                                   (what, _zone(box[0, :2], box[1, :2], z - 0.1, z + 0.25))))
    # door leaves inside an uncut host
    sills = []
    hosts = {k: e for k, e in els.items() if e.type in ("wall", "glazing") and k not in nav.leaves
             and not e.meta.get("door") and len(e.mesh.faces)}
    if hosts and nav.leaves:
        for k in nav.leaves:
            e = nav.sub.elements[k]
            v = np.asarray(e.mesh.vertices)
            if len(v) < 3:
                continue
            c0 = v[:, :2].mean(axis=0)
            cc = v[:, :2] - c0
            ev = np.linalg.eigh(cc.T @ cc)[1]
            n, u = ev[:, 0], ev[:, 1]
            if u[0] * n[1] - u[1] * n[0] < 0:
                n = -n
            pu, pn = cc @ u, cc @ n
            if np.ptp(pu) < 0.4:
                continue
            zlo, zhi = float(v[:, 2].min()), float(v[:, 2].max())
            if np.ptp(pn) <= 0.30 + 1e-6:   # a thin leaf: cut along it, 0.9 m deep
                cen = c0 + u * (pu.max() + pu.min()) / 2 + n * (pn.max() + pn.min()) / 2
                w = float(np.ptp(pu)) - 0.02
                T = np.eye(4)
                T[:2, 0], T[:2, 1], T[:3, 3] = u, n, [cen[0], cen[1], (zlo + 0.02 + zhi) / 2]
                box = trimesh.creation.box(extents=[w, 0.9, max(zhi - zlo - 0.02, 0.1)], transform=T)
                bb = box.bounds
                hit = [h_ for h_, he_ in hosts.items()
                       if np.all(he_.mesh.bounds[0] < bb[1]) and np.all(he_.mesh.bounds[1] > bb[0])]
                for h_ in hit:
                    cuts.setdefault(h_, []).append((box, (f"{h_} were cut for the door leaf {k}",
                                                          (cen, u, n, w / 2, 0.45, zlo - 0.35, zlo + 0.35))))
                    sills.append((h_, k, _sill(cen, u, n, w, 0.9, zlo)))
            elif np.ptp(pu) <= 3.5 and zhi - zlo >= 1.8:
                # a door drawn as a block (no wider than 3.5 m, door high): cut each wall it crosses where it
                # crosses it, along the wall and through its thickness (+0.45 m each side)
                bb = e.mesh.bounds
                for h_, he_ in hosts.items():
                    hb = he_.mesh.bounds
                    if not (np.all(hb[0] < bb[1]) and np.all(hb[1] > bb[0])):
                        continue
                    hv = np.asarray(he_.mesh.vertices)[:, :2]
                    hc = hv.mean(axis=0)
                    hev = np.linalg.eigh((hv - hc).T @ (hv - hc))[1]
                    hn, hu = hev[:, 0], hev[:, 1]
                    if hu[0] * hn[1] - hu[1] * hn[0] < 0:   # a rotation, not a mirror: the box stays outside-out
                        hn = -hn
                    hpu, hpn, lpu = (hv - hc) @ hu, (hv - hc) @ hn, (v[:, :2] - hc) @ hu
                    lo, hi = max(lpu.min(), hpu.min()), min(lpu.max(), hpu.max())
                    w = float(hi - lo) - 0.02
                    if w < 0.4:
                        continue
                    depth = float(np.ptp(hpn)) + 0.9
                    cen = hc + hu * (lo + hi) / 2 + hn * (hpn.max() + hpn.min()) / 2
                    T = np.eye(4)
                    T[:2, 0], T[:2, 1], T[:3, 3] = hu, hn, [cen[0], cen[1], (zlo + 0.02 + zhi) / 2]
                    box = trimesh.creation.box(extents=[w, depth, zhi - zlo - 0.02], transform=T)
                    cuts.setdefault(h_, []).append((box, (f"{h_} were cut for the door leaf {k}",
                                                          (cen, hu, hn, w / 2, depth / 2, zlo - 0.35, zlo + 0.35))))
                    sills.append((h_, k, _sill(cen, hu, hn, w, depth, zlo)))
    cut = set()
    for k, lst in cuts.items():
        mesh, done = _cut_boxes(els[k].mesh, [b for b, _ in lst])
        if done:
            els[k] = dataclasses.replace(els[k], mesh=mesh)
            mods += [m_ for _, m_ in lst]
            cut.add(k)
    # a threshold in each door cut: the 2 cm of wall left under it is no floor, and a thick wall leaves a gap
    for h_, k, plate in sills:
        if h_ in cut:
            sid = f"{k}~threshold~{h_}"
            els[sid] = dataclasses.replace(nav.sub.elements[k], id=sid, type="slab", meta={}, mesh=plate)
    return els, mods


def _sill(cen, u, n, w, depth, zlo):
    """A 0.04 m threshold plate (trimesh box) w along u by depth along n, centred on cen, its top 0.04 m over zlo."""
    import trimesh

    T = np.eye(4)
    T[:2, 0], T[:2, 1], T[:3, 3] = u, n, [cen[0], cen[1], zlo + 0.02]
    return trimesh.creation.box(extents=[w, depth, 0.04], transform=T)


class RelaxedNav(NavGraph):
    """The lenient re-run for the spaces the lenient body does not reach: steps up to RELAX_STEP, gaps in the floor
    up to RELAX_SLOT, passages from RELAX_PASSAGE wall to wall (measured, not left to the grid), the ground stood on
    where it covers a built top (a footing, a plate sunk in the ground) as well as the top, and the scene relaxed by
    `_relaxed_scene`. A space reached only so is not verified, never failed."""

    COVER_DEPTH = 0.05   # the ground over a built top is stood on too, unless flush with it (one surface)

    def __init__(self, base):
        self.base = base
        els, self.mods = _relaxed_scene(base)
        cfg = dict(base.cfg)
        cfg["max_step"] = max(float(cfg["max_step"]), RELAX_STEP)   # steps in every direction, as the body climbs
        cfg["lenient_step"] = 0.0
        cfg["lenient_slot_cells"] = max(int(cfg["lenient_slot_cells"]), int(RELAX_SLOT / base.h + 1e-9) - 1)
        NavGraph.__init__(self, _SubView(base.sub, els), base.site, {"walk": cfg})

    def _build_scene(self):
        # open leaves as in the base run: glazing with a sill within RELAX_STEP of a floor stays a window
        step, self.cfg["max_step"] = self.cfg["max_step"], self.base.cfg["max_step"]
        try:
            NavGraph._build_scene(self)
        finally:
            self.cfg["max_step"] = step

    def _build_clearance(self):
        NavGraph._build_clearance(self)
        cand = np.nonzero(self.navh_r & ~self.nav_r)[0]
        self.chord = np.full(self.N, np.inf)
        th = np.arange(8) * math.pi / 8
        dirs = np.column_stack([np.cos(th), np.sin(th), np.zeros(8)])
        for hh in (1.0, min(1.4, float(self.cfg["lenient_height"]) - 0.1)):
            for s in range(0, len(cand), 40_000):
                c = cand[s:s + 40_000]
                O = np.repeat(np.column_stack([self.x[c], self.y[c], self.z[c] + hh]), 8, axis=0)
                D = np.tile(dirs, (len(c), 1))
                f = np.minimum(_first_dist(self.scene_b, O, D), 5.0)
                b = np.minimum(_first_dist(self.scene_b, O, -D), 5.0)
                self.chord[c] = np.minimum(self.chord[c], (f + b).reshape(len(c), 8).min(axis=1))
        self.narrow = self.navh_r & ~self.nav_r & (self.chord >= RELAX_PASSAGE - 1e-6)
        self.nav_r = self.nav_r | self.narrow
        self.A_nav_r = self.graph(self.nav_r, high_steps=True)


def _relaxed_reasons(nav, spaces, paths=None) -> dict:
    """{space: why it is not verified} for the spaces (unreached by the lenient body) that the relaxed re-run reaches:
    the relaxations on its way in (as few as can be), each named with its place."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra

    rel = nav._cache.get("relaxed")
    if rel is None:
        rel = nav._cache["relaxed"] = RelaxedNav(nav)
    reach = set(rel.reachable_spaces(lenient=True))
    hit = [s for s in spaces if s in reach]
    if not hit or not len(rel.sources_r):
        return {}
    cfg, bcfg = rel.cfg, nav.cfg
    old_hi = _high_step(bcfg) + 1e-3
    # node tags: a passage narrower than the lenient body, a place the scene was relaxed
    tag = np.full(rel.N, -1)
    texts = []
    for i, (txt, z) in enumerate(rel.mods):
        texts.append(txt)
        if isinstance(z, str):
            m = rel.el == rel.el_index.get(z, -9)
        else:
            c, u, n, hu, hn, z0, z1 = z
            dx, dy = rel.x - c[0], rel.y - c[1]
            m = (np.abs(dx * u[0] + dy * u[1]) <= hu + rel.h) & (np.abs(dx * n[0] + dy * n[1]) <= hn + rel.h) \
                & (rel.z >= z0) & (rel.z <= z1)
        tag[m & (tag < 0)] = i
    narrow_tag = len(texts)
    # where the lenient body stands only in the re-run: a measured passage, or floor only the relaxed scene has
    kb = nav.find(rel.col, rel.z, 0.01)
    tag[rel.nav_r & (rel.narrow | ((kb >= 0) & ~nav.nav_r[np.maximum(kb, 0)])) & (tag < 0)] = narrow_tag
    texts += ["through a passage", "over floor only the relaxed scene has",
              "the ground over a buried top were walked on"]
    tag[rel.nav_r & (kb < 0) & (rel.code == T["terrain"]) & (tag < 0)] = narrow_tag + 2
    tag[rel.nav_r & (kb < 0) & (tag < 0)] = narrow_tag + 1
    pn = np.where(tag >= 0, RELAX_PEN, 0.0)
    m = rel.nav_r
    k = m[rel.eu] & m[rel.ev]
    u, v, w = rel.eu[k], rel.ev[k], rel.ew[k]
    k = m[rel.eu_hi] & m[rel.ev_hi]
    u, v, w = np.r_[u, rel.eu_hi[k]], np.r_[v, rel.ev_hi[k]], np.r_[w, rel.ew_hi[k]]
    cells = np.maximum(np.abs(rel.ix[v] - rel.ix[u]), np.abs(rel.iy[v] - rel.iy[u]))
    new = (np.abs(rel.z[v] - rel.z[u]) > old_hi) | (cells - 1 > int(bcfg["lenient_slot_cells"]))
    w = w + RELAX_PEN * new
    A = csr_matrix((np.r_[w + pn[v], w + pn[u]], (np.r_[u, v], np.r_[v, u])), shape=(rel.N, rel.N))
    dist, pred, _ = dijkstra(A, directed=True, indices=rel.sources_r, min_only=True, return_predecessors=True)
    out = {}
    for s in hit:
        raw = np.union1d(rel.space_raw(s), np.nonzero(rel.label == rel.sidx[s])[0])
        near = rel._dist(rel.A_raw, raw, float(cfg["body_radius"]) + rel.h) if len(raw) else np.full(rel.N, np.inf)
        tg = np.nonzero(np.isfinite(near) & m & np.isfinite(dist))[0]
        if not len(tg):
            continue
        inside = np.intersect1d(tg, raw)    # the way into the space itself, not just to its edge
        tg = inside if len(inside) else tg
        j = int(tg[np.argmin(dist[tg])])
        path = [j]
        while pred[path[-1]] >= 0:
            path.append(int(pred[path[-1]]))
        path = np.array(path[::-1])
        if paths is not None:
            paths[s] = path
        parts = []
        a, b = path[:-1], path[1:]
        cl = np.maximum(np.abs(rel.ix[b] - rel.ix[a]), np.abs(rel.iy[b] - rel.iy[a]))
        st = np.abs(rel.z[b] - rel.z[a])
        steps = np.nonzero(st > old_hi)[0]
        if len(steps):
            q = steps[np.argmax(st[steps])]
            parts.append(f"by a {st[q]:.2f} m step at ({rel.x[b[q]]:.1f}, {rel.y[b[q]]:.1f})"
                         + (f" ({len(steps)} such steps)" if len(steps) > 1 else ""))
        gaps = np.nonzero(cl - 1 > int(bcfg["lenient_slot_cells"]))[0]
        if len(gaps):
            q = gaps[np.argmax(cl[gaps])]
            parts.append(f"across a gap of about {(cl[q] - 1) * rel.h:.1f} m in the floor at "
                         f"({rel.x[a[q]]:.1f}, {rel.y[a[q]]:.1f})")
        tp = tag[path]
        nar = path[tp == narrow_tag]
        if len(nar):
            ch = rel.chord[nar].copy()
            if not np.isfinite(ch).all():
                P = np.column_stack([rel.x[nar], rel.y[nar], rel.z[nar]])[~np.isfinite(ch)]
                ch[~np.isfinite(ch)] = rel.min_chord(P, [1.0, 1.4], ndir=8, maxd=5.0)
            q = int(np.argmin(ch))
            at = f"({rel.x[nar[q]]:.1f}, {rel.y[nar[q]]:.1f})"
            parts.append(f"through a passage {ch[q]:.2f} m wide at {at}" if ch[q] < 1.5
                         else f"where the lenient run found no standing room at {at}")
        used = list(dict.fromkeys(texts[i] for i in tp[(tp >= 0) & (tp != narrow_tag)].tolist()))
        if used:
            parts.append("if " + " and ".join(used[:3]) + (f" (+{len(used) - 3} more)" if len(used) > 3 else ""))
        if not parts:
            parts.append(f"in the relaxed re-run (steps up to {RELAX_STEP:.2f} m, gaps up to {RELAX_SLOT:.2f} m, "
                         f"passages from {RELAX_PASSAGE:.2f} m, stairwells cut, door-like glazing opened)")
        out[s] = "reached only " + ", ".join(parts)
    return out


# ===================================================================== checks
def _na(name, source, why):
    return Check(name, GROUP, 1.0, f"not applicable: {why}", weight=0.0, source=source)


def _nv(name, source, why, score=0.0, value=None):
    """Not verified: the grader cannot decide (nothing drawn to measure, ambiguous geometry, an error)."""
    return Check(name, GROUP, score, f"not verified: {why}"[:600], value=value, source=source, passed=None,
                 outcome="NOT_VERIFIED")


REACH_NAME = "Reach on foot: spaces reachable from the site access"


def _built_inside(nav, poly) -> bool:
    import shapely

    x0, y0, x1, y1 = poly.bounds
    ix0, ix1 = int((x0 - nav.x0) / nav.h), int((x1 - nav.x0) / nav.h) + 1
    iy0, iy1 = int((y0 - nav.y0) / nav.h), int((y1 - nav.y0) / nav.h) + 1
    ix0, iy0 = max(ix0, 0), max(iy0, 0)
    ix1, iy1 = min(ix1, nav.nx - 1), min(iy1, nav.ny - 1)
    if ix1 < ix0 or iy1 < iy0:
        return False
    gx, gy = np.meshgrid(np.arange(ix0, ix1 + 1), np.arange(iy0, iy1 + 1))
    col = (gy * nav.nx + gx).ravel()
    x, y = nav.cell_xy(gx.ravel(), gy.ravel())
    inside = shapely.contains_xy(poly, x, y)
    return bool(nav.hit_any_elem[col[inside]].any())


BUILT = "built"


def built_verdicts(nav) -> dict:
    """Each space: "built", "not drawn (no room polygon)" or "nothing built inside its polygon". An open space
    (terrace, courtyard, balcony, roof garden), a stair or a ramp needs nothing built; any other space needs some
    element over or under its polygon (the terrain does not count). Lenient on purpose: a floor at the wrong height
    still counts as built. run.completeness reads it from sub.space_built."""
    out = {}
    for s, sp in nav.sub.spaces.items():
        if sp.polygon is None or sp.polygon.is_empty:
            out[s] = "not drawn (no room polygon)"
        elif sp.type in OPEN_TYPES or sp.type in ("stair", "ramp") or _built_inside(nav, sp.polygon):
            out[s] = BUILT
        else:
            out[s] = "nothing built inside its polygon"
    return out


def _high_step(cfg) -> float:
    return float(cfg["max_step"]) + float(cfg.get("lenient_step", 0.0))


def reach_verdicts(nav):
    """Each space: "reached", "fail", "nv: <why>" or "exempt: <why>" (see check_reach)."""
    sub = nav.sub
    reach = set(nav.reachable_spaces())
    reach_r = set(nav.reachable_spaces(lenient=True))
    out = {}
    for s in sub.spaces:
        sp = sub.spaces[s]
        if s in reach:
            out[s] = "reached"
        elif sp.polygon is None or sp.polygon.is_empty:
            out[s] = "nv: not drawn (no room polygon)"
        elif len(nav.space_raw(s)) == 0:
            if sp.type in OPEN_TYPES or sp.type in ("stair", "ramp"):
                out[s] = f"exempt: {sp.type} with no floor of its own at its level (open to below)"
            elif _built_inside(nav, sp.polygon):
                out[s] = "nv: no floor at its level inside its polygon (built elements at other heights)"
            else:
                out[s] = "nv: nothing built inside its polygon"
        elif s in reach_r:
            out[s] = (f"nv: reached only by stooping (headroom under {nav.cfg['body_height']:.2f} m), sidling "
                      f"(opening under {2 * nav.cfg['body_radius'] + 0.1:.2f} m at this grid) or a step over "
                      f"{nav.cfg['max_step']:.2f} m (up to {_high_step(nav.cfg):.2f} m)")
        else:
            out[s] = "fail"
    fails = [s for s in out if out[s] == "fail"]
    if fails:   # a FAIL must survive the relaxed re-run (RelaxedNav)
        try:
            for s, why in _relaxed_reasons(nav, fails).items():
                out[s] = "nv: " + why
        except Exception as exc:
            for s in fails:
                out[s] = f"nv: the relaxed re-run raised {type(exc).__name__}: {str(exc)[:80]}"
    return out


def check_reach(nav: NavGraph, w: dict) -> list:
    """Every room (and terrace) can be reached on foot from the site access.

    FAIL only for a space with a floor that even the relaxed re-run (RelaxedNav: the lenient body stooping to
    1.50 m, through passages measured from 0.45 m, steps up to 0.60 m, gaps up to 0.50 m, the ground over buried
    tops walked on, stairwells cut over stairs, "other" taken as floor, door-like glazing opened, door leaves cut
    through their hosts) cannot reach. Not verified: spaces without a polygon, without a floor at their level, or
    reached only by the lenient body or the relaxed re-run (the relaxation named). Open spaces and stairs with no
    floor of their own at their level are not required.
    """
    src = (w.get("reach") or {}).get("source", "regulations B")
    sub = nav.sub
    ids = list(sub.spaces)
    if not ids:
        return [_nv(REACH_NAME, src, "no spaces in design.json")]
    if len(nav.sources) == 0:
        return [_nv(REACH_NAME, src, f"no walkable ground within {nav.cfg['snap_radius']:.0f} m of the site access")]
    v = reach_verdicts(nav)
    judged = [s for s in ids if v[s] in ("reached", "fail")]
    fails = [s for s in ids if v[s] == "fail"]
    nvs = [s for s in ids if v[s].startswith("nv")]
    ex = [s for s in ids if v[s].startswith("exempt")]
    n_ok = sum(v[s] == "reached" for s in ids)
    frac = n_ok / len(judged) if judged else 1.0
    acc = ", ".join(f"{k} (snapped {d:.1f} m)" for k, (_, d) in nav.access_nodes.items())
    det = f"{n_ok}/{len(judged)} spaces judged are reachable on foot from {acc}"
    if fails:
        det += ": unreachable " + "; ".join(f"{_space_label(sub, s)} ({_why_unreached(nav, s)})" for s in fails)
    if nvs:
        det += "; not verified: " + "; ".join(f"{_space_label(sub, s)} ({v[s][4:]})" for s in nvs)
    if ex:
        det += "; not required: " + "; ".join(f"{s} ({v[s][8:]})" for s in ex)
    if not fails and nvs:
        return [_nv(REACH_NAME, src, det, score=frac, value=frac)]
    return [Check(REACH_NAME, GROUP, frac, det, value=frac, source=src, passed=not fails)]


def _why_unreached(nav, s) -> str:
    """Evidence for an unreachable space: where the lenient body gets closest to it (in the relaxed re-run if made)."""
    rel = nav._cache.get("relaxed")
    how = f"stooping, sidling or by a step up to {_high_step(nav.cfg):.2f} m"
    if rel is not None:
        nav = rel
        how = (f"stooping to {nav.cfg['lenient_height']:.2f} m, through a passage of {RELAX_PASSAGE:.2f} m, by a step "
               f"up to {RELAX_STEP:.2f} m or across a gap up to {RELAX_SLOT:.2f} m, on the ground over buried tops, "
               f"with stairwells cut and door-like glazing open")
    raw = nav.space_raw(s)
    reached = np.nonzero(nav.reach_nav_r | nav.reach_nav)[0]
    if len(raw) == 0 or len(reached) == 0:
        return "not reached"
    rx, ry, rz = nav.x[raw], nav.y[raw], nav.z[raw]
    from scipy.spatial import cKDTree

    t = cKDTree(np.column_stack([nav.x[reached], nav.y[reached], 3.0 * nav.z[reached]]))
    dd, ii = t.query(np.column_stack([rx, ry, 3.0 * rz]))
    k = int(np.argmin(dd))
    j = reached[ii[k]]
    return (f"not reached even {how}; nearest reachable floor ({nav.x[j]:.1f}, {nav.y[j]:.1f}, "
            f"z {nav.z[j]:.2f}) to its floor ({rx[k]:.1f}, {ry[k]:.1f}, z {rz[k]:.2f})")


def _door_name(nav, d):
    names = list(d["spaces"])
    if d["exterior"] and not any(nav.sub.spaces[s].type in OPEN_TYPES for s in names):
        names.append("outside")
    return "/".join(names) or "unlabelled"


def check_doors(nav: NavGraph, w: dict) -> list:
    cfg = _section(w, "doors")
    if not cfg:
        return []
    src = cfg.get("source", "regulations B")
    main_types = set(cfg.get("main_entrance_types", ["entrance", "hall"]))
    doors = [d for d in nav.doors if cfg.get("external", True) or not d["exterior"]]
    if not doors:
        why = "no internal doorway" if nav.doors else "no doorway found (no wall above a walkable opening)"
        return [_na("Door clear width", src, why), _na("Door clear height", src, why)]
    main = None
    if cfg.get("width_main_entrance"):
        ext = [d for d in doors if d["exterior"]]
        cands = [d for d in ext if any(nav.sub.spaces[s].type in main_types for s in d["interior"])] or ext
        if cands:
            main = max(cands, key=lambda d: d["width"])
    ws, hs, bad_w, bad_h = [], [], [], []
    hneed = float(cfg["height"])
    gaps = [d for d in doors if d["two_jambs"]]   # the head is judged only in a gap between two jambs
    for d in doors:
        need = float(cfg["width_main_entrance"]) if d is main else float(cfg["width"])
        sw = 1.0 if d["width"] >= need - DOOR_TOL else ramp_score(d["width"], need, need - 0.10)
        ws.append(sw)
        tag = ("main entrance " if d is main else "") + _door_name(nav, d)
        if sw < 1:
            bad_w.append(f"{tag} {d['width']:.2f} m (need {need:.2f}) at ({nav.x[d['center']]:.1f}, "
                         f"{nav.y[d['center']]:.1f}, z {d['z']:.2f})")
    for d in gaps:
        sh = 1.0 if d["head"] >= hneed - DOOR_TOL else ramp_score(d["head"], hneed, hneed - 0.15)
        hs.append(sh)
        if sh < 1:
            bad_h.append(f"{_door_name(nav, d)} {d['head']:.2f} m (need {hneed:.2f}) at ({nav.x[d['center']]:.1f}, "
                         f"{nav.y[d['center']]:.1f}, z {d['z']:.2f})")
    narrow = min(doors, key=lambda d: d["width"])
    dw = (f"{len(doors)} doorways measured (jamb to jamb along the wall, rays at 0.3 m, 1.0 m and under the head; "
          f"strips under {SLIVER:.2f} m are not doorways; {DOOR_TOL * 1000:.0f} mm tolerance), "
          f"{len(doors) - len(bad_w)} wide enough")
    dw += ("; too narrow: " + "; ".join(bad_w)) if bad_w else f"; narrowest {narrow['width']:.2f} m"
    if main is not None:
        dw += f"; main entrance {_door_name(nav, main)} {main['width']:.2f} m"
    elif cfg.get("width_main_entrance"):
        dw += "; main entrance not found"
    out = [Check("Door clear width", GROUP, float(np.mean(ws)), dw, value=narrow["width"], source=src)]
    if not gaps:
        out.append(_na("Door clear height", src, "no doorway between two jambs (open sides have no head to judge)"))
        return out
    low = min(gaps, key=lambda d: d["head"])
    dh = (f"{len(gaps)} doorways between two jambs: clear height from threshold to head, "
          f"{len(gaps) - len(bad_h)} high enough")
    dh += ("; too low: " + "; ".join(bad_h)) if bad_h else f"; lowest {low['head']:.2f} m"
    out.append(Check("Door clear height", GROUP, float(np.mean(hs)), dh, value=low["head"], source=src))
    return out


def check_hallways(nav: NavGraph, w: dict) -> list:
    """Clear width along the way through each hall: the widest threshold at which its floor still joins all its
    portals (doorways, other spaces, the outside), from horizontal chords at 0.5 and 1.5 m in 16 directions. A hall
    with no floor, or whose portals its own floor does not join (no way through it), is not judged; with no hall
    judged the check is not verified."""
    from scipy.sparse.csgraph import connected_components

    cfg = _section(w, "hallways")
    if not cfg:
        return []
    src = cfg.get("source", "regulations A")
    need = float(cfg["min_width"])
    types = set(cfg.get("types", ["hall", "circulation"]))
    halls = [s for s in nav.space_ids if nav.sub.spaces[s].type in types]
    if not halls:
        return [_na("Hallway width", src, "no hall or circulation space")]
    scores, parts, worst, skipped = [], [], math.inf, []
    for sid in halls:
        nodes = nav.space_raw(sid)
        nodes = nodes[nav.navh[nodes] & (nav.door_id[nodes] < 0)]
        if len(nodes) < 3:
            skipped.append(f"{sid} (no floor)")
            continue
        if len(nodes) > 20000:
            nodes = nodes[:: int(math.ceil(len(nodes) / 20000))]
        pts = np.column_stack([nav.x[nodes], nav.y[nodes], nav.z[nodes]])
        wl = nav.min_chord(pts, [0.5, 1.5], ndir=16, maxd=4.0)
        inn = np.zeros(nav.N, dtype=bool)
        inn[nodes] = True
        # portals: where the hall's floor meets a doorway, another space or the outside
        a, b = np.r_[nav.eu, nav.ev], np.r_[nav.ev, nav.eu]
        k = inn[a] & ~inn[b]
        keyb = np.where(nav.door_id[b[k]] >= 0, 100000 + nav.door_id[b[k]], nav.label_ext[b[k]])
        k2 = keyb != NONE
        groups: dict = {}
        for i, g in zip(a[k][k2], keyb[k2]):
            groups.setdefault(int(g), set()).add(int(i))
        local = {int(n): float(v) for n, v in zip(nodes, wl)}
        if len(groups) >= 2:
            pg = [np.array(sorted(g)) for g in groups.values()]

            def joined(t):
                m = np.zeros(nav.N, dtype=bool)
                m[nodes[wl >= t]] = True
                _, comp = connected_components(nav.graph(m), directed=False)
                reps = []
                for g in pg:
                    gg = g[m[g]]
                    reps.append(set(comp[gg].tolist()) if len(gg) else set())
                return bool(all(reps) and set.intersection(*reps))

            if not joined(0.0):
                skipped.append(f"{sid} (its floor joins only some of its {len(pg)} doorways and openings)")
                continue
            lo, hi = 0.0, float(wl.max())
            for _ in range(18):
                t = (lo + hi) / 2
                lo, hi = (t, hi) if joined(t) else (lo, t)
            width = lo
        else:
            width = float(np.median(list(local.values())))
        worst = min(worst, width)
        sc = 1.0 if width >= need - DOOR_TOL else ramp_score(width, need, need - 0.15)
        scores.append(sc)
        parts.append(f"{sid} {width:.2f} m")
    det = f"clear width along the way through each hall (need {need:.2f} m): " + "; ".join(parts)
    if skipped:
        det += "; not judged: " + ", ".join(skipped)
    if not scores:
        return [_nv("Hallway width", src, det)]
    return [Check("Hallway width", GROUP, float(np.mean(scores)), det,
                  value=worst if np.isfinite(worst) else None, source=src)]


# ------------------------------------------------------------------ stairs
def _stair_groups(nav):
    ids = [eid for eid, e in nav.elements.items() if e.type == "stair" and len(e.mesh.faces)]
    parent = list(range(len(ids)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    bounds = [nav.elements[i].mesh.bounds for i in ids]
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = bounds[i], bounds[j]
            if np.all(a[0] <= b[1] + 0.05) and np.all(b[0] <= a[1] + 0.05):
                parent[root(i)] = root(j)
    groups: dict = {}
    for i, eid in enumerate(ids):
        groups.setdefault(root(i), []).append(eid)
    return list(groups.values())


def _treads(nav, eids):
    import shapely
    from shapely.geometry import Polygon

    tris, zs, areas = [], [], []
    for eid in eids:
        m = nav.elements[eid].mesh
        up = m.face_normals[:, 2] >= 0.9
        if not up.any():
            continue
        tris.append(m.triangles[up])
        zs.append(m.triangles[up][:, :, 2].mean(axis=1))
        areas.append(m.area_faces[up])
    if not tris:
        return []
    tris, zs, areas = np.concatenate(tris), np.concatenate(zs), np.concatenate(areas)
    o = np.argsort(zs)
    tris, zs, areas = tris[o], zs[o], areas[o]
    cuts = np.nonzero(np.diff(zs) > 0.012)[0] + 1
    els = [nav.el_index[e] for e in eids if e in nav.el_index]
    on = np.isin(nav.el, els)
    out = []
    for s, e in zip(np.r_[0, cuts], np.r_[cuts, len(zs)]):
        if areas[s:e].sum() < 0.04:
            continue
        z = float(np.average(zs[s:e], weights=np.maximum(areas[s:e], 1e-12)))
        polys = [Polygon(t[:, :2]) for t, a in zip(tris[s:e], areas[s:e]) if a > 1e-8]
        poly = shapely.unary_union([p for p in polys if p.is_valid and p.area > 1e-8])
        if poly.is_empty:
            continue
        b = poly.bounds
        vis = on & (np.abs(nav.z - z) < 0.02) & (nav.x >= b[0] - nav.h) & (nav.x <= b[2] + nav.h) \
            & (nav.y >= b[1] - nav.h) & (nav.y <= b[3] + nav.h)
        if not vis.any():
            continue  # covered: not a surface anyone steps on
        rect = poly.minimum_rotated_rectangle
        xy = np.asarray(rect.exterior.coords)[:4] if rect.geom_type == "Polygon" else np.zeros((4, 2))
        sides = sorted([float(np.linalg.norm(xy[1] - xy[0])), float(np.linalg.norm(xy[2] - xy[1]))])
        out.append({"z": z, "poly": poly, "c": np.array(poly.centroid.coords[0]),
                    "landing": sides[0] >= 0.6 and poly.area >= 0.5, "short": sides[0]})
    return out


def _adjacent_floor(nav, poly, z, els, below: bool, with_code=False):
    """Height of the floor next to a stair's first (below) or last tread; with_code, also its element type code."""
    import shapely

    g = poly.buffer(0.6)
    b = g.bounds
    c = np.nonzero((nav.x >= b[0]) & (nav.x <= b[2]) & (nav.y >= b[1]) & (nav.y <= b[3]) & ~np.isin(nav.el, els))[0]
    c = c[shapely.contains_xy(g, nav.x[c], nav.y[c])]
    zc = nav.z[c]
    k = (zc >= z - 0.6) & (zc <= z + 0.02) if below else (zc >= z - 0.02) & (zc <= z + 0.6)
    zc, c = zc[k], c[k]
    if len(zc) == 0:
        return (None, -1) if with_code else None
    j = int(np.argmax(zc) if below else np.argmin(zc))
    return (float(zc[j]), int(nav.code[c[j]])) if with_code else float(zc[j])


BUILT_FLOORS = ("slab", "foundation", "roof", "ramp", "stair")


def _is_building_floor(nav, z, code) -> bool:
    """A floor of the building: a built floor element, or any surface at a level's elevation (a terrace slab)."""
    if z is None:
        return False
    if code >= 0 and TYPES[code] in BUILT_FLOORS:
        return True
    el = [nav.sub.elevation(l) for l in nav.sub.level_order]
    return any(np.isfinite(e) and abs(z - e) <= 0.05 for e in el)


def _proj(poly, u):
    xy = np.asarray(poly.exterior.coords) if poly.geom_type == "Polygon" else \
        np.vstack([np.asarray(p.exterior.coords) for p in poly.geoms])
    v = xy @ u
    return float(v.min()), float(v.max())


def _headroom(nav, pts):
    """Clear height straight up from each point, and the element it meets (built elements only: terrain over a
    tread is cut away). An upward face of a closed solid means the point is inside that solid (two elements overlap
    there): it is no ceiling, so it is passed."""
    n = len(pts)
    out, by = np.full(n, np.inf), [None] * n
    scene = getattr(nav, "scene_b", nav.scene)
    ray, dist, el, nz = _cast(scene, pts, np.tile([0.0, 0.0, 1.0], (n, 1)), multiple=True)
    if len(ray) == 0:
        return out, by
    els = nav.sub.elements
    solid = np.array([bool(els[i].is_solid) if i in els else False for i in scene.ids])
    inside = (nz > 0.1) & (el >= 0) & (solid[np.clip(el, 0, None)] if len(solid) else False)
    keep = (dist >= -1e-9) & ~inside
    for r, d, e in zip(ray[keep], np.maximum(dist[keep], 0.0), el[keep]):
        if d < out[r]:
            out[r], by[r] = float(d), (scene.ids[e] if e >= 0 else "the ground")
    return out, by


def _lowest_headroom(hd, hit):
    """The least clear height over the treads and what is there; (inf, None) when nothing is above."""
    k = int(np.argmin(hd))
    return (float(hd[k]), hit[k]) if math.isfinite(hd[k]) else (math.inf, None)


def measure_stair(nav, eids, cfg) -> dict:
    """Step-by-step measurement of one stair (a group of touching stair elements)."""
    els = [nav.el_index[e] for e in eids if e in nav.el_index]
    tr = _treads(nav, eids)
    res = {"ids": eids, "n_treads": len(tr)}
    if not tr:
        res["error"] = "no tread surfaces"
        return res
    zb, cb = _adjacent_floor(nav, tr[0]["poly"], tr[0]["z"], els, True, with_code=True)
    if zb is not None and zb >= tr[0]["z"] - 0.02:
        tr = tr[1:]
    zt, ct = _adjacent_floor(nav, tr[-1]["poly"], tr[-1]["z"], els, False, with_code=True) if tr else (None, -1)
    if tr and zt is not None and zt <= tr[-1]["z"] + 0.02:
        tr = tr[:-1]
    # garden steps: neither end at a floor of the building (terrain or site works at no level's height)
    res["landscape"] = not (_is_building_floor(nav, zb, cb) or _is_building_floor(nav, zt, ct))
    if not tr:
        res["error"] = "no treads between the floors"
        return res
    seq = [{"z": zb, "kind": "floor"}] + [dict(t, kind="landing" if t["landing"] else "tread") for t in tr] \
        + [{"z": zt, "kind": "floor"}]
    res["connects"] = zb is not None and zt is not None
    if zb is None:
        seq = seq[1:]
    if zt is None:
        seq = seq[:-1]
    zs = np.array([s["z"] for s in seq])
    risers = np.diff(zs)
    res["risers"] = risers
    res["bottom"], res["top"] = zb, zt
    # flights between floors and landings
    stops = [i for i, s in enumerate(seq) if s["kind"] != "tread"]
    if seq[0]["kind"] == "tread":
        stops = [0] + stops
    if seq[-1]["kind"] == "tread":
        stops = stops + [len(seq) - 1]
    flights = [(a, b) for a, b in zip(stops[:-1], stops[1:]) if b > a]
    res["flight_risers"] = [b - a for a, b in flights]
    res["flight_rises"] = [float(zs[b] - zs[a]) for a, b in flights]
    goings, widths = {}, []
    hpts, hidx = [], []
    for a, b in flights:
        tix = [i for i in range(a, b + 1) if seq[i]["kind"] == "tread"]
        if not tix:
            continue
        cs = np.array([seq[i]["c"] for i in tix])
        u_flight = None
        if len(tix) >= 2:
            v = cs[-1] - cs[0]
            if np.linalg.norm(v) > 1e-6:
                v = v / np.linalg.norm(v)
                perp = np.abs((cs - cs[0]) @ np.array([-v[1], v[0]]))
                if perp.max() < 0.15:
                    u_flight = v
        for k, i in enumerate(tix):
            t = seq[i]
            nxt = seq[i + 1] if i + 1 < len(seq) else None
            if u_flight is not None:
                u = u_flight
            elif nxt is not None and "c" in nxt and np.linalg.norm(nxt["c"] - t["c"]) > 1e-6:
                u = (nxt["c"] - t["c"]) / np.linalg.norm(nxt["c"] - t["c"])
            elif k > 0:
                u = (t["c"] - seq[tix[k - 1]]["c"]) / max(1e-9, np.linalg.norm(t["c"] - seq[tix[k - 1]]["c"]))
            else:
                u = None
            if u is None:  # a lone step: its short side is the going
                goings[i] = t["short"]
                continue
            s0, s1 = _proj(t["poly"], u)
            if nxt is not None and "poly" in nxt:
                goings[i] = _proj(nxt["poly"], u)[0] - s0      # nosing to nosing
            else:
                goings[i] = s1 - s0                             # last tread: its own depth
            up = np.array([-u[1], u[0]])
            p0, p1 = _proj(t["poly"], up)
            widths.append((i, p1 - p0, t["c"], up, t["z"]))
            mid = t["c"] + u * (s0 - t["c"] @ u + 0.03)
            half = max(0.0, (p1 - p0) / 2 - 0.3)   # headroom over the walking width, clear of handrails
                                                   # (which may project about 0.11 m into it, IRC R311.7.2)
            for off in (-half, 0.0, half):
                q = mid + up * off
                hpts.append([q[0], q[1], t["z"] + 0.02])
                hidx.append(i)
    # clear width: tread extent across, and the gap between walls and guards across the tread
    wmin = math.inf
    if widths:
        P = np.array([[c[0], c[1], z] for _, _, c, _, z in widths])
        D = np.array([[up[0], up[1], 0.0] for _, _, _, up, _ in widths])
        scene = getattr(nav, "scene_b", nav.scene)    # built elements only: terrain over a tread is cut away
        for hh in (0.5, 1.5):
            Q = P.copy()
            Q[:, 2] += hh
            f = np.minimum(_first_dist(scene, Q, D), 5.0)
            b = np.minimum(_first_dist(scene, Q, -D), 5.0)
            for k, (_, ext, _, _, _) in enumerate(widths):
                wmin = min(wmin, ext, f[k] + b[k])
    res["width"] = wmin
    if hpts:
        res["headroom"], res["headroom_by"] = _lowest_headroom(*_headroom(nav, np.array(hpts)))
    else:
        res["headroom"] = math.inf
    # steps: riser k leads onto seq[k+1]; its going is that tread's
    steps = []
    for k, r in enumerate(risers):
        steps.append((float(r), goings.get(k + 1)))
    res["steps"] = steps
    res["z_range"] = (float(zs[0]), float(zs[-1]))
    res["center"] = np.mean([t["c"] for t in tr], axis=0)
    return res


def _score_stair(res, cfg, width_need):
    if "error" in res:
        return 0.0, res["error"]
    rmax, gmin = float(cfg.get("riser_max", 9)), float(cfg.get("going_min", 0))
    bl = cfg.get("blondel")
    ok = []
    for r, g in res["steps"]:
        good = 0.03 <= r <= rmax + 1e-4
        if g is not None:
            good &= g >= gmin - 1e-4
            if bl:
                good &= float(bl[0]) - 1e-4 <= 2 * r + g <= float(bl[1]) + 1e-4
        ok.append(good)
    frac = float(np.mean(ok)) if ok else 0.0
    rs = np.array([r for r, _ in res["steps"]])
    if len(rs) == 0:
        return 0.0, f"{'+'.join(res['ids'])[:40]}: no risers measured"
    spread = float(rs.max() - rs.min()) if len(rs) else 0.0   # reported, not judged: no rule states it
    f_flight = 1.0
    if cfg.get("risers_per_flight_max"):
        mx = max(res["flight_risers"] or [0])
        f_flight *= ramp_score(mx, float(cfg["risers_per_flight_max"]), float(cfg["risers_per_flight_max"]) + 4)
    if cfg.get("rise_between_landings_max"):
        mx = max(res["flight_rises"] or [0.0])
        f_flight *= ramp_score(mx, float(cfg["rise_between_landings_max"]), float(cfg["rise_between_landings_max"]) + 0.6)
    # inf: nothing above the treads (open sky) or nothing across them to measure; neither is a defect
    s_w = 1.0 if math.isinf(res["width"]) else ramp_score(res["width"], width_need, width_need - 0.15)
    hneed = float(cfg.get("headroom_min", 2.0))
    s_h = 1.0 if math.isinf(res["headroom"]) else ramp_score(res["headroom"], hneed, hneed - 0.25)
    # A stair that links no two floors (garden steps, steps down to the water) is still measured, but not
    # failed for it: whether the floors are linked is the 'Levels connected' check.
    score = frac * f_flight * s_w * s_h
    gs = [g for _, g in res["steps"] if g is not None]
    mm = lambda lo, hi: f"{lo * 1000:.0f} mm" if round(lo * 1000) == round(hi * 1000) else f"{lo * 1000:.0f}-{hi * 1000:.0f} mm"
    limits = ", ".join(x for x in (f"riser at most {rmax * 1000:.0f} mm" if "riser_max" in cfg else "",
                                   f"going at least {gmin * 1000:.0f} mm" if "going_min" in cfg else "",
                                   f"2R+G {float(bl[0]) * 1000:.0f}-{float(bl[1]) * 1000:.0f} mm" if bl else "") if x)
    two_rg = [2 * r + g for r, g in res["steps"] if g is not None]
    fmax = cfg.get("risers_per_flight_max")
    problems = []
    if frac < 1.0:
        problems.append(f"{len(ok) - sum(ok)} step(s) outside the limits")
    if f_flight < 1.0:
        problems.append("flight too long between landings")
    if s_w < 1.0:
        problems.append("too narrow")
    if s_h < 1.0:
        by = res.get("headroom_by")
        problems.append("too little headroom" + (f": {by} is {res['headroom']:.2f} m above a tread" if by else ""))
    det = (f"{'+'.join(res['ids'])[:40]}: {len(rs)} risers of {mm(rs.min(), rs.max())}"
           + (f" (they differ by {spread * 1000:.0f} mm; reported, not judged)" if spread > 0.01 else "")
           + (f", goings {mm(min(gs), max(gs))}" if gs else "")
           + (f", 2R+G {mm(min(two_rg), max(two_rg))}" if two_rg and bl else "")
           + f"; {sum(ok)} of {len(ok)} steps within the limits" + (f" ({limits})" if limits else "")
           + f"; risers per flight {', '.join(str(x) for x in res['flight_risers'])}"
           + (f" (at most {fmax})" if fmax else "")
           + ("; clear width not limited by walls or guards" if math.isinf(res["width"])
              else f"; clear width {res['width']:.2f} m (needs {width_need:.2f} m)")
           + ("; open above" if math.isinf(res["headroom"])
              else f"; headroom {res['headroom']:.2f} m (needs {hneed:.2f} m)")
           + ("" if res.get("connects") else "; it links no two floors (not held against it here; see Levels connected)")
           + (f". Fails: {'; '.join(problems)}" if problems else ". Within the limits"))
    return score, det


def check_stairs(nav: NavGraph, w: dict) -> list:
    import shapely

    cfg = _section(w, "stairs")
    if not cfg:
        return []
    src = cfg.get("source", "regulations B")
    groups = _stair_groups(nav)
    nlev = len([l for l in nav.sub.level_order if any(s.level == l for s in nav.sub.spaces.values())])
    if not groups:
        if nlev > 1:
            return [Check("Stairs", GROUP, 0.0, f"{nlev} levels but no stair elements", source=src)]
        return [_na("Stairs", src, "no stairs, one level")]
    scores, parts, garden = [], [], []
    stair_spaces = [s for s in nav.sub.spaces.values() if s.type == "stair" and s.polygon is not None]
    for eids in groups:
        res = measure_stair(nav, eids, cfg)
        if res.get("landscape"):
            garden.append("+".join(eids)[:40])
            continue
        need = float(cfg.get("width_min", 0.9))
        if cfg.get("width_min_staff") and "center" in res:
            c = res["center"]
            over = [s for s in stair_spaces if shapely.contains_xy(s.polygon, c[0], c[1])]
            if over and all(s.user == "staff" for s in over):
                need = float(cfg["width_min_staff"])
        sc, det = _score_stair(res, cfg, need)
        scores.append(sc)
        parts.append(det)
    note = (f" Not judged: {len(garden)} garden steps linking no floor of the building ({', '.join(garden[:6])})."
            if garden else "")
    if not scores:
        return [_na("Stairs", src, "only garden steps, linking no floor of the building." + note)]
    det = f"{len(scores)} stairs measured step by step from their treads. " + " | ".join(parts) + note
    return [Check("Stairs", GROUP, float(np.mean(scores)), det, value=float(np.mean(scores)), source=src)]


def check_levels(nav: NavGraph, w: dict) -> list:
    src = (w.get("reach") or {}).get("source", "regulations B")
    sub = nav.sub
    levels = [l for l in sub.level_order if any(s.level == l for s in sub.spaces.values())]
    if len(levels) < 2:
        return [_na("Levels connected", src, "one level")]
    ok, parts = [], []
    for a, b in zip(levels[:-1], levels[1:]):
        na, nb = nav.level_nodes(a), nav.level_nodes(b)
        conn = len(na) > 0 and len(nb) > 0 and bool(np.intersect1d(nav.comp[na], nav.comp[nb]).size)
        ok.append(conn)
        parts.append(f"{a}-{b} {'walkable' if conn else 'not connected'}")
    frac = float(np.mean(ok))
    return [Check("Levels connected", GROUP, frac, "walkable route between consecutive levels: " + ", ".join(parts),
                  value=frac, source=src)]


def check_ramps(nav: NavGraph, w: dict) -> list:
    cfg = _section(w, "ramps")
    if not cfg:
        return []
    src = cfg.get("source", "regulations B")
    ramps = [e for e in nav.elements.values() if e.type == "ramp" and len(e.mesh.faces)]
    if not ramps:
        return [_na("Ramps", src, "no ramp elements")]
    cos_w = math.cos(math.radians(nav.cfg["max_slope_deg"]))
    smax = float(cfg["slope_max"])
    scores, parts = [], []
    for e in ramps:
        m = e.mesh
        nz = m.face_normals[:, 2]
        sl = (nz >= cos_w) & (nz < math.cos(math.radians(0.6)))
        if not sl.any() or m.area_faces[sl].sum() < 0.1:
            parts.append(f"{e.id}: no sloped walking surface")
            continue
        a = m.area_faces[sl]
        slopes = np.tan(np.arccos(np.clip(nz[sl], -1, 1)))
        big = a >= 0.1 * a.max()                 # the main faces; a surface split into many faces has none over 10% of the sum
        slope = float(slopes[big].max())
        k = np.argmax(np.where(big, a, 0))
        g = m.face_normals[sl][k, :2]
        g = g / max(1e-9, np.linalg.norm(g))
        up = np.array([-g[1], g[0]])
        xy = m.triangles[sl][:, :, :2].reshape(-1, 2)
        width = float((xy @ up).max() - (xy @ up).min())
        c = m.triangles[sl][k].mean(axis=0)
        for hh in (0.5,):
            P = np.array([[c[0], c[1], c[2] + hh]])
            D = np.array([[up[0], up[1], 0.0]])
            width = min(width, float(min(_first_dist(nav.scene, P, D)[0], 5) + min(_first_dist(nav.scene, P, -D)[0], 5)))
        sc = ramp_score(slope, smax, smax * 1.5)
        txt = f"{e.id}: slope 1:{1 / max(slope, 1e-6):.1f}"
        if cfg.get("width_min"):
            sc *= ramp_score(width, float(cfg["width_min"]), float(cfg["width_min"]) - 0.2)
            txt += f", width {width:.2f}"
        scores.append(sc)
        parts.append(txt)
    if not scores:
        return [_na("Ramps", src, "; ".join(parts))]
    det = f"limit 1:{1 / smax:.0f}" + (f", width >= {float(cfg['width_min']):.2f}" if cfg.get("width_min") else "") \
        + ": " + "; ".join(parts)
    return [Check("Ramps", GROUP, float(np.mean(scores)), det, source=src)]


# ------------------------------------------------------------------ guards
GUARD_NAME, GAP_NAME = "Guards at drops", "Guard openings (gaps)"
_FEATURE_SKIP = ("woods", "orchard", "cliff", "rock_shelf")


def _site_prisms(nav) -> list:
    """Site features standing above the terrain grid (the stream boulder): (plan polygon + 0.05 m, top z, id).
    The terrain grid does not carry them, so a drop search would fall through them to the ground beneath."""
    from shapely.geometry import Polygon

    out = []
    for f in (getattr(nav.site, "features", None) or []):
        if str(f.get("kind", "")) in _FEATURE_SKIP or f.get("top_z") is None or not f.get("polygon"):
            continue
        try:
            poly, top = Polygon(f["polygon"]), float(f["top_z"])
            c = poly.representative_point()
            g = float(np.asarray(nav.site.ground_z(np.array([c.x]), np.array([c.y])), dtype=float).ravel()[0])
        except Exception:
            continue
        if not np.isfinite(g) or top > g + 0.05:
            out.append((poly.buffer(0.05, join_style=2), top, str(f.get("id", f.get("kind", "feature")))))
    return out


def _first_surface(nav, P):
    """One ray straight down from each point P: (surface z, source, element). The first face that is not steep
    is the surface; if it faces down on a closed solid the point is inside that solid (surface = P's own z).
    source: 0 built, 1 terrain or site ground (when nothing is hit), 3 nothing at all."""
    n = len(P)
    s, src, sel = np.full(n, np.nan), np.full(n, 3), np.full(n, -1)
    ray, dist, el, nz = _cast(nav.scene, P, np.tile([0.0, 0.0, -1.0], (n, 1)), multiple=True)
    m = np.abs(nz) > 0.5
    ray, dist, el, nz = ray[m], dist[m], el[m], nz[m]
    if len(ray):
        o = np.lexsort((dist, ray))
        ray, dist, el, nz = ray[o], dist[o], el[o], nz[o]
        f = np.r_[True, ray[1:] != ray[:-1]]
        ray, dist, el, nz = ray[f], dist[f], el[f], nz[f]
        inside = (nz < -0.5) & nav.wt_of(el)
        s[ray] = np.where(inside, P[ray, 2], P[ray, 2] - dist)
        src[ray] = np.where(el == TERRAIN, 1, 0)
        sel[ray] = el
    miss = ~np.isfinite(s)
    if miss.any() and nav.site is not None:
        try:
            g = np.asarray(nav.site.ground_z(P[miss, 0], P[miss, 1]), dtype=float)
            s[miss] = g
            src[np.nonzero(miss)[0][np.isfinite(g)]] = 1
        except Exception:
            pass
    return s, src, sel


def _drops(nav, S, DX, K, prisms):
    """Lowest surface within K cells out from each edge node S in direction DX: (drop, source, element, column xy).
    Each probe column is read by one ray down from a step above the edge: a fixture, lid or tank top under the edge's
    level is landed on; a column filled by a solid at the edge's level has no drop. source 2: a site feature."""
    import shapely

    n, step = len(S), nav.cfg["max_step"]
    z0 = nav.z[S]
    lowest, ksrc, kel = np.full(n, np.inf), np.full(n, 3), np.full(n, -1)
    kxy = np.zeros((n, 2))
    for k in range(1, K + 1):
        cx, cy = nav.cell_xy(nav.ix[S] + k * DX[:, 0].astype(int), nav.iy[S] + k * DX[:, 1].astype(int))
        s, src, el = _first_surface(nav, np.column_stack([cx, cy, z0 + step + 1e-3]))
        for poly, top, _ in prisms:
            hit = shapely.contains_xy(poly, cx, cy) & (~np.isfinite(s) | (s < top))
            s[hit] = np.minimum(top, z0[hit])
            src[hit] = 2
        s = np.where(np.isfinite(s), s, -1e3)
        b = s < lowest
        lowest[b], ksrc[b], kel[b] = s[b], src[b], el[b]
        kxy[b] = np.column_stack([cx, cy])[b]
    return z0 - lowest, ksrc, kel, kxy


def _safe_rows(nav, S, DX, K, hz, trigger):
    """(len(S), len(hz)): a horizontal ray at that height over the edge is closed when every surface under it within
    the probe is no more than `trigger` below the edge (a floor beyond a closed upstand: nothing to fall down)."""
    m = len(S)
    z0 = nav.z[S]
    low = np.full((m, len(hz)), np.inf)
    for k in range(1, K + 1):
        cx, cy = nav.cell_xy(nav.ix[S] + k * DX[:, 0].astype(int), nav.iy[S] + k * DX[:, 1].astype(int))
        P = np.column_stack([np.repeat(cx, len(hz)), np.repeat(cy, len(hz)), (z0[:, None] + hz[None, :]).ravel()])
        s, _, _ = _first_surface(nav, P)
        low = np.minimum(low, np.where(np.isfinite(s), s, -1e3).reshape(m, len(hz)))
    return (z0[:, None] - low) <= trigger + 1e-6


def _edge_chains(nav, S, DX):
    """Edge cells in runs along one straight edge: same face and line, adjacent, within a step in height (a stair's
    side is one run); stacked edges on the same line at other heights are other runs. Cells ascend along the edge."""
    n = len(S)
    if n == 0:
        return []
    dx, dy = DX[:, 0].astype(int), DX[:, 1].astype(int)
    line = np.where(dx != 0, nav.ix[S], nav.iy[S])
    pos = np.where(dx != 0, nav.iy[S], nav.ix[S])
    z = nav.z[S]
    step = nav.cfg["max_step"]
    at = {}
    for i in range(n):
        at.setdefault((dx[i], dy[i], line[i], pos[i]), []).append(i)
    cand = sorted((abs(z[i] - z[j]), i, j) for i in range(n) for j in at.get((dx[i], dy[i], line[i], pos[i] + 1), ())
                  if abs(z[i] - z[j]) <= step + 1e-9)
    nxt, prv = np.full(n, -1), np.full(n, -1)
    for _, i, j in cand:                  # the closest heights link first
        if nxt[i] < 0 and prv[j] < 0:
            nxt[i], prv[j] = j, i
    chains = []
    for i in np.argsort(pos, kind="stable"):
        if prv[i] >= 0:
            continue
        ch = [int(i)]
        while nxt[ch[-1]] >= 0:
            ch.append(int(nxt[ch[-1]]))
        chains.append(ch)
    return chains


def _guard_eval(nav, B, hz, need_h, chains, flips, gaps, h, z0, H_thick=None, thick=None, zb=None):
    """Height and openings per edge cell from the blocked samples B (n, lateral, height).

    tall: the guard top (highest blocked sample) reaches need_h - 0.03 on >= 60 % of the cell, after dips in the top
    narrower than about 0.2 m along the edge are closed (a grey closing: a slot between panels is an opening, left to
    the gap test, while a sloped rail keeps its height). The closing runs on absolute heights and each sample reads
    the result from the walking surface directly below it (zb, (n, lateral); default
    the cell's own surface z0): along a stair, from the tread under that point of the guard.
    gap: a sphere passes where the free elevation holds a disc wider than the limit (diameter read as 2 e - 0.0225 m
    from the distance e to the nearest blocked sample); "fail" only when even the smallest opening the samples allow
    (one sample spacing less towards the nearest blocked sample: 0.01 m along the edge, 0.025 m in height) is over
    limit + 0.015 m, one cell more where the free area meets the end of the edge (a joint the grid cannot place);
    "nv" in between."""
    from scipy.ndimage import distance_transform_edt, grey_closing

    n, nl, _ = B.shape
    zb = np.repeat(np.asarray(z0, dtype=float)[:, None], nl, axis=1) if zb is None else zb
    top = np.where(B.any(axis=2), hz[np.argmax(np.where(B, hz[None, None, :], -1), axis=2)], 0.0)
    tall = np.zeros(n, dtype=bool)
    rel = np.zeros((n, nl))                   # the guard top as read over the walking surface below each sample
    gap_fail = np.zeros(n, dtype=bool)
    gap_nv = np.zeros(n, dtype=bool)
    lim = np.array([next((g for a, g in gaps if hh <= a + 1e-9), gaps[-1][1]) for hh in hz])
    dl = h / nl
    win = 2 * int(round(0.10 / dl)) + 1
    end_px = int(round(0.10 / dl))
    for ch in chains:
        tops = np.concatenate([(top[i][::-1] if flips[i] else top[i]) + z0[i] for i in ch])
        tops_f = grey_closing(tops, size=win, mode="nearest")
        for c, i in enumerate(ch):
            seg = tops_f[c * nl:(c + 1) * nl] - (zb[i][::-1] if flips[i] else zb[i])
            rel[i] = seg
            tall[i] = (seg >= need_h[i] - 0.03).mean() >= 0.6
            if not tall[i] and H_thick and thick is not None and thick[i]:
                tall[i] = (seg >= float(H_thick) - 0.03).mean() >= 0.6
        img = []
        for i in ch:
            b = B[i].T.copy()
            b[hz > need_h[i] + 1e-9] = True
            img.append(b[:, ::-1] if flips[i] else b)
        free = ~np.concatenate(img, axis=1)
        if not free.any():
            continue
        e, (ir, ic) = distance_transform_edt(np.pad(free, 1, constant_values=False), sampling=(0.025, dl),
                                             return_indices=True)
        rr, cc = np.indices(e.shape)
        # the sample spacing towards the nearest blocked sample: the true opening may be that much smaller
        s = np.where(np.abs(rr - ir) * 0.025 > np.abs(cc - ic) * dl, 0.025, dl)[1:-1, 1:-1]
        e = e[1:-1, 1:-1]
        cols = np.arange(free.shape[1])
        near_end = (cols < end_px) | (cols >= free.shape[1] - end_px)
        fail = 2 * (e - s) > lim[:, None] + 0.015 + np.where(near_end, h, 0.0)[None, :] + 1e-9
        nv = (2 * e - 0.0225 >= lim[:, None] - 1e-9) & ~fail
        for c in np.unique(np.nonzero(fail.any(axis=0))[0] // nl):
            gap_fail[ch[c]] = True
        for c in np.unique(np.nonzero(nv.any(axis=0))[0] // nl):
            gap_nv[ch[c]] = True
    return tall, gap_fail, gap_nv & ~gap_fail, rel


def _water_mask(nav, idx, land_xy, access_height):
    """Edges of a way into the water, which the rules given do not address: an edge at the water (within water_reach
    of it, no more than water_step above its normal level), or an edge of an open space or an outdoor surface (a
    bathing stage, a swim landing) whose drop lands in the water, no more than `access_height` above its level."""
    import shapely

    out = np.zeros(len(idx), dtype=bool)
    lab = nav.label[idx]
    outdoor = (lab < 0) | np.isin(nav.space_types[np.where(lab >= 0, lab, -1)], list(OPEN_TYPES))
    for poly, wdef in _water(nav.site):
        lvl = wdef.get("normal_z")
        if lvl is None:
            continue
        g = poly.buffer(nav.cfg["water_reach"])
        out |= shapely.contains_xy(g, nav.x[idx], nav.y[idx]) & (nav.z[idx] <= float(lvl) + nav.cfg["water_step"])
        out |= outdoor & shapely.contains_xy(poly, land_xy[:, 0], land_xy[:, 1]) \
            & (nav.z[idx] <= float(lvl) + access_height)
    return out


def _guard_dist(scene, origins, dirs, maxd):
    """_first_dist for the guard's elevation rays. A first hit a hair behind the origin (an origin on the face of a
    solid behind it, rounded onto that face in float32) is the only hit a single-hit cast returns, and dropping it
    reads the ray as open: such a ray is cast again from 1 mm on, so what stands in front of it counts (6MrRcUP: rays
    from the face of a stair stringer read open through the solid balustrade 0.1 m in front)."""
    out = np.full(len(origins), np.inf)
    ray, dist, _, _ = _cast(scene, origins, dirs)
    ok = dist >= -1e-9
    out[ray[ok]] = np.maximum(dist[ok], 0.0)
    redo = ray[~ok]
    if len(redo):
        nudge = 1e-3
        ray2, dist2, _, _ = _cast(scene, origins[redo] + dirs[redo] * nudge, dirs[redo])
        ok2 = dist2 >= -1e-9
        out[redo[ray2[ok2]]] = dist2[ok2] + nudge
    out[out > maxd] = np.inf
    return out


def _el_name(nav, el) -> str:
    if el == TERRAIN:
        return "terrain"
    if el < 0:
        return "nothing"
    return str(nav.scene.ids[int(el)])


def _runs(chains, bad):
    """Maximal runs of bad cells along each chain: (chain index, start, stop) with stop exclusive."""
    out = []
    for ci, ch in enumerate(chains):
        f = np.array([bad[i] for i in ch], dtype=bool)
        if not f.any():
            continue
        d = np.diff(np.r_[0, f.astype(int), 0])
        for a, b in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
            out.append((ci, int(a), int(b)))
    return out


def _classify_runs(chains, bad, unsure, h):
    """(clear-fail runs as lists of cells, cells not verified) for a per-cell failure mask. Cells flagged unsure
    are not verified; so is a run of 0.10 m or less at a corner or the end of an edge (a joint the grid cannot
    place). Every other run fails."""
    bad = np.asarray(bad, dtype=bool)
    unsure = np.asarray(unsure, dtype=bool)
    clear_runs, nv_cells = [], bad & unsure
    for ci, a, b in _runs(chains, bad & ~unsure):
        ch = chains[ci]
        if (b - a) * h <= 0.10 + 1e-6 and (a == 0 or b == len(ch)):
            nv_cells[ch[a:b]] = True
        else:
            clear_runs.append(list(ch[a:b]))
    return clear_runs, nv_cells


def check_guards(nav: NavGraph, w: dict) -> list:
    """Every reachable edge that drops more than `trigger` within `probe` has a guard `height` tall without
    openings a sphere of the gap limit passes through.

    FAIL needs a clear failure: a run of edge longer than 0.10 m (or not at the end of an edge), dropping at least
    0.10 m more than the trigger to a built surface (0.25 m to terrain or a site feature), not a way into the water
    (see _water_mask; spec guards.water_access_height, default 3.5 m), guarded lower than required or with an
    opening over limit + 0.015 m. Runs short of that are not verified."""
    cfg = _section(w, "guards")
    if not cfg:
        return []
    src = cfg.get("source", "regulations A")
    h, step = nav.h, nav.cfg["max_step"]
    trigger, probe = float(cfg["trigger"]), float(cfg.get("probe", 0.5))
    H = float(cfg["height"])
    H_stair = float(cfg.get("height_stair", H))
    H_thick, thick_min = cfg.get("height_thick"), cfg.get("thick_min")
    gaps = sorted([(float(a), float(b)) for a, b in (cfg.get("gaps") or [[99.0, 0.10]])])
    split = bool(cfg.get("split_gaps"))
    # surfaces under the terrain (buried pipes, footings) are not walked on: the design does not show their cover
    buried = nav.terr_over > step + 1e-6
    considered = (nav.reach_raw | (nav.label >= 0)) & ~(nav.code == T["terrain"]) & ~buried
    nodes = np.nonzero(considered)[0]
    K = max(1, int(round(probe / h)))
    prisms = _site_prisms(nav)
    parts = []
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        j = nav.neighbour(dx, dy, nodes=nodes)
        miss = nodes[j < 0]
        if len(miss) == 0:
            continue
        D2 = np.tile([float(dx), float(dy)], (len(miss), 1))
        drop, dsrc, del_, dxy = _drops(nav, miss, D2, K, prisms)
        need = drop > trigger + 1e-6
        if need.any():
            parts.append((miss[need], D2[need], drop[need], dsrc[need], del_[need], dxy[need]))
    if not parts:
        return [Check(GUARD_NAME, GROUP, 1.0, f"no reachable edge drops more than {trigger:.2f} m within {probe:.2f} m",
                      value=0.0, source=src, passed=True)]
    S = np.concatenate([p[0] for p in parts])
    DX = np.column_stack([np.concatenate([p[1] for p in parts]), np.zeros(len(S))])
    drop = np.concatenate([p[2] for p in parts])
    dsrc = np.concatenate([p[3] for p in parts])
    del_ = np.concatenate([p[4] for p in parts])
    dxy = np.concatenate([p[5] for p in parts])
    # rays start half a cell back inside the walkable area, so a guard face on the cell centre is still met
    base = np.column_stack([nav.x[S], nav.y[S], nav.z[S]]) - DX * (h / 2)
    maxd = (K + 1.5) * h
    # an edge closed by a wall (taller than a person can see over) is not an open side
    hi = base.copy()
    hi[:, 2] += nav.cfg["body_height"] - 0.15
    keep = ~np.isfinite(_first_dist(nav.scene, hi, DX, maxd))
    S, DX, base, drop, dsrc, del_, dxy = S[keep], DX[keep], base[keep], drop[keep], dsrc[keep], del_[keep], dxy[keep]
    n = len(S)
    if not n:
        return [Check(GUARD_NAME, GROUP, 1.0, f"every edge dropping more than {trigger:.2f} m is closed by walls",
                      value=0.0, source=src, passed=True)]
    # stair guards are measured from the tread at the edge (the walking surface directly below the guard)
    need_h = np.where(nav.code[S] == T["stair"], H_stair, H)
    # the guard's elevation, finely: 10 rays across each cell, every 0.025 m up to 0.30 m over the required height
    nl = 10
    lat = (np.arange(nl) + 0.5) / nl * h - h / 2
    hz = np.arange(0.05, need_h.max() + 0.301, 0.025)
    nzr = len(hz)
    perp = np.column_stack([-DX[:, 1], DX[:, 0], np.zeros(n)])
    O = np.repeat(base, nl * nzr, axis=0)
    O[:, :2] += np.tile(np.repeat(lat, nzr), n)[:, None] * np.repeat(perp, nl * nzr, axis=0)[:, :2]
    O[:, 2] += np.tile(hz, n * nl)
    B = np.isfinite(_guard_dist(nav.scene, O, np.repeat(DX, nl * nzr, axis=0), maxd)).reshape(n, nl, nzr)
    # no guard at or over the ceiling above the edge: a floor slab 1.30 m over a stair is not its guard's top
    over = (hz[None, :] >= nav.clear[S][:, None] - 1e-3)[:, None, :]
    B &= ~over
    # the walking surface directly below each lateral sample (a stair cell can straddle a nosing)
    Pz = np.repeat(np.column_stack([nav.x[S], nav.y[S], nav.z[S] + step + 0.01]), nl, axis=0)
    Pz[:, :2] += np.tile(lat, n)[:, None] * np.repeat(perp, nl, axis=0)[:, :2]
    zb = _first_surface(nav, Pz)[0].reshape(n, nl)
    zb = np.where(np.isfinite(zb) & (np.abs(zb - nav.z[S][:, None]) <= step + 1e-6), zb, nav.z[S][:, None])
    chains = _edge_chains(nav, S, DX)
    flips = np.where(DX[:, 1] != 0, perp[:, 0], perp[:, 1]) <= 0   # samples ascending along the edge
    thick = None
    if H_thick and thick_min:
        P = base.copy()
        P[:, 2] += float(H_thick) - 0.15
        ray, dist, _, _ = _cast(nav.scene, P, DX, multiple=True)
        thick = np.zeros(n, dtype=bool)
        for i in range(n):
            d = np.sort(dist[ray == i])
            thick[i] = len(d) >= 2 and d[0] <= maxd and d[1] - d[0] >= float(thick_min) - 0.02
    ev = lambda BB: _guard_eval(nav, BB, hz, need_h, chains, flips, gaps, h, nav.z[S], H_thick, thick, zb)
    tall, gfail, gnv, top = ev(B)
    bad = ~tall | gfail | gnv
    if bad.any():   # a free ray over a floor that goes on at the edge's level is closed (nothing to fall down)
        idx = np.nonzero(bad)[0]
        B2 = B.copy()
        B2[idx] |= _safe_rows(nav, S[idx], DX[idx], K, hz, trigger)[:, None, :]
        B2 &= ~over
        tall, gfail, gnv, top = ev(B2)
    # cells whose failure the grader cannot call: a drop just over the trigger, the water's edge
    margin = drop - trigger
    small = margin < np.where(dsrc == 0, 0.10, 0.25)
    water = _water_mask(nav, S, dxy, float(cfg.get("water_access_height", 3.5)))
    unsure = small | water

    def where(i):
        sp = nav.label[S[i]]
        return nav.space_ids[sp] if sp >= 0 else f"z {nav.z[S[i]]:.2f}"

    def run_text(run, why):
        i = run[len(run) // 2]
        xs, ys = nav.x[S[run]], nav.y[S[run]]
        face = {(1, 0): "+x", (-1, 0): "-x", (0, 1): "+y", (0, -1): "-y"}[(int(DX[i, 0]), int(DX[i, 1]))]
        P = np.tile(base[i], (3, 1))
        P[:, 2] += np.array([0.3, 0.6, need_h[i] - 0.03])
        r_, d_, e_, _ = _cast(nav.scene, P, np.tile(DX[i], (3, 1)))
        met = sorted({_el_name(nav, e) for e, d in zip(e_, d_) if d <= maxd})
        return (f"{len(run) * h:.1f} m {why} on the {face} side of {where(i)} ({_el_name(nav, nav.el[S[i]])}) at "
                f"x {xs.min():.1f}-{xs.max():.1f} y {ys.min():.1f}-{ys.max():.1f} z {nav.z[S[i]]:.2f}: drop "
                f"{drop[run].max():.2f} m to {_el_name(nav, del_[i]) if dsrc[i] != 2 else 'site feature'}, guard top "
                f"{float(np.percentile(top[run], 40)):.2f} m (reached by 60 % of the run) of {need_h[i]:.2f} m needed"
                + (f", met {', '.join(met[:4])}" if met else ", nothing met"))

    def nv_text(nv_cells):
        k = np.nonzero(nv_cells)[0]
        if not len(k):
            return ""
        parts_ = []
        for lab, m in (("drop within the tolerance of the trigger", small[k]), ("at the water", water[k]),
                       ("short run at a corner or the end of an edge", ~small[k] & ~water[k])):
            if m.any():
                i = k[m][0]
                parts_.append(f"{m.sum() * h:.1f} m {lab} (e.g. {where(i)} at {nav.x[S[i]]:.1f}, {nav.y[S[i]]:.1f})")
        return "; ".join(parts_)

    def verdict(name, bad_cells, base_det, why_fn, total):
        runs, nv_cells = _classify_runs(chains, bad_cells, unsure, h)
        nfail = int(sum(len(r) for r in runs))
        score = 1.0 - nfail / max(total, 1)
        det = base_det
        if runs:
            runs.sort(key=lambda r: (-len(r), -drop[r].max()))
            det += f"; unguarded {nfail * h:.1f} m in {len(runs)} run(s), worst " + run_text(runs[0], why_fn(runs[0]))
            if nv_cells.any():
                det += "; also not verified: " + nv_text(nv_cells)
            return Check(name, GROUP, score, det, value=nfail * h, source=src, passed=False)
        if nv_cells.any():
            return _nv(name, src, f"{nv_text(nv_cells)}; {base_det}", score=score, value=0.0)
        return Check(name, GROUP, 1.0, det, value=0.0, source=src, passed=True)

    L = n * h
    lim_txt = ", ".join(f"{g:.2f} m up to {a:.2f} m" if a < 50 else f"{g:.2f} m above" for a, g in gaps)
    if not split:
        bad_cells = ~tall | gfail | gnv
        det = (f"{L:.1f} m of reachable edges drop more than {trigger:.2f} m within {probe:.2f} m; "
               f"{(~bad_cells).sum() * h:.1f} m guarded to {H:.2f} m without gaps ({lim_txt})")
        why = lambda r: "too low or open" if (~tall[r]).any() else "with an opening over the limit"
        # an opening within the tolerance band alone is not verified, never failed
        bad_fail = ~tall | gfail
        runs_det = verdict(GUARD_NAME, bad_fail, det, why, n)
        if runs_det.passed is True and gnv.any():
            return [_nv(GUARD_NAME, src, f"{gnv.sum() * h:.1f} m of guard has an opening within 0.015 m of the "
                                         f"limit ({lim_txt}); {det}", score=1.0, value=0.0)]
        return [runs_det]
    # height and openings apart (spec guards.split_gaps; safety.py admits each on its own)
    det_h = (f"{L:.1f} m of reachable edges drop more than {trigger:.2f} m within {probe:.2f} m; "
             f"{tall.sum() * h:.1f} m guarded to {H:.2f} m")
    out = [verdict(GUARD_NAME, ~tall, det_h, lambda r: "too low or open", n)]
    nt = int(tall.sum())
    if nt:
        det_g = (f"{nt * h:.1f} m of guard tall enough; {(tall & gfail).sum() * h:.1f} m lets a sphere through "
                 f"({lim_txt}, by more than 0.015 m)")
        g = verdict(GAP_NAME, tall & gfail, det_g, lambda r: "with an opening over the limit + 0.015 m", nt)
        if g.passed is True and (tall & gnv).any():
            g = _nv(GAP_NAME, src, f"{(tall & gnv).sum() * h:.1f} m of guard has an opening within 0.015 m of the "
                                   f"limit; {det_g}", score=1.0, value=0.0)
        out.append(g)
    return out


# ------------------------------------------------------------------ routes
def select_spaces(sub, sel) -> list:
    """Space ids matching a selector: an id, a list (union), or a dict of ids / types / users / name (regex) /
    level, all of which must match; {all: true} matches every space; `not` removes a selector's matches."""
    if sel is None:
        return []
    if isinstance(sel, (list, tuple)):
        out = []
        for s in sel:
            out += [x for x in select_spaces(sub, s) if x not in out]
        return out
    if isinstance(sel, str):
        return [sel] if sel in sub.spaces else []
    if not isinstance(sel, dict):
        return []
    out = []
    for sid, sp in sub.spaces.items():
        if not sel.get("all"):
            if "ids" in sel and sid not in [str(i) for i in sel["ids"]]:
                continue
            if "types" in sel and sp.type not in sel["types"]:
                continue
            if "users" in sel and sp.user not in [str(u).lower() for u in sel["users"]]:
                continue
            if "level" in sel and sp.level != str(sel["level"]):
                continue
            if "name" in sel and not re.search(str(sel["name"]), sp.name, re.I):
                continue
            if not any(k in sel for k in ("ids", "types", "users", "level", "name")):
                continue
        out.append(sid)
    if sel.get("not") is not None:
        no = set(select_spaces(sub, sel["not"]))
        out = [s for s in out if s not in no]
    return out


def _water_nodes(nav):
    import shapely

    cfg = nav.cfg
    out = np.zeros(nav.N, dtype=bool)
    for poly, wdef in _water(nav.site):
        lvl = wdef.get("normal_z")
        if lvl is None:
            continue
        g = poly.buffer(cfg["water_reach"])
        m = shapely.contains_xy(g, nav.x, nav.y) & (nav.z <= float(lvl) + cfg["water_step"]) \
            & (nav.z >= float(lvl) - 2.0)
        out |= m
    return np.nonzero(out)[0]


def _endpoint(nav, item):
    """[(name, nav nodes)] for an endpoint: 'access', 'outside', 'water', or a space selector."""
    if item == "access":
        return [("site access", nav.sources)]
    if item == "outside":
        return [("outside", np.nonzero(nav.nav & nav.ground)[0])]
    if item == "water":
        return [("the water", nav.touching_nav(_water_nodes(nav)))]
    if isinstance(item, list) and any(isinstance(i, str) and i in ("access", "outside", "water") for i in item):
        out = []
        for i in item:
            out += _endpoint(nav, i)
        return out
    return [(_space_label(nav.sub, s), nav.space_nodes(s)) for s in select_spaces(nav.sub, item)]


def _route(nav: NavGraph, r: dict) -> Check:
    """One route of the brief. A side that matches no space, or a space with no floor to walk on, is not judged;
    nor is a pair reached only by the lenient body (stooping, sidling, a high step). With nothing judged (or, for
    `each: false`, no target reached while some are not judged) the route is not verified."""
    name = f"Route: {r.get('name', 'route')}"
    src = r.get("source", "brief")
    sub = nav.sub
    dist_cfg = r.get("max_distance")

    def dscore(d):
        if not dist_cfg:
            return 1.0
        good, bad = (dist_cfg if isinstance(dist_cfg, (list, tuple)) else (dist_cfg, 2 * float(dist_cfg)))
        return ramp_score(d, float(good), float(bad))

    def lenient_ok(a, b, avoid, keep):
        return bool(np.isfinite(nav.distances(a, avoid, keep=keep, lenient=True)[b]).any())

    if "between" in r:
        groups = [_endpoint(nav, g) for g in r["between"]]
        named = [(", ".join(n for n, _ in g) or f"no space matching {str(sel)[:50]}",
                  np.concatenate([x for _, x in g]) if g else np.zeros(0, int)) for g, sel in zip(groups, r["between"])]
        ends_all = [x for _, x in named]
        ends_ids = set(select_spaces(sub, list(r["between"])))
        avoid = [s for s in select_spaces(sub, r.get("avoid")) if s not in ends_ids]
        scores, parts, unjudged = [], [], []
        for i in range(len(named)):
            for j in range(i + 1, len(named)):
                (na, a), (nb, b) = named[i], named[j]
                if not groups[i] or not groups[j]:
                    unjudged.append(f"{(na if not groups[i] else nb)[:60]}: nothing to route to")
                    continue
                if len(a) == 0 or len(b) == 0:
                    unjudged.append(f"{(na if len(a) == 0 else nb)[:60]}: no floor to stand on at full height and width")
                    continue
                d = nav.distances(a, avoid, keep=tuple(ends_all))[b].min()
                if not np.isfinite(d) and lenient_ok(a, b, avoid, tuple(ends_all)):
                    unjudged.append(f"{na[:30]} - {nb[:30]}: reached only stooping, sidling or by a high step")
                    continue
                scores.append(dscore(d) if np.isfinite(d) else 0.0)
                parts.append(f"{na[:30]} - {nb[:30]}: " + (f"{d:.0f} m" if np.isfinite(d) else _why_not(nav, a, b)))
        det = "between " + " / ".join(n[:40] for n, _ in named) + ("; avoiding " + ", ".join(avoid) if avoid else "") \
            + ": " + "; ".join(parts) + ("; not judged: " + "; ".join(unjudged) if unjudged else "")
        if not scores:
            return _nv(name, src, det)
        return Check(name, GROUP, float(np.mean(scores)), det, source=src)

    frm = _endpoint(nav, r.get("from", "access"))
    a = np.concatenate([x for _, x in frm]) if frm else np.zeros(0, int)
    tos = _endpoint(nav, r.get("to"))
    to_ids = set(select_spaces(sub, r.get("to"))) | set(select_spaces(sub, r.get("from")))
    avoid = [s for s in select_spaces(sub, r.get("avoid")) if s not in to_ids]
    if len(a) == 0:
        return _nv(name, src, f"start not found or with no floor ({str(r.get('from'))[:80]})")
    if not tos:
        return _nv(name, src, f"no space matching the target ({str(r.get('to'))[:80]})")
    keep = tuple(x for _, x in tos)
    d_all = nav.distances(a, avoid, keep=keep)
    res, unjudged = [], []
    for tn, b in tos:
        d = float(d_all[b].min()) if len(b) else math.inf
        if len(b) and not np.isfinite(d) and lenient_ok(a, b, avoid, keep):
            unjudged.append(f"{tn}: reached only stooping, sidling or by a high step")
        elif len(b) == 0 and tn != "the water":
            unjudged.append(f"{tn}: no floor to stand on at full height and width")
        else:
            res.append((tn, d, b))
    parts = [f"{tn}: " + (f"{d:.0f} m" if np.isfinite(d) else
                          ("nothing walkable there" if len(b) == 0 else _why_not(nav, a, b))) for tn, d, b in res]
    sc = [dscore(d) if np.isfinite(d) else 0.0 for _, d, _ in res]
    fr = ", ".join(n for n, _ in frm)
    det = f"from {fr[:60]}" + (f" avoiding {', '.join(avoid)}" if avoid else "") + ": " + "; ".join(parts) \
        + ("; not judged: " + "; ".join(unjudged) if unjudged else "")
    if dist_cfg:
        det += f" (full credit within {dist_cfg[0] if isinstance(dist_cfg, (list, tuple)) else dist_cfg} m)"
    each = r.get("each", True)
    if not sc or (not each and unjudged and max(sc) < 1.0):
        return _nv(name, src, det)
    return Check(name, GROUP, float(np.mean(sc)) if each else float(max(sc)), det, source=src)


def _why_not(nav, a, b):
    if np.intersect1d(nav.comp[a], nav.comp[b]).size:
        return "only through avoided spaces"
    return "not reachable on foot"


def check_routes(nav: NavGraph, w: dict) -> list:
    out = []
    for r in (w.get("routes") or []):
        if isinstance(r, dict):
            try:
                out.append(_route(nav, r))
            except Exception as exc:
                out.append(_nv(f"Route: {r.get('name', 'route')}", r.get("source", "brief"),
                               f"check raised {type(exc).__name__}: {exc}"))
    return out


EGRESS_SKY = 1.5   # covered floor outside the rooms counts as outside within this walk of the open sky (eaves, porches)
EGRESS_STEP = 0.76  # a drop outside the door up to this (the height that needs no guard) is a step, not a wall


def _egress_steps(nav):
    """Straight steps over max_step up to EGRESS_STEP (each once, from below), probed sideways for thin obstacles
    like the walking edges: (u, v). The egress rule asks for a door straight outside; a step down outside it does
    not take the door away (a way out found only by such a step is not verified, never failed)."""
    if "egress_steps" in nav._cache:
        return nav._cache["egress_steps"]
    us, vs = [], []
    for dx, dy in ((1, 0), (0, 1), (-1, 0), (0, -1)):
        j = nav.neighbour(dx, dy, tol=EGRESS_STEP)
        ok = (j >= 0) & (nav.neighbour(dx, dy) < 0)
        ok &= np.where(ok, nav.z[np.maximum(j, 0)] > nav.z, False)
        us.append(np.nonzero(ok)[0])
        vs.append(j[ok])
    u, v = np.concatenate(us), np.concatenate(vs)
    if len(u):
        zb = np.maximum(nav.z[u], nav.z[v])
        dxy = np.column_stack([nav.x[v] - nav.x[u], nav.y[v] - nav.y[u], np.zeros(len(u))])
        L = np.linalg.norm(dxy, axis=1)
        free = np.ones(len(u), dtype=bool)
        for hh in (0.5, 1.1):
            free &= _first_dist(nav.scene_b, np.column_stack([nav.x[u], nav.y[u], zb + hh]), dxy) > L + 1e-6
        u, v = u[free], v[free]
    nav._cache["egress_steps"] = (u, v)
    return u, v


def _egress_graph(nav, mask, extra=None, high_steps=False):
    """nav.graph(mask, high_steps), plus the `extra` edges (u, v) within the mask."""
    from scipy.sparse import csr_matrix

    A = nav.graph(mask, high_steps=high_steps)
    if extra is None or not len(extra[0]):
        return A
    u, v = extra
    k = mask[u] & mask[v]
    u, v = u[k], v[k]
    w = nav._weights(u, v)
    return A + csr_matrix((np.r_[w, w], (np.r_[u, v], np.r_[v, u])), shape=A.shape)


def _egress_sides(nav, extra=None):
    """(room, outside, outside_relaxed) node masks for the egress rule. The dwelling (room) is the covered floor of
    the interior spaces other than a garage or a carport; a garage is neither inside nor outside (no way out through
    it). Outside is floor joined on foot to the ground (terrain, site works) without entering a room or a doorway:
    open floor, open spaces and carports, and covered floor outside the rooms within EGRESS_SKY of them (eaves, a
    porch). outside_relaxed also takes covered floor outside the rooms farther in (a deep porch, or a strip between
    a room's polygon and its wall that leads out elsewhere). `extra`: more walking edges (u, v), e.g. _egress_steps."""
    from scipy.sparse.csgraph import connected_components

    lab = np.where(nav.label >= 0, nav.label, -1)
    ty = nav.space_types[lab]
    covered = (nav.ceil_code >= 0) & np.isfinite(nav.clear)
    room = nav.interior & covered & ~np.isin(ty, ["garage", "carport"])
    m = ~room & ~(nav.interior & (ty == "garage")) & ~nav.is_door

    def grounded(mask):
        _, comp = connected_components(_egress_graph(nav, mask, extra), directed=False)
        return mask & np.isin(comp, np.unique(comp[mask & nav.ground]))

    relaxed = grounded(m)
    sky = m & (~covered | np.isin(ty, list(OPEN_TYPES | {"carport"})))
    near = m & np.isfinite(nav._dist(_egress_graph(nav, m, extra), np.nonzero(sky)[0], EGRESS_SKY))
    return room, grounded(near), relaxed


def _egress_openings(nav, room, outside, extra=None) -> list:
    """Openings from the dwelling (`room` nodes) straight to the `outside` nodes (see `_egress_sides`): doorways
    under a head, and gaps with no head (a full-height opening, a glazed sliding door taken as open, an open side).
    Each is a dict: name, kind, width (jamb to jamb), head (clear height), node. `extra`: more walking edges (u, v)."""
    from scipy.sparse.csgraph import connected_components

    eu, ev = (nav.eu, nav.ev) if extra is None else (np.r_[nav.eu, extra[0]], np.r_[nav.ev, extra[1]])
    a, b = np.r_[eu, ev], np.r_[ev, eu]
    out = []
    did = nav.door_id
    k = (did[a] >= 0) & (did[b] < 0)
    to_room = set(did[a[k & room[b]]].tolist()) | set(did[(did >= 0) & room].tolist())
    to_out = set(did[a[k & outside[b]]].tolist())
    for d in nav.doors:
        c = int(did[d["center"]])
        if c in to_room and c in to_out:
            names = [s for s in d["spaces"] if nav.sub.spaces[s].type not in OPEN_TYPES | {"carport"}] or d["spaces"]
            out.append({"name": "/".join(names) + "/outside", "kind": "doorway", "width": d["width"],
                        "head": d["head"], "node": d["center"]})
    if extra is not None:   # a doorway with a step down outside it: not in nav.doors (one side only joins on foot)
        known = {int(did[d["center"]]) for d in nav.doors}
        for c in sorted((to_room & to_out) - known):
            nodes = np.nonzero(did == c)[0]
            if len(nodes) < 2:
                continue
            ctr = int(nodes[np.argmax(nav.clear_raw[nodes])])
            hd = float(np.median(nav.clear[nodes]))
            P = np.array([[nav.x[ctr], nav.y[ctr], nav.z[ctr]]])
            wd = float(nav.min_chord(P, np.array([[0.3, 1.0, min(max(hd - 0.1, 0.3), 1.9)]]), ndir=16, maxd=3.0)[0])
            rl = nav.label[b[(did[a] == c) & room[b]]]
            sp = nav.space_ids[int(rl[rl >= 0][0])] if (rl >= 0).any() else "a room"
            out.append({"name": f"{sp}/outside", "kind": "doorway", "width": wd, "head": hd, "node": ctr})
    k = room[a] & outside[b] & ~nav.is_door[a]
    if not k.any():
        return out
    a, b = a[k], b[k]
    mm = np.zeros(nav.N, dtype=bool)
    mm[a] = True
    _, comp = connected_components(nav.graph(mm), directed=False)
    ca = comp[a]
    for c in np.unique(ca):
        e = np.nonzero(ca == c)[0]
        e = e[np.argsort(nav.x[a[e]] + nav.y[a[e]])][np.linspace(0, len(e) - 1, min(8, len(e))).astype(int)]
        u, v = a[e], b[e]
        # the narrowest chord on the way across (inside node, midway, outside node): the jambs, where there are any
        P = np.vstack([np.column_stack([nav.x[u], nav.y[u], nav.z[u]]),
                       np.column_stack([(nav.x[u] + nav.x[v]) / 2, (nav.y[u] + nav.y[v]) / 2,
                                        np.maximum(nav.z[u], nav.z[v])]),
                       np.column_stack([nav.x[v], nav.y[v], nav.z[v]])])
        hd = np.tile(np.minimum(nav.clear[u], nav.clear[v]), 3)
        hs = np.column_stack([np.full(len(P), 0.3), np.full(len(P), 1.0), np.clip(hd - 0.1, 0.3, 1.9)])
        wch = nav.min_chord(P, hs, ndir=16, maxd=3.0).reshape(3, len(u)).min(axis=0)
        j = int(np.argmax(np.minimum(wch, 3.0) + 0.001 * np.minimum(hd[:len(u)], 3.0)))
        sp = nav.space_ids[nav.label[u[j]]]
        out.append({"name": f"{sp}/outside (no head)", "kind": "opening", "width": float(wch[j]),
                    "head": float(hd[j]), "node": int(u[j])})
    return out


def _egress_step_way(nav, node, outside, steps) -> str:
    """The steps over max_step on the way from a door (node) to the ground over the `outside` nodes, as text."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra

    m = outside | nav.is_door
    m[node] = True
    A = nav.graph(m)
    u, v = steps
    k = m[u] & m[v]
    u, v = u[k], v[k]
    w = nav._weights(u, v) + 100.0 + 1000.0 * np.abs(nav.z[v] - nav.z[u])   # as few and as low steps as may be
    A = A + csr_matrix((np.r_[w, w], (np.r_[u, v], np.r_[v, u])), shape=A.shape)
    d, pred = dijkstra(A, indices=int(node), return_predecessors=True)
    g = np.nonzero(m & nav.ground & np.isfinite(d))[0]
    if not len(g):
        return f"by steps up to {EGRESS_STEP:.2f} m"
    path = [int(g[np.argmin(d[g])])]
    while path[-1] != node and pred[path[-1]] >= 0:
        path.append(int(pred[path[-1]]))
    p = np.array(path)
    dz = np.abs(np.diff(nav.z[p]))
    big = np.nonzero(dz > float(nav.cfg["max_step"]) + 1e-3)[0]
    if not len(big):
        return f"by steps up to {EGRESS_STEP:.2f} m"
    q = big[np.argmax(dz[big])]
    more = f" ({len(big)} such steps)" if len(big) > 1 else ""
    return f"by a {dz[q]:.2f} m step at ({nav.x[p[q]]:.1f}, {nav.y[p[q]]:.1f}){more}"


def check_egress(nav: NavGraph, w: dict) -> list:
    """At least one door leads directly outside (to the ground, or to a surface joined to it on foot), at least
    `width` clear wide and `height` high. Doorways under a head and headless openings under cover both count (see
    `_egress_openings`); a doorway passes DOOR_TOL under the need. Not verified: no room polygons, no outside ground,
    or the best headless opening within one grid step under the width (its jambs are sampled, not traced), or a
    door that leads to the ground only by a step down outside it over max_step, up to EGRESS_STEP. The walk
    from each bedroom to the ground outside is reported, not judged (Reach on foot judges it)."""
    cfg = _section(w, "egress")
    if not cfg:
        return []
    name = "Egress"
    src = cfg.get("source", "regulations A")
    sub = nav.sub
    wn, hn = float(cfg["width"]), float(cfg["height"])
    if not nav.interior.any():
        return [_nv(name, src, "no interior room polygons to find a door out of")]
    if not (nav.outdoor & nav.ground).any():
        return [_nv(name, src, "no outside ground found around the building")]
    room, outside, relaxed = _egress_sides(nav)
    if not room.any():
        return [_nv(name, src, "no covered floor in the rooms (no roof or floor drawn over them) to tell inside from "
                    "outside")]
    ops = _egress_openings(nav, room, outside)

    def fit(o):
        return min(o["width"] / wn, o["head"] / hn)

    ok = [o for o in ops if o["width"] >= wn - DOOR_TOL and o["head"] >= hn - DOOR_TOL]
    near = [o for o in ops if o["kind"] == "opening" and wn - nav.h <= o["width"] < wn - DOOR_TOL
            and o["head"] >= hn - DOOR_TOL]
    best = max(ok or near or ops, key=fit) if ops else None

    def desc(o):
        n = o["node"]
        return (f"{o['name']} {o['width']:.2f} x {o['head']:.2f} m at ({nav.x[n]:.1f}, {nav.y[n]:.1f}, "
                f"z {nav.z[n]:.2f})")

    beds = [s for s in nav.space_ids if sub.spaces[s].type == "bedroom"]
    parts = []
    if beds:
        dout = nav.distances(np.nonzero(nav.nav & nav.ground)[0])
        for s in beds:
            nodes = nav.space_nodes(s)
            d = float(dout[nodes].min()) if len(nodes) else math.inf
            parts.append(f"{s} {d:.0f} m" if np.isfinite(d) else f"{s} no way out")
    tail = ("; walk from each bedroom to the ground outside (reported, not judged): " + ", ".join(parts)) if parts else ""
    balc = [d for d in nav.doors if d["exterior"] and not d["to_ground"]]
    det = (f"{len(ops)} doors or openings lead from rooms straight to the ground outside (need {wn:.2f} x {hn:.2f} m, "
           f"{DOOR_TOL * 1000:.0f} mm tolerance)")
    if ok:
        return [Check(name, GROUP, 1.0, det + f"; best {desc(best)}" + tail, value=best["width"], source=src,
                      passed=True)]
    far = [o for o in _egress_openings(nav, room, relaxed) if o["width"] >= wn - DOOR_TOL and o["head"] >= hn - DOOR_TOL]
    if far:
        o = max(far, key=fit)
        return [_nv(name, src, det + f"; {desc(o)} leads only onto covered floor outside the rooms, more than "
                    f"{EGRESS_SKY:.1f} m from the open sky (a deep porch, or a strip inside the walls that leads out "
                    f"elsewhere)" + tail, value=o["width"])]
    if near:
        return [_nv(name, src, det + f"; best {desc(best)}: a headless opening within one grid step "
                    f"({nav.h:.2f} m) of the width, its jambs sampled, not traced" + tail, value=best["width"])]
    # a door straight outside, with a step down outside it (up to EGRESS_STEP): not verified, never failed
    st = _egress_steps(nav)
    if len(st[0]):
        room2, out2, rel2 = _egress_sides(nav, st)
        wide = [o for o in _egress_openings(nav, room2, out2, st) + _egress_openings(nav, room2, rel2, st)
                if o["width"] >= wn - DOOR_TOL and o["head"] >= hn - DOOR_TOL]
        if wide:
            o = max(wide, key=fit)
            way = _egress_step_way(nav, o["node"], rel2, st)
            return [_nv(name, src, det + f"; {desc(o)} leads to the ground only {way}" + tail, value=o["width"])]
    if best is not None:
        det += f"; best {desc(best)}"
    else:
        from scipy.sparse.csgraph import connected_components

        garage = nav.interior & (nav.space_types[np.where(nav.label >= 0, nav.label, -1)] == "garage")
        _, comp = connected_components(_egress_graph(nav, ~garage, st, high_steps=True), directed=False)
        if np.isin(comp[room], np.unique(comp[~garage & nav.ground])).any():
            return [_nv(name, src, det + "; none identified, yet the floor of a room joins the ground on foot "
                        f"(steps up to {EGRESS_STEP:.2f} m; the way out was not recognised as a door)" + tail)]
        det += (f"; none found: no floor of any room joins the ground on foot (steps up to "
                f"{EGRESS_STEP:.2f} m, garage excluded); {len(balc)} doorways lead to balconies or terraces "
                f"with no way down, {sum(1 for d in nav.doors if d['interior'] and not d['exterior'])} doorways "
                f"between rooms, {sum(1 for v in nav.leaves.values() if 'door' in v)} door leaves drawn")
    return [Check(name, GROUP, 0.0 if best is None else ramp_score(fit(best), 1.0, 0.8), det + tail,
                  value=best["width"] if best else 0.0, source=src, passed=False)]


CHECKS = (("Reach on foot", check_reach), ("Door clear width", check_doors), ("Hallway width", check_hallways),
          ("Stairs", check_stairs), ("Levels connected", check_levels), ("Ramps", check_ramps),
          ("Guards at drops", check_guards), ("Routes", check_routes), ("Egress", check_egress))


def run(sub, site, spec) -> list:
    w = (spec or {}).get("walk") or {}
    try:
        nav = build_navgraph(sub, site, spec)
    except Exception as exc:
        return [_nv(REACH_NAME, (w.get("reach") or {}).get("source", "regulations B"),
                    f"the navigation graph raised {type(exc).__name__}: {exc}"[:300])]
    try:   # grader 5.3: which spaces are built, for run.completeness
        sub.space_built = built_verdicts(nav)
    except Exception:
        sub.space_built = None
    out = []
    for name, fn in CHECKS:
        try:
            out += fn(nav, w)
        except Exception as exc:
            out.append(_nv(name, "", f"check raised {type(exc).__name__}: {exc}"[:300]))
    if nav.notes and out:
        out[0].detail = (out[0].detail + " [notes: " + "; ".join(nav.notes[:4]) + "]")[:600]
    return out
