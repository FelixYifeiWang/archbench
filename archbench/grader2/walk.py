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
HEAD_CODES = np.array([T["wall"], T["glazing"]])
NONE, OUT = -1, -2

DEFAULTS = {
    "cell": 0.10,            # grid spacing (m); coarsened when the area would exceed max_columns
    "margin": 3.0,           # sampled around the building, the spaces and the access points (m)
    "max_columns": 1_600_000,
    "body_height": 1.95,
    "body_radius": 0.30,
    "max_step": 0.22,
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
        self.door_glass = []
        for k, e in self.sub.elements.items():
            if e.type == "door":
                continue
            if e.type == "glazing" and _is_door_glass(e):
                self.door_glass.append(k)
                continue
            keep[k] = e
        if self.door_glass:
            self.notes.append(f"glazing taken as open door leaves: {', '.join(self.door_glass[:5])}")
        self.elements = keep
        self.scene = RayScene(SimpleNamespace(elements=keep, site=self.site), with_terrain=self.site is not None)
        if self.scene.mesh is None:
            raise ValueError("nothing to walk on: no elements and no terrain")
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
        hc, dist, he, hnz = _cast(self.scene, o, d, multiple=True)
        hz = ztop - dist
        order = np.lexsort((-hz, hc))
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
            covered = nxt_ok[ti] & (hz[ti] - hz[nv] < 0.3)    # a built surface just below: stand on that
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
        self.ceil_code = ceil_code[sel]
        self.N = len(sel)
        self.key = self.col * self.KZ + (self.z - self.zmin)
        if self.N == 0:
            raise ValueError("no walkable surface found")

    def find(self, tcol, tz, tol, valid=None):
        """Index of the node in column tcol within tol of tz (closest), or -1."""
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
            ok = valid & (c >= 0) & (c < self.N) & (self.col[cc] == tcol) & (dz <= tol) & (dz < bestd)
            best[ok], bestd[ok] = cc[ok], dz[ok]
        return best

    def neighbour(self, dx, dy, tol=None, nodes=None):
        nodes = np.arange(self.N) if nodes is None else nodes
        jx, jy = self.ix[nodes] + dx, self.iy[nodes] + dy
        ok = (jx >= 0) & (jx < self.nx) & (jy >= 0) & (jy < self.ny)
        return self.find(jy * self.nx + jx, self.z[nodes], self.cfg["max_step"] if tol is None else tol, ok)

    # ------------------------------------------------------------ edges
    def _build_edges(self):
        cfg, h = self.cfg, self.h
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
        eu, ev = np.concatenate(us), np.concatenate(vs)
        # thin obstacles (glass, balustrades) can fall between the columns: probe each edge sideways
        from scipy.ndimage import binary_dilation
        near = binary_dilation(self.hit_any_elem.reshape(self.ny, self.nx), iterations=2).ravel()
        probe = np.nonzero(near[self.col[eu]] | near[self.col[ev]])[0]
        blocked = np.zeros(len(eu), dtype=bool)
        if len(probe):
            u, v = eu[probe], ev[probe]
            zb = np.maximum(self.z[u], self.z[v])
            dxy = np.column_stack([self.x[v] - self.x[u], self.y[v] - self.y[u], np.zeros(len(u))])
            L = np.linalg.norm(dxy, axis=1)
            for hh in (0.5, 1.1):
                o = np.column_stack([self.x[u], self.y[u], zb + hh])
                dd = _first_dist(self.scene, o, dxy)
                blocked[probe] |= dd <= L + 1e-6
        k = ~blocked
        self.eu, self.ev = eu[k], ev[k]
        dz = self.z[self.ev] - self.z[self.eu]
        dxy = h * np.hypot(self.ix[self.ev] - self.ix[self.eu], self.iy[self.ev] - self.iy[self.eu])
        self.ew = np.sqrt(dxy ** 2 + dz ** 2)
        self.n_blocked_edges = int(blocked.sum())

    def graph(self, mask=None):
        from scipy.sparse import csr_matrix

        k = slice(None) if mask is None else (mask[self.eu] & mask[self.ev])
        u, v, w = self.eu[k], self.ev[k], self.ew[k]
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
        bn = np.nonzero(self.navh & (self._degree(self.navh) < 8))[0]
        d = self._dist(self.graph(self.navh), bn, lim)
        self.clear_nav = np.where(self.navh, np.where(np.isfinite(d), d, lim) + h / 2, 0.0)
        self.nav = self.navh & (self.clear_nav >= cfg["body_radius"] - 1e-6)
        self.A_nav = self.graph(self.nav)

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

    def _measure_door_widths(self):
        c = np.array([d["center"] for d in self.doors])
        pts = np.column_stack([self.x[c], self.y[c], self.z[c]])
        heads = np.array([d["head"] for d in self.doors])
        hs = np.column_stack([np.full(len(c), 0.3), np.full(len(c), 1.0), np.clip(heads - 0.1, 0.3, 1.6)])
        w = self.min_chord(pts, hs, ndir=16, maxd=3.0)
        for d, wr in zip(self.doors, w):
            d["ray_width"] = float(wr)
            # the narrowest obstacle chord, unless a drop or a step narrows the way more than the jambs
            d["width"] = float(wr) if wr <= d["grid_width"] + 3 * self.h else d["grid_width"]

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

    def distances(self, sources, avoid_spaces=(), keep=()):
        """Walking distance (m) from the nearest source to every node, on the nav graph minus avoided spaces."""
        sources = np.asarray(sources, dtype=int)
        if not avoid_spaces:
            return self._dist(self.A_nav, sources)
        mask = self.nav & ~self.avoid_mask(avoid_spaces, keep=(sources,) + tuple(keep))
        return self._dist(self.graph(mask), sources)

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

    def reachable_spaces(self) -> list:
        """Space ids with a floor point that a body walking from the site access can touch."""
        return [s for s in self.space_ids if self.reach_raw[self.label == self.sidx[s]].any()]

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


# ===================================================================== checks
def _na(name, source, why):
    return Check(name, GROUP, 1.0, f"not applicable: {why}", weight=0.0, source=source)


def check_reach(nav: NavGraph, w: dict) -> list:
    src = (w.get("reach") or {}).get("source", "regulations B")
    sub = nav.sub
    ids = list(sub.spaces)
    if not ids:
        return [Check("Reach on foot", GROUP, 0.0, "no spaces in design.json", source=src)]
    if len(nav.sources) == 0:
        return [Check("Reach on foot", GROUP, 0.0, "no walkable ground within "
                      f"{nav.cfg['snap_radius']:.0f} m of the site access", value=0.0, source=src)]
    reach = set(nav.reachable_spaces())
    bad = []
    for s in ids:
        if s in reach:
            continue
        sp = sub.spaces[s]
        why = "not drawn" if sp.polygon is None else \
            ("no floor at its level" if len(nav.space_raw(s)) == 0 else "not reached")
        bad.append(f"{_space_label(sub, s)} ({why})")
    frac = len(reach) / len(ids)
    acc = ", ".join(f"{k} (snapped {d:.1f} m)" for k, (_, d) in nav.access_nodes.items())
    det = f"{len(reach)}/{len(ids)} spaces reachable on foot from {acc}"
    det += (": unreachable " + "; ".join(bad)) if bad else ""
    return [Check("Reach on foot: spaces reachable from the site access", GROUP, frac, det, value=frac, source=src)]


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
    for d in doors:
        need = float(cfg["width_main_entrance"]) if d is main else float(cfg["width"])
        sw = ramp_score(d["width"], need, need - 0.10)
        ws.append(sw)
        tag = ("main entrance " if d is main else "") + _door_name(nav, d)
        if sw < 1:
            bad_w.append(f"{tag} {d['width']:.2f} m (need {need:.2f})")
        hneed = float(cfg["height"])
        sh = ramp_score(d["head"], hneed, hneed - 0.15)
        hs.append(sh)
        if sh < 1:
            bad_h.append(f"{tag} {d['head']:.2f} m (need {hneed:.2f})")
    narrow = min(doors, key=lambda d: d["width"])
    dw = f"{len(doors)} doorways measured (horizontal rays between the jambs), {len(doors) - len(bad_w)} wide enough"
    dw += ("; too narrow: " + "; ".join(bad_w)) if bad_w else f"; narrowest {narrow['width']:.2f} m"
    if main is not None:
        dw += f"; main entrance {_door_name(nav, main)} {main['width']:.2f} m"
    elif cfg.get("width_main_entrance"):
        dw += "; main entrance not found"
    low = min(doors, key=lambda d: d["head"])
    dh = f"{len(doors)} doorways: clear height from threshold to head, {len(doors) - len(bad_h)} high enough"
    dh += ("; too low: " + "; ".join(bad_h)) if bad_h else f"; lowest {low['head']:.2f} m"
    return [Check("Door clear width", GROUP, float(np.mean(ws)), dw, value=narrow["width"], source=src),
            Check("Door clear height", GROUP, float(np.mean(hs)), dh, value=low["head"], source=src)]


def check_hallways(nav: NavGraph, w: dict) -> list:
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
    scores, parts, worst = [], [], math.inf
    for sid in halls:
        nodes = nav.space_raw(sid)
        nodes = nodes[nav.navh[nodes] & (nav.door_id[nodes] < 0)]
        if len(nodes) < 3:
            parts.append(f"{sid}: no floor")
            scores.append(0.0)
            continue
        if len(nodes) > 20000:
            nodes = nodes[:: int(math.ceil(len(nodes) / 20000))]
        pts = np.column_stack([nav.x[nodes], nav.y[nodes], nav.z[nodes]])
        wl = nav.min_chord(pts, [0.5, 1.5], ndir=8, maxd=4.0)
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
            lo, hi = 0.0, float(wl.max())
            pg = [np.array(sorted(g)) for g in groups.values()]
            for _ in range(18):
                t = (lo + hi) / 2
                m = np.zeros(nav.N, dtype=bool)
                m[nodes[wl >= t]] = True
                _, comp = connected_components(nav.graph(m), directed=False)
                reps = []
                for g in pg:
                    gg = g[m[g]]
                    reps.append(set(comp[gg].tolist()) if len(gg) else set())
                ok = all(reps) and set.intersection(*reps)
                lo, hi = (t, hi) if ok else (lo, t)
            width = lo
        else:
            width = float(np.median(list(local.values())))
        worst = min(worst, width)
        sc = ramp_score(width, need, need - 0.15)
        scores.append(sc)
        parts.append(f"{sid} {width:.2f} m")
    det = f"clear width along the way through each hall (need {need:.2f} m): " + "; ".join(parts)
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


def _adjacent_floor(nav, poly, z, els, below: bool):
    import shapely

    g = poly.buffer(0.6)
    b = g.bounds
    c = np.nonzero((nav.x >= b[0]) & (nav.x <= b[2]) & (nav.y >= b[1]) & (nav.y <= b[3]) & ~np.isin(nav.el, els))[0]
    c = c[shapely.contains_xy(g, nav.x[c], nav.y[c])]
    zc = nav.z[c]
    zc = zc[(zc >= z - 0.6) & (zc <= z + 0.02)] if below else zc[(zc >= z - 0.02) & (zc <= z + 0.6)]
    if len(zc) == 0:
        return None
    return float(zc.max() if below else zc.min())


def _proj(poly, u):
    xy = np.asarray(poly.exterior.coords) if poly.geom_type == "Polygon" else \
        np.vstack([np.asarray(p.exterior.coords) for p in poly.geoms])
    v = xy @ u
    return float(v.min()), float(v.max())


def _headroom(nav, pts):
    """Clear height straight up from each point, and the element it meets. An upward face of a closed solid
    means the point is inside that solid (two elements overlap there): it is no ceiling, so it is passed."""
    n = len(pts)
    out, by = np.full(n, np.inf), [None] * n
    ray, dist, el, nz = _cast(nav.scene, pts, np.tile([0.0, 0.0, 1.0], (n, 1)), multiple=True)
    if len(ray) == 0:
        return out, by
    solid = getattr(nav, "_solid", None)
    if solid is None:
        els = nav.sub.elements
        solid = np.array([bool(els[i].is_solid) if i in els else False for i in nav.scene.ids])
        nav._solid = solid
    inside = (nz > 0.1) & (el >= 0) & (solid[np.clip(el, 0, None)] if len(solid) else False)
    keep = (dist >= -1e-9) & ~inside
    for r, d, e in zip(ray[keep], np.maximum(dist[keep], 0.0), el[keep]):
        if d < out[r]:
            out[r], by[r] = float(d), (nav.scene.ids[e] if e >= 0 else "the ground")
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
    zb = _adjacent_floor(nav, tr[0]["poly"], tr[0]["z"], els, True)
    if zb is not None and zb >= tr[0]["z"] - 0.02:
        tr = tr[1:]
    zt = _adjacent_floor(nav, tr[-1]["poly"], tr[-1]["z"], els, False) if tr else None
    if tr and zt is not None and zt <= tr[-1]["z"] + 0.02:
        tr = tr[:-1]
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
    goings, widths, heads = {}, [], []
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
        for hh in (0.5, 1.5):
            Q = P.copy()
            Q[:, 2] += hh
            f = np.minimum(_first_dist(nav.scene, Q, D), 5.0)
            b = np.minimum(_first_dist(nav.scene, Q, -D), 5.0)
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
    spread = float(rs.max() - rs.min()) if len(rs) else 0.0
    f_irreg = 0.5 + 0.5 * ramp_score(spread, 0.01, 0.05)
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
    score = frac * f_irreg * f_flight * s_w * s_h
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
    if f_irreg < 1.0:
        problems.append(f"risers differ by {spread * 1000:.0f} mm")
    if f_flight < 1.0:
        problems.append("flight too long between landings")
    if s_w < 1.0:
        problems.append("too narrow")
    if s_h < 1.0:
        by = res.get("headroom_by")
        problems.append("too little headroom" + (f": {by} is {res['headroom']:.2f} m above a tread" if by else ""))
    det = (f"{'+'.join(res['ids'])[:40]}: {len(rs)} risers of {mm(rs.min(), rs.max())}"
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
    scores, parts = [], []
    stair_spaces = [s for s in nav.sub.spaces.values() if s.type == "stair" and s.polygon is not None]
    for eids in groups:
        res = measure_stair(nav, eids, cfg)
        need = float(cfg.get("width_min", 0.9))
        if cfg.get("width_min_staff") and "center" in res:
            c = res["center"]
            over = [s for s in stair_spaces if shapely.contains_xy(s.polygon, c[0], c[1])]
            if over and all(s.user == "staff" for s in over):
                need = float(cfg["width_min_staff"])
        sc, det = _score_stair(res, cfg, need)
        scores.append(sc)
        parts.append(det)
    det = f"{len(groups)} stairs measured step by step from their treads. " + " | ".join(parts)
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
        big = a >= 0.1 * a.sum()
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
def check_guards(nav: NavGraph, w: dict) -> list:
    from scipy.ndimage import distance_transform_edt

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
    considered = (nav.reach_raw | (nav.label >= 0)) & ~(nav.code == T["terrain"])
    nodes = np.nonzero(considered)[0]
    K = max(1, int(round(probe / h)))
    sides = []   # (node, dx, dy)
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        j = nav.neighbour(dx, dy, nodes=nodes)
        miss = nodes[j < 0]
        if len(miss) == 0:
            continue
        z0 = nav.z[miss]
        lowest = np.full(len(miss), np.inf)
        for k in range(1, K + 1):
            jx, jy = nav.ix[miss] + k * dx, nav.iy[miss] + k * dy
            inr = (jx >= 0) & (jx < nav.nx) & (jy >= 0) & (jy < nav.ny)
            tcol = np.where(inr, jy * nav.nx + jx, -1)
            if len(nav.f_key):   # highest floor or ground surface in that column, up to the edge's own level
                i = np.searchsorted(nav.f_key, tcol * nav.KZ + (z0 + step - nav.zmin), side="right") - 1
                ic = np.clip(i, 0, len(nav.f_key) - 1)
                has = inr & (i >= 0) & (nav.f_col[ic] == tcol)
                s = np.where(has, nav.f_z[ic], np.nan)
            else:
                has, s = np.zeros(len(miss), dtype=bool), np.full(len(miss), np.nan)
            if (~has).any():
                gx, gy = nav.cell_xy(jx[~has], jy[~has])
                try:
                    s[~has] = np.asarray(nav.site.ground_z(gx, gy), dtype=float)
                except Exception:
                    pass
            s = np.where(np.isfinite(s), s, -1e3)
            lowest = np.minimum(lowest, s)
        drop = z0 - lowest
        need = drop > trigger + 1e-6
        for n, dr in zip(miss[need], drop[need]):
            sides.append((int(n), dx, dy, float(dr)))
    if not sides:
        return [Check("Guards at drops", GROUP, 1.0, f"no reachable edge drops more than {trigger:.2f} m "
                      f"within {probe:.2f} m", value=0.0, source=src)]
    S = np.array([s[0] for s in sides])
    DX = np.array([[s[1], s[2], 0.0] for s in sides], dtype=float)
    # rays start half a cell back inside the walkable area, so a guard face on the cell centre is still met
    base = np.column_stack([nav.x[S], nav.y[S], nav.z[S]]) - DX * (h / 2)
    maxd = (K + 1.5) * h
    # an edge closed by a wall (taller than a person can see over) is not an open side
    hi = base.copy()
    hi[:, 2] += nav.cfg["body_height"] - 0.15
    enclosed = np.isfinite(_first_dist(nav.scene, hi, DX, maxd))
    keep = ~enclosed
    S, DX, base = S[keep], DX[keep], base[keep]
    sides = [s for s, k in zip(sides, keep) if k]
    if not len(S):
        return [Check("Guards at drops", GROUP, 1.0, f"every edge dropping more than {trigger:.2f} m is closed by walls",
                      value=0.0, source=src)]
    need_h = np.where(nav.code[S] == T["stair"], H_stair, H)
    hs = np.arange(0.05, need_h.max() + 1e-9, 0.025)
    offs = np.linspace(-h / 2 + 0.01, h / 2 - 0.01, 5)
    perp = np.column_stack([-DX[:, 1], DX[:, 0], np.zeros(len(S))])
    n, nh, no = len(S), len(hs), len(offs)
    O = np.repeat(base, nh * no, axis=0)
    O[:, :2] += (np.tile(np.repeat(offs, 1), n * nh)[:, None] * np.repeat(perp, nh * no, axis=0)[:, :2])
    O[:, 2] += np.tile(np.repeat(hs, no), n)
    D = np.repeat(DX, nh * no, axis=0)
    blocked = np.isfinite(_first_dist(nav.scene, O, D, maxd)).reshape(n, nh, no)
    # height: the row just under the required height is closed on most of the side
    top_row = np.array([np.searchsorted(hs, H_i - 0.03) for H_i in need_h]).clip(0, nh - 1)
    tall = blocked[np.arange(n), top_row].mean(axis=1) >= 0.6
    if H_thick and thick_min:
        cand = np.nonzero(~tall)[0]
        tr = np.searchsorted(hs, float(H_thick) - 0.03).clip(0, nh - 1)
        cand = cand[blocked[cand, tr].mean(axis=1) >= 0.6]
        if len(cand):
            P = base[cand].copy()
            P[:, 2] += float(H_thick) - 0.15
            ray, dist, _, _ = _cast(nav.scene, P, DX[cand], multiple=True)
            for c_i, k in enumerate(cand):
                d = np.sort(dist[ray == c_i])
                if len(d) >= 2 and d[0] <= maxd and d[1] - d[0] >= float(thick_min) - 0.02:
                    tall[k] = True
    # gaps: a sphere passes where the free area of the guard's elevation holds a disc of its diameter
    gap = np.zeros(n, dtype=bool)
    order = sorted(range(n), key=lambda i: (sides[i][1], sides[i][2],
                                            nav.ix[S[i]] if sides[i][1] else nav.iy[S[i]],
                                            round(nav.z[S[i]] / 0.25),
                                            nav.iy[S[i]] if sides[i][1] else nav.ix[S[i]]))
    chains, cur = [], [order[0]]
    for a, b in zip(order[:-1], order[1:]):
        sa, sb = sides[a], sides[b]
        same = sa[1:3] == sb[1:3] and (nav.ix[S[a]] == nav.ix[S[b]] if sa[1] else nav.iy[S[a]] == nav.iy[S[b]]) \
            and abs(nav.z[S[a]] - nav.z[S[b]]) <= step \
            and abs((nav.iy[S[b]] - nav.iy[S[a]]) if sa[1] else (nav.ix[S[b]] - nav.ix[S[a]])) == 1
        if same:
            cur.append(b)
        else:
            chains.append(cur)
            cur = [b]
    chains.append(cur)
    dl = offs[1] - offs[0] if no > 1 else h
    for ch in chains:
        img = []
        for i in ch:
            b = blocked[i].copy()
            b[hs > need_h[i] + 1e-9] = True
            lat = perp[i, 0] if sides[i][2] else perp[i, 1]   # keep the samples in ascending order along the edge
            img.append(b if (lat > 0) else b[:, ::-1])
        free = ~np.concatenate(img, axis=1)
        if not free.any():
            continue
        e = distance_transform_edt(np.pad(free, 1, constant_values=False), sampling=(0.025, dl))[1:-1, 1:-1]
        lim = np.array([next((g for a, g in gaps if hh <= a + 1e-9), gaps[-1][1]) for hh in hs])
        bad = e >= (lim[:, None] + 0.0225) / 2
        if bad.any():
            cols = np.nonzero(bad.any(axis=0))[0] // no
            for c in np.unique(cols):
                gap[ch[c]] = True
    ok = tall & ~gap
    L = n * h
    good = float(ok.sum()) * h
    det = (f"{L:.1f} m of reachable edges drop more than {trigger:.2f} m within {probe:.2f} m; "
           f"{good:.1f} m guarded to {H:.2f} m without gaps")
    if (~ok).any():
        bad_idx = np.nonzero(~ok)[0]
        pts = []
        for i in bad_idx[:: max(1, len(bad_idx) // 4)][:4]:
            why = "too low or open" if not tall[i] else "gap"
            sp = nav.label[S[i]]
            where = nav.space_ids[sp] if sp >= 0 else f"z {nav.z[S[i]]:.1f}"
            pts.append(f"({nav.x[S[i]]:.1f}, {nav.y[S[i]]:.1f}) {where} drop {sides[i][3]:.1f} m {why}")
        det += f"; unguarded {(n - ok.sum()) * h:.1f} m, e.g. " + "; ".join(pts)
    if not cfg.get("split_gaps"):
        return [Check("Guards at drops", GROUP, good / L, det, value=(n - ok.sum()) * h, source=src)]
    # Height and openings apart, when they come from different sources (spec guards.split_gaps; safety.py
    # admits each on its own): the height rule alone, then the gap rule over the stretches tall enough.
    good_h = float(tall.sum()) * h
    det_h = (f"{L:.1f} m of reachable edges drop more than {trigger:.2f} m within {probe:.2f} m; "
             f"{good_h:.1f} m guarded to {H:.2f} m")
    if (~tall).any():
        bad_idx = np.nonzero(~tall)[0]
        pts = []
        for i in bad_idx[:: max(1, len(bad_idx) // 4)][:4]:
            sp = nav.label[S[i]]
            where = nav.space_ids[sp] if sp >= 0 else f"z {nav.z[S[i]]:.1f}"
            pts.append(f"({nav.x[S[i]]:.1f}, {nav.y[S[i]]:.1f}) {where} drop {sides[i][3]:.1f} m too low or open")
        det_h += f"; unguarded {(n - tall.sum()) * h:.1f} m, e.g. " + "; ".join(pts)
    out = [Check("Guards at drops", GROUP, good_h / L, det_h, value=(n - tall.sum()) * h, source=src)]
    nt = int(tall.sum())
    if nt:
        ng = int((tall & gap).sum())
        lim = ", ".join(f"{g:.2f} m up to {a:.2f} m" if a < 50 else f"{g:.2f} m above" for a, g in gaps)
        out.append(Check("Guard openings (gaps)", GROUP, 1.0 - ng / nt,
                         f"{nt * h:.1f} m of guard tall enough; {ng * h:.1f} m lets a sphere through ({lim})",
                         value=ng * h, source=src))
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
    name = f"Route: {r.get('name', 'route')}"
    src = r.get("source", "brief")
    sub = nav.sub
    dist_cfg = r.get("max_distance")

    def dscore(d):
        if not dist_cfg:
            return 1.0
        good, bad = (dist_cfg if isinstance(dist_cfg, (list, tuple)) else (dist_cfg, 2 * float(dist_cfg)))
        return ramp_score(d, float(good), float(bad))

    if "between" in r:
        groups = [_endpoint(nav, g) for g in r["between"]]
        named = [(", ".join(n for n, _ in g) or f"no space matching {str(sel)[:50]}",
                  np.concatenate([x for _, x in g]) if g else np.zeros(0, int)) for g, sel in zip(groups, r["between"])]
        ends_all = [x for _, x in named]
        ends_ids = set(select_spaces(sub, list(r["between"])))
        avoid = [s for s in select_spaces(sub, r.get("avoid")) if s not in ends_ids]
        scores, parts = [], []
        for i in range(len(named)):
            for j in range(i + 1, len(named)):
                (na, a), (nb, b) = named[i], named[j]
                if len(a) == 0 or len(b) == 0:
                    scores.append(0.0)
                    parts.append(f"{(na if len(a) == 0 else nb)[:60]}: nothing to walk to")
                    continue
                d = nav.distances(a, avoid, keep=tuple(ends_all))[b].min()
                scores.append(dscore(d) if np.isfinite(d) else 0.0)
                parts.append(f"{na[:30]} - {nb[:30]}: " + (f"{d:.0f} m" if np.isfinite(d) else _why_not(nav, a, b)))
        det = "between " + " / ".join(n[:40] for n, _ in named) + ("; avoiding " + ", ".join(avoid) if avoid else "") \
            + ": " + "; ".join(parts)
        return Check(name, GROUP, float(np.mean(scores)) if scores else 0.0, det, source=src)

    frm = _endpoint(nav, r.get("from", "access"))
    a = np.concatenate([x for _, x in frm]) if frm else np.zeros(0, int)
    tos = _endpoint(nav, r.get("to"))
    to_ids = set(select_spaces(sub, r.get("to"))) | set(select_spaces(sub, r.get("from")))
    avoid = [s for s in select_spaces(sub, r.get("avoid")) if s not in to_ids]
    if len(a) == 0:
        return Check(name, GROUP, 0.0, f"start not found ({r.get('from')})", source=src)
    if not tos:
        return Check(name, GROUP, 0.0, f"no target found ({r.get('to')})", source=src)
    d_all = nav.distances(a, avoid, keep=tuple(x for _, x in tos))
    res = []
    for tn, b in tos:
        d = float(d_all[b].min()) if len(b) else math.inf
        res.append((tn, d, b))
    parts = [f"{tn}: " + (f"{d:.0f} m" if np.isfinite(d) else
                          ("nothing walkable there" if len(b) == 0 else _why_not(nav, a, b))) for tn, d, b in res]
    sc = [dscore(d) if np.isfinite(d) else 0.0 for _, d, _ in res]
    score = float(np.mean(sc)) if r.get("each", True) else float(max(sc))
    fr = ", ".join(n for n, _ in frm)
    det = f"from {fr[:60]}" + (f" avoiding {', '.join(avoid)}" if avoid else "") + ": " + "; ".join(parts)
    if dist_cfg:
        det += f" (full credit within {dist_cfg[0] if isinstance(dist_cfg, (list, tuple)) else dist_cfg} m)"
    return Check(name, GROUP, score, det, source=src)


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
                out.append(Check(f"Route: {r.get('name', 'route')}", GROUP, 0.0,
                                 f"error: {type(exc).__name__}: {exc}", source=r.get("source", "brief")))
    return out


def check_egress(nav: NavGraph, w: dict) -> list:
    cfg = _section(w, "egress")
    if not cfg:
        return []
    src = cfg.get("source", "regulations A")
    sub = nav.sub
    hab_levels = {s.level for s in sub.spaces.values() if s.type in
                  ("living", "dining", "kitchen", "bedroom", "study", "workroom", "family_room")}
    # a door straight from an interior space to outside ground (terrain or site works), not to a balcony
    ext = [d for d in nav.doors if d["to_ground"] and any(sub.spaces[s].level in hab_levels for s in d["interior"])]
    wn, hn = float(cfg["width"]), float(cfg["height"])
    best, bd = 0.0, None
    for d in ext:
        s = min(ramp_score(d["width"], wn, wn - 0.10), ramp_score(d["head"], hn, hn - 0.15))
        if s >= best:
            best, bd = s, d
    beds = [s for s in nav.space_ids if sub.spaces[s].type == "bedroom"]
    dout = nav.distances(np.nonzero(nav.nav & nav.ground)[0])
    parts, n_ok = [], 0
    for s in beds:
        nodes = nav.space_nodes(s)
        d = float(dout[nodes].min()) if len(nodes) else math.inf
        n_ok += np.isfinite(d)
        parts.append(f"{s} {d:.0f} m" if np.isfinite(d) else f"{s} no way out")
    frac = n_ok / len(beds) if beds else 1.0
    det = (f"{len(ext)} doors lead outside from habitable levels"
           + (f"; best {_door_name(nav, bd)} {bd['width']:.2f} x {bd['head']:.2f} m (need {wn:.2f} x {hn:.2f})"
              if bd else "") + ("; walk from each bedroom to the ground outside: " + ", ".join(parts) if parts else ""))
    return [Check("Egress", GROUP, best * frac, det, source=src)]


CHECKS = (("Reach on foot", check_reach), ("Door clear width", check_doors), ("Hallway width", check_hallways),
          ("Stairs", check_stairs), ("Levels connected", check_levels), ("Ramps", check_ramps),
          ("Guards at drops", check_guards), ("Routes", check_routes), ("Egress", check_egress))


def run(sub, site, spec) -> list:
    w = (spec or {}).get("walk") or {}
    try:
        nav = build_navgraph(sub, site, spec)
    except Exception as exc:
        return [Check("Reach on foot: spaces reachable from the site access", GROUP, 0.0,
                      f"navigation graph failed: {type(exc).__name__}: {exc}"[:300],
                      source=(w.get("reach") or {}).get("source", "regulations B"))]
    out = []
    for name, fn in CHECKS:
        try:
            out += fn(nav, w)
        except Exception as exc:
            out.append(Check(name, GROUP, 0.0, f"error: {type(exc).__name__}: {exc}"[:300]))
    if nav.notes and out:
        out[0].detail = (out[0].detail + " [notes: " + "; ".join(nav.notes[:4]) + "]")[:600]
    return out
