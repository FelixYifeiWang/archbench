"""Structure: does the house stand up on this ground, and does it stay out of the floods.

Method (deterministic, numpy/scipy only, a few seconds for a 400 m2 house on one CPU):

1. Column model. Every element mesh is rasterised on a horizontal grid (`grid_m`, 0.05 m): the
   vertical line through each grid point crosses the element's non-vertical faces; a winding count
   over those crossings (faces facing down enter the solid, faces facing up leave it) gives the z
   intervals of solid material at that point. Open meshes fall back to [lowest, highest] crossing;
   elements too thin for the grid (glass panes) are rasterised from surface samples. This one
   structure answers "what lies under, over and beside what" without ray tracing.
2. Weight. Each element weighs its mesh volume x the regulation's unit weight of its material (the
   thickness-weighted mean over its `layers` when given). An open mesh has no volume: it is taken as
   area / 2 x 0.15 m and flagged. Imposed loads by space type go on the floor element under each
   space polygon (tables of the regulations), roof imposed load or snow (with the slope factor and
   the flat-roof extra) on every exposed top surface, water on tanks (`capacity_l`).
3. Load path. Element A rests on B where, on A's underside, B's material reaches A's bottom from
   below (B starts lower and ends within `contact_tol_m` of A's bottom, or passes through it), or
   does so on a ring of `side_tol_m` around A (slabs framed into walls, beams into columns). A rests
   on the ground where nothing is under it and its bottom is at or below the terrain (or the top of
   a bearing feature such as the boulder). Any solid element but glazing and doors carries what rests
   on it, whatever its type ("other" included) or material (strength is checked separately); guards,
   fixtures, stairs and ramps carry light items only; light attached items (glazing, doors, guards,
   fixtures, "other") hang on anything they touch.
   Floors and paving on grade bear on a sub-base up to `subbase_m` above the terrain. Side connections
   the bearing search cannot see are added after it: member ends framed into a carried host (stringer
   into landing, rib into beam), elements hung from the side of a carried one, lintels over openings
   (see _side_frames); none may close a loop of supports. Loads go down the graph in topological
   order (a cycle is broken inside the cycle that blocks the order); inside each element every grid
   cell sends its load to the nearest support cell in plan, and on to the element or the ground below.
   Only primary structure (walls, columns, footings carrying 1 kN; slabs, roofs, beams, stairs, ramps,
   site works and other items carrying 5 kN) can fail the load path; window and door frames typed as
   beams or columns are not structure. A gap within `build_up_m` of a support, or within that plus the
   terrain grid's relief (its four nodes around the point: the contract does not say how the grid is
   interpolated) of the terrain, is not verified.
4. Spans. For every slab, roof, beam, stair and ramp, each grid row and column is scanned for the
   supports under it: between two supports a simply supported strip, past the last one a cantilever.
   Influence-weighted equivalent loads give the exact mid-span (or tip) deflection of each strip,
   5wL^4/384EI or wc^4/8EI, with thickness from the geometry and E per material (concrete with an
   effective 0.5 for cracking and creep). The two directions act as parallel springs, reduced by a
   torsion factor for two-way panels (Timoshenko plate coefficients over Grashof-Rankine strips).
   Limits per task; a cantilever's span is twice its length. Bending: concrete 0.15 fck b d2,
   timber, steel, masonry and stone against allowable stresses; beams by whole cross-sections. Each
   element's utilisation is robust (exceeded over 10% of it or throughout a 1 m window) and only a
   grounded element with a structural material can fail; within 2% of 1, or governed by an element
   with no material, the check is not verified. Timber whose layers put insulation against the timber
   is also read with that insulation as solid timber (rafters or joists with insulation between, which
   the layer list cannot say): failing only as drawn is not verified. Treads of a stair drawn as treads
   resting on each other count only where they span clear between supports with nothing under them.
   The ratio that decides gross failure (Check.ratio of bending, shear, compression and bearing) uses
   only the demand the grader knows for certain: self-weight, area loads and what rests on an element,
   not what reaches it through side connections or treads resting on treads (_certain_loads).
5. Ground. Footings are foundations, walls and columns on the ground, and floors or paving on grade
   that take more than 10% of their load straight from walls or columns. Each footing's mean contact
   pressure (load / exact base area) is compared with `site.bearing_at` under it (a footing in
   topsoil or fill bears on the first layer below with an allowable); the worst ratio is the check's
   ratio. A contact under 4 raster cells or smaller than its post's section is a raster artifact (not
   verified). Footing depth against `site.min_footing_depth` with a 5 cm tolerance (rock zones have none).
6. Floods, lateral system (city, SNI 1726 SDC D), wind overturning and sliding of the whole house
   about the convex hull of its ground contacts: see the checks below.

`load_takedown(sub, site, spec)` returns the per-element loads and per-foundation pressures (cached
on `sub`) for the other modules.
"""
from __future__ import annotations

import copy
import json
import math
import re
from dataclasses import dataclass, field

import numpy as np

from .model import OPEN_TYPES, Check, ramp_score, sample_polygon

GROUP = "structure"
GROUND = -2
SPAN_TYPES = ("slab", "roof", "beam", "stair", "ramp")
PLATE_TYPES = ("slab", "roof")        # analysed as plates (plate.py); beams, stairs and ramps as strips
FLOOR_SURFACES = {"slab", "stair", "ramp", "roof", "site", "foundation", "beam"}
ATTACHED = {"glazing", "door", "guard", "fixture", "other"}
NEVER_SUPPORT_TYPES = {"glazing", "door"}
LIGHT_SUPPORT_TYPES = {"stair", "ramp", "guard"}   # carry stairs and attached items, not the building
NO_HEAVY_SUPPORT = LIGHT_SUPPORT_TYPES | {"fixture"}  # fixtures and guards hold nothing structural up
NONSTRUCT_MAT = {"glass", "mineral_wool", "render", "roof_tile", "soil"}
STRUCT_MAT = ("concrete", "masonry", "stone", "steel", "timber")
INSULATION_MAT = ("mineral_wool",)
PATH_TYPES = {"slab", "roof", "beam", "column", "wall", "stair", "ramp", "foundation"}  # must reach the ground
PRIMARY_TYPES = PATH_TYPES | {"site"}   # primary structure: a floating one fails the load path
BEARING_ONLY = {"wall", "column", "foundation"}   # must stand on something; never "hung" from a neighbour
HOST_TYPES = {"wall", "column", "beam", "slab", "roof", "foundation", "site"}   # can carry what is fixed to its side
SIDE_HOSTS = HOST_TYPES | {"stair", "ramp"}   # a step fixed to the side of a carried landing or flight is carried
FRAMED_TYPES = ("beam", "stair", "ramp")      # members whose end may be framed into the side of a host
SUBBASE_TYPES = ("slab", "site")              # floors and paving on grade bear on a sub-base
PARKING = {"garage", "carport"}
SNOW_TYPES = {"roof", "slab", "stair", "ramp", "beam", "glazing", "fixture", "other"}
# window and door joinery that a design may type as beam or column: not structure
FRAME_WORDS = ("sash", "mullion", "transom", "casement", "muntin", "glazing bar", "glazing-bar", "glazing_bar",
               "window frame", "window-frame", "window_frame", "door frame", "door-frame", "door_frame")

DEFAULTS: dict = {
    "grid_m": 0.05,
    "max_crossings": 6_000_000,
    "contact_tol_m": 0.08,
    "side_tol_m": 0.06,
    "pad_gap_m": 0.5,               # a column this far over its own pad: a buried footing (soil or a stub between)
    "plate_over_ld": 30.0,          # a slab or roof may span over a beam to supports this many depths apart
    "ground_tol_m": 0.10,
    "open_mesh_thickness_m": 0.15,
    "tank_shell_m": 0.01,
    # Grader v5.0 method settings (not rules): see the checks that use them
    "fixture_bulk_kN_m3": 5.0,      # equipment, furniture, built-ins: weight / enclosed volume (a full radiator,
                                    # a cast-iron stove; heat pumps, boilers and kitchen islands weigh 1-3)
    "subbase_m": 0.25,              # a floor or paving on grade within this of the terrain bears on its sub-base
    "build_up_m": 0.15,             # screed and finishes a model may leave out between a slab and what stands on it
    "load_path_secondary_kN": 5.0,  # slabs, beams, stairs, roofs, site items carrying less are secondary pieces
    "load_path_bearing_min_kN": 1.0,  # walls, columns, footings carrying less are scraps
    "lintel_max_span_m": 6.0,       # a wall piece over an opening spans at most this between the walls beside it
    "lintel_min_opening_m": 0.5,    # ... over an opening at least this tall (or over a window or door)
    "util_tolerance": 0.02,         # utilisation within 2% of 1.0 (span length to one raster step): not verified
    "robust_window_m": 1.0,         # a utilisation governs when exceeded over 10% of an element or a 1 m window
    "depth_tol_m": 0.05,            # footing depth: terrain slope across a footing and finished-grade uncertainty
    "floor_tol_m": 0.02,            # floor levels against the flood: within 2 cm is not verified
    "cover_min_m": 1.8,             # a room has a slab, roof or glazing over it at least this far above its floor
    "unit_weight_kN_m3": {"concrete": 25.0, "masonry": 20.0, "stone": 25.0, "steel": 78.5, "timber": 5.0,
                          "glass": 25.0, "mineral_wool": 0.3, "render": 18.0, "roof_tile": 19.0, "soil": 18.0},
    "default_unit_weight_kN_m3": 20.0,
    "water_kN_m3": 10.0,
    "live_kPa": {"default": 2.0, "roof": 0.6, "by_space": {}},
    "snow": {"ground_kPa": 0.0, "roof_factor": 0.8, "min_kPa": 0.0, "flat_extra_kPa": 0.0,
             "flat_max_slope": 0.03, "slope_deg": [30.0, 60.0]},
    "E_GPa": {"concrete": 30.0, "timber": 11.0, "steel": 200.0, "masonry": 5.0, "stone": 20.0},
    "E_eff_factor": {"concrete": 0.5},
    "deflection": {"limits": [{"applies": ["floor", "roof"], "load": "total", "ratio": 250}],
                   "cantilever_span_factor": 2.0, "lateral_spread_m": 0.6, "source": "regulations A"},
    "strength": {"load_factor": 1.4, "concrete_fck_MPa": 25.0, "concrete_k": 0.15,
                 "allow_bending_MPa": {"timber": 10.0, "steel": 150.0, "masonry": 0.25, "stone": 1.0}},
    "compression": {"allow_MPa": {"concrete": 10.0, "masonry": 1.5, "stone": 4.0, "timber": 8.0, "steel": 140.0},
                    "allow_upper_MPa": {"concrete": 20.0, "masonry": 4.0, "stone": 8.0, "timber": 9.9, "steel": 211.0},
                    "buckling_fs": 3.0, "wall_slenderness_max": 27.0, "storey_height_m": 3.5},
    "cantilever_backspan": None,
    "foundations": {"overload_zero_at": 2.0, "subgrade_k_MN_m3": 30.0, "block_m": 0.25,
                    "depth_zero_at_fraction": 0.5, "pile_min_length_m": 3.0, "soft_words": [],
                    "differential": False, "rock_words": ["rock", "sandstone", "limestone", "boulder", "shelf"]},
    "cliff": None,
    "flood": {"mode": "none"},
    "lateral": {"enabled": False, "min_wall_line_m": 1.0},
    "wind": {"V_m_s": 25.0, "exposure_factor": 1.0, "Cp": 1.3, "fs_required": 1.5, "fs_zero": 1.0,
             "friction": 0.5, "raster_m": 0.25},
    "weights": {},
}


# ---------------------------------------------------------------- config
def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _cfg(spec: dict) -> dict:
    return _merge(DEFAULTS, (spec or {}).get("structure") or {})


# ---------------------------------------------------------------- rasteriser
def _split4(tri: np.ndarray) -> np.ndarray:
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
    return np.concatenate([np.stack(t, 1) for t in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])


def _crossings(tri: np.ndarray, x0: float, y0: float, step: float, nx: int, ny: int, chunk: int = 2_000_000):
    """Vertical lines through cell centres x0 + (i + .5) step crossing triangles (n, 3, 3).
    Returns (flat cell j * nx + i, z, unit normal z) of every crossing of a non-vertical face."""
    empty = (np.zeros(0, np.int64), np.zeros(0), np.zeros(0))
    if len(tri) == 0:
        return empty
    tri = np.asarray(tri, dtype=float)
    for _ in range(12):
        e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        cr = np.cross(e1, e2)
        n2 = np.linalg.norm(cr, axis=1)
        nz = np.divide(cr[:, 2], n2, out=np.zeros(len(tri)), where=n2 > 1e-14)
        keep = np.abs(nz) > 1e-3
        tri, e1, e2, nz = tri[keep], e1[keep], e2[keep], nz[keep]
        xs, ys = tri[:, :, 0], tri[:, :, 1]
        i0 = np.clip(np.ceil((xs.min(1) - x0) / step - 0.5), 0, nx).astype(np.int64)
        i1 = np.clip(np.floor((xs.max(1) - x0) / step - 0.5), -1, nx - 1).astype(np.int64)
        j0 = np.clip(np.ceil((ys.min(1) - y0) / step - 0.5), 0, ny).astype(np.int64)
        j1 = np.clip(np.floor((ys.max(1) - y0) / step - 0.5), -1, ny - 1).astype(np.int64)
        ni, nj = i1 - i0 + 1, j1 - j0 + 1
        cnt = np.where((ni > 0) & (nj > 0), ni * nj, 0)
        big = cnt > chunk
        if not big.any():
            break
        tri = np.concatenate([tri[~big], _split4(tri[big])])
    sel = cnt > 0
    if not sel.any():
        return empty
    tri, e1, e2, nz, i0, j0, ni, cnt = tri[sel], e1[sel], e2[sel], nz[sel], i0[sel], j0[sel], ni[sel], cnt[sel]
    ax, ay, az = tri[:, 0, 0], tri[:, 0, 1], tri[:, 0, 2]
    det = e1[:, 0] * e2[:, 1] - e2[:, 0] * e1[:, 1]
    csum = np.cumsum(cnt)
    out_c, out_z, out_n = [], [], []
    start = 0
    while start < len(cnt):
        base = csum[start - 1] if start else 0
        end = max(int(np.searchsorted(csum, base + chunk, "right")), start + 1)
        c = cnt[start:end]
        tot = int(c.sum())
        rep = np.repeat(np.arange(start, end), c)
        k = np.arange(tot) - np.repeat(np.cumsum(c) - c, c)
        nis = ni[rep]
        I = i0[rep] + k % nis
        J = j0[rep] + k // nis
        wx = x0 + (I + 0.5) * step - ax[rep]
        wy = y0 + (J + 0.5) * step - ay[rep]
        d = det[rep]
        u = (wx * e2[rep, 1] - e2[rep, 0] * wy) / d
        v = (e1[rep, 0] * wy - wx * e1[rep, 1]) / d
        ok = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
        r = rep[ok]
        out_c.append(J[ok] * nx + I[ok])
        out_z.append(az[r] + u[ok] * e1[r, 2] + v[ok] * e2[r, 2])
        out_n.append(nz[r])
        start = end
    return np.concatenate(out_c), np.concatenate(out_z), np.concatenate(out_n)


def _intervals(cells, z, nz, solid: bool, vsign: float):
    """Crossings of one element -> (cell, z0, z1, |nz| at bottom, |nz| at top) intervals of solid material."""
    if len(cells) == 0:
        return (np.zeros(0, np.int64),) + (np.zeros(0),) * 4
    o = np.lexsort((z, cells))
    c, z, nz = cells[o], z[o], nz[o]
    start = np.r_[True, c[1:] != c[:-1]]
    gid = np.cumsum(start) - 1
    ng = int(gid[-1]) + 1
    good = np.zeros(ng, bool)
    res = []
    if solid:
        d = np.where(nz * vsign < 0, 1, -1)
        dup = np.r_[False, (c[1:] == c[:-1]) & (np.abs(z[1:] - z[:-1]) < 1e-7) & (d[1:] == d[:-1])]
        c, z, nz, d, start, gid = c[~dup], z[~dup], nz[~dup], d[~dup], None, gid[~dup]
        cs = np.cumsum(d)
        first = np.r_[True, gid[1:] != gid[:-1]]
        base = (cs - d)[first][gid]
        cnt = cs - base
        prev = cnt - d
        last = np.r_[gid[1:] != gid[:-1], True]
        neg = np.zeros(ng, bool)
        np.logical_or.at(neg, gid, cnt < 0)
        endbad = np.zeros(ng, bool)
        endbad[gid[last]] = cnt[last] != 0
        good = ~(neg | endbad)
        gk = good[gid]
        opens = np.nonzero(gk & (prev == 0) & (d == 1))[0]
        closes = np.nonzero(gk & (cnt == 0) & (d == -1))[0]
        if len(opens) == len(closes) and len(opens):
            res.append((c[opens], z[opens], z[closes], np.abs(nz[opens]), np.abs(nz[closes])))
    bad = ~good
    if bad.any():
        bk = bad[gid]
        cb, zb, nb, gb = c[bk], z[bk], nz[bk], gid[bk]
        f = np.r_[True, gb[1:] != gb[:-1]]
        lst = np.r_[gb[1:] != gb[:-1], True]
        res.append((cb[f], zb[f], zb[lst], np.abs(nb[f]), np.abs(nb[lst])))
    if not res:
        return (np.zeros(0, np.int64),) + (np.zeros(0),) * 4
    return tuple(np.concatenate([r[i] for r in res]) for i in range(5))


def _sampled_intervals(mesh, x0, y0, step, nx, ny):
    """Fallback for elements thinner than the grid: [zmin, zmax] of surface samples per cell."""
    import trimesh

    try:
        v, _ = trimesh.remesh.subdivide_to_size(mesh.vertices, mesh.faces, max_edge=step / 2, max_iter=12)
    except Exception:
        v = mesh.vertices
    v = np.asarray(v, float)
    i = np.floor((v[:, 0] - x0) / step).astype(np.int64)
    j = np.floor((v[:, 1] - y0) / step).astype(np.int64)
    ok = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
    if not ok.any():
        return (np.zeros(0, np.int64),) + (np.zeros(0),) * 4
    cell = j[ok] * nx + i[ok]
    z = v[ok, 2]
    o = np.lexsort((z, cell))
    cell, z = cell[o], z[o]
    f = np.r_[True, cell[1:] != cell[:-1]]
    lst = np.r_[cell[1:] != cell[:-1], True]
    n = int(f.sum())
    return cell[f], z[f], z[lst], np.ones(n), np.ones(n)


# ---------------------------------------------------------------- element data
@dataclass
class _El:
    id: str
    type: str
    material: str
    meta: dict
    solid: bool
    volume: float
    gamma: float
    weight: float
    struct_frac: float
    smat: str | None             # structural material (stiffness, strength)
    water_kN: float = 0.0
    flags: list = field(default_factory=list)
    centroid: tuple = (0.0, 0.0, 0.0)
    struct_frac_fav: float | None = None   # timber with insulation against it: may be a rafter or joist zone
    struct_t: float = 0.0                  # sum of the structural layers' thicknesses (0 without layers)
    layers_t: float = 0.0                  # sum of all layers' thicknesses (0 without layers)


def _num(x, default=0.0) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _no_smat(material: str | None) -> str:
    """Why an element has no structural material: none given in design.json (the contract asks for one), or a
    declared material that is not structural."""
    return ("no structural material: no material in design.json" if not material
            else f"no structural material: '{material}' is not structural")


def _element_props(e, cfg) -> _El:
    uw = cfg["unit_weight_kN_m3"]
    flags = []
    mat = (e.material or "").lower()
    layers = [la for la in (e.meta.get("layers") or []) if isinstance(la, dict)]
    tot, gsum, struct_t, best = 0.0, 0.0, 0.0, (0.0, None)
    seq = []   # (material, thickness) of the layers in their order, for the rafter-zone reading
    for la in layers:
        t = _num(la.get("thickness"))
        m = str(la.get("material", "")).lower()
        if t <= 0:
            continue
        seq.append((m, t))
        g = uw.get(m)
        if g is None:
            g = cfg["default_unit_weight_kN_m3"]
            flags.append(f"layer material '{m}' unknown")
        tot += t
        gsum += t * float(g)
        if m in STRUCT_MAT:
            struct_t += t
            if t > best[0]:
                best = (t, m)
    frac_fav = None
    if tot > 0:
        gamma = gsum / tot
        struct_frac = struct_t / tot if struct_t > 0 else 1.0
        smat = best[1] or (mat if mat in STRUCT_MAT else None)
        if smat == "timber" and struct_t > 0:
            # the layer list cannot say "rafters (or joists) with insulation between": an insulation layer directly
            # against a timber layer may be that zone. Most favourable reading: it is solid timber (weight as drawn)
            ins = sum(t for i, (m_, t) in enumerate(seq) if m_ in INSULATION_MAT
                      and any(0 <= j < len(seq) and seq[j][0] == "timber" for j in (i - 1, i + 1)))
            if ins > 0:
                frac_fav = min(1.0, (struct_t + ins) / tot)
    else:
        g = uw.get(mat)
        if g is None:
            g = cfg["default_unit_weight_kN_m3"]
            if e.type not in ("glazing",):
                flags.append(f"material '{mat or '-'}' unknown")
            if e.type == "glazing":
                g = uw.get("glass", 25.0)
        gamma = float(g)
        struct_frac = 1.0
        smat = mat if mat in STRUCT_MAT else None
    m = e.mesh
    solid = bool(e.is_solid)
    if solid:
        vol = float(e.volume)
    else:
        vol = float(m.area) / 2.0 * float(cfg["open_mesh_thickness_m"])
        flags.append("open mesh: volume estimated as area/2 x %.2f m" % cfg["open_mesh_thickness_m"])
    water = 0.0
    cap = _num(e.meta.get("capacity_l"))
    if cap > 0:
        water = cap / 1000.0 * float(cfg["water_kN_m3"])
        if solid and e.type in ("fixture", "other"):  # a tank is a hollow shell, not a solid block
            vol = min(vol, float(m.area) * float(cfg.get("tank_shell_m", 0.01)))
            flags.append("tank: weighed as a %.0f mm shell plus its water" % (1000 * float(cfg.get("tank_shell_m", 0.01))))
    elif e.type == "fixture":
        # Equipment, furniture and built-ins are drawn as closed boxes: their solid volume x the density of steel or
        # stone is ten to fifty times what they weigh. Weigh them at a bulk density instead (never more than solid).
        bulk = float(cfg.get("fixture_bulk_kN_m3", 5.0))
        if bulk < gamma:
            flags.append("fixture: weighed at a bulk %.1f kN/m3 of its volume, not as solid %s" % (bulk, mat or "-"))
            gamma = bulk
    try:
        cen = tuple(float(v) for v in (m.center_mass if solid else m.bounds.mean(0)))
    except Exception:
        cen = tuple(float(v) for v in m.bounds.mean(0))
    return _El(e.id, e.type, mat, e.meta, solid, vol, gamma, vol * gamma, struct_frac, smat, water, flags, cen,
               frac_fav, struct_t, tot)


def _is_frame(el: _El) -> bool:
    """Window or door joinery typed beam or column (a sash rail, a mullion): not structure."""
    if el.type not in ("beam", "column"):
        return False
    text = " ".join(str(x) for x in (el.id, el.meta.get("name", ""), el.meta.get("what", ""))).lower()
    return any(w in text for w in FRAME_WORDS)


# ---------------------------------------------------------------- the column model
class _Model:
    """Rasterised elements: intervals (cell, elem, z0, z1) sorted by cell, and per-element cell summaries."""

    def __init__(self, sub, site, cfg):
        self.cfg = cfg
        self.site = site
        ids = sorted(k for k, e in sub.elements.items() if len(e.mesh.faces))
        self.ids = ids
        self.els = [_element_props(sub.elements[k], cfg) for k in ids]
        n = len(ids)
        self.n = n
        if n == 0:
            raise ValueError("the model has no elements")
        meshes = [sub.elements[k].mesh for k in ids]
        lo = np.min([m.bounds[0] for m in meshes], axis=0)
        hi = np.max([m.bounds[1] for m in meshes], axis=0)
        proj = sum(float(np.abs(m.area_faces * m.face_normals[:, 2]).sum()) for m in meshes)
        step = float(cfg["grid_m"])
        step = max(step, math.sqrt(proj / float(cfg["max_crossings"])))
        self.step = step
        self.coarsened = step > float(cfg["grid_m"]) + 1e-9
        self.x0 = math.floor(lo[0]) - 1.0 + 0.00731
        self.y0 = math.floor(lo[1]) - 1.0 + 0.00377
        self.nx = int(math.ceil((hi[0] - self.x0) / step)) + 3
        self.ny = int(math.ceil((hi[1] - self.y0) / step)) + 3
        self.cell_area = step * step
        self.zmin, self.zmax = float(lo[2]), float(hi[2])
        parts = []
        for k, m in enumerate(meshes):
            el = self.els[k]
            c, z, nzv = _crossings(m.triangles, self.x0, self.y0, step, self.nx, self.ny)
            vs = 1.0 if float(m.volume) >= 0 else -1.0
            iv = _intervals(c, z, nzv, el.solid, vs)
            rvol = float(np.sum(iv[2] - iv[1])) * self.cell_area
            if len(iv[0]) == 0 or (el.solid and rvol < 0.3 * el.volume):
                sv = _sampled_intervals(m, self.x0, self.y0, step, self.nx, self.ny)
                if len(sv[0]):
                    iv = tuple(np.concatenate([a, b]) for a, b in zip(iv, sv)) if len(iv[0]) else sv
                    el.flags.append("thinner than the grid: rasterised from surface samples")
            if len(iv[0]) == 0:  # degenerate: one cell at its centre
                cx, cy = m.bounds.mean(0)[:2]
                cell = np.array([int((cy - self.y0) // step) * self.nx + int((cx - self.x0) // step)], np.int64)
                iv = (cell, np.array([m.bounds[0][2]]), np.array([m.bounds[1][2]]), np.ones(1), np.ones(1))
            parts.append((np.full(len(iv[0]), k, np.int32),) + iv)
        IE = np.concatenate([p[0] for p in parts])
        IC = np.concatenate([p[1] for p in parts])
        Z0 = np.concatenate([p[2] for p in parts])
        Z1 = np.concatenate([p[3] for p in parts])
        NB = np.concatenate([p[4] for p in parts])
        NT = np.concatenate([p[5] for p in parts])
        o = np.lexsort((Z0, IC))
        self.IC, self.IE, self.Z0, self.Z1, self.NB, self.NT = IC[o], IE[o], Z0[o], Z1[o], NB[o], NT[o]
        # per element summaries
        o2 = np.lexsort((Z0, IC, IE))
        e2, c2, a0, a1, nb, nt = IE[o2], IC[o2], Z0[o2], Z1[o2], NB[o2], NT[o2]
        f = np.r_[True, (e2[1:] != e2[:-1]) | (c2[1:] != c2[:-1])]
        gid = np.cumsum(f) - 1
        ng = int(gid[-1]) + 1
        top = np.full(ng, -np.inf)
        np.maximum.at(top, gid, a1)
        thick = np.bincount(gid, weights=a1 - a0, minlength=ng)
        is_top = a1 >= top[gid] - 1e-12
        ntop = np.zeros(ng)
        ntop[gid[is_top]] = nt[is_top]
        ge, gc, a0f, nbf = e2[f], c2[f], a0[f], nb[f]
        bounds = np.searchsorted(ge, np.arange(n + 1))
        self.cells, self.cz0, self.cz1, self.ct, self.cnb, self.cnt = [], [], [], [], [], []
        for k in range(n):
            s, t = bounds[k], bounds[k + 1]
            self.cells.append(gc[s:t])
            self.cz0.append(a0f[s:t])
            self.cz1.append(top[s:t])
            self.ct.append(thick[s:t])
            self.cnb.append(nbf[s:t])
            self.cnt.append(ntop[s:t])
        self._by_elem = np.argsort(self.IE, kind="stable")
        self._eb = np.searchsorted(self.IE[self._by_elem], np.arange(n + 1))
        self.types = np.array([el.type for el in self.els])
        self.attached = np.array([el.type in ATTACHED for el in self.els])
        # a rendered wall with a concrete or masonry layer is structure: the layers decide, not the finish named first
        self.structural = np.array([el.type not in NEVER_SUPPORT_TYPES
                                    and (el.smat is not None or el.material not in NONSTRUCT_MAT)
                                    for el in self.els])
        # bearing (load path): any solid element but glazing and doors carries what rests on it geometrically, whatever
        # its type ("other" is a type the contract allows) or material; whether it is strong enough is a strength
        # check (not verified without a structural material). Guards and fixtures carry light items only (below)
        self.can_support = np.array([el.type not in NEVER_SUPPORT_TYPES for el in self.els])
        self.can_support_heavy = self.can_support & ~np.isin(self.types, list(NO_HEAVY_SUPPORT))
        self.light_query = self.attached | np.isin(self.types, ["stair", "ramp"])
        self.frame = np.array([_is_frame(el) for el in self.els])
        # exact plan area of each element's underside (down-facing faces): footing contact areas without the
        # raster's edge error
        self.base_area = []
        for m in meshes:
            try:
                nz = m.face_normals[:, 2]
                dn = nz < -0.5
                self.base_area.append(float(np.sum(m.area_faces[dn] * -nz[dn])))
            except Exception:
                self.base_area.append(0.0)
        # wall thickness from the mesh: 2 x volume / area of its vertical faces (both faces of a wall)
        self.t_mesh = np.zeros(n)
        for k, m in enumerate(meshes):
            if self.els[k].type == "wall" and self.els[k].solid:
                try:
                    vert = np.abs(m.face_normals[:, 2]) < 0.1
                    av = float(m.area_faces[vert].sum())
                    if av > 0:
                        self.t_mesh[k] = 2.0 * abs(float(m.volume)) / av
                except Exception:
                    pass
        self._bfeat = None

    def ivals(self, k: int):
        """Indices of element k's intervals in the cell-sorted arrays."""
        return self._by_elem[self._eb[k]:self._eb[k + 1]]

    # ---- grid helpers
    def xy(self, cells):
        cells = np.asarray(cells, np.int64)
        return self.x0 + (cells % self.nx + 0.5) * self.step, self.y0 + (cells // self.nx + 0.5) * self.step

    def cell_of(self, x, y):
        i = np.floor((np.asarray(x) - self.x0) / self.step).astype(np.int64)
        j = np.floor((np.asarray(y) - self.y0) / self.step).astype(np.int64)
        ok = (i >= 0) & (i < self.nx) & (j >= 0) & (j < self.ny)
        return np.where(ok, j * self.nx + i, -1)

    def pairs(self, qcell):
        """(query index, interval index) for every interval in each query cell."""
        qcell = np.asarray(qcell, np.int64)
        s = np.searchsorted(self.IC, qcell, "left")
        e = np.searchsorted(self.IC, qcell, "right")
        n = e - s
        tot = int(n.sum())
        q = np.repeat(np.arange(len(qcell)), n)
        k = s[q] + np.arange(tot) - np.repeat(np.cumsum(n) - n, n)
        return q, k

    def local(self, k_or_cells, pad: int):
        cells = self.cells[k_or_cells] if isinstance(k_or_cells, (int, np.integer)) else k_or_cells
        i, j = cells % self.nx, cells // self.nx
        i0, j0 = int(i.min()) - pad, int(j.min()) - pad
        W, H = int(i.max()) - i0 + 1 + pad, int(j.max()) - j0 + 1 + pad
        return i0, j0, H, W, (j - j0).astype(np.int64), (i - i0).astype(np.int64)

    # ---- site
    def ground_top(self, x, y):
        """Terrain level, raised to the top of bearing features (the boulder, rock shelves)."""
        x = np.atleast_1d(np.asarray(x, float))
        y = np.atleast_1d(np.asarray(y, float))
        if self.site is None:
            return np.full(x.shape, self.zmin)
        g = _site_vec(self.site.ground_z, x, y)
        if self._bfeat is None:
            from shapely.geometry import Polygon
            self._bfeat = []
            for f in getattr(self.site, "features", []) or []:
                try:
                    if f.get("allowable_kPa") is not None and f.get("top_z") is not None and f.get("polygon"):
                        self._bfeat.append((Polygon(f["polygon"]), float(f["top_z"])))
                except Exception:
                    pass
        if self._bfeat:
            import shapely
            for poly, top in self._bfeat:
                inside = shapely.contains_xy(poly, x, y)
                g = np.where(inside, np.fmax(g, top), g)
        return g


def _site_vec(fn, x, y):
    try:
        r = np.asarray(fn(x, y), dtype=float)
        if r.shape == np.shape(x):
            return r
    except Exception:
        pass
    return np.array([_num(fn(float(a), float(b)), np.nan) for a, b in zip(np.ravel(x), np.ravel(y))]).reshape(np.shape(x))


# ---------------------------------------------------------------- supports
def _best_support(M: _Model, qcell, qelem, qz, qtop=None, mode="bearing", chunk=400_000, fav=()):
    """For each query (cell, element, underside z): the element whose material reaches that underside from
    below (or, mode 'contact', touches the element's z range at all). Returns element index or -1.
    A support's material must start at least 2 cm below the underside (an element beside it at the same level is not
    under it). Favourable readings (`fav`, for the uncertainty reruns only): "thin" also accepts material thinner than
    that lying wholly under the underside (a 6 mm flange); "overlap" also accepts material that starts at the
    underside's level (a post cast through a slab, a column fused into a wall corner); "pad" lets a column bear on
    a footing up to `pad_gap_m` under it (a buried pad with soil or an undrawn stub between)."""
    out = np.full(len(qcell), -1, np.int64)
    tol, eps = float(M.cfg["contact_tol_m"]), 0.02
    fav = set(fav or ())
    for s in range(0, len(qcell), chunk):
        sl = slice(s, s + chunk)
        q, k = M.pairs(qcell[sl])
        if len(q) == 0:
            continue
        qe = qelem[sl][q]
        B = M.IE[k]
        b0, b1 = M.Z0[k], M.Z1[k]
        z = qz[sl][q]
        if mode == "bearing":
            elig = np.where(M.light_query[qe], M.can_support[B] | M.attached[qe], M.can_support_heavy[B])
            low = b0 < z - eps
            if "thin" in fav:
                low |= b1 <= z + 1e-3
            if "overlap" in fav:
                low |= b0 <= z + 1e-3
            tl = tol
            if "pad" in fav:
                pad = (M.types[qe] == "column") & (M.types[B] == "foundation")
                tl = np.where(pad, max(tol, float(M.cfg.get("pad_gap_m", 0.5))), tol)
            ok = (B != qe) & low & (b1 >= z - tl - 1e-6) & elig
            gap = np.abs(b1 - z)
        else:
            zt = qtop[sl][q]
            ok = (B != qe) & (b0 <= zt + tol) & (b1 >= z - tol)
            gap = np.maximum(0.0, z - b1)
        if not ok.any():
            continue
        q, B, gap = q[ok], B[ok], gap[ok]
        o = np.lexsort((gap, q))
        q, B = q[o], B[o]
        f = np.r_[True, q[1:] != q[:-1]]
        out[s + q[f]] = B[f]
    return out


def _disk(r: int):
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return (xx * xx + yy * yy) <= r * r + 0.5


def _ring(M: _Model, k: int, r: int):
    """Cells within r of element k but outside it, with the bottom / top z of the nearest element cell."""
    from scipy import ndimage

    i0, j0, H, W, jj, ii = M.local(k, r + 1)
    mask = np.zeros((H, W), bool)
    mask[jj, ii] = True
    z0 = np.zeros((H, W))
    z1 = np.zeros((H, W))
    z0[jj, ii] = M.cz0[k]
    z1[jj, ii] = M.cz1[k]
    ring = ndimage.binary_dilation(mask, structure=_disk(r)) & ~mask
    if not ring.any():
        return np.zeros(0, np.int64), np.zeros(0), np.zeros(0)
    _, (nj, ni) = ndimage.distance_transform_edt(~mask, return_indices=True)
    rj, ri = np.nonzero(ring)
    cells = (rj + j0).astype(np.int64) * M.nx + (ri + i0)
    sj, si = nj[rj, ri], ni[rj, ri]
    return cells, z0[sj, si], z1[sj, si]


@dataclass
class _Supports:
    cell: list          # per element: support cells (flat)
    target: list        # per element: target element index or GROUND
    ground_mask: list   # per element: bool over its own cells, True where it bears on the ground
    sup_mask: list      # per element: bool over its own cells, True where something is under it


def _find_supports(M: _Model, ground_band=None, fav=()) -> _Supports:
    """Bearing supports of every element (and side contacts in a ring around it). `ground_band` (m): bear on the
    terrain also within this plus the terrain grid's relief at each point (the load path's uncertainty band). `fav`:
    favourable readings of _best_support, and "subbase": a floor or paving on grade (and an untyped 'other' element)
    bears on its sub-base within `subbase_m` plus the terrain grid's relief (the band's reading of the sub-base);
    "linear": the band adds the spread among linear readings of the grid (_terrain_spread_at), not the relief."""
    n = M.n
    fav = set(fav or ())
    tol_g = float(M.cfg["ground_tol_m"])
    r = max(1, int(math.ceil(float(M.cfg["side_tol_m"]) / M.step - 1e-9)))
    qc = np.concatenate(M.cells)
    qe = np.concatenate([np.full(len(M.cells[k]), k, np.int64) for k in range(n)])
    qz = np.concatenate(M.cz0)
    # a post fused into a host at its own level ("overlap") only where nothing is under it and the ground is not
    # within reach: otherwise two pieces standing side by side on the ground would bear on each other
    best = _best_support(M, qc, qe, qz, fav=fav - {"overlap"})
    none = best < 0
    if none.any():
        x, y = M.xy(qc[none])
        g = M.ground_top(x, y)
        # a floor or paving on grade a little above the terrain bears on its sub-base (hardcore, 150-250 mm)
        sub_t = list(SUBBASE_TYPES) + (["other"] if "subbase" in fav else [])
        on_sub = np.isin(M.types[qe[none]], sub_t)
        tol_e = np.where(on_sub, max(tol_g, float(M.cfg.get("subbase_m", 0.25))), tol_g)
        if ground_band is not None:
            # where a modelled element stands under the point above the terrain as drawn, the gap is to that element
            # and exact: the band applies only where nothing modelled is under it
            rel = _terrain_relief_at(M, x, y)
            over = _over_element(M, qc[none], qe[none], qz[none], g)
            band_e = np.where(over, 0.0, float(ground_band) + (_terrain_spread_at(M, x, y) if "linear" in fav
                                                                   else rel))
            if "subbase" in fav:
                band_e = np.maximum(band_e, np.where(on_sub & ~over, float(M.cfg.get("subbase_m", 0.25)) + rel, 0.0))
            tol_e = np.maximum(tol_e, band_e)
        on = np.nan_to_num(qz[none] - g, nan=np.inf) <= tol_e + 1e-6
        b = best[none]
        b[on] = GROUND
        if "overlap" in fav and (~on).any():
            ii = np.nonzero(none)[0][~on]
            b[~on] = _best_support(M, qc[ii], qe[ii], qz[ii], fav=fav)
        best[none] = b
    bounds = np.r_[0, np.cumsum([len(c) for c in M.cells])]
    cell, target, gmask, smask = [], [], [], []
    ring_c, ring_e, ring_z0, ring_z1 = [], [], [], []
    for k in range(n):
        rc, rz0, rz1 = _ring(M, k, r)
        ring_c.append(rc)
        ring_e.append(np.full(len(rc), k, np.int64))
        ring_z0.append(rz0)
        ring_z1.append(rz1)
    rc = np.concatenate(ring_c)
    re = np.concatenate(ring_e)
    rz0 = np.concatenate(ring_z0)
    rz1 = np.concatenate(ring_z1)
    rbest = _best_support(M, rc, re, rz0, fav=fav)
    rb = np.r_[0, np.cumsum([len(c) for c in ring_c])]
    for k in range(n):
        b = best[bounds[k]:bounds[k + 1]]
        own = b != -1
        rr = rbest[rb[k]:rb[k + 1]]
        side = rr >= 0
        c = np.concatenate([M.cells[k][own], ring_c[k][side]])
        t = np.concatenate([b[own], rr[side]])
        if len(c) == 0 and M.attached[k]:  # light items hang on whatever they touch
            allc = np.concatenate([M.cells[k], ring_c[k]])
            a0 = np.concatenate([M.cz0[k], ring_z0[k]])
            a1 = np.concatenate([M.cz1[k], ring_z1[k]])
            hb = _best_support(M, allc, np.full(len(allc), k, np.int64), a0, a1, mode="contact")
            ok = hb >= 0
            c, t = allc[ok], hb[ok]
        cell.append(c)
        target.append(t)
        gmask.append(b == GROUND)
        smask.append(own)
    _deep_walls(M, cell, target)
    return _Supports(cell, target, gmask, smask)


DEEP_MATS = ("concrete", "masonry", "stone")


def _deep_walls(M: _Model, cell: list, target: list) -> None:
    """Solid walls standing on a slab over supports below act as deep beams: their load goes through the slab
    straight into those supports, not into the slab between them. Walls that touch at the same level are one
    assembly (a wall split into pieces, an L at a corner). It qualifies when every part of it on that slab lies
    within 2 x its height of a point where the slab is supported (clear spans up to 4 x the height, ACI 318
    9.9.1.1; cantilevered ends up to 2 x). Openings in the walls are not taken into account."""
    from scipy.spatial import cKDTree

    supported = {}
    for p in range(M.n):
        if M.types[p] in PLATE_TYPES and len(cell[p]):
            own = np.isin(cell[p], M.cells[p]) & (target[p] != -1)
            supported[p] = np.unique(cell[p][own])
    cand = [k for k in range(M.n) if M.els[k].type == "wall" and (M.els[k].smat or M.els[k].material) in DEEP_MATS
            and len(cell[k]) and len(M.cz0[k]) and float(np.median(M.cz1[k] - M.cz0[k])) > 0.5
            and any(int(t) in supported for t in np.unique(target[k]) if t >= 0)]
    if not cand:
        return
    # assemblies: footprints within one cell of each other, overlapping in height
    parent = {k: k for k in cand}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    owner = {}
    for k in cand:
        for c in M.cells[k]:
            owner.setdefault(int(c), []).append(k)
    nx = M.nx
    zr = {k: (float(np.median(M.cz0[k])), float(np.median(M.cz1[k]))) for k in cand}
    for k in cand:
        ring = (M.cells[k][:, None] + np.array([-nx - 1, -nx, -nx + 1, -1, 1, nx - 1, nx, nx + 1])[None, :]).ravel()
        for c in np.unique(ring):
            for j in owner.get(int(c), ()):
                if j != k and min(zr[k][1], zr[j][1]) - max(zr[k][0], zr[j][0]) > 0.3:
                    parent[find(k)] = find(j)
    groups = {}
    for k in cand:
        groups.setdefault(find(k), []).append(k)
    for ws in groups.values():
        h = min(zr[k][1] - zr[k][0] for k in ws)
        for p in {int(t) for k in ws for t in np.unique(target[k]) if int(t) in supported}:
            on_c = np.concatenate([cell[k][target[k] == p] for k in ws])
            if len(on_c) == 0:
                continue
            hit = np.unique(on_c[np.isin(on_c, supported[p])])
            if len(hit) == 0 or len(hit) == len(np.unique(on_c)):
                continue
            hx, hy = M.xy(hit)
            ax_, ay_ = M.xy(on_c)
            dmax = float(cKDTree(np.column_stack([hx, hy])).query(np.column_stack([ax_, ay_]))[0].max())
            if dmax > 2.0 * h:
                continue
            for k in ws:
                keep = target[k] != p
                if keep.all():
                    continue
                cell[k] = np.concatenate([cell[k][keep], hit])
                target[k] = np.concatenate([target[k][keep], np.full(len(hit), p, target[k].dtype)])


# ---------------------------------------------------------------- side connections
def _touch(M: _Model, k: int, H):
    """Pairs (cell index of k, host cell, host element, height overlap m) where a cell of k is on or next to (8
    neighbours) a cell of a host element in H = (sorted cells, z0, z1, owner)."""
    hc, hz0, hz1, ho = H
    nx = M.nx
    off = np.array([0, -nx - 1, -nx, -nx + 1, -1, 1, nx - 1, nx, nx + 1], np.int64)
    q = (M.cells[k][:, None] + off[None, :]).ravel()
    qi = np.repeat(np.arange(len(M.cells[k])), len(off))
    lo = np.searchsorted(hc, q, "left")
    hi = np.searchsorted(hc, q, "right")
    nn = hi - lo
    tot = int(nn.sum())
    if tot == 0:
        e = np.zeros(0, np.int64)
        return e, e, e, np.zeros(0)
    rep = np.repeat(np.arange(len(q)), nn)
    idx = lo[rep] + np.arange(tot) - np.repeat(np.cumsum(nn) - nn, nn)
    ki = qi[rep]
    ov = np.minimum(M.cz1[k][ki], hz1[idx]) - np.maximum(M.cz0[k][ki], hz0[idx])
    sel = ho[idx] != k
    return ki[sel], hc[idx][sel], ho[idx][sel], ov[sel]


def _axis_u(M: _Model, k: int):
    """Position of each cell of k along its long axis in plan (m), and the element's length along it."""
    x, y = M.xy(M.cells[k])
    if len(x) < 3:
        return np.zeros(len(x)), M.step
    pts = np.column_stack([x - x.mean(), y - y.mean()])
    ev, evec = np.linalg.eigh(np.cov(pts.T))
    u = pts @ evec[:, 1]
    return u - u.min(), float(np.ptp(u)) + M.step


def _axis_proj(M: _Model, k: int, cells):
    """Positions of arbitrary cells along element k's long axis, in the frame of _axis_u."""
    x, y = M.xy(M.cells[k])
    qx, qy = M.xy(np.asarray(cells, np.int64))
    if len(x) < 3:
        return np.zeros(len(qx))
    pts = np.column_stack([x - x.mean(), y - y.mean()])
    ev, evec = np.linalg.eigh(np.cov(pts.T))
    a = evec[:, 1]
    return np.column_stack([qx - x.mean(), qy - y.mean()]) @ a - float((pts @ a).min())


def _opening_below(M: _Model, k: int) -> float:
    """Share of k's cells over an opening: a window or door just under it, or a gap of at least
    `lintel_min_opening_m` down to the next element or the terrain."""
    tol = float(M.cfg["contact_tol_m"])
    hmin = float(M.cfg.get("lintel_min_opening_m", 0.5))
    cells, z0 = M.cells[k], M.cz0[k]
    q, kk = M.pairs(cells)
    B = M.IE[kk]
    below = (B != k) & (M.Z1[kk] <= z0[q] + tol)
    top = np.full(len(cells), -np.inf)
    np.maximum.at(top, q[below], M.Z1[kk][below])
    joinery = np.zeros(len(cells), bool)
    jb = below & np.isin(M.types[B], ["glazing", "door"]) & (M.Z1[kk] >= z0[q] - tol)
    joinery[q[jb]] = True
    x, y = M.xy(cells)
    g = np.nan_to_num(M.ground_top(x, y), nan=-np.inf)
    floor = np.maximum(top, g)
    opening = joinery | (z0 - floor >= hmin)
    return float(opening.mean()) if len(cells) else 0.0


def _framed_sel(M: _Model, S: _Supports, k: int, ki, hh, ov, depth) -> np.ndarray:
    """Which side contacts of member k (from _touch) frame its ends into a host: in the last max(0.15 m, 2 cells) of
    its length, overlapping the host in height by half its depth (at most 0.15 m needed). A host that rests on the
    member there (the bearing search took the deeper member as a side support of the host) has the member framed into
    it instead when the host stands without it; otherwise the host keeps resting on the member and is not one."""
    u, Lk = _axis_u(M, k)
    e = max(0.15, 2 * M.step)
    end = (u[ki] <= e) | (u[ki] >= Lk - M.step - e)
    sel = end & (ov >= np.minimum(0.5 * depth, 0.15)) & np.isin(M.types[hh], list(SIDE_HOSTS))
    bad = []
    for h in np.unique(hh[sel]):
        h = int(h)
        if not np.any(S.target[h] == k):
            continue
        keep = S.target[h] != k
        if keep.any():
            save = (S.cell[h], S.target[h])
            S.cell[h], S.target[h] = S.cell[h][keep], S.target[h][keep]
            # the host stands without the member, and no longer rests on it through anything else (no loop)
            if _grounded(M.n, S)[h] and not _reaches(S, h, k):
                continue
            S.cell[h], S.target[h] = save
        bad.append(h)
    if bad:
        sel &= ~np.isin(hh, bad)
    return sel


def _side_frames(M: _Model, S: _Supports) -> dict:
    """Side connections the bearing search does not see, added to S as supports. Repeats until nothing changes, so
    what rests on (or hangs from) a newly carried element is carried too.

    - framed: a beam, stair or ramp whose end (the last max(0.15 m, 2 cells) of its length) is framed into the side of
      a carried host: a stringer into a landing, a hanger into a beam. Host and member overlap in height by half the
      member's depth there (at most 0.15 m needed). A host that rests on the member is not one. A member with no
      path otherwise is framed by its ends when it can be, before it is taken as hung.
    - hung: an element that is not a wall, column or footing and has no path otherwise, fixed to the side of a carried
      wall, column, beam, slab, roof, footing, site element, stair or ramp it touches (8-neighbour cells, heights overlapping or
      within 5 cm): a cantilevered tread, a canopy, a wall-hung basin. It needs a fixing detail.
    - lintel: a wall piece with no path otherwise, over an opening (a window or door under it, or a gap at least
      `lintel_min_opening_m` tall), touching carried walls, columns or beams at both ends of its length, over at most
      `lintel_max_span_m`.
    Returns {element index: (kind, set of host ids)}."""
    n = M.n
    rel: dict = {}
    pairs_done = set()
    span_max = float(M.cfg.get("lintel_max_span_m", 6.0))
    for _it in range(60):
        g = _grounded(n, S)
        hosts = [j for j in range(n) if g[j] and M.types[j] in SIDE_HOSTS and not M.frame[j] and M.structural[j]
                 and len(M.cells[j])]
        if not hosts:
            break
        hc = np.concatenate([M.cells[j] for j in hosts])
        hz0 = np.concatenate([M.cz0[j] for j in hosts])
        hz1 = np.concatenate([M.cz1[j] for j in hosts])
        ho = np.concatenate([np.full(len(M.cells[j]), j, np.int64) for j in hosts])
        o = np.argsort(hc, kind="stable")
        H = (hc[o], hz0[o], hz1[o], ho[o])
        added = False
        for k in range(n):
            if not len(M.cells[k]) or M.frame[k]:
                continue
            t = M.types[k]
            framed = t in FRAMED_TYPES
            if g[k] and not framed:
                continue
            ki, cc, hh, ov = _touch(M, k, H)
            if len(ki) == 0:
                continue
            depth = M.cz1[k][ki] - M.cz0[k][ki]
            kind = None
            fsel = _framed_sel(M, S, k, ki, hh, ov, depth) if framed else None
            if fsel is not None and fsel.any():
                # a beam, stair or ramp framed by its end: a rib into the beam that anchors it, a stringer into a
                # landing (never hung from the slab it carries)
                sel = fsel
                kind = "framed"
            elif not g[k] and t not in BEARING_ONLY:
                sel = ov > -0.05
                kind = "hung"
            elif not g[k] and t == "wall":
                sel = (ov >= np.minimum(0.5 * depth, 0.3)) & np.isin(M.types[hh], ["wall", "column", "beam"])
                if not sel.any():
                    continue
                u, Lk = _axis_u(M, k)
                e = max(0.15 * Lk, 2 * M.step)
                uc = u[ki[sel]]
                if not (Lk <= span_max and uc.min() <= e and uc.max() >= Lk - M.step - e):
                    continue
                if _opening_below(M, k) < 0.5:
                    continue
                kind = "lintel"
            else:
                continue
            if not sel.any():
                continue
            new_c, new_t = [], []
            for h in np.unique(hh[sel]):
                h = int(h)
                if (k, h) in pairs_done:
                    continue
                if kind == "framed" and _reaches(S, h, k):
                    continue   # h rests on k (directly or not): framing k into h would make a loop
                if kind != "framed":   # k had no path: whatever h sent into k was lost; h carries k now
                    keep = S.target[h] != k
                    S.cell[h], S.target[h] = S.cell[h][keep], S.target[h][keep]
                pairs_done.add((k, h))
                cs = np.unique(cc[sel & (hh == h)])
                new_c.append(cs)
                new_t.append(np.full(len(cs), h, np.int64))
                rel.setdefault(k, (kind, set()))[1].add(M.ids[h])
            if new_c:
                S.cell[k] = np.concatenate([S.cell[k]] + new_c)
                S.target[k] = np.concatenate([S.target[k].astype(np.int64)] + new_t)
                added = True
        if not added:
            break
    return rel


# ---------------------------------------------------------------- applied loads
def _live_for(space_type: str, cfg) -> float:
    lv = cfg["live_kPa"]
    return float((lv.get("by_space") or {}).get(space_type, lv.get("default", 2.0)))


def _snow_at(slope_deg: np.ndarray, cfg) -> np.ndarray:
    s = cfg["snow"]
    sk = float(s.get("ground_kPa", 0.0))
    if sk <= 0:
        return np.zeros_like(slope_deg)
    a0, a1 = (float(v) for v in s.get("slope_deg", [30.0, 60.0]))
    mu = float(s.get("roof_factor", 0.8)) * np.clip((a1 - slope_deg) / max(a1 - a0, 1e-6), 0.0, 1.0)
    val = np.maximum(mu * sk, float(s.get("min_kPa", 0.0)) * (mu > 0))
    flat = np.tan(np.radians(slope_deg)) < float(s.get("flat_max_slope", 0.03))
    return val + np.where(flat, float(s.get("flat_extra_kPa", 0.0)), 0.0)


def _space_cells(M: _Model, poly):
    from shapely import contains_xy

    x0, y0, x1, y1 = poly.bounds
    i0 = max(0, int((x0 - M.x0) / M.step) - 1)
    i1 = min(M.nx - 1, int((x1 - M.x0) / M.step) + 1)
    j0 = max(0, int((y0 - M.y0) / M.step) - 1)
    j1 = min(M.ny - 1, int((y1 - M.y0) / M.step) + 1)
    if i1 < i0 or j1 < j0:
        return np.zeros(0, np.int64)
    I, J = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1))
    cells = (J * M.nx + I).ravel().astype(np.int64)
    x, y = M.xy(cells)
    return cells[contains_xy(poly, x, y)]


def _floor_at(M: _Model, cells, elev: float, lo: float, hi: float, types=FLOOR_SURFACES):
    """Per cell: the element (or -1) whose top surface lies in [elev + lo, elev + hi], the one closest to elev
    from below first; and that top z."""
    el = np.full(len(cells), -1, np.int64)
    zt = np.full(len(cells), np.nan)
    if len(cells) == 0:
        return el, zt
    q, k = M.pairs(cells)
    if len(q) == 0:
        return el, zt
    B = M.IE[k]
    z1 = M.Z1[k]
    tmask = np.isin(M.types[B], list(types))
    ok = tmask & (z1 >= elev + lo) & (z1 <= elev + hi)
    q, B, z1 = q[ok], B[ok], z1[ok]
    key = np.where(z1 <= elev + 0.05, elev - z1, 10.0 + z1 - elev)
    o = np.lexsort((key, q))
    q, B, z1 = q[o], B[o], z1[o]
    f = np.r_[True, q[1:] != q[:-1]] if len(q) else np.zeros(0, bool)
    el[q[f]] = B[f]
    zt[q[f]] = z1[f]
    return el, zt


def _applied_loads(M: _Model, sub, cfg, notes: list):
    """Per element per cell (kN): own dead, live (imposed + water), snow."""
    n = M.n
    ca = M.cell_area
    dead = []
    live = [np.zeros(len(M.cells[k])) for k in range(n)]
    snow = [np.zeros(len(M.cells[k])) for k in range(n)]
    for k in range(n):
        t = M.ct[k]
        w = t / t.sum() if t.sum() > 0 else np.full(len(t), 1.0 / len(t))
        dead.append(M.els[k].weight * w)
        if M.els[k].water_kN > 0:
            live[k] += M.els[k].water_kN * w
    covered = {}  # (elem, cell) -> live already applied

    def add(elems, cells, q, arr):
        for k in np.unique(elems):
            cs = cells[elems == k]
            idx = np.clip(np.searchsorted(M.cells[k], cs), 0, len(M.cells[k]) - 1)
            good = M.cells[k][idx] == cs
            np.add.at(arr[k], idx[good], q * ca)

    levels_with_polys = set()
    n_missing = 0
    live_floorless = 0.0
    for sp in sub.spaces.values():
        elev = sub.elevation(sp.level)
        if sp.polygon is None or not math.isfinite(elev):
            n_missing += 1
            continue
        levels_with_polys.add(sp.level)
        cells = _space_cells(M, sp.polygon)
        if len(cells) == 0:
            continue
        hi = 4.0 if sp.type in ("stair", "ramp") else 0.35
        el, _ = _floor_at(M, cells, elev, -0.35, hi)
        q = _live_for(sp.type, cfg)
        ok = el >= 0
        live_floorless += float((~ok).sum()) * ca * q
        for kk, cc in zip(el[ok], cells[ok]):
            covered[(int(kk), int(cc))] = q
        add(el[ok], cells[ok], q, live)
    # levels with rooms but no room polygons: the default floor load on slabs at that level
    # (a level with no spaces at all is a roof: it gets the roof load and snow below)
    qd = float(cfg["live_kPa"].get("default", 2.0))
    levels_with_spaces = {sp.level for sp in sub.spaces.values()}
    for lid, lv in sub.levels.items():
        if lid in levels_with_polys or lid not in levels_with_spaces:
            continue
        e = _num(lv.get("elevation"), np.nan)
        if not math.isfinite(e):
            continue
        for k in range(n):
            if M.els[k].type not in ("slab", "stair", "ramp"):
                continue
            sel = np.abs(M.cz1[k] - e) <= 0.35
            for c in M.cells[k][sel]:
                covered[(k, int(c))] = qd
            live[k][sel] += qd * ca
    # exposed tops: roof imposed load or snow
    o = np.lexsort((M.Z1, M.IC))
    last = np.r_[M.IC[o][1:] != M.IC[o][:-1], True]
    o = o[last]
    tc, te, tz, tn = M.IC[o], M.IE[o], M.Z1[o], M.NT[o]
    exp_ok = np.isin(M.types[te], list(SNOW_TYPES))
    tc, te, tz, tn = tc[exp_ok], te[exp_ok], tz[exp_ok], tn[exp_ok]
    if len(tc):
        x, y = M.xy(tc)
        g = M.ground_top(x, y)
        above = np.nan_to_num(tz - g, nan=10.0) > 0.3
        tc, te, tn = tc[above], te[above], tn[above]
    slope = np.degrees(np.arccos(np.clip(tn, 0.0, 1.0)))
    s_val = _snow_at(slope, cfg)
    q_roof = float(cfg["live_kPa"].get("roof", 0.6))
    roof_area = 0.0
    for k in np.unique(te):
        sel = te == k
        cells = tc[sel]
        idx = np.clip(np.searchsorted(M.cells[k], cells), 0, len(M.cells[k]) - 1)
        good = M.cells[k][idx] == cells
        idx, sv, cells = idx[good], s_val[sel][good], cells[good]
        qexist = np.array([covered.get((int(k), int(c)), -1.0) for c in cells])
        bare = qexist < 0
        qr = q_roof if M.els[k].type in ("roof", "slab", "stair", "ramp") else 0.0  # maintenance load on roofs only
        if qr > 0:
            roof_area += float(bare.sum()) * ca
        # a bare roof carries its imposed load or snow, whichever is larger, never both (ASCE 7 2.3.1 "Lr or S"; EN
        # 1991-1-1 3.3.2 (1)): the roof variable load, in the snow component (S); a covered top (a roof terrace, a
        # room's floor) carries the room's imposed load (L) and the snow beyond it
        np.add.at(snow[k], idx, np.where(bare, np.maximum(qr, sv), np.maximum(0.0, sv - qexist)) * ca)
    if n_missing:
        notes.append(f"{n_missing} space(s) without a plan polygon or level: no imposed load placed for them")
    if live_floorless > 1.0:
        notes.append(f"{live_floorless:.0f} kN of imposed load over parts of rooms with no floor found under them")
    return dead, live, snow, roof_area


# ---------------------------------------------------------------- takedown
@dataclass
class Takedown:
    """Loads (kN) and pressures (kPa) for each element. Components are (dead, live, snow)."""
    elements: dict
    foundations: dict
    totals: dict
    notes: list
    grid_m: float
    model: object = None
    supports: object = None
    applied: object = None
    received: object = None
    ground_load: object = None


def _cycle_pick(succ: list, done, zmed) -> int:
    """Kahn's order is stuck on a cycle of supports: the element to take next. Only a cycle that nothing outside it
    rests on can be blocking (a strongly connected component of what is left with no support edge into it from the
    rest); its highest element goes first. Taking the highest element left anywhere would put an element that is in
    no cycle ahead of what rests on it, and cut a sound support."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    rest = np.nonzero(~done)[0]
    at = {int(v): i for i, v in enumerate(rest)}
    rows, cols = [], []
    for a in rest:
        for b in succ[int(a)]:
            if not done[b]:
                rows.append(at[int(a)])
                cols.append(at[b])
    g = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(rest), len(rest)))
    _, lab = connected_components(g, directed=True, connection="strong")
    fed = np.zeros(int(lab.max()) + 1, bool)
    r_, c_ = np.asarray(rows, np.int64), np.asarray(cols, np.int64)
    cross = lab[r_] != lab[c_]
    fed[lab[c_[cross]]] = True
    cand = rest[~fed[lab]]
    if len(cand) == 0:
        cand = rest
    return int(max(cand, key=lambda k: zmed[k]))


def _propagate(M: _Model, S: _Supports, order: list, applied: list, skip=frozenset()) -> dict:
    """Send every element's load (applied, then what it receives) down its support edges in `order`, split over its
    support cells by nearest cell. `skip`: (element, support) edges that carry nothing here (the load sent to them
    is dropped): used for the demand the grader knows for certain (see _certain_loads)."""
    from scipy.spatial import cKDTree

    n = M.n
    pending = [a.copy() for a in applied]
    received = [np.zeros((len(M.cells[k]), 3)) for k in range(n)]
    out_total = np.zeros((n, 3))
    ground_cells = [np.zeros(0, np.int64) for _ in range(n)]
    ground_load = [np.zeros((0, 3)) for _ in range(n)]
    edges: list[dict] = [dict() for _ in range(n)]
    floating = np.zeros(3)
    trees = {}
    recv_pp = [dict() for _ in range(n)]    # plate -> plate transfers, by source (for plate groups)
    for _sweep in range(40):
        moved = False
        for k in order:
            P = pending[k]
            if not P.any():
                continue
            moved = True
            pending[k] = np.zeros_like(P)
            sc, st = S.cell[k], S.target[k]
            if len(sc) == 0:
                floating += P.sum(0)
                continue
            if k not in trees:
                sx, sy = M.xy(sc)
                trees[k] = cKDTree(np.column_stack([sx, sy]))
            cx, cy = M.xy(M.cells[k])
            _, nearest = trees[k].query(np.column_stack([cx, cy]))
            dl = np.zeros((len(sc), 3))
            for c in range(3):
                dl[:, c] = np.bincount(nearest, weights=P[:, c], minlength=len(sc))
            out_total[k] += P.sum(0)
            hit = dl.sum(1) > 0
            for t in np.unique(st[hit]):
                sel = hit & (st == t)
                load = dl[sel]
                edges[k][int(t)] = edges[k].get(int(t), 0.0) + float(load.sum())
                if (k, int(t)) in skip:
                    continue
                if t == GROUND:
                    ground_cells[k] = np.r_[ground_cells[k], sc[sel]]
                    ground_load[k] = np.vstack([ground_load[k], load])
                    continue
                idx = np.clip(np.searchsorted(M.cells[t], sc[sel]), 0, len(M.cells[t]) - 1)
                bad = M.cells[t][idx] != sc[sel]
                if bad.any():
                    bx, by = M.xy(sc[sel][bad])
                    tx, ty = M.xy(M.cells[t])
                    _, nn = cKDTree(np.column_stack([tx, ty])).query(np.column_stack([bx, by]))
                    idx[bad] = nn
                for c in range(3):
                    np.add.at(pending[t][:, c], idx, load[:, c])
                    np.add.at(received[t][:, c], idx, load[:, c])
                if M.types[k] in PLATE_TYPES and M.types[t] in PLATE_TYPES:
                    rp = recv_pp[int(t)].setdefault(k, np.zeros((len(M.cells[t]), 3)))
                    for c in range(3):
                        np.add.at(rp[:, c], idx, load[:, c])
        if not moved:
            break
    return {"received": received, "out": out_total, "gcells": ground_cells, "gload": ground_load, "edges": edges,
            "recv_pp": recv_pp, "floating": floating, "pending": pending}


def _takedown(M: _Model, S: _Supports, sub, cfg) -> Takedown:
    n = M.n
    notes: list = []
    dead, live, snow, roof_area = _applied_loads(M, sub, cfg, notes)
    applied = [np.column_stack([dead[k], live[k], snow[k]]) for k in range(n)]
    # processing order: Kahn on A -> B (A rests on B); cycles broken by height
    succ = [set(int(t) for t in np.unique(S.target[k]) if t >= 0 and t != k) for k in range(n)]
    indeg = np.zeros(n, int)
    for k in range(n):
        for t in succ[k]:
            indeg[t] += 1
    zmed = np.array([float(np.median(M.cz0[k])) for k in range(n)])
    order, done = [], np.zeros(n, bool)
    ready = sorted([k for k in range(n) if indeg[k] == 0], key=lambda k: -zmed[k])
    while len(order) < n:
        if not ready:
            ready = [_cycle_pick(succ, done, zmed)]
        k = ready.pop(0)
        if done[k]:
            continue
        done[k] = True
        order.append(k)
        for t in succ[k]:
            indeg[t] -= 1
            if indeg[t] <= 0 and not done[t]:
                ready.append(t)
        ready.sort(key=lambda k: -zmed[k])
    # A load must never travel back up: drop every support edge to an element earlier in the order (a cycle,
    # e.g. a slab and a fixture touching at its underside). Otherwise the load circulates and is counted again on
    # each sweep. An element left with no support sends its load nowhere (counted as floating).
    pos = np.empty(n, int)
    pos[np.array(order)] = np.arange(n)
    cut = 0
    for k in range(n):
        st = S.target[k]
        up = (st >= 0) & (pos[np.maximum(st, 0)] < pos[k])
        if up.any():
            cut += 1
            S.cell[k], S.target[k] = S.cell[k][~up], st[~up]
    if cut:
        notes.append(f"{cut} element(s) touched an element above them in the load order; those contacts carry nothing")
    P_ = _propagate(M, S, order, applied)
    received, out_total, ground_cells, ground_load = P_["received"], P_["out"], P_["gcells"], P_["gload"]
    edges, recv_pp, floating, pending = P_["edges"], P_["recv_pp"], P_["floating"], P_["pending"]
    unresolved = np.sum([p.sum(0) for p in pending], axis=0)
    # merge duplicate ground cells
    for k in range(n):
        if len(ground_cells[k]):
            u, inv = np.unique(ground_cells[k], return_inverse=True)
            gl = np.zeros((len(u), 3))
            for c in range(3):
                gl[:, c] = np.bincount(inv, weights=ground_load[k][:, c], minlength=len(u))
            ground_cells[k], ground_load[k] = u, gl
    grounded = _grounded(n, S)
    elements = {}
    for k in range(n):
        el = M.els[k]
        a = applied[k].sum(0)
        elements[el.id] = {
            "type": el.type, "material": el.material, "solid": el.solid, "volume_m3": round(el.volume, 4),
            "unit_weight_kN_m3": round(el.gamma, 3), "weight_kN": round(el.weight, 3),
            "applied_kN": [round(float(v), 3) for v in a],
            "received_kN": [round(float(v), 3) for v in received[k].sum(0)],
            "carried_kN": round(float(out_total[k].sum()), 3),
            "carried": [round(float(v), 3) for v in out_total[k]],
            "supports": {("ground" if t == GROUND else M.ids[t]): round(v, 3) for t, v in edges[k].items()},
            "grounded": bool(grounded[k]),
            "flags": list(el.flags),
        }
    tot_dead = float(sum(a[:, 0].sum() for a in applied))
    totals = {
        "dead_kN": tot_dead, "live_kN": float(sum(a[:, 1].sum() for a in applied)),
        "snow_kN": float(sum(a[:, 2].sum() for a in applied)),
        "water_kN": float(sum(el.water_kN for el in M.els)),
        "ground_kN": float(sum(g.sum() for g in ground_load)),
        "floating_kN": float(floating.sum()), "unresolved_kN": float(unresolved.sum()),
        "roof_area_m2": roof_area,
        "grounded_weight_fraction": float(sum(M.els[k].weight for k in range(n) if grounded[k])
                                          / max(1e-9, sum(el.weight for el in M.els))),
    }
    td = Takedown(elements, {}, totals, notes, M.step, M, S, applied, received,
                  (ground_cells, ground_load))
    td._grounded = grounded
    td._recv_pp = recv_pp
    td._sub = sub
    td._edges = edges
    td._order = order
    return td


def _uncertain_edges(td: Takedown) -> set:
    """Support edges (element, support) whose load the drawing does not determine: the side connections the bearing
    search does not see (hung, lintel, framed: see _side_frames), and treads resting on treads (in a stair drawn as
    stacked treads, how an upper tread shares its load between the tread under it and its own supports is not
    drawn)."""
    M, S = td.model, td.supports
    idx = {eid: k for k, eid in enumerate(M.ids)}
    out = set()
    for k, (_kind, hosts) in (getattr(td, "_side", None) or {}).items():
        for h in hosts:
            if h in idx:
                out.add((int(k), idx[h]))
    for k in range(M.n):
        if M.types[k] == "stair":
            for t in np.unique(S.target[k]):
                if t >= 0 and t != k and M.types[int(t)] == "stair":
                    out.add((k, int(t)))
    return out


def _certain_loads(td: Takedown) -> dict:
    """The demand the grader knows for certain (for the block-gross ratios): self-weight, the area loads on each
    element and the loads of what rests on it, without what reaches it only through an uncertain edge
    (_uncertain_edges). Returns {"received", "recv_pp", "carried" (kN per element), "ground" (kN to the ground per
    element), "edges"}; the full demand's arrays when there is no uncertain edge."""
    c = getattr(td, "_certain", None)
    if c is not None:
        return c
    M = td.model
    skip = _uncertain_edges(td)
    if skip and getattr(td, "_order", None) is not None:
        P_ = _propagate(M, td.supports, td._order, td.applied, skip=frozenset(skip))
        c = {"received": P_["received"], "recv_pp": P_["recv_pp"], "carried": P_["out"].sum(1),
             "ground": np.array([float(g.sum()) for g in P_["gload"]]), "edges": skip}
    else:
        gl = td.ground_load[1] if td.ground_load is not None else [np.zeros((0, 3))] * M.n
        c = {"received": td.received, "recv_pp": getattr(td, "_recv_pp", None),
             "carried": np.array([float(td.elements[M.ids[k]]["carried_kN"]) for k in range(M.n)]),
             "ground": np.array([float(g.sum()) for g in gl]), "edges": skip}
    td._certain = c
    return c


def _grounded(n: int, S: _Supports) -> np.ndarray:
    g = np.array([bool(np.any(S.target[k] == GROUND)) for k in range(n)])
    rev = [[] for _ in range(n)]
    for k in range(n):
        for t in np.unique(S.target[k]):
            if t >= 0 and t != k:
                rev[int(t)].append(k)
    stack = [k for k in range(n) if g[k]]
    while stack:
        t = stack.pop()
        for k in rev[t]:
            if not g[k]:
                g[k] = True
                stack.append(k)
    return g


def _reaches(S: _Supports, src: int, dst: int) -> bool:
    """True when src rests on dst, directly or through other elements (support edges of S)."""
    seen, stack = {src}, [src]
    while stack:
        a = stack.pop()
        for t in np.unique(S.target[a]):
            t = int(t)
            if t == dst:
                return True
            if t >= 0 and t not in seen:
                seen.add(t)
                stack.append(t)
    return False


# ---------------------------------------------------------------- foundations
def _E_kPa(smat, cfg, effective=True) -> float:
    E = float(cfg["E_GPa"].get(smat or "", cfg["E_GPa"].get("masonry", 5.0))) * 1e6
    if effective:
        E *= float((cfg.get("E_eff_factor") or {}).get(smat or "", 1.0))
    return E


def _is_rock(name: str, cfg) -> bool:
    low = (name or "").lower()
    return any(w in low for w in cfg["foundations"].get("rock_words", []))


def _surface_replaced(site, x, y, depth):
    """A footing whose underside lies in a surface layer with no allowable pressure (topsoil, fill): the site report
    has that layer removed under any foundation, and the model cannot show the sub-base or blinding that replaces it.
    Returns (allowable kPa, name) of the first layer below that has one, or (None, None)."""
    try:
        zone = site.ground_zone(x, y)
    except Exception:
        return None, None
    if not zone:
        return None, None
    layers = [la for la in (zone.get("layers") or []) if isinstance(la, dict)]
    la = site._layer(zone, max(depth, 0.0)) if hasattr(site, "_layer") else None
    if la is None or la.get("allowable_kPa") is not None or _num(la.get("from_depth"), 1.0) > 1e-6:
        return None, None
    i = next((n for n, x_ in enumerate(layers) if x_ is la), None)
    if i is None:
        return None, None
    for nxt in layers[i + 1:]:
        if nxt.get("allowable_kPa") is not None:
            return float(nxt["allowable_kPa"]), f"{la.get('name')} removed, on {nxt.get('name')}"
    return None, None


def _foundations(td: Takedown, site, cfg):
    """Bearing pressure and depth under every element that delivers load to the ground.

    Per element: its load to the ground over its contact area (the exact area of its underside, in the share of its
    footprint that bears on the ground) against the allowable pressure of what it bears on at each 0.25 m block (a
    capacity-weighted allowable); depth below the terrain per block. Loads are also spread by a Gaussian of the
    Winkler characteristic length (E I / k)^1/4 for the local peak pressures (cliff edge check)."""
    from scipy import ndimage

    M = td.model
    fc = cfg["foundations"]
    gcells, gload = td.ground_load
    k_sub = float(fc.get("subgrade_k_MN_m3", 30.0)) * 1000.0  # kN/m3
    block = max(M.step, float(fc.get("block_m", 0.25)))
    zero_at = float(fc.get("overload_zero_at", 2.0))
    dz = float(fc.get("depth_zero_at_fraction", 0.5))
    dtol = float(cfg.get("depth_tol_m", 0.05))
    by_layer = {str(k): float(v) for k, v in (fc.get("allowable_by_layer") or {}).items()}  # report's zone values
    tol_g = float(cfg["ground_tol_m"])   # the same tolerance that decided the element bears on the ground
    tol_sb = max(tol_g, float(cfg.get("subbase_m", 0.25)))
    near_m = float(fc.get("zone_near_m", 10.0))   # ground just outside the surveyed zones: nearest zone's
    edges = getattr(td, "_edges", None) or [dict() for _ in range(M.n)]
    from_wc = np.zeros(M.n)
    for j in range(M.n):
        if M.els[j].type in ("wall", "column"):
            for t, v in edges[j].items():
                if t >= 0:
                    from_wc[t] += v
    res = {}
    for k in range(M.n):
        cells = gcells[k]
        if len(cells) == 0:
            continue
        el = M.els[k]
        L = gload[k].sum(1)
        if L.sum() <= 0:
            continue
        tol_k = tol_sb if el.type in SUBBASE_TYPES else tol_g
        idx = np.clip(np.searchsorted(M.cells[k], cells), 0, len(M.cells[k]) - 1)
        zb = M.cz0[k][idx]
        t_med = float(np.median(M.ct[k][idx])) * el.struct_frac
        E = _E_kPa(el.smat or "concrete", cfg)
        ell = min(float(fc.get("max_spread_m", 4.0)), (E * max(t_med, 0.05) ** 3 / 12.0 / k_sub) ** 0.25)
        x, y = M.xy(cells)
        bi = np.floor((x - M.x0) / block).astype(np.int64)
        bj = np.floor((y - M.y0) / block).astype(np.int64)
        key = bj * 10_000_000 + bi
        ub, inv = np.unique(key, return_inverse=True)
        cnt = np.bincount(inv).astype(float)
        bload = np.bincount(inv, weights=L)
        ubi, ubj = ub % 10_000_000, ub // 10_000_000
        sig = max(ell / block, 0.5)
        pad = int(3 * sig) + 2
        i0, j0 = int(ubi.min()) - pad, int(ubj.min()) - pad
        H, W = int(ubj.max()) - j0 + 1 + pad, int(ubi.max()) - i0 + 1 + pad
        cgrid = np.zeros((H, W))
        lgrid = np.zeros((H, W))
        cgrid[ubj - j0, ubi - i0] = cnt
        lgrid[ubj - j0, ubi - i0] = bload
        den = ndimage.gaussian_filter(cgrid, sig, mode="constant", truncate=3.0)
        spread = cgrid * ndimage.gaussian_filter(np.divide(lgrid, den, out=np.zeros_like(lgrid), where=den > 1e-12),
                                                 sig, mode="constant", truncate=3.0)
        bl = spread[ubj - j0, ubi - i0]                       # kN per block after spreading
        bp = bl / (cnt * M.cell_area)                          # kPa per block
        bx = np.bincount(inv, weights=x) / cnt
        by = np.bincount(inv, weights=y) / cnt
        bz = np.bincount(inv, weights=zb) / cnt
        bdepth = np.bincount(inv, weights=M.ground_top(x, y) - zb) / cnt
        allow = np.full(len(ub), np.nan)
        mind = np.full(len(ub), np.nan)
        rock = np.zeros(len(ub), bool)
        replaced = np.zeros(len(ub), bool)
        names = []
        for b in range(len(ub)):
            try:
                a, name = site.bearing_at(bx[b], by[b], bz[b], tol=tol_k, near_m=near_m) if site is not None \
                    else (None, "no site")
            except Exception as exc:
                a, name = None, f"site error {type(exc).__name__}"
            if a is None and str(name) in by_layer:
                a = by_layer[str(name)]
            if a is None and site is not None:
                a2, n2 = _surface_replaced(site, bx[b], by[b], bdepth[b])
                if a2 is not None:
                    a, name, replaced[b] = a2, n2, True
            allow[b] = np.nan if a is None else float(a)
            names.append(str(name))
            rock[b] = a is not None and not replaced[b] and _is_rock(name, cfg)
            try:
                md = site.min_footing_depth(bx[b], by[b]) if site is not None else None
            except Exception:
                md = None
            mind[b] = np.nan if md is None else float(md)
        noa = np.isnan(allow)
        # contact area: the exact underside area of the element in the share of its footprint on the ground
        scale = 1.0
        if el.solid and M.base_area[k] > 0 and len(M.cells[k]):
            scale = float(np.clip(M.base_area[k] / (len(M.cells[k]) * M.cell_area), 0.5, 2.0))
        barea = cnt * M.cell_area * scale
        Lb = np.bincount(inv, weights=L)                       # kN per block, unspread
        cap = float(np.sum(np.where(noa, 0.0, allow) * barea))
        known = float(Lb[~noa].sum())
        unknown = float(Lb[noa].sum())
        ratio_f = known / cap if cap > 0 else (np.inf if known > 0 else np.nan)
        ratio = np.where(noa, np.inf, bp / np.where(noa, 1.0, allow))
        sc = np.where(ratio <= 1.0, 1.0, np.where(noa, 0.0, np.clip((zero_at - ratio) / (zero_at - 1.0), 0, 1)))
        need = ~np.isnan(mind) & ~rock
        req = np.nan_to_num(mind)
        dsc = np.where(need, np.clip((bdepth + dtol - dz * req) / np.maximum((1 - dz) * req, 1e-6), 0.0, 1.0), 1.0)
        lay_load: dict = {}
        for nm, v in zip(names, bl):
            lay_load[nm] = lay_load.get(nm, 0.0) + float(v)
        layer = max(lay_load, key=lay_load.get)
        length = float(np.max(M.cz1[k])) - float(np.min(zb))
        span = min(float(np.ptp(x)), float(np.ptp(y))) + M.step
        is_pile = el.type == "foundation" and ("pile" in el.id.lower() or (
            length >= float(fc.get("pile_min_length_m", 3.0)) and length >= 5 * span))
        wsum = max(float(bl.sum()), 1e-12)
        nd = need & np.isfinite(bdepth)
        res[el.id] = {
            "k": k, "type": el.type, "base_area_m2": round(float(barea.sum()), 4),
            "load_kN": round(float(L.sum()), 3),
            "mean_kPa": round(float(L.sum() / max(float(barea.sum()), 1e-9)), 2),
            "peak_kPa": round(float(bp.max()), 2),
            "allowable_kPa": None if noa.all() else round(float(np.nanmin(allow)), 1),
            "ratio": float(ratio_f) if np.isfinite(ratio_f) else None,
            "unknown_kN": round(unknown, 3), "replaced": bool(replaced.any()),
            "layer": layer, "layers": {a: round(v, 2) for a, v in lay_load.items()},
            "z_base": round(float(np.median(zb)), 3), "depth_m": round(float(np.median(bdepth)), 3),
            "check_depth_m": round(float(np.median(bdepth[nd])), 3) if nd.any() else None,
            "min_depth_m": None if np.isnan(mind[need]).all() or not need.any() else round(float(np.nanmax(mind[need])), 3),
            "bearing_score": float(np.sum(sc * bl) / wsum),
            "depth_score": float(np.sum(dsc * bl) / wsum),
            "depth_checked": bool(need.any()),
            "spread_m": round(ell, 2), "pile": bool(is_pile), "received_kN": round(float(td.received[k].sum()), 3),
            "n_contact": int(len(cells)),
            "section_m2": (round(float(el.volume) / max(float(np.max(M.cz1[k]) - np.min(M.cz0[k])), 1e-6), 4)
                           if el.type == "column" and el.solid else None),
            "from_walls_kN": round(float(from_wc[k]), 3),
            "_bx": bx, "_by": by, "_bp": bp, "_bl": bl,
        }
    td.foundations = res
    return res


def _is_footing(f: dict) -> bool:
    """Footings: foundations, walls and columns on the ground, and floors or paving on grade that take more than
    10% of their load directly from walls or columns standing on them. Stairs, ramps, doors, fixtures, beams and
    floors carrying only themselves are not footings."""
    if f["type"] in ("foundation", "wall", "column"):
        return True
    if f["type"] in ("slab", "site"):
        return f.get("from_walls_kN", 0.0) > 0.10 * f["load_kN"]
    return False


_bearing_scored = _is_footing   # earlier name


# ---------------------------------------------------------------- public API
def load_takedown(sub, site, spec) -> Takedown:
    """Per-element loads (applied, received, carried; kN) and per-foundation pressures (kPa), cached on sub."""
    cfg = _cfg(spec)
    key = json.dumps(cfg, sort_keys=True, default=str)
    cache = getattr(sub, "_structure_cache", None)
    if cache is not None and cache[0] == key and cache[1] is site:
        return cache[2]
    M = _Model(sub, site, cfg)
    S = _find_supports(M)
    side = _side_frames(M, S)
    td = _takedown(M, S, sub, cfg)
    td._side = side
    _foundations(td, site, cfg)
    try:
        sub._structure_cache = (key, site, td)
    except Exception:
        pass
    return td


def run(sub, site, spec) -> list:
    cfg = _cfg(spec)
    W = cfg.get("weights") or {}
    checks: list = []

    def wt(name, default):
        return float(W.get(name, default))

    try:
        td = load_takedown(sub, site, spec)
    except Exception as exc:
        msg = f"not verified: the structural model failed: {type(exc).__name__}: {exc}"[:300]
        return [Check(nm, GROUP, 0.0, msg, 1.0, source="regulations A", passed=None, outcome="NOT_VERIFIED")
                for nm in ("Load path to the ground", "Bending strength of floors and roofs",
                           "Shear and punching of floors and roofs", "Columns and walls in compression",
                           "Bearing pressure on the ground")]
    steps = [
        ("weight", 0.0, _check_weight), ("load_path", 1.0, _check_load_path), ("spans", None, _check_spans),
        ("compression", 1.0, _check_compression), ("bearing", 2.0, _check_bearing),
        ("depth", 1.0, _check_depth), ("differential", 1.0, _check_differential), ("cliff", 0.5, _check_cliff),
        ("flood", 2.0, _check_flood), ("floodway", 1.0, _check_floodway), ("ground_floor", 1.0, _check_ground_floor),
        ("lateral", None, _check_lateral), ("wind", 1.0, _check_wind),
    ]
    for name, w, fn in steps:
        try:
            got = fn(td, sub, site, cfg)
            for c in (got if isinstance(got, list) else [got]):
                if c is None:
                    continue
                if c.name in W:
                    c.weight = float(W[c.name])
                checks.append(c)
        except Exception as exc:
            # a check that raises cannot decide: not verified under its own name(s), never a failure
            for nm in STEP_NAMES.get(name, (f"{name}: check failed",)):
                checks.append(Check(nm, GROUP, 0.0, f"not verified: check raised {type(exc).__name__}: {exc}"[:300],
                                    wt(name, w if w is not None else 1.0), source="regulations A", passed=None,
                                    outcome="NOT_VERIFIED"))
    _verified_rerun(td, sub, site, cfg, checks)
    return checks


STEP_NAMES = {
    "load_path": ("Load path to the ground",),
    "spans": ("Deflection of floors and roofs", "Bending strength of floors and roofs",
              "Shear and punching of floors and roofs", "Cantilevers backed by the floor behind them"),
    "compression": ("Columns and walls in compression", "Wall slenderness"),
    "bearing": ("Bearing pressure on the ground",), "depth": ("Footing depth",),
    "differential": ("Differential settlement",), "cliff": ("Nothing heavy near the cliff edge",),
    "flood": ("Floors above the flood",), "floodway": ("Floodway kept clear",),
    "ground_floor": ("Ground floor level",), "wind": ("Wind overturning and sliding",),
    "lateral": ("Lateral system in both directions", "Lateral wall area", "No soft storey", "Floor diaphragms"),
}

# Member checks whose demand includes loads that the spec may mark unverified (structure.unverified_loads)
LOAD_DEPENDENT = ("Bending strength of floors and roofs", "Shear and punching of floors and roofs",
                  "Columns and walls in compression", "Deflection of floors and roofs")


def _verified_cfg(cfg: dict, loads) -> dict:
    """The structure config with the unverified loads taken out (only snow is a separate load component)."""
    v = copy.deepcopy(cfg)
    if "snow" in loads:
        v["snow"] = dict(v.get("snow") or {}, ground_kPa=0.0, min_kPa=0.0, flat_extra_kPa=0.0)
    return v


def _verified_rerun(td: Takedown, sub, site, cfg, checks: list) -> None:
    """Rule revision 2026-12-11: when a load input is unverified for this site (structure.unverified_loads), the
    member checks are run again with that load taken out. Removing a load only lowers the demand, so a member
    that fails without it fails for certain (a verified failure); one that passes is not verified, because the
    load that was taken out may still govern. The result goes on each check's `verified`; safety.py decides."""
    loads = [str(x) for x in (cfg.get("unverified_loads") or [])]
    if not loads:
        return
    targets = [c for c in checks if c.name in LOAD_DEPENDENT]
    if not targets:
        return
    try:
        cfg_v = _verified_cfg(cfg, loads)
        td_v = _takedown(td.model, td.supports, sub, cfg_v)        # same geometry and supports, fewer loads
        td_v._side = getattr(td, "_side", None)
        alt = {c.name: c for c in _check_spans(td_v, sub, site, cfg_v) or [] if c is not None}
        for comp in _check_compression(td_v, sub, site, cfg_v) or []:
            if comp is not None:
                alt[comp.name] = comp
    except Exception as exc:
        for c in targets:
            c.verified = {"loads_excluded": loads, "error": f"{type(exc).__name__}: {exc}"[:200]}
        return
    for c in targets:
        v = alt.get(c.name)
        if v is None:
            c.verified = {"loads_excluded": loads, "error": "not produced without those loads"}
            continue
        ok = (bool(v.passed) if v.passed is not None else v.score >= 0.999) if v.outcome != "NOT_VERIFIED" else None
        # the verified run carries its own severity, outcome and ratio (a failure that only remains in a lesser
        # form without the unverified load must not keep the full run's label)
        c.verified = {"loads_excluded": loads, "passed": ok, "score": round(float(v.score), 4),
                      "severity": v.severity, "outcome": v.outcome or ("PASS" if ok else "FAIL"),
                      "ratio": None if v.ratio is None or not math.isfinite(v.ratio) else round(float(v.ratio), 3),
                      "detail": v.detail[:400]}


def _na(name: str, detail: str, source: str = "regulations A") -> Check:
    return Check(name, GROUP, 1.0, "not applicable: " + detail, 0.0, source=source)


def _fmt_ids(items, n=6) -> str:
    items = list(items)
    s = ", ".join(items[:n])
    return s + (f" (+{len(items) - n} more)" if len(items) > n else "")


# ---------------------------------------------------------------- 1 weight
def _check_weight(td: Takedown, sub, site, cfg) -> Check:
    T = td.totals
    M = td.model
    by_mat: dict = {}
    for el in M.els:
        by_mat[el.material or "-"] = by_mat.get(el.material or "-", 0.0) + el.weight
    open_ids = [el.id for el in M.els if not el.solid and el.type not in ("glazing", "door")]
    unknown = sorted({el.id for el in M.els if any("unknown" in f for f in el.flags)})
    claim = ((sub.design or {}).get("claims") or {}).get("self_weight_kN")
    mats = ", ".join(f"{m} {v:.0f}" for m, v in sorted(by_mat.items(), key=lambda kv: -kv[1])[:6])
    d = (f"self-weight {T['dead_kN']:.0f} kN ({mats}); imposed {T['live_kN']:.0f} kN incl. water "
         f"{T['water_kN']:.0f} kN; roof imposed load or snow, whichever is larger, {T['snow_kN']:.0f} kN; roof area "
         f"{T['roof_area_m2']:.0f} m2. "
         f"Claimed self_weight_kN: {claim if claim is not None else 'none'}.")
    if open_ids:
        d += f" Open meshes estimated: {_fmt_ids(open_ids)}."
    if unknown:
        d += f" Unknown materials: {_fmt_ids(unknown)}."
    if td.notes:
        d += " " + " ".join(td.notes)
    if M.coarsened:
        d += f" Grid coarsened to {M.step:.3f} m."
    return Check("Weight and loads (informative)", GROUP, 1.0, d, 0.0, value=T["dead_kN"], source="regulations A")


# ---------------------------------------------------------------- 2 load path
def _gap_below(M: _Model, k: int):
    """Smallest vertical gap (m) under element k to another element below it, or to the terrain (the point where the
    gap less the terrain grid's relief there is least): (gap, what, terrain relief there)."""
    cells, z0 = M.cells[k], M.cz0[k]
    q, kk = M.pairs(cells)
    B = M.IE[kk]
    below = (B != k) & (M.Z0[kk] < z0[q] - 0.02) & (M.Z1[kk] <= z0[q] + float(M.cfg["contact_tol_m"]))
    best = (np.inf, "nothing")
    if below.any():
        gaps = z0[q][below] - M.Z1[kk][below]
        i = int(np.argmin(gaps))
        best = (float(gaps[i]), M.ids[int(B[below][i])])
    x, y = M.xy(cells)
    gt = M.ground_top(x, y)
    gg = z0 - gt
    rl = 0.0
    if np.isfinite(gg).any():
        # the terrain point nearest within its grid uncertainty (gap less the relief of the nodes around it); no
        # uncertainty where a modelled element stands under the point above the terrain
        rel = np.where(_over_element(M, cells, np.full(len(cells), k), z0, gt), 0.0, _terrain_relief_at(M, x, y))
        i = int(np.nanargmin(gg - rel))
        if gg[i] < best[0]:
            best, rl = (float(gg[i]), "the terrain"), float(rel[i])
    return best[0], best[1], rl


def _primary_floating(td: Takedown, cfg, g) -> list:
    """Ungrounded elements that are primary structure: walls, columns and footings carrying at least
    `load_path_bearing_min_kN`; slabs, roofs, beams, stairs, ramps and site items (and untyped 'other' elements)
    carrying at least `load_path_secondary_kN`; water tanks whose water weighs that much. Window joinery, glazing,
    doors, guards and fixtures are secondary. Returns [(k, load kN)]."""
    M = td.model
    sec = float(cfg.get("load_path_secondary_kN", cfg.get("load_path_heavy_kN", 5.0)))
    bmin = float(cfg.get("load_path_bearing_min_kN", 1.0))
    out = []
    for k in range(M.n):
        if g[k] or M.frame[k]:
            continue
        el = M.els[k]
        load = float(td.applied[k].sum() + td.received[k].sum())
        if el.type in BEARING_ONLY:
            prim = load >= bmin
        elif el.type in PRIMARY_TYPES or el.type == "other":
            prim = load >= sec
        elif el.type == "fixture":
            prim = el.water_kN >= sec
        else:
            prim = False
        if prim:
            out.append((k, load))
    return out


def _over_element(M: _Model, cells, owners, z0, g) -> np.ndarray:
    """Per query cell: does another modelled element lie under it (top at or below z0 + contact tolerance) and stand
    above the terrain as drawn there (top above g)? Buried elements do not count."""
    cells = np.asarray(cells, np.int64)
    out = np.zeros(len(cells), bool)
    if not len(cells):
        return out
    q, kk = M.pairs(cells)
    gq = np.nan_to_num(np.asarray(g, float), nan=-np.inf)[q]
    hit = ((M.IE[kk] != np.asarray(owners)[q]) & (M.Z1[kk] <= np.asarray(z0, float)[q] + float(M.cfg["contact_tol_m"]))
           & (M.Z1[kk] > gq))
    out[q[hit]] = True
    return out


def _terrain_relief_at(M: _Model, x, y) -> np.ndarray:
    """Max - min of the four terrain grid nodes around each point (0 outside the grid or without one). The contract
    gives the terrain as a grid without saying how it is interpolated between the nodes, so the terrain level at a
    point is known only to within this."""
    x = np.atleast_1d(np.asarray(x, float))
    y = np.atleast_1d(np.asarray(y, float))
    site = M.site
    z = getattr(site, "_z", None)
    out = np.zeros(x.shape)
    if z is None or not len(x):
        return out
    s_ = float(site._s)
    fx, fy = (x - float(site._x0)) / s_, (y - float(site._y0)) / s_
    ny, nx = z.shape
    ok = (fx >= -1e-9) & (fx <= nx - 1 + 1e-9) & (fy >= -1e-9) & (fy <= ny - 1 + 1e-9)
    i = np.clip(np.floor(fx[ok]).astype(int), 0, nx - 2)
    j = np.clip(np.floor(fy[ok]).astype(int), 0, ny - 2)
    v = np.stack([z[j, i], z[j, i + 1], z[j + 1, i], z[j + 1, i + 1]])
    out[ok] = v.max(0) - v.min(0)
    return out


def _terrain_spread_at(M: _Model, x, y) -> np.ndarray:
    """How far the linear readings of the terrain grid (bilinear, or either triangulation of the cell) can differ at
    each point: |z00 + z11 - z01 - z10| / 2, the gap between the two triangulations at the cell's centre (0 on a
    planar cell, however steep, and 0 outside the grid). A terrain surface is not read as steps, so this, not the
    nodes' relief, bounds the level where a span may bear on the ground in the favourable reading."""
    x = np.atleast_1d(np.asarray(x, float))
    y = np.atleast_1d(np.asarray(y, float))
    site = M.site
    z = getattr(site, "_z", None)
    out = np.zeros(x.shape)
    if z is None or not len(x):
        return out
    s_ = float(site._s)
    fx, fy = (x - float(site._x0)) / s_, (y - float(site._y0)) / s_
    ny, nx = z.shape
    ok = (fx >= -1e-9) & (fx <= nx - 1 + 1e-9) & (fy >= -1e-9) & (fy <= ny - 1 + 1e-9)
    i = np.clip(np.floor(fx[ok]).astype(int), 0, nx - 2)
    j = np.clip(np.floor(fy[ok]).astype(int), 0, ny - 2)
    out[ok] = np.abs(z[j, i] + z[j + 1, i + 1] - z[j, i + 1] - z[j + 1, i]) / 2.0
    return out


def _grounded_with_tol(td: Takedown, tol: float, ground_band=None, fav=(), side_tol=None) -> np.ndarray:
    """Grounding again with the contact tolerance widened to `tol` (same eligibility rules) and, with `ground_band`
    (m), bearing on the terrain within it plus the terrain grid's relief at each point; `fav`: favourable readings
    of the bearing search (_find_supports); `side_tol`: the side ring widened to it."""
    M = td.model
    old = M.cfg
    try:
        M.cfg = dict(old, contact_tol_m=float(tol))
        if side_tol is not None:
            M.cfg["side_tol_m"] = max(float(old["side_tol_m"]), float(side_tol))
        S2 = _find_supports(M, ground_band, fav=fav)
        _side_frames(M, S2)
        return _grounded(M.n, S2)
    finally:
        M.cfg = old


def _sparse_open_under(td: Takedown, ks, band: float) -> dict:
    """{k: text} for the elements in ks whose bottom lies within `band` of the level of an open (zero-thickness)
    floor, slab, paving, site or foundation mesh whose plan extent covers it while the raster resolves under a quarter
    of that mesh (a sheet the grid samples only where it crosses cell centres): whether k stands on it is not
    measured."""
    M = td.model
    sub = getattr(td, "_sub", None)
    if sub is None or not len(ks):
        return {}
    out = {}
    cand = []
    for j in range(M.n):
        el = M.els[j]
        if el.solid or el.type not in ("slab", "site", "foundation", "floor", "paving"):
            continue
        e = sub.elements.get(M.ids[j]) if hasattr(sub.elements, "get") else None
        if e is None:
            continue
        try:
            (x0, y0, z0), (x1, y1, z1) = e.mesh.bounds
            plan = float(e.mesh.area)
        except Exception:
            continue
        if plan <= 0 or len(M.cells[j]) * M.cell_area >= 0.25 * plan:
            continue
        cand.append((j, x0, y0, z0, x1, y1, z1, len(M.cells[j]) * M.cell_area / plan))
    if not cand:
        return {}
    for k in ks:
        if not len(M.cells[k]):
            continue
        x, y = M.xy(M.cells[k])
        zb = float(np.min(M.cz0[k]))
        for j, x0, y0, z0, x1, y1, z1, cov in cand:
            if j == k:
                continue
            inside = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
            if inside.mean() >= 0.5 and z0 - band <= zb <= z1 + band:
                out[k] = f"open mesh {M.ids[j]}, which the raster resolves over {cov:.0%} of its area"
                break
    return out


def _check_load_path(td: Takedown, sub, site, cfg) -> Check:
    name = "Load path to the ground"
    M = td.model
    g = td._grounded
    tot = sum(el.weight for el in M.els)
    frac = sum(M.els[k].weight for k in range(M.n) if g[k]) / max(tot, 1e-9)
    floating = sorted(((M.els[k].weight, M.els[k].id) for k in range(M.n) if not g[k]), reverse=True)
    d = f"{frac:.1%} of {tot:.0f} kN of self-weight has a continuous load path to the ground"
    side = getattr(td, "_side", None) or {}
    for kind, what in (("hung", "fixed to the side of a carried element (needs a fixing detail)"),
                       ("lintel", "wall pieces over openings carried by the walls beside them"),
                       ("framed", "ends framed into the side of a carried element")):
        items = [(M.ids[k], sorted(h)) for k, (kd, h) in side.items() if kd == kind and g[k]]
        if items:
            d += f"; {what}: " + ", ".join(f"{i} on {'/'.join(h[:2])}" for i, h in items[:5]) + (
                f" (+{len(items) - 5} more)" if len(items) > 5 else "")
    T = td.totals
    bad = _primary_floating(td, cfg, g)
    secondary = [(M.els[k].weight, M.els[k].id) for k in range(M.n)
                 if not g[k] and k not in {b for b, _ in bad}]
    secondary.sort(reverse=True)
    if secondary:
        d += "; secondary items without a path (not structure, need a fixing): " + ", ".join(
            f"{i} ({w:.1f} kN)" for w, i in secondary[:6]) + (f" (+{len(secondary) - 6} more)" if len(secondary) > 6
                                                            else "")
    if not bad:
        if T["unresolved_kN"] > float(cfg.get("load_path_secondary_kN", 5.0)):
            return Check(name, GROUP, frac, f"not verified: {T['unresolved_kN']:.0f} kN still circulates in a support "
                         f"loop after the takedown. " + d, 1.0, value=frac, source="regulations A", passed=None,
                         outcome="NOT_VERIFIED")
        return Check(name, GROUP, frac, d + " (every primary element has a path)", 1.0, value=frac,
                     source="regulations A", passed=True)
    band = float(cfg.get("build_up_m", 0.15))
    # Uncertainty band: a gap to another element is exact up to the screed and finishes a model may leave out
    # (`build_up_m`); a gap to the terrain also up to the terrain grid's relief there (the four nodes around the
    # point), because the contract does not say how the grid is interpolated between its nodes
    # the favourable reading also lets material thinner than 2 cm under an underside bear (a steel flange), a post
    # bear on a host it is cast through or fused into (starting at its own level), a column bear on its own footing up
    # to `pad_gap_m` under it (a buried pad), an untyped element bear on its sub-base, and widens the side ring by one
    # raster step (plan positions are measured to the grid)
    side_b = float(cfg.get("side_tol_m", M.cfg["side_tol_m"])) + M.step
    try:
        g2 = _grounded_with_tol(td, band, ground_band=band, fav=("thin", "overlap", "subbase", "pad"), side_tol=side_b)
    except Exception:
        g2 = np.zeros(M.n, bool)
    sparse = _sparse_open_under(td, [k for k, _ in bad], band)
    for k in sparse:
        g2[k] = True
    bad.sort(key=lambda t: (bool(g2[t[0]]), -t[1]))   # those outside the band first
    ev = []
    for k, load in bad[:8]:
        gap, what, rl = _gap_below(M, k)
        rel = f", terrain grid relief there {rl:.2f} m" if what == "the terrain" else ""
        ev.append(f"{M.ids[k]} ({M.els[k].type}, carries {load:.1f} kN; "
                  + (f"{gap:.2f} m above {what}{rel}" if math.isfinite(gap) else "nothing below it")
                  + (f"; over {sparse[k]}" if k in sparse else "")
                  + ("; within the uncertainty band)" if g2[k] else ")"))
    d += "; primary structure with no path: " + "; ".join(ev) + (f" (+{len(bad) - 8} more)" if len(bad) > 8 else "")
    if all(g2[k] for k, _ in bad):
        return Check(name, GROUP, frac, f"not verified: every primary element without a path stands within "
                     f"{band:g} m of a support (screed and finishes the model may leave out; a post through or fused "
                     f"into its host, a column up to {float(M.cfg.get('pad_gap_m', 0.5)):g} m over its own footing, "
                     f"side contacts within {side_b:.2f} m), within {band:g} m plus the terrain grid's relief under it "
                     f"of the terrain (the contract does not say how the grid is interpolated), or over an open mesh "
                     f"floor the raster does not resolve. " + d, 1.0, value=frac, source="regulations A", passed=None,
                     outcome="NOT_VERIFIED")
    return Check(name, GROUP, frac, d, 1.0, value=frac, source="regulations A", passed=False)


# ---------------------------------------------------------------- 3 spans and deflection
_TWOWAY = (np.array([1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 3.0, 4.0, 100.0]),
           np.array([0.624, 0.642, 0.682, 0.725, 0.765, 0.827, 0.951, 0.988, 1.0]))


def _scan(inside: np.ndarray, support: np.ndarray):
    """Row scan (axis 1): nearest support left/right inside the run of element cells, and the run's edges."""
    H, W = inside.shape
    valid = inside | support
    idx = np.broadcast_to(np.arange(W), (H, W))
    big = W + 10
    a = np.where(support | ~valid, idx, -1)
    la = np.maximum.accumulate(a, axis=1)
    lsup = np.where((la >= 0) & np.take_along_axis(support, np.clip(la, 0, W - 1), 1), la, -1)
    b = np.where(support | ~valid, idx, big)
    rb = np.flip(np.minimum.accumulate(np.flip(b, 1), axis=1), 1)
    rsup = np.where((rb < big) & np.take_along_axis(support, np.clip(rb, 0, W - 1), 1), rb, big)
    el = np.maximum.accumulate(np.where(~valid, idx, -1), axis=1) + 1
    er = np.flip(np.minimum.accumulate(np.flip(np.where(~valid, idx, W), 1), axis=1), 1) - 1
    return lsup, rsup, el, er, big


def _strips(inside, support, comps: dict, t, cosb, step, tm=None):
    """One direction (rows). Returns per-cell dict: kind (0 none, 1 support, 2 span, 3 cantilever), length (m),
    backspan (m), equivalent loads for deflection and for moment per component, mean thickness, mean cos."""
    H, W = inside.shape
    lsup, rsup, el, er, big = _scan(inside, support)
    jj, ii = np.nonzero(inside)
    out = {"kind": np.zeros(len(jj), np.int8), "L": np.full(len(jj), np.inf), "back": np.full(len(jj), np.inf),
           "t": np.zeros(len(jj)), "cos": np.ones(len(jj))}
    for c in comps:
        out["wd_" + c] = np.zeros(len(jj))
        out["wm_" + c] = np.zeros(len(jj))
    sup_here = support[jj, ii]
    L_, R_ = lsup[jj, ii], rsup[jj, ii]
    E_, Rr = el[jj, ii], er[jj, ii]
    hasL, hasR = L_ >= 0, R_ < big
    kind = np.where(sup_here, 1, np.where(hasL & hasR, 2, np.where(hasL | hasR, 3, 0))).astype(np.int8)
    out["kind"] = kind
    span = kind == 2
    cr = (kind == 3) & hasL      # support on the left, free edge on the right
    cl = (kind == 3) & ~hasL     # support on the right
    n = np.ones(len(jj))
    xi = np.zeros(len(jj))
    keyv = np.full(len(jj), -1, np.int64)
    n[span] = (R_ - L_)[span]
    xi[span] = np.minimum(ii - L_, R_ - ii)[span] / n[span]
    keyv[span] = (jj * W + L_)[span]
    n[cr] = (Rr - L_ + 0.5)[cr]
    xi[cr] = (ii - L_)[cr] / n[cr]
    keyv[cr] = (H * W + jj * W + L_)[cr]
    n[cl] = (R_ - E_ + 0.5)[cl]
    xi[cl] = (R_ - ii)[cl] / n[cl]
    keyv[cl] = (2 * H * W + jj * W + R_)[cl]
    out["L"] = np.where(kind >= 2, n * step, np.where(kind == 1, 0.0, np.inf))
    back = np.full(len(jj), np.inf)
    back[cr] = ((L_ - E_) + 0.5)[cr] * step
    back[cl] = ((Rr - R_) + 0.5)[cl] * step
    out["back"] = back
    out["_lsup"], out["_rsup"] = L_, R_
    m = keyv >= 0
    if m.any():
        uk, inv = np.unique(keyv[m], return_inverse=True)
        xs = xi[m]
        fs = np.where(span[m], 1.6 * xs * (3 - 4 * xs * xs), (4.0 / 3.0) * xs * xs * (3 - xs))
        hs = np.where(span[m], 4 * xs, 2 * xs)
        nn = n[m]
        cnt = np.bincount(inv, minlength=len(uk))
        for c, arr in comps.items():
            v = arr[jj[m], ii[m]]
            out["wd_" + c][m] = (np.bincount(inv, weights=v * fs / nn, minlength=len(uk)))[inv]
            out["wm_" + c][m] = (np.bincount(inv, weights=v * hs / nn, minlength=len(uk)))[inv]
        out["t"][m] = (np.bincount(inv, weights=t[jj[m], ii[m]], minlength=len(uk)) / cnt)[inv]
        if tm is not None:
            out["tm"] = np.zeros(len(jj))
            out["tm"][m] = (np.bincount(inv, weights=tm[jj[m], ii[m]], minlength=len(uk)) / cnt)[inv]
        out["cos"][m] = (np.bincount(inv, weights=cosb[jj[m], ii[m]], minlength=len(uk)) / cnt)[inv]
    return out


def _cell_section(M: _Model, k: int):
    """Per raster column of element k: equivalent depth for stiffness (12 I)^(1/3) and for bending (6 Z)^(1/2),
    with I and Z of all its solid intervals about their common centroid (per unit width)."""
    iv = M.ivals(k)
    c, z0, z1 = M.IC[iv], M.Z0[iv], M.Z1[iv]
    idx = np.clip(np.searchsorted(M.cells[k], c), 0, len(M.cells[k]) - 1)
    n = len(M.cells[k])
    A = np.bincount(idx, weights=z1 - z0, minlength=n)
    Sz = np.bincount(idx, weights=(z1 ** 2 - z0 ** 2) / 2.0, minlength=n)
    zc = np.divide(Sz, A, out=np.zeros(n), where=A > 0)
    a0, a1 = z0 - zc[idx], z1 - zc[idx]
    I = np.bincount(idx, weights=(a1 ** 3 - a0 ** 3) / 3.0, minlength=n)
    cmax = np.maximum(M.cz1[k] - zc, zc - M.cz0[k])
    te = np.cbrt(np.maximum(12.0 * I, 0.0))
    tm = np.sqrt(np.maximum(6.0 * np.divide(I, cmax, out=np.zeros(n), where=cmax > 0), 0.0))
    bad = A <= 0
    te[bad] = M.ct[k][bad]
    tm[bad] = M.ct[k][bad]
    return te, tm


def _element_spans(td: Takedown, k: int, cfg, need_back=False, slice_sup=False):
    """Strip analysis of element k. `slice_sup` (favourable reading, beams): a slice across the member with any of its
    cells, or a side contact beside it, over a support is supported across its whole width (a beam bears across its
    section on a post narrower than it; its edge rows are not cantilevers or long spans of their own)."""
    from scipy import ndimage

    M = td.model
    S = td.supports
    el = M.els[k]
    r = max(1, int(math.ceil(float(cfg["side_tol_m"]) / M.step)))
    cells = M.cells[k]
    i0, j0, H, W, jj, ii = M.local(k, r + 1)
    inside = np.zeros((H, W), bool)
    inside[jj, ii] = True
    support = np.zeros((H, W), bool)
    gsup = np.zeros((H, W), bool)
    sc, st = S.cell[k], S.target[k]
    if len(sc):
        si, sj = sc % M.nx - i0, sc // M.nx - j0
        ok = (si >= 0) & (si < W) & (sj >= 0) & (sj < H)
        support[sj[ok], si[ok]] = True
        gsup[sj[ok & (st == GROUND)], si[ok & (st == GROUND)]] = True
        if slice_sup and el.type == "beam" and len(cells) >= 3:
            u_k, Lk = _axis_u(M, k)
            u_s = np.clip(_axis_proj(M, k, sc[ok]), 0.0, max(Lk - M.step, 0.0))
            sl_k = np.floor(u_k / M.step + 1e-9).astype(np.int64)
            held = np.isin(sl_k, np.unique(np.floor(u_s / M.step + 1e-9).astype(np.int64)))
            support[jj[held], ii[held]] = True
    ca = M.cell_area
    own = td.applied[k]
    rec = td.received[k]
    comps = {}
    spread = float(cfg["deflection"].get("lateral_spread_m", 0.6)) / M.step
    msk = inside.astype(float)
    den = ndimage.gaussian_filter(msk, spread, mode="constant") if spread > 0 else msk

    def field_(vals, smooth):
        a = np.zeros((H, W))
        a[jj, ii] = vals / ca
        if smooth and spread > 0:
            a = ndimage.gaussian_filter(np.divide(a, den, out=np.zeros_like(a), where=den > 1e-12), spread,
                                        mode="constant") * inside
        return a

    comps["self"] = field_(own[:, 0], False)
    comps["D"] = field_(rec[:, 0], True)
    comps["L"] = field_(own[:, 1] + rec[:, 1], True)
    comps["S"] = field_(own[:, 2] + rec[:, 2], True)
    t = np.zeros((H, W))
    tt = M.ct[k] * el.struct_frac
    tm = None
    if el.type == "stair":
        tt = np.full(len(tt), float(np.percentile(tt, 10)))
    elif el.type == "beam":
        # a steel I or hollow section: both flanges lie in the same raster column, and its web is often thinner
        # than the grid. Each column's second moment about its own centroid gives the equivalent depth for
        # stiffness, its section modulus the one for bending (a solid rectangle gives its depth for both)
        te, tmv = _cell_section(M, k)
        tt = te * el.struct_frac
        tm = np.zeros((H, W))
        tm[jj, ii] = tmv * el.struct_frac
    t[jj, ii] = tt
    cosb = np.ones((H, W))
    cosb[jj, ii] = np.clip(M.cnb[k], 0.2, 1.0)
    dx = _strips(inside, support, comps, t, cosb, M.step, tm)
    dy = _strips(inside.T, support.T, {c: a.T for c, a in comps.items()}, t.T, cosb.T, M.step,
                 None if tm is None else tm.T)
    # dy is in the transposed raster's order: map it to dx's (row-major) order
    yi, yj = np.nonzero(inside.T)          # (i, j) of each dy cell
    jx, ix = np.nonzero(inside)
    lin_x = jx * W + ix
    lin_y = yj * W + yi
    sort_y = np.argsort(lin_y)
    perm = sort_y[np.searchsorted(lin_y[sort_y], lin_x)]
    for key in list(dy.keys()):
        dy[key] = dy[key][perm]
    sup_id = np.full((H, W), -1, np.int64)
    if len(sc):
        sup_id[sj[ok], si[ok]] = st[ok]
    out = {"dx": dx, "dy": dy, "jx": jx, "ix": ix, "gsup": gsup[jx, ix], "i0": i0, "j0": j0, "H": H, "W": W,
           "inside": inside, "support": support, "comps": {c: a[jx, ix] for c, a in comps.items()}, "virt": None,
           "rast": {"t": t, "cos": cosb, "comps": comps, "sup_id": sup_id,
                    "raw": {"self": field_(own[:, 0], False), "D": field_(rec[:, 0], False),
                            "L": field_(own[:, 1] + rec[:, 1], False), "S": field_(own[:, 2] + rec[:, 2], False)}}}
    # flat-slab panels: no support in the row nor the column. Crossing-beam estimate (ACI 435): the middle strip
    # spans between the column lines (rows and columns of the raster that hold a support somewhere), and the
    # column lines deflect between the supports on them.
    bn = (dx["kind"] == 0) & (dy["kind"] == 0)
    if bn.any() and support.any():
        pos = np.full((H, W), -1, np.int64)
        pos[jx, ix] = np.arange(len(jx))
        vsx = support | (inside & support.any(axis=0)[None, :])
        vsy = support | (inside & support.any(axis=1)[:, None])
        dvx = _strips(inside, vsx, comps, t, cosb, M.step)
        dvy = _strips(inside.T, vsy.T, {c: a.T for c, a in comps.items()}, t.T, cosb.T, M.step)
        for key in list(dvy.keys()):
            dvy[key] = dvy[key][perm]

        def line(rows, cols):
            ok = (cols >= 0) & (cols < W) & (rows >= 0) & (rows < H)
            r = np.full(len(rows), -1, np.int64)
            r[ok] = pos[rows[ok], cols[ok]]
            return r

        out["virt"] = {"bn": bn, "dvx": dvx, "dvy": dvy,
                       "xl": line(jx, dvx["_lsup"]), "xr": line(jx, dvx["_rsup"]),
                       "yl": line(dvy["_lsup"], ix), "yr": line(dvy["_rsup"], ix)}
    return out


def _combine(sp: dict, el: _El, cfg, case: str):
    """Deflection (m) and governing limit length (m) per cell for one load case."""
    dx, dy = sp["dx"], sp["dy"]
    E_eff = _E_kPa(el.smat, cfg)
    E_full = _E_kPa(el.smat, cfg, effective=False)
    fac = float(cfg["deflection"].get("cantilever_span_factor", 2.0))

    def unit(d):
        I = np.maximum(d["t"] * d["cos"], 1e-3) ** 3 / 12.0
        coef = np.where(d["kind"] == 2, 5.0 / 384.0, 1.0 / 8.0)
        return coef * np.where(np.isfinite(d["L"]), d["L"], 0.0) ** 4 / I / np.maximum(d["cos"], 0.2) ** 2

    def defl(d, comps, E):
        w = sum(d["wd_" + c] for c in comps)
        v = w * unit(d) / E
        return np.where(d["kind"] == 1, 0.0, np.where((d["kind"] == 0) | ~np.isfinite(d["L"]), np.inf, v))

    comps = {"total": ("self", "D", "L", "S"), "live": ("L",), "live_snow": ("L", "S"),
             "incremental": ("self", "D", "L", "S")}[case]

    def dcase(d):
        v = defl(d, comps, E_eff)
        if case == "incremental":
            with np.errstate(invalid="ignore"):
                v = np.where(np.isfinite(v), v - defl(d, ("self",), E_full), v)
        return v

    vx, vy = dcase(dx), dcase(dy)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = np.where(vx > 0, 1.0 / vx, np.where(vx == 0, np.inf, 0.0)) + \
              np.where(vy > 0, 1.0 / vy, np.where(vy == 0, np.inf, 0.0))
        delta = np.where(np.isinf(inv), 0.0, np.where(inv > 0, 1.0 / inv, np.inf))
    both = (dx["kind"] == 2) & (dy["kind"] == 2)
    with np.errstate(invalid="ignore"):
        ratio = np.where(both, np.maximum(dx["L"], dy["L"]) / np.maximum(np.minimum(dx["L"], dy["L"]), 1e-9), 100.0)
    kt = np.interp(np.where(both, ratio, 100.0), *_TWOWAY)
    delta = delta * np.where(both, kt, 1.0)
    # governing direction: the stiffer one under total load
    ux, uy = defl(dx, ("self", "D", "L", "S"), E_eff), defl(dy, ("self", "D", "L", "S"), E_eff)
    gx = ux <= uy
    Lg = np.where(gx, dx["L"] * np.where(dx["kind"] == 3, fac, 1.0) / np.maximum(dx["cos"], 0.2),
                  dy["L"] * np.where(dy["kind"] == 3, fac, 1.0) / np.maximum(dy["cos"], 0.2))
    V = sp.get("virt")
    if V is not None:
        bn = V["bn"]
        est, lims = [], []
        for dv, other, il, ir in ((V["dvx"], vy, V["xl"], V["xr"]), (V["dvy"], vx, V["yl"], V["yr"])):
            mid = dcase(dv)[bn]
            a = np.where(il[bn] >= 0, other[np.maximum(il[bn], 0)], np.nan)
            b = np.where(ir[bn] >= 0, other[np.maximum(ir[bn], 0)], np.nan)
            n_ = np.isfinite(a).astype(float) + np.isfinite(b).astype(float)
            cs = np.where(n_ > 0, (np.nan_to_num(a, posinf=0) * np.isfinite(a) + np.nan_to_num(b, posinf=0)
                                   * np.isfinite(b)) / np.maximum(n_, 1), np.inf)
            est.append(np.where(np.isfinite(mid), mid + cs, np.inf))
            lims.append(np.where(np.isfinite(dv["L"][bn]), dv["L"][bn] * np.where(dv["kind"][bn] == 3, fac, 1.0)
                                 / np.maximum(dv["cos"][bn], 0.2), 0.0))
        e0, e1 = est
        fin0, fin1 = np.isfinite(e0), np.isfinite(e1)
        both_f = fin0 & fin1
        dv_ = np.where(both_f, (np.where(fin0, e0, 0) + np.where(fin1, e1, 0)) / 2,
                       np.where(fin0, e0, np.where(fin1, e1, np.inf)))
        delta = delta.copy()
        Lg = Lg.copy()
        delta[bn] = dv_
        Lg[bn] = np.where(np.isfinite(dv_), np.maximum(lims[0], lims[1]), np.inf)
    return np.maximum(delta, 0.0), Lg, gx


def _moment_util(sp: dict, el: _El, cfg, want_moment=False):
    """Bending utilisation per cell of a strip-analysed element (and, with want_moment, the design moment per unit
    width, kNm/m, that it is made of)."""
    dx, dy = sp["dx"], sp["dy"]
    st = cfg["strength"]
    E = _E_kPa(el.smat, cfg)

    def M_dir(d):
        w = sum(d["wm_" + c] for c in ("self", "D", "L", "S"))
        L = np.where(np.isfinite(d["L"]), d["L"], 0.0)
        return np.where(d["kind"] == 2, w * L * L / 8.0, np.where(d["kind"] == 3, w * L * L / 2.0, 0.0))

    def stiff(d):
        w = sum(d["wd_" + c] for c in ("self", "D", "L", "S"))
        I = np.maximum(d["t"], 1e-3) ** 3 / 12.0
        coef = np.where(d["kind"] == 2, 5.0 / 384.0, 1.0 / 8.0)
        L = np.where(np.isfinite(d["L"]), d["L"], 0.0)
        dd = coef * np.maximum(w, 1e-9) * L ** 4 / (E * I)
        return np.where(d["kind"] == 1, np.inf, np.where(d["kind"] == 0, 0.0, 1.0 / np.maximum(dd, 1e-15)))

    sx, sy = stiff(dx), stiff(dy)
    tot = sx + sy
    with np.errstate(invalid="ignore", divide="ignore"):
        fx = np.where(np.isinf(sx), 1.0, np.where(tot > 0, sx / tot, 0.5))
        fy = np.where(np.isinf(sy), 1.0, np.where(tot > 0, sy / tot, 0.5))
    Mx, My = M_dir(dx) * fx, M_dir(dy) * fy
    Mmax = np.maximum(Mx, My)
    t = np.where(Mx >= My, dx.get("tm", dx["t"]), dy.get("tm", dy["t"]))
    t = np.maximum(t, 1e-3)
    mat = el.smat or "masonry"
    if mat == "concrete":
        d = np.maximum(0.8 * t, t - 0.04)
        cap = float(st["concrete_k"]) * float(st["concrete_fck_MPa"]) * 1000.0 * d * d
        u = float(st["load_factor"]) * Mmax / cap
    else:
        f = float(st["allow_bending_MPa"].get(mat, 0.25)) * 1000.0
        u = 6.0 * Mmax / (t * t) / f
    none = (dx["kind"] == 0) & (dy["kind"] == 0)
    V = sp.get("virt")
    if V is not None:  # flat-slab panels: the full panel moment on the governing virtual strip
        bn = V["bn"]
        Mv = np.maximum(M_dir(V["dvx"]), M_dir(V["dvy"]))[bn]
        tv = np.maximum(np.where(M_dir(V["dvx"]) >= M_dir(V["dvy"]), V["dvx"]["t"], V["dvy"]["t"])[bn], 1e-3)
        if mat == "concrete":
            dv = np.maximum(0.8 * tv, tv - 0.04)
            uv = float(st["load_factor"]) * Mv / (float(st["concrete_k"]) * float(st["concrete_fck_MPa"]) * 1000.0 * dv * dv)
        else:
            uv = 6.0 * Mv / (tv * tv) / (float(st["allow_bending_MPa"].get(mat, 0.25)) * 1000.0)
        fin = (V["dvx"]["kind"][bn] >= 2) | (V["dvy"]["kind"][bn] >= 2)
        u = u.copy()
        u[bn] = np.where(fin, uv, np.inf)
        none = none & ~V["bn"]
        Mmax = Mmax.copy()
        Mmax[bn] = np.where(fin, Mv, np.inf)
    if want_moment == "depth":
        tg = t.copy()
        if V is not None:
            tg[V["bn"]] = tv
        return np.where(none, np.inf, u), tg
    if want_moment:
        return np.where(none, np.inf, u), np.where(none, np.inf, Mmax)
    return np.where(none, np.inf, u)


def _slice_sections(step, si, z0, z1, ns):
    """Per slice: section modulus Z (m3) of the intervals (I about the slice's own centroid / the furthest fibre) and
    the depth from the lowest to the highest fibre."""
    A = np.bincount(si, weights=z1 - z0, minlength=ns)
    Sz = np.bincount(si, weights=(z1 ** 2 - z0 ** 2) / 2.0, minlength=ns)
    zc = np.divide(Sz, A, out=np.zeros(ns), where=A > 0)
    a0, a1 = z0 - zc[si], z1 - zc[si]
    I = np.bincount(si, weights=(a1 ** 3 - a0 ** 3) / 3.0, minlength=ns) * step
    zlo = np.full(ns, np.inf)
    zhi = np.full(ns, -np.inf)
    np.minimum.at(zlo, si, z0)
    np.maximum.at(zhi, si, z1)
    cmax = np.maximum(zhi - zc, zc - zlo)
    Z = np.divide(I, cmax, out=np.zeros(ns), where=cmax > 0)
    return Z, np.maximum(zhi - zlo, 1e-3)


def _beam_section_util(M: _Model, k: int, Mcell, el: _El, cfg, extra=None):
    """Bending utilisation of a beam by whole cross-sections, not by raster strips: for each 1-cell slice across its
    long axis, the design moment summed over the slice against the section modulus of everything in it (I about the
    slice's own centroid / the furthest fibre). A beam whose section is not a box on the grid (rotated, tapered at
    its edges, round, an I) has edge strips only millimetres deep; analysed alone they cannot carry anything, but they
    are part of one section. Returns per cell (same order as M.cells[k]) the utilisation of its slice, and the same
    against the largest capacity the design code allows (_cap_upper_factor).
    `extra` (favourable reading, _beam_extras): "iv" (cell index in k, z0, z1) of a concrete plate cast on a concrete
    beam, added to its section (a T-beam, flange width the web's); "cap" (u0, u1, kNm, kNm at the upper capacity) the
    bending capacity of plates on the beam that also bear at both its ends (they span along it with it), added to the
    slices between its outermost supports. Each slice takes the largest of the readings."""
    st = cfg["strength"]
    step = M.step
    lf = float(st["load_factor"])
    u_ax, _ = _axis_u(M, k)
    sl = np.floor(u_ax / step + 1e-9).astype(np.int64)
    ns = int(sl.max()) + 1 if len(sl) else 0
    iv = M.ivals(k)
    idx = np.clip(np.searchsorted(M.cells[k], M.IC[iv]), 0, len(M.cells[k]) - 1)
    si = sl[idx]
    z0, z1 = M.Z0[iv], M.Z1[iv]
    fin = np.isfinite(Mcell)
    Ms = np.bincount(sl[fin], weights=Mcell[fin] * step, minlength=ns)
    has = np.bincount(sl[fin], minlength=ns) > 0
    mat = el.smat or "masonry"

    def cap_service(Z, depth):
        """Capacity in the units of the service moment Ms (concrete: design resistance / load factor)."""
        if mat == "concrete":
            dd = np.maximum(0.8, 1.0 - 0.04 / depth)
            return float(st["concrete_k"]) * float(st["concrete_fck_MPa"]) * 1000.0 * 6.0 * Z * dd * dd / lf
        return float(st["allow_bending_MPa"].get(mat, 0.25)) * 1000.0 * Z

    Z, depth = _slice_sections(step, si, z0, z1, ns)
    Z = Z * el.struct_frac ** 2
    cap = cap_service(Z, depth)
    cap_ub = cap / _cap_upper_factor(mat, depth, cfg)
    if extra:
        if extra.get("iv") is not None and len(extra["iv"][0]):
            ci, e0, e1 = extra["iv"]
            ZT, dT = _slice_sections(step, np.concatenate([si, sl[ci]]), np.concatenate([z0, e0]),
                                     np.concatenate([z1, e1]), ns)
            ZT = ZT * el.struct_frac ** 2
            cT = cap_service(ZT, dT)
            cap = np.maximum(cap, cT)
            cap_ub = np.maximum(cap_ub, cT / _cap_upper_factor(mat, dT, cfg))
        if extra.get("cap") is not None:
            u0, u1, cp, cp_ub = extra["cap"]
            us_ = (np.arange(ns) + 0.5) * step
            inr = (us_ >= u0) & (us_ <= u1)
            base = cap_service(Z, depth)
            cap = np.where(inr, np.maximum(cap, base + cp), cap)
            cap_ub = np.where(inr, np.maximum(cap_ub, base / _cap_upper_factor(mat, depth, cfg) + cp_ub), cap_ub)
    us = np.where(has, Ms / np.maximum(cap, 1e-12), np.inf)
    us_ub = np.where(has, Ms / np.maximum(cap_ub, 1e-12), np.inf)
    return us[sl], us_ub[sl]


def _rest_on(S: _Supports, n: int) -> dict:
    """{element: [elements resting on it]} from the support edges of S."""
    out: dict = {}
    for j in range(n):
        for t in np.unique(S.target[j]):
            if t >= 0 and t != j:
                out.setdefault(int(t), []).append(j)
    return out


def _plate_cap_m(M: _Model, p: int, cfg):
    """Bending capacity of plate p per metre width (kNm/m) in service units (concrete: design resistance / load
    factor), and at the largest capacity the code allows; its structural depth."""
    st = cfg["strength"]
    el = M.els[p]
    t = max(float(np.median(M.ct[p])) * el.struct_frac, 1e-3)
    if el.smat == "concrete":
        d = float(_eff_depth(np.array(t)))
        c = float(st["concrete_k"]) * float(st["concrete_fck_MPa"]) * 1000.0 * d * d / float(st["load_factor"])
    else:
        c = float(st["allow_bending_MPa"].get(el.smat or "masonry", 0.25)) * 1000.0 * t * t / 6.0
    return c, c / float(_cap_upper_factor(el.smat or "masonry", np.array(t), cfg)), t


def _beam_extras(td: Takedown, k: int, cfg, rest_on: dict, why: dict):
    """Favourable section readings of beam k for _beam_section_util (see there): a concrete slab or roof cast on a
    concrete beam (its underside within `contact_tol_m` of the beam's top where it rests on it) is the flange of a
    T-beam; a slab or roof resting on the beam that also bears at both of the beam's ends (on the beam's own end
    supports, or on the beam right over them, at its outermost supports) spans along it with it, over its
    tributary width (the plate area that sends its load to the beam / the beam's span). Notes what applied in why[k].
    "Right over them": the plate rests on the beam within a side tolerance plus one cell of the beam's support
    cells at that end (a canopy on a girder over its posts), so its load there goes straight into the support.
    A beam whose supports all lie within 1 m and that reaches 1 m or more past them is a cantilever: a plate resting
    on it that also bears on (or right beside) those supports cantilevers along it with it, over its whole length,
    with the tributary width the plate area it loads / the cantilever's length (a roof deck on cantilever rafters
    built into the same wall)."""
    from scipy.spatial import cKDTree

    M, S = td.model, td.supports
    el = M.els[k]
    tol = float(cfg["contact_tol_m"])
    out = {}
    plates = [p for p in rest_on.get(k, ()) if M.types[p] in PLATE_TYPES and M.els[p].smat]
    if not plates:
        return out
    ck = M.cells[k]
    # T-beam: concrete plate cast on a concrete beam
    if el.smat == "concrete":
        ci_l, e0_l, e1_l, ids = [], [], [], []
        for p in plates:
            if M.els[p].smat != "concrete":
                continue
            on = np.unique(S.cell[p][S.target[p] == k])
            on = on[np.isin(on, ck)]
            if not len(on):
                continue
            ivp = M.ivals(p)
            sel = np.isin(M.IC[ivp], on)
            cc, pz0, pz1 = M.IC[ivp][sel], M.Z0[ivp][sel], M.Z1[ivp][sel]
            ik = np.clip(np.searchsorted(ck, cc), 0, len(ck) - 1)
            top = M.cz1[k][ik]
            good = (pz0 - top <= tol + 1e-6) & (pz0 - top >= -0.02) & (pz1 > top + 0.01)
            if not good.any():
                continue
            fr = M.els[p].struct_frac
            ci_l.append(ik[good])
            e0_l.append(top[good])
            e1_l.append(pz0[good] + (pz1[good] - pz0[good]) * fr)
            ids.append(M.ids[p])
        if ci_l:
            out["iv"] = (np.concatenate(ci_l), np.concatenate(e0_l), np.concatenate(e1_l))
            why.setdefault(k, set()).add("T-beam with " + "/".join(ids[:2]))
    # plates spanning along the beam with it
    sc, st_ = S.cell[k], S.target[k]
    if len(sc) == 0:
        return out
    u_s = _axis_proj(M, k, sc)
    u0, u1 = float(u_s.min()), float(u_s.max())
    _, L = _axis_u(M, k)
    # supports all within 1 m: a cantilever (or a member balanced on one support) if it reaches 1 m past them;
    # the plate then cantilevers along it with it from those supports, over its whole length
    cant = u1 - u0 < 1.0
    if cant and L - (u1 - u0) < 1.0:
        return out
    e = max(0.5, 2 * M.step)
    near = max(float(M.cfg["side_tol_m"]), M.step) + M.step
    ends = []
    for sel in ((np.ones(len(sc), bool),) if cant else (u_s <= u0 + e, u_s >= u1 - e)):
        ex, ey = M.xy(sc[sel])
        ends.append(({int(t) for t in np.unique(st_[sel]) if t != k}, cKDTree(np.column_stack([ex, ey]))))
    span = max(L - (u1 - u0), M.step) if cant else max(u1 - u0, M.step)
    cp = cp_ub = 0.0
    ids = []
    for p in plates:
        tp = {int(t) for t in np.unique(S.target[p])}
        on = S.cell[p][S.target[p] == k]
        ox, oy = M.xy(on)
        okend = []
        for tset, tree in ends:
            # on the beam's own end supports, or on the beam right over (beside) them
            okend.append(bool(tp & tset) or (len(on) > 0 and float(tree.query(np.column_stack([ox, oy]))[0].min())
                                             <= near))
        if not all(okend) or len(S.cell[p]) == 0:
            continue
        sx, sy = M.xy(S.cell[p])
        px, py = M.xy(M.cells[p])
        _, nn = cKDTree(np.column_stack([sx, sy])).query(np.column_stack([px, py]))
        area = float(np.count_nonzero(S.target[p][nn] == k)) * M.cell_area
        b = area / span
        if b <= 0:
            continue
        c, c_ub, _t = _plate_cap_m(M, p, cfg)
        cp += c * b
        cp_ub += c_ub * b
        ids.append(f"{M.ids[p]} ({b:.1f} m)")
    if cp > 0:
        out["cap"] = (0.0, L, cp, cp_ub) if cant else (u0, u1, cp, cp_ub)
        why.setdefault(k, set()).add("with " + "/".join(ids[:2]) + (" cantilevering along it from its support"
                                                                    if cant else " spanning along it"))
    return out


def _combos(cfg) -> list:
    """Ultimate load combinations: factors on G (self weight and dead), Q (imposed), S (roof imposed load or snow,
    whichever is larger; snow beyond the imposed load on a covered top)."""
    st = cfg["strength"]
    cs = st.get("combinations")
    if cs:
        return [{"G": float(c.get("G", 0.0)), "Q": float(c.get("Q", 0.0)), "S": float(c.get("S", 0.0))} for c in cs]
    lf = float(st.get("load_factor", 1.4))
    return [{"G": lf, "Q": lf, "S": lf}]



def _util_text(u):
    """Utilisation for review text; an unsupported element has no finite value."""
    return f"{u:.2f}" if math.isfinite(u) else "unbounded (an element has no support under it)"

def _combo_text(cfg) -> str:
    return " / ".join(f"{c['G']:g}G+{c['Q']:g}Q+{c['S']:g}S" for c in _combos(cfg))


def _eff_depth(t):
    return np.maximum(0.8 * t, t - 0.04)


def _m_upper_MPa_m2(h, cfg):
    """Largest design bending resistance per metre width (MNm/m) the governing code permits for a concrete section of
    depth h (m) whose reinforcement is not drawn (the most favourable reading; for the gross-failure ratio only): a
    doubly reinforced section at the code's maximum steel, As + As' = `as_max` (0.04) x the gross section (EN 1992-1-1
    9.2.1.1 (3) and 9.3.1.1; ACI 318 gives no cap in beams and slabs, so the same 4% is used as the practical limit), d
    as for the section as drawn and d' = h - d (the same cover to both faces). EN 1992-1-1: the concrete part at the
    balanced limit K' = 0.167 (x = 0.45 d, rectangular block 0.8 x, 0.567 fck), fyd = fyk / 1.15; ACI 318-19 / 318-14
    (SNI 2847): tension-controlled, eps_t = 0.005 (c = 0.375 d, phi 0.9), 0.85 f'c over beta1 c. The tension steel
    balances the concrete block; the rest is split so that the compression steel (stress from the strain at d', capped
    at yield) and the extra tension steel form a couple over d - d'."""
    st = cfg["strength"]
    up = st.get("bending_upper") or {}
    fck = float(st["concrete_fck_MPa"])
    h = np.maximum(np.asarray(h, float), 1e-3)
    d = _eff_depth(h)
    d2 = h - d
    es = 200000.0
    as_max = float(up.get("as_max", 0.04)) * h
    if _concrete_code(cfg) == "EC2":
        fyd = float(up.get("fyk_MPa", 500.0)) / 1.15
        x = 0.45 * d
        C = 0.567 * fck * 0.8 * x                 # MN per m width
        Mc = C * (d - 0.4 * x)
        eps_c, phi = 0.0035, 1.0
    else:
        fyd = float(up.get("fy_MPa", 420.0))
        b1 = min(0.85, max(0.65, 0.85 - 0.05 * (fck - 28.0) / 7.0))
        x = 0.375 * d
        C = 0.85 * fck * b1 * x
        Mc = C * (d - b1 * x / 2.0)
        eps_c, phi = 0.003, 0.9
    as_bal = C / fyd
    fsc = np.clip(es * eps_c * (x - d2) / np.maximum(x, 1e-9), 0.0, fyd)
    as2 = np.maximum(as_max - as_bal, 0.0) / (1.0 + fsc / fyd)
    M = Mc + as2 * fsc * np.maximum(d - d2, 0.0)
    # less steel than the balanced amount (never at 4%, kept for completeness): singly reinforced with all of it
    short = as_max < as_bal
    if np.any(short):
        xs = as_max * fyd / np.maximum(C / np.maximum(x, 1e-9), 1e-9)
        M = np.where(short, as_max * fyd * (d - (0.4 if eps_c == 0.0035 else b1 / 2.0) * xs), M)
    return phi * M


def _cap_upper_factor(mat, h, cfg):
    """Bending capacity as drawn / the largest the design code allows, per unit width of a section of depth h (m), for
    the gross-failure ratio: concrete 0.15 fck b d2 against _m_upper_MPa_m2; timber and steel, whose grades are not
    drawn, against the highest common structural grade (`strength.allow_bending_upper_MPa`); others 1."""
    st = cfg["strength"]
    h = np.maximum(np.asarray(h, float), 1e-3)
    if mat == "concrete":
        d = _eff_depth(h)
        cap = float(st["concrete_k"]) * float(st["concrete_fck_MPa"]) * d * d
        return np.minimum(1.0, cap / np.maximum(_m_upper_MPa_m2(h, cfg), 1e-12))
    lo = float((st.get("allow_bending_MPa") or {}).get(mat, 0.25))
    up = float((st.get("allow_bending_upper_MPa") or {}).get(mat, lo))
    return np.full(h.shape, min(1.0, lo / up) if up > 0 else 1.0)


def _vrdc_MPa(t, cfg, rho=None):
    """Concrete shear resistance without shear reinforcement (EN 1992-1-1 6.2.2 (1), C_Rd,c = 0.18 / 1.5)."""
    st = cfg["strength"]
    fck = float(st["concrete_fck_MPa"])
    d = _eff_depth(t)
    k = np.minimum(2.0, 1.0 + np.sqrt(200.0 / np.maximum(d * 1000.0, 1.0)))
    rho = float(st.get("rho_l", 0.005)) if rho is None else float(rho)
    return np.maximum(0.12 * k * (100.0 * rho * fck) ** (1.0 / 3.0), 0.035 * k ** 1.5 * fck ** 0.5)


def _concrete_code(cfg) -> str:
    """The governing concrete code, from strength.design_code: 'EC2' (EN 1992-1-1, the default), 'ACI318-19', or
    'ACI318-14' (SNI 2847:2019 follows ACI 318-14)."""
    c = str(cfg["strength"].get("design_code", "EN 1992-1-1")).upper().replace(" ", "")
    if "SNI" in c or "318-14" in c:
        return "ACI318-14"
    if "ACI" in c or "318" in c:
        return "ACI318-19"
    return "EC2"


def _v_upper_MPa(t, cfg):
    """Largest one-way shear resistance (MPa on b d, design value) the governing code permits for a concrete section
    whose reinforcement is not drawn (the most favourable reading; for the gross-failure ratio only). At least
    `shear_links_min_t_m` (0.2 m; EN 1992-1-1 9.3.2 (1) allows no links in thinner slabs) thick: shear links up to the
    strut-crushing limit (EN 1992-1-1 6.2.3 (3) V_Rd,max with cot theta 1, z 0.9 d, nu1 0.6 (1 - fck/250); ACI 318
    22.5.1.2 phi (V_c,max + 0.66 sqrt f'c)). Thinner: the concrete alone with 2% tension steel (V_Rd,c; ACI 318-19
    22.5.5.1 with the size effect; ACI 318-14 / SNI 2847 the 0.29 sqrt f'c upper bound)."""
    st = cfg["strength"]
    fck = float(st["concrete_fck_MPa"])
    t = np.asarray(t, float)
    d = _eff_depth(t)
    sq = math.sqrt(fck)
    code = _concrete_code(cfg)
    if code == "EC2":
        with_links = 0.9 * 0.6 * (1.0 - fck / 250.0) * (fck / 1.5) / 2.0
        without = _vrdc_MPa(t, cfg, rho=0.02)
    elif code == "ACI318-19":
        with_links = 0.75 * (0.42 + 0.66) * sq
        lam_s = np.minimum(1.0, np.sqrt(2.0 / (1.0 + 0.004 * d * 1000.0)))
        without = 0.75 * np.minimum(0.66 * lam_s * 0.02 ** (1.0 / 3.0) * sq, 0.42 * sq)
    else:
        with_links = 0.75 * (0.29 + 0.66) * sq
        without = np.full(t.shape, 0.75 * 0.29 * sq)
    links = t >= float(st.get("shear_links_min_t_m", 0.20)) - 1e-4   # a mesh exported in float32: 0.19999997 m
    return np.where(links, with_links, without)


def _punch_upper_ratio(V, a, b, frac, beta, d, t, v_ed1, cfg) -> float:
    """Punching utilisation against the largest resistance the governing code permits with shear reinforcement
    (reinforcement is not drawn; for the gross-failure ratio only). EN 1992-1-1 6.4.5: the larger of
    v_Ed,0 / v_Rd,max at the column face u0 (0.5 nu fcd, the 2004 value; interior 2 (a + b), edge c2 + 3d <= c2 + 2c1,
    corner 3d <= a + b) and v_Ed / (k_max v_Rd,c) at the basic control perimeter (rho_l 2%, k_max 2.0). ACI 318 /
    SNI 2847 headed shear studs: phi 0.66 sqrt f'c at the d/2 section. V kN, a, b, d, t m, v_ed1 MPa (at u1)."""
    st = cfg["strength"]
    fck = float(st["concrete_fck_MPa"])
    c2, c1 = max(a, b), min(a, b)
    interior, edge = frac > 0.9, frac > 0.6
    if _concrete_code(cfg) == "EC2":
        u0 = 2.0 * (a + b) if interior else (min(c2 + 3.0 * d, c2 + 2.0 * c1) if edge else min(3.0 * d, a + b))
        vmax = 0.5 * 0.6 * (1.0 - fck / 250.0) * fck / 1.5
        r0 = beta * V / (u0 * d) / 1000.0 / vmax
        kmax = float(st.get("punching_kmax_upper", 2.0))
        r1 = v_ed1 / (kmax * float(_vrdc_MPa(np.array(t), cfg, rho=0.02)))
        return max(r0, r1)
    b0 = 2.0 * (a + b) + 4.0 * d if interior else (c2 + 2.0 * c1 + 2.0 * d if edge else a + b + d)
    return beta * V / (b0 * d) / 1000.0 / (0.75 * 0.66 * math.sqrt(fck))


def _plate_groups(td: Takedown, cfg, abut=False) -> list:
    """Slabs and roofs that touch side by side at the same level are one plate (cast together, continuous):
    groups of element indices, by contact in the load path and overlapping z ranges. `abut` (favourable reading): also
    plates of the same structural material whose cells adjoin (8 neighbours) with heights overlapping by 2 cm, though
    neither rests on the other (a balcony slab beside the floor slab it continues). With `td._split_mat` set (a
    favourable reading), plates of different structural materials are never one plate: they are not cast together."""
    M, S = td.model, td.supports
    split = bool(getattr(td, "_split_mat", False))
    plates = [k for k in range(M.n) if M.els[k].type in PLATE_TYPES and len(M.cells[k])]
    pset = set(plates)
    parent = {k: k for k in plates}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    zr = {k: (float(np.median(M.cz0[k])), float(np.median(M.cz1[k]))) for k in plates}
    for k in plates:
        for t in np.unique(S.target[k]):
            t = int(t)
            if t in pset and t != k:
                if split and M.els[k].smat != M.els[t].smat:
                    continue
                (a0, a1), (b0, b1) = zr[k], zr[t]
                if min(a1, b1) - max(a0, b0) > 0.02:          # side by side, not one on top of the other
                    parent[find(k)] = find(t)
    if abut and len(plates) > 1:
        hc = np.concatenate([M.cells[k] for k in plates])
        hz0 = np.concatenate([M.cz0[k] for k in plates])
        hz1 = np.concatenate([M.cz1[k] for k in plates])
        ho = np.concatenate([np.full(len(M.cells[k]), k, np.int64) for k in plates])
        o = np.argsort(hc, kind="stable")
        H = (hc[o], hz0[o], hz1[o], ho[o])
        for k in plates:
            if not M.els[k].smat:
                continue
            _, _, hh, ov = _touch(M, k, H)
            for t in np.unique(hh[ov > 0.02]):
                t = int(t)
                if t != k and M.els[t].smat == M.els[k].smat:
                    parent[find(k)] = find(t)
    groups: dict = {}
    for k in plates:
        groups.setdefault(find(k), []).append(k)
    return list(groups.values())


def _plate_group_rows(td: Takedown, cfg, members: list, roles: dict, limits) -> dict:
    """Plate finite elements (plate.py) for one group of slabs and roofs. Returns, per member element, arrays over
    its cells (M.cells order): deflection utilisation per limit, bending and shear utilisation, and the group's
    punching results (on the first member)."""
    from scipy import ndimage
    from . import plate as P

    M, S = td.model, td.supports
    st = cfg["strength"]
    pc = cfg.get("plate", {}) or {}
    mem = set(members)
    # raster over the group and its supports
    allc = [M.cells[k] for k in members]
    supc, supt = [], []
    for k in members:
        keep = ~np.isin(S.target[k], list(mem))
        supc.append(S.cell[k][keep])
        supt.append(S.target[k][keep])
    supc = np.concatenate(supc) if supc else np.zeros(0, np.int64)
    supt = np.concatenate(supt) if supt else np.zeros(0, np.int64)
    every = np.concatenate(allc + [supc])
    i0, j0, H, W, _, _ = M.local(every, 1)
    inside = np.zeros((H, W), bool)
    t_r = np.zeros((H, W))
    cos_r = np.ones((H, W))
    E_r = np.zeros((H, W))
    Ef_r = np.zeros((H, W))
    comps = ("self", "D", "L", "S")
    ld = {c: np.zeros((H, W)) for c in comps}
    pos = {}
    for k in members:
        el = M.els[k]
        c_ = M.cells[k]
        lj, li = c_ // M.nx - j0, c_ % M.nx - i0
        pos[k] = (lj, li)
        inside[lj, li] = True
        t_r[lj, li] = np.maximum(t_r[lj, li], M.ct[k] * el.struct_frac)
        cos_r[lj, li] = np.clip(M.cnb[k], 0.2, 1.0)
        E_r[lj, li] = _E_kPa(el.smat, cfg)
        Ef_r[lj, li] = _E_kPa(el.smat, cfg, effective=False)
        own = td.applied[k]
        rec = td.received[k].copy()
        for src, arr in (getattr(td, "_recv_pp", None) or [{}] * M.n)[k].items():
            if src in mem:
                rec -= arr
        rec = np.maximum(rec, 0.0)
        np.add.at(ld["self"], (lj, li), own[:, 0])
        np.add.at(ld["D"], (lj, li), rec[:, 0])
        np.add.at(ld["L"], (lj, li), own[:, 1] + rec[:, 1])
        np.add.at(ld["S"], (lj, li), own[:, 2] + rec[:, 2])
    sup_id = np.full((H, W), -1, np.int64)
    if len(supc):
        sup_id[supc // M.nx - j0, supc % M.nx - i0] = supt
    on_sup = sup_id != -1
    loads = {c: np.where(on_sup, 0.0, ld[c]) for c in comps}
    a_v = ndimage.distance_transform_edt(~on_sup) * M.step
    beta = np.clip(a_v / (2.0 * _eff_depth(np.maximum(t_r, 0.05))), 0.25, 1.0)
    loads.update({"v" + c: loads[c] * beta for c in comps})
    E_ref = float(np.median(E_r[inside])) if inside.any() else 3e7
    res = P.solve(inside, on_sup, t_r * cos_r * np.cbrt(np.where(inside, E_r, E_ref) / E_ref), E_ref, loads, M.step,
                  float(pc.get("fe_m", 0.2)), support_id=sup_id)
    if res is None:
        return {}
    m = len(res.elems)
    elem_of = -np.ones((H, W), np.int64)
    cj, ci = np.nonzero(inside)
    elem_of[cj, ci] = res.cell_elem
    cnt = np.maximum(np.bincount(res.cell_elem, minlength=m), 1)
    cos_e = np.bincount(res.cell_elem, weights=cos_r[cj, ci], minlength=m) / cnt
    dist = res.support_distance()
    Leff = 2.0 * dist / np.maximum(cos_e, 0.2)
    unsupported = len(res.restrained) == 0
    wc = {c: res.w_centre(c) for c in comps}
    # design actions: ultimate combinations (concrete) and service loads (allowable stress), smoothed over ~1 m
    fac = lambda c: {"self": c["G"], "D": c["G"], "L": c["Q"], "S": c["S"]}

    def actions(combos):
        Md, Vd, Rr = np.zeros(m), np.zeros(m), []
        for c in combos:
            f = fac(c)
            Mc = sum(f[x] * res.M[x] for x in comps)
            Qc = sum(f[x] * res.Q["v" + x] for x in comps)
            Md = np.maximum(Md, np.maximum(np.abs(Mc[:, 0]), np.abs(Mc[:, 1])) + np.abs(Mc[:, 2]))
            Vd = np.maximum(Vd, np.hypot(Qc[:, 0], Qc[:, 1]))
            Rr.append(-sum(f[x] * res.R[x] for x in comps))
        return Md, Vd, Rr
    t_e = np.bincount(res.cell_elem, weights=t_r[cj, ci], minlength=m) / cnt
    en = res.elems
    crit = ~(res.free_edge_node[en].any(1) & np.isin(en, res.restrained).any(1)) & (dist >= _eff_depth(t_e))
    ej, ei = res.elem_ij[:, 0], res.elem_ij[:, 1]
    Hc, Wc = int(ej.max()) + 1, int(ei.max()) + 1
    n_ = max(1, int(round(float(pc.get("avg_m", 1.0)) / res.fe_m)))

    def smooth(v, w=None):
        if n_ <= 1:
            return v
        w = np.ones(m) if w is None else w.astype(float)
        a_ = np.zeros((Hc, Wc))
        b_ = np.zeros((Hc, Wc))
        a_[ej, ei] = v * w
        b_[ej, ei] = w
        num = ndimage.uniform_filter(a_, n_, mode="constant")
        den = ndimage.uniform_filter(b_, n_, mode="constant")
        return np.where(w > 0, num[ej, ei] / np.maximum(den[ej, ei], 1e-12), 0.0)
    acts = {}
    for key, combos in (("u", _combos(cfg)), ("s", [{"G": 1.0, "Q": 1.0, "S": 1.0}])):
        Md, Vd, Rr = actions(combos)
        acts[key] = (smooth(Md), smooth(Vd, crit), Rr)
    # punching at column heads (concrete members)
    punch = []
    edges_ = getattr(td, "_edges", None)
    conc = any((M.els[k].smat or "") == "concrete" for k in members)
    cen = (res.elem_ij[:, ::-1] + 0.5) * res.fe_m
    no_v = ~crit
    if conc and len(res.restrained):
        rid = res.restrained_id
        for col in [int(c) for c in np.unique(rid) if c >= 0 and M.els[int(c)].type == "column"]:
            sel = rid == col
            V = max(float(r[sel].sum()) for r in acts["u"][2])
            pj, pi = np.nonzero(sup_id == col)
            if len(pj) == 0 or V <= 0:
                continue
            a_ = (pi.max() - pi.min() + 1) * M.step
            b_ = (pj.max() - pj.min() + 1) * M.step
            cx, cy = (pi.mean() + 0.5) * M.step, (pj.mean() + 0.5) * M.step
            near = np.hypot(cen[:, 0] - cx, cen[:, 1] - cy) < max(a_, b_) / 2 + 0.6
            tt = float(np.median(t_e[near])) if near.any() else float(np.median(t_e))
            dd = float(_eff_depth(np.array(tt)))
            u1 = 2 * (a_ + b_) + 4 * math.pi * dd
            r_eq = u1 / (2 * math.pi)
            ang = np.linspace(0, 2 * math.pi, 72, endpoint=False)
            px = np.floor((cx + r_eq * np.cos(ang)) / M.step).astype(int)
            py = np.floor((cy + r_eq * np.sin(ang)) / M.step).astype(int)
            okp = (px >= 0) & (px < W) & (py >= 0) & (py < H)
            frac = float(np.mean(okp & inside[np.clip(py, 0, H - 1), np.clip(px, 0, W - 1)]))
            frac = max(frac, 0.25)
            beta_p = 1.15 if frac > 0.9 else (1.4 if frac > 0.6 else 1.5)
            v_ed = beta_p * V / (frac * u1 * dd) / 1000.0
            v_rd = float(_vrdc_MPa(np.array(tt), cfg))
            r_ub = _punch_upper_ratio(V, a_, b_, frac, beta_p, dd, tt, v_ed, cfg)
            # the plate model's reaction can exceed what reaches the column at all (reactions split between a column
            # and a touching edge member, a sliver of support beside it): the favourable reading caps it at 1.25 x
            # the takedown's load from these plates into it, factored by 1.5 (above any ULS combination)
            v_td = 1.5 * sum(float(edges_[p].get(col, 0.0)) for p in members) if edges_ is not None else 0.0
            capf = min(1.0, 1.25 * v_td / V) if v_td > 0 else 1.0
            punch.append((v_ed / v_rd, M.els[col].id, V, v_ed, v_rd, r_ub, capf))
            no_v |= np.hypot(cen[:, 0] - cx, cen[:, 1] - cy) < max(a_, b_) / 2 + 2 * dd
    out = {}
    first = True
    for k in members:
        el = M.els[k]
        lj, li = pos[k]
        e = elem_of[lj, li]
        mat = el.smat or "masonry"
        Ee = float(_E_kPa(el.smat, cfg))
        Ef = float(_E_kPa(el.smat, cfg, effective=False))
        util = {}
        for lim in limits:
            ap = lim.get("applies", ["floor", "roof"])
            ap = [ap] if isinstance(ap, str) else ap
            if roles[k] not in ap:
                continue
            case = lim.get("load", "total")
            if case == "live":
                v = wc["L"]
            elif case == "live_snow":
                v = wc["L"] + wc["S"]
            else:
                v = wc["self"] + wc["D"] + wc["L"] + wc["S"]
                if case == "incremental":
                    v = v - wc["self"] * Ee / Ef
            ue = np.maximum(v, 0.0) * float(lim["ratio"]) / np.maximum(Leff, 1e-6)
            util[f"{case} L/{lim['ratio']}"] = np.full(len(e), np.inf) if unsupported else ue[e]
        tk = np.maximum(M.ct[k] * el.struct_frac, 1e-3)
        if mat == "concrete":
            Md, Vd, _ = acts["u"]
            d = _eff_depth(tk)
            mcap = float(st["concrete_k"]) * float(st["concrete_fck_MPa"]) * 1000.0 * d * d
            vcap = _vrdc_MPa(tk, cfg) * 1000.0 * d
            vcap_ub = _v_upper_MPa(tk, cfg) * 1000.0 * d
        else:
            Md, Vd, _ = acts["s"]
            f_b = float(st["allow_bending_MPa"].get(mat, 0.25)) * 1000.0
            f_v = float((st.get("allow_shear_MPa") or {}).get(
                mat, {"timber": 1.0, "steel": 90.0, "masonry": 0.1, "stone": 0.3}.get(mat, 0.1))) * 1000.0
            mcap = f_b * tk * tk / 6.0
            vcap = f_v * tk / 1.5
            vcap_ub = vcap
        mu = Md[e] / np.maximum(mcap, 1e-9)
        mub = mu * _cap_upper_factor(mat, tk, cfg)
        vu = np.where(no_v[e], 0.0, Vd[e] / np.maximum(vcap, 1e-9))
        vub = np.where(no_v[e], 0.0, Vd[e] / np.maximum(vcap_ub, 1e-9))
        if unsupported:
            mu = np.full(len(e), np.inf)
            mub = np.full(len(e), np.inf)
            vu = np.full(len(e), np.inf)
            vub = np.full(len(e), np.inf)
        fin = Leff[np.isfinite(Leff)]
        out[k] = {"util": util, "mutil": mu, "mutil_ub": mub, "vutil": vu, "vutil_ub": vub,
                  "punch": punch if first else [],
                  "span_m": float(fin.max()) if len(fin) else float("inf"),
                  "wmax_mm": float(np.max((wc["self"] + wc["D"] + wc["L"] + wc["S"])[np.unique(e)]) * 1000.0),
                  "group": [M.els[x].id for x in members]}
        first = False
    return out


def _floor_carriers(td: Takedown) -> set:
    """Elements that carry a floor (slab, stair, ramp) directly."""
    M = td.model
    out = set()
    for j in range(M.n):
        if M.els[j].type in ("slab", "stair", "ramp"):
            out.update(int(t) for t in np.unique(td.supports.target[j]) if t >= 0)
    return out


def _span_analysis(td: Takedown, cfg):
    """Rows of the span analysis (deflection, bending, shear per spanning element), cached on td. Also two variants
    for the elements they change: `_spans_fav`, timber elements read with the insulation against their timber as
    solid timber (a rafter or joist zone the layer list cannot express), and `_spans_cert`, under the demand the
    grader knows for certain (_certain_loads) with that favourable reading: the block-gross ratio."""
    if getattr(td, "_spans", None) is not None:
        return td._spans
    M = td.model
    rows, embedded = _span_rows(td, cfg)
    # weights: plan area for slabs, roofs, stairs; carried load / mean floor load for beams
    plate = [r for r in rows if M.els[r["k"]].type != "beam" and len(r["wtot"])]
    wref = (np.sum([r["wtot"].sum() for r in plate]) / max(1, sum(len(r["wtot"]) for r in plate))) if plate else 5.0
    for r in rows:
        if M.els[r["k"]].type == "beam":
            r["area"] = M.cell_area * r["wtot"] / max(wref, 1e-6)
        else:
            r["area"] = np.full(len(r["wtot"]), M.cell_area)
    td._spans = rows
    td._embedded = embedded
    have = {r["k"] for r in rows}
    fav = {k: M.els[k].struct_frac_fav for k in have
           if M.els[k].struct_frac_fav is not None and M.els[k].struct_frac_fav > M.els[k].struct_frac + 1e-9}
    td._spans_fav = _span_variant(td, cfg, set(fav), frac=fav) if fav else {}
    cert = _certain_loads(td)
    changed = set()
    if cert["received"] is not td.received:
        changed = {k for k in have if float(np.abs(cert["received"][k] - td.received[k]).sum()) > 1e-6}
    only = changed | set(fav)
    td._spans_cert = _span_variant(td, cfg, only, frac=fav, certain=cert) if only else {}
    # the favourable readings of the elements failing as drawn (bending or one-way shear)
    win = float(cfg.get("robust_window_m", 1.0))
    failing = set()
    for r in rows:
        if not M.els[r["k"]].smat:
            continue          # no structural material: not verified whatever the reading, it cannot fail for certain
        jj, ii = r["sp"]["jx"][r["susp"]], r["sp"]["ix"][r["susp"]]
        for key in ("mutil", "vutil"):
            u = r.get(key)
            if (u is not None and len(u) and len(u) == len(jj)
                    and _robust(np.asarray(u, float), jj, ii, M.step, win) > 1.0):
                failing.add(r["k"])
    td._reads, td._reads_error = {}, ""
    if failing:
        try:
            td._reads = _favourable_readings(td, cfg, failing)
        except Exception as exc:
            td._reads_error = f"{type(exc).__name__}: {exc}"[:200]
    return rows


def _span_variant(td: Takedown, cfg, only: set, frac=None, certain=None, received=None, fav=False) -> dict:
    """Span rows {k: row} for the elements in `only` (and the plate groups they are in), with element k's structural
    share of its thickness set to frac[k] and, with `certain`, the received loads replaced by the certain ones (or by
    `received` = (received, plate-to-plate received)); `fav`: the favourable section readings (_span_rows)."""
    M = td.model
    saved_frac = {}
    saved = (td.received, getattr(td, "_recv_pp", None))
    try:
        for k, f in (frac or {}).items():
            saved_frac[k] = M.els[k].struct_frac
            M.els[k].struct_frac = float(f)
        if certain is not None:
            td.received, td._recv_pp = certain["received"], certain["recv_pp"]
        if received is not None:
            td.received, td._recv_pp = received
        rows, _ = _span_rows(td, cfg, only, fav=fav)
    finally:
        for k, f in saved_frac.items():
            M.els[k].struct_frac = f
        td.received, td._recv_pp = saved
    return {r["k"]: r for r in rows}


def _frac_favourable(M: _Model, k: int):
    """Favourable structural share of element k's mesh thickness, and what it reads: insulation against timber read as
    solid timber (_element_props), and, where the layers add up to more than the mesh is thick (they cannot all be in
    it), the structural layers filling the mesh up to their own thickness: min(mesh, structural layers) structural."""
    el = M.els[k]
    f, why = el.struct_frac, []
    if el.struct_frac_fav is not None and el.struct_frac_fav > f + 1e-9:
        f = el.struct_frac_fav
        why.append(INSUL_WHY)
    if el.layers_t > 0 and el.struct_t > 0 and len(M.ct[k]):
        ctm = float(np.median(M.ct[k]))
        if ctm > 0 and el.layers_t > ctm + 0.005:
            s_t = el.struct_t + (max(0.0, (el.struct_frac_fav or 0.0) * el.layers_t - el.struct_t)
                                 if el.struct_frac_fav is not None else 0.0)
            f6 = min(1.0, s_t / ctm)
            if f6 > f + 1e-9:
                f = f6
                why.append(f"its layers add up to {el.layers_t:.2f} m in a {ctm:.2f} m mesh: structural depth "
                           f"{min(ctm, s_t):.2f} m (min of the mesh and its structural layers), not "
                           f"{el.struct_frac * ctm:.2f} m")
    return f, why


INSUL_WHY = ("the insulation against its timber read as solid timber (rafters or joists with insulation between, which "
             "the layer list cannot say)")


def _fav_takedown(td: Takedown, cfg) -> Takedown:
    """The takedown under the favourable support reading (for the strength checks' favourable readings): a gap up to
    `build_up_m` to an element under it is closed by build-up the model may leave out (the contact tolerance widened to
    it), material thinner than 2 cm wholly under an underside bears (a steel flange), a column bears on its own
    footing up to `pad_gap_m` under it (a buried pad), and a floor or paving on grade bears on its sub-base within
    `subbase_m` plus the terrain grid's relief (the terrain band of the load path). Anything else bears on the terrain
    within `build_up_m` plus the spread among linear readings of the grid (a stair over a steep but planar slope is
    not propped by the slope's relief). Cached on td."""
    if getattr(td, "_fav_td", None) is not None:
        return td._fav_td
    M = td.model
    band = float(cfg.get("build_up_m", 0.15))
    old = M.cfg
    try:
        M.cfg = dict(old, contact_tol_m=max(float(old["contact_tol_m"]), band))
        S1 = _find_supports(M, ground_band=band, fav=("thin", "subbase", "pad", "linear"))
        side = _side_frames(M, S1)
    finally:
        M.cfg = old
    td1 = _takedown(M, S1, td._sub, cfg)
    td1._side = side
    td._fav_td = td1
    return td1


def _touch_takedown(td: Takedown, cfg, ks: set, groups: dict) -> Takedown:
    """The takedown of td with each element in `ks` framed into what touches it at its own level: its cells within
    side_tol plus one cell of a grounded structural wall, column, beam, slab or roof outside its plate group (heights
    overlapping by 2 cm) bear on that element (a slab edge cast into a wall it abuts, a cantilever tip framed into a
    beam). One read as resting on it carries it instead when its soffit is no more than the contact tolerance above
    k's (or lower) and it bears on something else too (which frames into which is not drawn); one whose soffit is
    higher is a member framed into k's side in the ordinary way. One resting on k alone may instead hang from an
    element resting on it that bears on something else grounded (a steel hanger under a bridge holding a stair
    carriage): it carries k and hangs from that element."""
    M, S = td.model, td.supports
    g = _grounded(M.n, S)
    cell, target = list(S.cell), list(S.target)
    rr = max(1, int(math.ceil(float(M.cfg["side_tol_m"]) / M.step - 1e-9))) + 1
    disk = np.argwhere(_disk(rr)) - rr
    offs = disk[:, 0] * M.nx + disk[:, 1]
    tol_c = float(M.cfg["contact_tol_m"])
    touch, hung = {}, {}
    for k in sorted(ks):
        c = M.cells[k]
        if not len(c):
            continue
        grp = set(int(x) for x in groups.get(k, ())) | {k}
        # the touching (element, own cell) pairs, a chunk of k's cells at a time (all at once, a large plate's cells
        # times the disk offsets times the elements in each column take gigabytes)
        Bl, Z0l, QZ0l, OWNl = [], [], [], []
        step_c = max(1, 200_000 // len(offs))
        for s0 in range(0, len(c), step_c):
            cc = c[s0:s0 + step_c]
            q = (cc[:, None] + offs[None, :]).ravel()
            qz0 = np.repeat(M.cz0[k][s0:s0 + step_c], len(offs))
            qz1 = np.repeat(M.cz1[k][s0:s0 + step_c], len(offs))
            qq, kk = M.pairs(q)
            B = M.IE[kk]
            ov = np.minimum(M.Z1[kk], qz1[qq]) - np.maximum(M.Z0[kk], qz0[qq])
            sel = (np.isin(M.types[B], list(TOUCH_TIP)) & M.structural[B] & ~M.frame[B] & (ov > 0.02)
                   & ~np.isin(B, list(grp)) & g[B])
            Bl.append(B[sel])
            Z0l.append(M.Z0[kk][sel])
            QZ0l.append(qz0[qq][sel])
            OWNl.append(qq[sel] // len(offs) + s0)
        Bs = np.concatenate(Bl) if Bl else np.zeros(0, np.int64)
        Z0s = np.concatenate(Z0l) if Z0l else np.zeros(0)
        QZ0s = np.concatenate(QZ0l) if QZ0l else np.zeros(0)
        OWN = np.concatenate(OWNl) if OWNl else np.zeros(0, np.int64)
        if len(Bs):
            # one resting on k: it may carry k instead when its soffit is within the contact tolerance of k's or
            # lower (which frames into which is not drawn) and it bears on something besides k
            keep = np.ones(len(Bs), bool)
            ub = np.unique(Bs)
            other, hang = {}, {}
            for b in ub:
                b = int(b)
                tg = target[b]
                other[b] = bool(np.any((tg == GROUND) | ((tg >= 0) & (tg != k) & g[np.clip(tg, 0, None)])))
                if not other[b] and np.any(tg == k):
                    # resting on k alone: it may hang from what rests on it and bears elsewhere (a hanger under a
                    # bridge holding a stair carriage)
                    hang[b] = [p for p in range(M.n) if p not in (b, k) and M.structural[p] and np.any(target[p] == b)
                               and np.any((target[p] == GROUND) | ((target[p] >= 0) & ~np.isin(target[p], [b, k])
                                                                   & g[np.clip(target[p], 0, None)]))]
            for n_ in range(len(Bs)):
                b = int(Bs[n_])
                if hang.get(b):
                    continue
                if np.any(target[b] == k) and (Z0s[n_] > QZ0s[n_] + tol_c or not other[b]):
                    keep[n_] = False
            Bs, OWN = Bs[keep], OWN[keep]
            for b in {int(x) for x in Bs} & set(hang):
                for p in hang[b]:
                    # b hangs from p; p no longer rests on b, nor on k, which now hangs from it through b
                    on = target[p] == b
                    cell[b] = np.concatenate([cell[b], cell[p][on]])
                    target[b] = np.concatenate([target[b], np.full(int(on.sum()), p, np.int64)])
                    off = ~on & (target[p] != k)
                    cell[p], target[p] = cell[p][off], target[p][off]
                hung[b] = [M.ids[p] for p in hang[b]]
        if not len(Bs):
            continue
        newc, newt = c[OWN], Bs.astype(np.int64)
        _, first = np.unique(newc, return_index=True)
        newc, newt = newc[first], newt[first]
        cell[k] = np.concatenate([cell[k], newc])
        target[k] = np.concatenate([target[k], newt])
        touch[k] = sorted(M.ids[int(j)] + (" hung from " + "/".join(hung[int(j)][:2]) if int(j) in hung else "")
                          for j in np.unique(newt))
        for j in np.unique(newt):
            j = int(j)
            keep = target[j] != k
            if not keep.all():
                cell[j], target[j] = cell[j][keep], target[j][keep]
    S2 = _Supports(cell, target, S.ground_mask, S.sup_mask)
    td2 = _takedown(M, S2, td._sub, cfg)
    td2._side = getattr(td, "_side", None)
    td2._touch = touch
    return td2


def _ring_sources(td: Takedown) -> set:
    """(j, k): beam j rests on spanning element k only beside it (side contacts outside k's plan) while j also bears
    near both of its own ends on other supports. Two members side by side over the same supports: either may carry
    itself, which carries which is not drawn (the favourable reading for k: it does not carry j)."""
    M, S = td.model, td.supports
    out = set()
    for j in range(M.n):
        if M.types[j] != "beam" or len(S.cell[j]) == 0 or len(M.cells[j]) < 3:
            continue
        tg = S.target[j]
        ks = [int(t) for t in np.unique(tg) if t >= 0 and t != j and M.types[int(t)] in SPAN_TYPES]
        if not ks:
            continue
        u_s = _axis_proj(M, j, S.cell[j])
        _, L = _axis_u(M, j)
        e = max(0.3, 0.15 * L)
        for k in ks:
            on = S.cell[j][tg == k]
            if np.isin(on, M.cells[k]).any():
                continue
            other = tg != k
            if (other & (u_s <= e)).any() and (other & (u_s >= L - M.step - e)).any():
                out.add((j, k))
    return out


def _plate_over_sources(td: Takedown, ks: set, ld_max: float) -> set:
    """(p, k): slab or roof p rests on beam k (one of `ks`) and, wherever it does, also bears on grounded supports
    outside `ks` on both sides of k, no more than ld_max x p's favourable structural depth apart: p may span over k by
    itself, and which carries which is not drawn (a deck on two bearers with a joist between them; the favourable
    reading for k: it does not carry p). p's own check reads its supports as drawn."""
    M, S = td.model, td.supports
    g = _grounded(M.n, S)
    out = set()
    for k in sorted(ks):
        if M.types[k] != "beam" or len(M.cells[k]) < 3:
            continue
        x, y = M.xy(M.cells[k])
        cx, cy = float(x.mean()), float(y.mean())
        _, evec = np.linalg.eigh(np.cov(np.column_stack([x - cx, y - cy]).T))
        a, n_ = evec[:, 1], evec[:, 0]
        vk = (x - cx) * n_[0] + (y - cy) * n_[1]
        lo_k, hi_k = float(vk.min()) - M.step / 2, float(vk.max()) + M.step / 2
        for p in range(M.n):
            if p == k or M.types[p] not in ("slab", "roof") or not M.structural[p] or len(M.ct[p]) == 0:
                continue
            tg, sc = S.target[p], S.cell[p]
            on = tg == k
            if not on.any():
                continue
            tc = np.clip(tg, 0, None)
            oth = (tg == GROUND) | ((tg >= 0) & (tg != k) & ~np.isin(tg, list(ks)) & g[tc] & M.structural[tc])
            if not oth.any():
                continue
            depth = _frac_favourable(M, p)[0] * float(np.median(M.ct[p]))
            if depth <= 0:
                continue
            px, py = M.xy(sc)
            u = np.rint(((px - cx) * a[0] + (py - cy) * a[1]) / M.step).astype(np.int64)
            v = (px - cx) * n_[0] + (py - cy) * n_[1]
            uo, vo = u[oth], v[oth]
            ok = True
            for ub in np.unique(u[on]):
                near = np.abs(uo - ub) <= 1
                left, right = vo[near & (vo < lo_k)], vo[near & (vo > hi_k)]
                if not len(left) or not len(right) or float(right.min() - left.max()) > ld_max * depth:
                    ok = False
                    break
            if ok:
                out.add((p, k))
    return out


def _reroute(td: Takedown, pairs: set):
    """Received loads (full and certain demand) with the support edges in `pairs` removed: what j sent to k goes to
    j's other supports instead."""
    M, S = td.model, td.supports
    S2 = _Supports(list(S.cell), list(S.target), S.ground_mask, S.sup_mask)
    for j, k in pairs:
        keep = S2.target[j] != k
        S2.cell[j], S2.target[j] = S2.cell[j][keep], S2.target[j][keep]
    full = _propagate(M, S2, td._order, td.applied)
    cert = _propagate(M, S2, td._order, td.applied, skip=frozenset(_uncertain_edges(td)))
    return (full["received"], full["recv_pp"]), (cert["received"], cert["recv_pp"])


def _favourable_readings(td: Takedown, cfg, only: set) -> dict:
    """The most favourable credible reading of what the model was not told, for the elements in `only` (those failing
    as drawn): {k: {"full": [(reading, row)], "cert": [(reading, row)], "why": {reading: set of texts}}}. Two support
    readings, as drawn and with the build-up band (_fav_takedown); in both, the favourable structural depth
    (_frac_favourable), the favourable section readings (_span_rows fav) and side-by-side beams carrying themselves
    (_ring_sources); "full" under the whole demand, "cert" under the demand known for certain (_certain_loads)."""
    M = td.model
    frac, fwhy = {}, {}
    for k in range(M.n):
        if M.types[k] in SPAN_TYPES:
            f, w = _frac_favourable(M, k)
            if f > M.els[k].struct_frac + 1e-9:
                frac[k], fwhy[k] = f, w
    reads: dict = {}
    tds = [("as drawn", td)]
    try:
        tds.append(("with the build-up band", _fav_takedown(td, cfg)))
    except Exception as exc:   # the as-drawn reading stands alone; say so
        td._reads_note = f"band reading failed: {type(exc).__name__}: {exc}"[:200]
    for name, tdr in tds:
        _read_one(td, cfg, only, name, tdr, frac, fwhy, reads)
    # still failing in both: framed into what touches it at its own level (the band's supports and those touches)
    win = float(cfg.get("robust_window_m", 1.0))
    still = {k for k in only if k in reads and all(_row_fails(M, rr, win) for _, rr in reads[k]["full"])}
    td._touched = set()
    if still:
        groups = {}
        for gg in _plate_groups(td, cfg, abut=True):
            for k in gg:
                groups[int(k)] = gg
        try:
            tdt = _touch_takedown(tds[-1][1], cfg, still, groups)
        except Exception as exc:
            td._reads_note = f"touch reading failed: {type(exc).__name__}: {exc}"[:200]
        else:
            _read_one(td, cfg, still, "framed into what touches it", tdt, frac, fwhy, reads, base=tds[-1][0])
            td._touched = set(still)
    # plates still failing in a plate with plates of another material: not cast with them (stone or timber beside
    # concrete), each spanning to them as its supports
    still = {k for k in only if k in reads and M.types[k] in PLATE_TYPES
             and all(_row_fails(M, rr, win) for _, rr in reads[k]["full"])}
    if still:
        mixed = {}
        for g in _plate_groups(td, cfg):
            mats = {M.els[int(x)].smat for x in g}
            for k in still & {int(x) for x in g}:
                other = sorted(str(m) for m in mats - {M.els[k].smat} if m)
                if other:
                    mixed[k] = other
        if mixed:
            tdo = tds[-1][1]
            name = "not cast with the plates of another material beside it"
            tdo._split_mat = True
            try:
                _read_one(td, cfg, set(mixed), name, tdo, frac, fwhy, reads, base=tds[-1][0])
            except Exception as exc:
                td._reads_note = f"split reading failed: {type(exc).__name__}: {exc}"[:200]
            else:
                for k, other in mixed.items():
                    if k in reads and name in reads[k]["why"]:
                        reads[k]["why"][name].add(f"the {' and '.join(other)} plates beside it as separate pieces, "
                                                  f"not cast with it")
            finally:
                tdo._split_mat = False
    # beams still failing: not carrying a slab or roof that spans over them to supports on both sides
    still = {k for k in only if k in reads and M.types[k] == "beam"
             and all(_row_fails(M, rr, win) for _, rr in reads[k]["full"])}
    if still:
        try:
            tdo = tds[-1][1]
            over = _plate_over_sources(tdo, still, float(cfg.get("plate_over_ld", 30.0)))
        except Exception as exc:
            td._reads_note = f"plate-over reading failed: {type(exc).__name__}: {exc}"[:200]
        else:
            ks = {k for _, k in over}
            if ks:
                _read_one(td, cfg, ks, "with the plate over it spanning to its other supports", tdo, frac, fwhy,
                          reads, base=tds[-1][0], over=over)
    return reads


def _row_fails(M: _Model, r: dict, win: float) -> bool:
    """Whether a stored reading row r (_reading_row) fails in bending or one-way shear (robust utilisation over 1)."""
    return any(r["rob"].get(key, 0.0) > 1.0 for key in ("mutil", "vutil"))


READ_KEYS = ("mutil", "vutil", "mutil_ub", "vutil_ub")


def _reading_row(M: _Model, r: dict, win: float, full: bool) -> dict:
    """What later steps read from a favourable reading's span row: the robust value of each strength utilisation
    ("rob") and the punching list; `full` keeps the whole row too (the as-drawn reading, which _touch_reason reads).
    The whole rows hold several per-cell arrays each: kept for every reading of every failing element they exhaust
    the memory on a large plate."""
    jj, ii = r["sp"]["jx"][r["susp"]], r["sp"]["ix"][r["susp"]]
    rob = {}
    for key in READ_KEYS:
        u = r.get(key)
        if u is not None and len(u) and len(u) == len(jj):
            rob[key] = _robust(np.asarray(u, float), jj, ii, M.step, win)
    if full:
        return dict(r, rob=rob)
    return {"k": r["k"], "rob": rob, "punch": r.get("punch")}


def _read_one(td: Takedown, cfg, only: set, name: str, tdr: Takedown, frac: dict, fwhy: dict, reads: dict,
              base: str = "", over: set | None = None) -> None:
    """One favourable reading (support takedown tdr) of the elements in `only`, added to `reads`; `over`: (p, k)
    plates spanning over beams (_plate_over_sources) that the beams do not carry in this reading."""
    M = td.model
    tdr._why = {}
    pairs = _ring_sources(tdr) | set(over or ())
    if pairs:
        full, cert = _reroute(tdr, pairs)
        for j, k in pairs:
            tdr._why.setdefault(k, set()).add(
                f"not carrying {M.ids[j]}, which spans over it to the supports on both sides" if (j, k) in (over or ())
                else f"not carrying {M.ids[j]} beside it (it bears near both its own ends)")
    else:
        c = _certain_loads(tdr)
        full, cert = (tdr.received, getattr(tdr, "_recv_pp", None)), (c["received"], c["recv_pp"])
    win = float(cfg.get("robust_window_m", 1.0))
    for key, ld in (("full", full), ("cert", cert)):
        rr = _span_variant(tdr, cfg, only, frac=frac, received=ld, fav=True)
        for k, r in rr.items():
            if k in only:
                row = _reading_row(M, r, win, full=(key == "full" and name == "as drawn"))
                reads.setdefault(k, {"full": [], "cert": [], "why": {}})[key].append((name, row))
        del rr
    for k in only:
        if k in reads:
            w = set(tdr._why.get(k, set())) | set(fwhy.get(k, []))
            if name != "as drawn" and (base or name) != "as drawn":
                w.add(f"supports within the {float(cfg.get('build_up_m', 0.15)):g} m build-up band")
            tch = (getattr(tdr, "_touch", None) or {}).get(k)
            if tch:
                w.add("framed into what touches it at its own level (" + ", ".join(tch[:3])
                      + (", ..." if len(tch) > 3 else "") + ")")
            reads[k]["why"][name] = w


def _chain_treads(td: Takedown) -> set:
    """Stair elements in a stair drawn as treads resting on each other: a tread that bears on another stair element or
    that another stair element bears on (side connections excluded)."""
    M, S = td.model, td.supports
    side = getattr(td, "_side", None) or {}
    idx = {eid: k for k, eid in enumerate(M.ids)}
    sidep = {(int(k), idx[h]) for k, (_, hs) in side.items() for h in hs if h in idx}
    out = set()
    for k in range(M.n):
        if M.types[k] != "stair":
            continue
        for t in np.unique(S.target[k]):
            t = int(t)
            if t >= 0 and t != k and M.types[t] == "stair" and (k, t) not in sidep:
                out.update((k, t))
    return out


def _clear_span_cells(td: Takedown, k: int, sp: dict, susp, cfg):
    """For a tread in a stacked stair: the suspended cells that span clear between supports (a span, not a
    cantilever, in the directions found) with nothing under them: no element top and no terrain within `build_up_m`
    below its underside (the fill or bedding under a stair on grade is not drawn)."""
    M = td.model
    kx, ky = sp["dx"]["kind"][susp], sp["dy"]["kind"][susp]
    span = ((kx == 2) | (ky == 2)) & (kx != 3) & (ky != 3)
    jx, ix = sp["jx"][susp], sp["ix"][susp]
    cells = (jx + sp["j0"]) * M.nx + (ix + sp["i0"])
    idx = np.clip(np.searchsorted(M.cells[k], cells), 0, len(M.cells[k]) - 1)
    z0 = M.cz0[k][idx]
    band = float(cfg.get("build_up_m", 0.15))
    q, kk = M.pairs(cells)
    B = M.IE[kk]
    near = (B != k) & (M.Z1[kk] <= z0[q] + 0.02) & (M.Z1[kk] >= z0[q] - band)
    under = np.zeros(len(cells), bool)
    under[q[near]] = True
    x, y = M.xy(cells)
    gap = np.nan_to_num(z0 - M.ground_top(x, y), nan=np.inf)
    return span & ~under & (gap > band)


def _span_rows(td: Takedown, cfg, only=None, fav=False):
    """(rows, embedded beam ids) of the span analysis for every spanning element, or for those in `only` and the
    plate groups they belong to. `fav`: the favourable section readings (abutting plates of one material as one plate,
    beam slices supported across, T-beams and plates spanning along beams: _beam_extras); what applied goes in
    td._why."""
    M = td.model
    limits = cfg["deflection"]["limits"]
    rows = []
    carriers = _floor_carriers(td)
    chain = _chain_treads(td)
    plate_res = {}
    why = getattr(td, "_why", None)
    if why is None:
        why = td._why = {}
    rest_on = _rest_on(td.supports, M.n) if fav else {}
    if (cfg.get("plate", {}) or {}).get("enabled", True):
        base_groups = {frozenset(g) for g in _plate_groups(td, cfg)} if fav else set()
        for g in _plate_groups(td, cfg, abut=fav):
            if only is not None and not (set(int(x) for x in g) & only):
                continue
            roles = {k: ("roof" if M.els[k].type == "roof" else "floor") for k in g}
            plate_res.update(_plate_group_rows(td, cfg, g, roles, limits))
            if fav and frozenset(g) not in base_groups:
                for k in g:
                    why.setdefault(k, set()).add("one plate with the slabs and roofs abutting it")
    embedded = []
    for k in range(M.n):
        el = M.els[k]
        if el.type not in SPAN_TYPES or len(M.cells[k]) == 0 or M.frame[k]:
            continue
        if only is not None and k not in only and k not in plate_res:
            continue
        if el.type == "beam" and _embedded_share(M, k) >= 0.5:
            embedded.append(el.id)   # a joist or lintel drawn inside a slab, roof or wall: part of it, not alone
            continue
        sp = _element_spans(td, k, cfg, slice_sup=fav)
        role = "roof" if el.type == "roof" else ("floor" if el.type != "beam" or k in carriers else "roof")
        susp = ~(sp["dx"]["kind"] == 1) & ~(sp["dy"]["kind"] == 1)
        clear = _clear_span_cells(td, k, sp, susp, cfg) if k in chain else None
        if k in plate_res:
            pr = plate_res[k]
            if not np.all(np.diff(M.cells[k]) > 0):
                raise ValueError("element cells are not sorted")
            util = {key: u[susp] for key, u in pr["util"].items()}
            okc = np.ones(int(susp.sum()), bool)
            for u in util.values():
                okc &= u <= 1.0
            rows.append({"k": k, "role": role, "ok": okc, "util": util, "mutil": pr["mutil"][susp],
                         "mutil_ub": pr["mutil_ub"][susp], "vutil": pr["vutil"][susp],
                         "vutil_ub": pr["vutil_ub"][susp], "punch": pr["punch"],
                         "sp": sp, "susp": susp,
                         "wtot": sum(sp["comps"][c] for c in ("self", "D", "L", "S"))[susp], "method": "plate",
                         "span_m": pr["span_m"], "wmax_mm": pr["wmax_mm"], "group": pr["group"]})
            continue
        if not susp.any():
            rows.append({"k": k, "role": role, "area": np.zeros(0), "ok": np.zeros(0, bool), "util": {},
                         "mutil": np.zeros(0), "mutil_ub": np.zeros(0), "sp": sp, "susp": susp, "wtot": np.zeros(0)})
            continue
        util = {}
        okc = np.ones(int(susp.sum()), bool)
        for lim in limits:
            ap = lim.get("applies", ["floor", "roof"])
            ap = [ap] if isinstance(ap, str) else ap
            if role not in ap:
                continue
            delta, Lg, _ = _combine(sp, el, cfg, lim.get("load", "total"))
            with np.errstate(invalid="ignore"):
                u = delta[susp] * float(lim["ratio"]) / np.maximum(Lg[susp], 1e-6)
            u = np.where(np.isfinite(Lg[susp]) & np.isfinite(delta[susp]), u, np.inf)
            util[f"{lim.get('load', 'total')} L/{lim['ratio']}"] = u
            okc &= u <= 1.0
        if el.type == "beam":
            _, Mc = _moment_util(sp, el, cfg, want_moment=True)
            ex = _beam_extras(td, k, cfg, rest_on, why) if fav else None
            mu, mub = _beam_section_util(M, k, Mc, el, cfg, ex)
            mu, mub = mu[susp], mub[susp]
        else:
            mu, tg = _moment_util(sp, el, cfg, want_moment="depth")
            mub = (mu * _cap_upper_factor(el.smat or "masonry", tg, cfg))[susp]
            mu = mu[susp]
        wtot = sum(sp["comps"][c] for c in ("self", "D", "L", "S"))[susp]
        rows.append({"k": k, "role": role, "ok": okc, "util": util, "mutil": mu, "mutil_ub": mub, "sp": sp,
                     "susp": susp, "wtot": wtot, "clear": clear})
    return rows, embedded


def _embedded_share(M: _Model, k: int, tol: float = 0.01) -> float:
    """Share of element k's cells where a structural slab, roof or wall encloses its whole height: a beam drawn inside
    another element (a joist in a slab's depth, a lintel in a wall) acts with it and is not analysed alone."""
    cells = M.cells[k]
    if len(cells) == 0:
        return 0.0
    q, kk = M.pairs(cells)
    B = M.IE[kk]
    ok = ((B != k) & np.isin(M.types[B], ["slab", "roof", "wall"]) & M.structural[B]
          & (M.Z0[kk] <= M.cz0[k][q] + tol) & (M.Z1[kk] >= M.cz1[k][q] - tol))
    inside = np.zeros(len(cells), bool)
    inside[q[ok]] = True
    return float(inside.mean())


MIN_GOVERN_CELLS = 20   # an element with fewer suspended cells (0.05 m2 at 0.05 m) is a sliver: it cannot govern


def _robust(u, jj, ii, step: float, win_m: float = 1.0) -> float:
    """Element-level utilisation that one raster cell, a corner singularity or a sliver cannot drive: the larger of
    the value reached or exceeded over 10% of the element's cells and the largest value reached throughout a window
    of `win_m` x `win_m` (at least half of its cells, or half the element, inside the element)."""
    from scipy import ndimage

    u = np.asarray(u, float)
    n = len(u)
    if n == 0:
        return 0.0
    srt = np.sort(u)
    p90 = float(srt[n - max(1, int(math.ceil(0.1 * n)))])
    h = max(1, int(round(win_m / step / 2.0)))
    w = 2 * h + 1
    j0, i0 = jj - jj.min(), ii - ii.min()
    R = np.full((int(j0.max()) + 1, int(i0.max()) + 1), np.inf)
    R[j0, i0] = u
    mk = np.zeros(R.shape)
    mk[j0, i0] = 1.0
    wmin = ndimage.minimum_filter(R, size=w, mode="constant", cval=np.inf)
    cnt = ndimage.uniform_filter(mk, size=w, mode="constant") * w * w
    ok = (mk > 0) & (cnt >= 0.5 * min(w * w, n) - 1e-6)
    wv = float(wmin[ok].max()) if ok.any() else -np.inf
    return max(p90, wv)


TOUCH_TIP = ("beam", "column", "wall", "slab", "roof")
TOUCH_SPAN = ("beam", "column", "wall")


def _touch_reason(td: Takedown, k: int, r: dict, group=()) -> str:
    """Why element k's failure depends on a support direction the drawing does not settle, or "": where it fails
    (cells over 1 in row r), the free end of a cantilever touches another wall, column, beam, slab or roof at its own
    level (heights overlapping by 2 cm; the end may be framed into it), or the middle half of a span is crossed or
    touched at its own level by a wall, column or beam that it does not rest on and that does not simply rest on it
    (no bearing either way, or one reaching lower than k read as resting on it: which carries which is not drawn)."""
    M, S = td.model, td.supports
    sp, susp = r["sp"], r["susp"]
    u = np.asarray(r.get("mutil", []), float)
    if not len(u) or len(u) != int(susp.sum()):
        return ""
    fail = np.zeros(len(susp), bool)
    fail[np.nonzero(susp)[0][u > 1.0]] = True
    if not fail.any():
        return ""
    inside, support = sp["inside"], sp["support"]
    i0, j0 = sp["i0"], sp["j0"]
    jx, ix = sp["jx"], sp["ix"]
    pos = {int(c): n for n, c in enumerate(M.cells[k])}
    rr = max(1, int(math.ceil(float(M.cfg["side_tol_m"]) / M.step - 1e-9))) + 1
    disk = np.argwhere(_disk(rr)) - rr
    grp = set(int(g) for g in group) | {k}
    rest_on_k = {j for j in range(M.n) if np.any(S.target[j] == k)}
    k_on = {int(t) for t in np.unique(S.target[k]) if t >= 0}

    def hits(cj, ci, kinds, span):
        """cells (local rows, cols) of k -> first touching element id."""
        if not len(cj):
            return ""
        gc = (cj + j0) * M.nx + (ci + i0)
        zi = np.array([pos.get(int(c), -1) for c in gc])
        ok = zi >= 0
        gc, z0k, z1k = gc[ok], M.cz0[k][zi[ok]], M.cz1[k][zi[ok]]
        q = (gc[:, None] + (disk[:, 0] * M.nx + disk[:, 1])[None, :]).ravel()
        qz0, qz1 = np.repeat(z0k, len(disk)), np.repeat(z1k, len(disk))
        qq, kk = M.pairs(q)
        B = M.IE[kk]
        ov = np.minimum(M.Z1[kk], qz1[qq]) - np.maximum(M.Z0[kk], qz0[qq])
        sel = (np.isin(M.types[B], list(kinds)) & M.structural[B] & ~M.frame[B] & (ov > 0.02)
               & ~np.isin(B, list(grp)))
        for b, z0b, zq in zip(B[sel], M.Z0[kk][sel], qz0[qq][sel]):
            b = int(b)
            if span:
                if b in k_on:
                    continue          # k rests on it: a support
                if b in rest_on_k and z0b >= zq - 0.02:
                    continue          # it rests on k in the ordinary way
            return M.ids[b]
        return ""

    for d, T in ((sp["dx"], False), (sp["dy"], True)):
        kind = d["kind"]
        ins, sup = (inside.T, support.T) if T else (inside, support)
        _, _, el_, er_, _ = _scan(ins, sup)
        rows_, cols_ = (ix, jx) if T else (jx, ix)
        cant = fail & (kind == 3)
        if cant.any():
            hasL = d["_lsup"][cant] >= 0
            rc, cc = rows_[cant], cols_[cant]
            tip = np.where(hasL, er_[rc, cc], el_[rc, cc])
            key = np.unique(rc * 100000 + tip)
            tr, tc = key // 100000, key % 100000
            cj, ci = (tc, tr) if T else (tr, tc)
            h = hits(cj, ci, TOUCH_TIP, False)
            if h:
                return f"its free end touches {h} at its own level (the end may be framed into it)"
        spn = fail & (kind == 2)
        if spn.any():
            L_, R_ = d["_lsup"][spn], d["_rsup"][spn]
            p_ = cols_[spn]
            xi = np.minimum(p_ - L_, R_ - p_) / np.maximum(R_ - L_, 1)
            mid = xi >= 0.25
            if mid.any():
                h = hits(jx[spn][mid], ix[spn][mid], TOUCH_SPAN, True)
                if h:
                    return (f"{h} crosses its span at its own level with no bearing either way (which carries which is "
                            f"not drawn)")
    return ""


def _span_outcome(name, items, tol, what, extra_nv=()):
    """items: dicts {u: robust utilisation as drawn, id, mat: structural material or None, g: grounded, n: cells,
    mx: cell max, fav: robust utilisation in the most favourable credible reading of what the model was not told
    (_favourable_readings; insulation against timber read as solid timber included), why: that reading, cert: the
    same under the demand known for certain, blk: that against the largest capacity the design code allows, nv: why
    it cannot be measured or decided, or ""}.
    Returns (outcome ratio, block-gross ratio, passed, outcome, note) for a member check. An element fails for certain
    when it is grounded, has a structural material and a finite value above 1 + tol in its favourable reading (and as
    drawn): the check FAILs and its block-gross ratio is the largest `blk` of those elements, reported as the lower end
    of its measurement band (/ (1 + tol)). Failing as drawn but not in the favourable reading: not verified (the
    failure depends on the reading). Within tol of 1: not verified. An element that cannot be measured or decided (no
    structural material, no span found, treads of a stacked stair with no clear span, a support direction the drawing
    does not settle) and would govern: not verified, unless another element fails for certain."""
    # an element with no load path fails the load path check; its supports here are partial, so it cannot govern
    gov = [it for it in items if it["mat"] and it["g"] and it["n"] >= MIN_GOVERN_CELLS and math.isfinite(it["u"])
           and not it["nv"]]

    def eff(it):
        return min(it["u"], it["fav"]) if math.isfinite(it["fav"]) else it["u"]
    ratio = max([eff(it) for it in gov] + [0.0])
    sure = [it for it in gov if eff(it) > tol]
    rblock = max([it.get("blk", it["cert"]) for it in sure if math.isfinite(it.get("blk", it["cert"]))] + [0.0]) / tol
    depend = [it for it in gov if it["u"] > tol and eff(it) <= tol]
    undet = [it for it in items if it["n"] >= MIN_GOVERN_CELLS and it["g"] and it["u"] > 1.0 and
             (not it["mat"] or not math.isfinite(it["u"]) or it["nv"])]
    if sure:
        return ratio, rblock, False, "", ""
    if ratio > 1.0:
        return ratio, None, None, "NOT_VERIFIED", (f"not verified: worst robust {what} {ratio:.3f} is within the "
                                                   f"{tol - 1:.0%} tolerance of 1.0 (span length to one raster step). ")
    if depend:
        parts = [f"{it['id']} {it['u']:.2f} as drawn, {it['fav']:.2f} with {it.get('why') or 'the favourable reading'}"
                 for it in depend[:4]]
        return ratio, None, None, "NOT_VERIFIED", ("not verified: the failure depends on a reading of what the model "
                                                   "was not told: " + "; ".join(parts) + ". ")
    if undet or extra_nv:
        parts = [f"{it['id']} ({it['nv'] or (_no_smat(it.get('raw')) if not it['mat'] else 'no span found between its supports')})"
                 for it in undet[:4]] + list(extra_nv)
        return ratio, None, None, "NOT_VERIFIED", ("not verified: would govern but cannot be checked: "
                                                   + "; ".join(parts) + ". ")
    return ratio, rblock, True, "", ""


def _check_spans(td: Takedown, sub, site, cfg) -> list:
    """Deflection, bending and shear of everything that spans. Each element's robust utilisation (exceeded over 10% of
    it or throughout a 1 m window) governs `passed` and `ratio`; the score is the share of the spanning area that
    meets the limit (as drawn). Bending and shear fail only where the most favourable credible reading of what the
    model was not told fails too (_favourable_readings); otherwise not verified."""
    M = td.model
    rows = _span_analysis(td, cfg)
    src = cfg["deflection"].get("source", "regulations A")
    tol = 1.0 + float(cfg.get("util_tolerance", 0.02))
    win = float(cfg.get("robust_window_m", 1.0))
    g = td._grounded
    tot = sum(float(r["area"].sum()) for r in rows)
    out = []
    method = ("plate finite elements (MITC4, 0.2 m) for slabs and roofs, beam strips for beams and stairs"
              if any(r.get("method") == "plate" for r in rows) else "beam strips")
    names = ("Deflection of floors and roofs", "Bending strength of floors and roofs",
             "Shear and punching of floors and roofs")
    if tot <= 0:
        for nm, w in zip(names, (2.0, 1.0, 1.0)):
            out.append(Check(nm, GROUP, 1.0, "no floor or roof spans: every part bears directly on something", w,
                             source=src, passed=True, ratio=0.0))
        out.append(_check_backspan(td, rows, cfg))
        return out

    fav_rows = getattr(td, "_spans_fav", None) or {}
    cert_rows = getattr(td, "_spans_cert", None) or {}
    reads = getattr(td, "_reads", None) or {}
    rerr = getattr(td, "_reads_error", "") or ""
    touched = getattr(td, "_touched", None) or set()   # framed into what touches it: already a reading
    stack = "tread of a stacked stair with no clear span measured: fill or bedding under it is not drawn"
    groups = {}
    for gg in _plate_groups(td, cfg, abut=True):
        for k in gg:
            groups[int(k)] = gg

    def uvec(r, key):
        if r is None:
            return None
        if key == "defl":
            if not r["util"]:
                return None
            return np.max(np.vstack([np.asarray(v, float) for v in r["util"].values()]), axis=0)
        if key not in r or not len(r[key]):
            return None
        return np.asarray(r[key], float)

    def rob(r, u, mask):
        jj, ii = r["sp"]["jx"][r["susp"]], r["sp"]["ix"][r["susp"]]
        if mask is not None:
            u, jj, ii = u[mask], jj[mask], ii[mask]
        return _robust(u, jj, ii, M.step, win) if len(u) else 0.0

    def read_vals(k, which, key):
        """[(robust value, reading name, row)] of element k's favourable readings."""
        return [(rr["rob"][key], nm, rr) for nm, rr in (reads.get(k) or {}).get(which, []) if key in rr["rob"]]

    def stats(key, blk_key=None, touch=False, readings=True):
        items = []
        for r in rows:
            k = r["k"]
            el = M.els[k]
            u = uvec(r, key)
            if u is None or not len(u):
                continue
            uf, uc = uvec(fav_rows.get(k), key), uvec(cert_rows.get(k), key)
            clear = r.get("clear")
            parts = [(None, "")] if clear is None else [(clear, ""), (~clear, stack)]
            for mask, nv in parts:
                n_ = len(u) if mask is None else int(mask.sum())
                if n_ == 0:
                    continue
                rb = rob(r, u, mask)
                rf = rob(r, uf, mask) if uf is not None and len(uf) == len(u) else rb
                rc = rob(r, uc, mask) if uc is not None and len(uc) == len(u) else rf
                why = INSUL_WHY if rf < rb - 1e-9 else ""
                src_ = cert_rows.get(k) or fav_rows.get(k) or r
                ub = uvec(src_, blk_key) if blk_key else None
                blk = min(rc, rob(r, ub, mask)) if ub is not None and len(ub) == len(u) else rc
                if mask is None and k in reads and readings:
                    fv = read_vals(k, "full", key)
                    if fv:
                        best = min(fv, key=lambda t: t[0])
                        if best[0] < rf - 1e-9:
                            rf = best[0]
                            ws = sorted((reads[k].get("why") or {}).get(best[1], set()))
                            why = "; ".join(ws) if ws else f"the favourable reading ({best[1]})"
                    cv = read_vals(k, "cert", key)
                    if cv:
                        rc = min([rc] + [t[0] for t in cv])
                        blk = min(blk, rc)
                        if blk_key:
                            bv = read_vals(k, "cert", blk_key)
                            if bv:
                                blk = min([blk] + [t[0] for t in bv])
                elif mask is None and rb > 1.0 and rerr and not nv and readings:
                    nv = f"its favourable reading could not be computed ({rerr})"
                mx = float(np.max(u if mask is None else u[mask]))
                it_ = {"u": rb, "id": el.id, "mat": el.smat, "g": bool(g[k]), "n": n_, "mx": mx, "fav": rf,
                       "cert": rc, "blk": blk, "nv": nv, "raw": el.material, "why": why}
                if (touch and not nv and mask is None and el.smat and bool(g[k])
                        and min(rb, rf) > tol and k in reads and k not in touched):
                    r0 = next((rr for nm, rr in reads[k]["full"] if nm == "as drawn"), None)
                    reason = _touch_reason(td, k, r0 if r0 is not None else r, groups.get(k, ()))
                    if reason:
                        it_["nv"] = reason
                items.append(it_)
        items.sort(key=lambda t: -t["u"] if math.isfinite(t["u"]) else -1e18)
        return items

    def listing(items, n=5):
        out_ = []
        for it in items[:n]:
            u = it["u"]
            t_ = f"{it['id']} ({it['mat'] or 'no structural material'}) {_util_text(u)}"
            if math.isfinite(it["mx"]) and it["mx"] > u + 0.05:
                t_ += f", cell max {it['mx']:.2f}"
            if math.isfinite(it["fav"]) and it["fav"] < u - 0.005:
                t_ += f", {it['fav']:.2f} with {it.get('why') or 'the favourable reading'}"
            if math.isfinite(it["cert"]) and it["cert"] < min(u, it["fav"]) - 0.005:
                t_ += f", {it['cert']:.2f} under the demand known for certain"
            if "blk" in it and math.isfinite(it["blk"]) and it["blk"] < min(u, it["fav"], it["cert"]) - 0.005:
                t_ += f", {it['blk']:.2f} against the largest resistance the code allows for the section"
            if it["nv"]:
                t_ += f" [not verified: {it['nv']}]"
            if it["n"] < MIN_GOVERN_CELLS:
                t_ += " [sliver: cannot govern]"
            if not it["g"]:
                t_ += " [no load path: cannot govern]"
            out_.append(t_)
        return "; ".join(out_)

    def rtxt(rb):
        return "not used (no element fails for certain)" if rb is None else f"{rb:.2f}"

    band_txt = (f"; the gross-failure ratio is the lower end of its {tol - 1:.0%} measurement band (span length to one "
                f"raster step)")
    certain_txt = ("; in the most favourable credible reading of what the model was not told (supports within the "
                   "build-up band, T-beams, plates spanning along the beams under them, abutting plates continuous, "
                   "beam slices supported across, structural depth up to the mesh, side-by-side beams carrying "
                   "themselves, plates of different materials not cast together), under the demand the grader knows "
                   "for certain (self-weight, area loads, what rests on "
                   "it; not what reaches it through side connections or treads resting on treads) {} (the ratio for "
                   "gross failure" + band_txt + ")")

    code_ = {"EC2": "EN 1992-1-1", "ACI318-19": "ACI 318-19", "ACI318-14": "ACI 318-14 / SNI 2847:2019"}[
        _concrete_code(cfg)]
    bend_txt = certain_txt.replace(" {} (the ratio", (
        " and against the largest resistance the design code allows for the section as drawn (its reinforcement and "
        "grade are not drawn: concrete doubly reinforced with 4% steel, " + code_ + "; timber and steel at the highest "
        "common structural grade) {} (the ratio"))
    shear_txt = certain_txt.replace(" {} (the ratio", (
        " and, for concrete, against the largest resistance " + code_ + " allows for the section as drawn (its "
        "reinforcement is not drawn: shear links up to the strut-crushing limit where at least 0.2 m thick, 2% tension "
        "steel without links where thinner, shear reinforcement at column heads) {} (the ratio"))

    # deflection (score)
    it = stats("defl", readings=False)       # the favourable readings are for strength (block-gross) only
    okA = sum(float(r["area"][r["ok"]].sum()) for r in rows)
    lims = "; ".join(f"{li.get('applies')} {li.get('load')} L/{li['ratio']}" for li in cfg["deflection"]["limits"])
    ratio, _rb, ok, oc, note = _span_outcome(names[0], it, tol, "deflection utilisation")
    d = (note + f"{method}. Worst robust utilisation {ratio:.2f} (pass at 1.0; exceeded over 10% of an element or "
         f"throughout a {win:g} m window). {okA / tot:.1%} of {tot:.0f} m2 of spanning floor and roof within the limits "
         f"({lims}; cantilever span = {cfg['deflection'].get('cantilever_span_factor', 2)} x length). Worst: "
         + listing(it))
    out.append(Check(names[0], GROUP, okA / tot, d, 2.0, value=ratio, source=src, passed=ok, severity="code",
                     outcome=oc, ratio=ratio))
    # bending (block-gross)
    it = stats("mutil", "mutil_ub", touch=True)
    td._bend_items = [{k_: (round(v, 3) if isinstance(v, float) and math.isfinite(v) else v) for k_, v in x.items()}
                      for x in it[:40]]
    okM = sum(float(r["area"][r["mutil"] <= 1.0].sum()) for r in rows)
    umax = max([x["u"] for x in it if x["mat"] and x["g"] and x["n"] >= MIN_GOVERN_CELLS and math.isfinite(x["u"])]
               + [0.0])
    ratio, rblock, ok, oc, note = _span_outcome(names[1], it, tol, "bending utilisation")
    d = (note + f"{method}. Worst robust utilisation as drawn {umax:.2f}; {ratio:.2f} in the most favourable credible "
         f"reading" + bend_txt.format(rtxt(rblock)) + ". Concrete: design moment (Wood-Armer) under "
         f"{_combo_text(cfg)} against 0.15 fck b d2, fck {cfg['strength']['concrete_fck_MPa']} MPa; other materials "
         f"against allowable stress under service loads; beams by whole cross-sections (their own second moment). "
         f"{okM / tot:.1%} of the spanning area within capacity as drawn. Worst: " + listing(it))
    emb = getattr(td, "_embedded", None) or []
    if emb:
        d += f". Beams inside a slab, roof or wall (part of it, not checked alone): {_fmt_ids(emb, 4)}"
    out.append(Check(names[1], GROUP, okM / tot, d, 1.0, value=ratio, source="regulations A", passed=ok,
                     severity="life-safety", outcome=oc, ratio=rblock))
    # shear and punching (block-gross)
    prow = [r for r in rows if "vutil" in r]
    if prow:
        pa = sum(float(r["area"].sum()) for r in prow)
        okV = sum(float(r["area"][r["vutil"] <= 1.0].sum()) for r in prow)
        punch = sorted((p for r in prow for p in r["punch"]), reverse=True)
        npass = sum(p[0] <= 1.0 for p in punch)
        it = stats("vutil", "vutil_ub")
        kmax = float(cfg["strength"].get("punching_kmax", 1.5))
        pc_, pcb_ = {}, {}
        for r in cert_rows.values():
            for p in r.get("punch") or []:
                pc_[p[1]] = max(pc_.get(p[1], 0.0), float(p[0]))
                pcb_[p[1]] = max(pcb_.get(p[1], 0.0), float(p[5]))
        # favourable readings of the punching: the reaction capped by the takedown (p[6]) and the readings' plates
        pf_, pfb_, pfw_ = {}, {}, {}
        for p in punch:
            pf_[p[1]] = min(pf_.get(p[1], np.inf), float(p[0]) * float(p[6]))
            pfb_[p[1]] = min(pfb_.get(p[1], np.inf), float(p[5]) * float(p[6]))
            if p[6] < 1.0 - 1e-9:
                pfw_[p[1]] = (f"its reaction capped at 1.25 x the load the takedown brings into it "
                              f"({float(p[2]) * float(p[6]):.0f} kN)")
        for rk in reads.values():
            for which, store in (("full", pf_), ("cert", pfb_)):
                for nm, rr in rk.get(which, []):
                    for p in rr.get("punch") or []:
                        if p[1] in pf_:
                            v = float(p[0] if which == "full" else p[5]) * float(p[6] if len(p) > 6 else 1.0)
                            if v < store[p[1]] - 1e-9:
                                store[p[1]] = v
                                if which == "full":
                                    pfw_[p[1]] = f"in the reading {nm}"
        pitems = [{"u": float(p[0]), "id": p[1], "mat": "concrete", "g": True, "n": MIN_GOVERN_CELLS,
                   "mx": float(p[0]), "fav": min(float(p[0]), pf_.get(p[1], float(p[0]))),
                   "cert": min(float(p[0]), pc_.get(p[1], float(p[0]))),
                   "blk": min(float(p[5]), pcb_.get(p[1], float(p[5])), pfb_.get(p[1], float(p[5]))), "nv": "",
                   "why": pfw_.get(p[1], "")} for p in punch]
        allit = sorted(it + pitems, key=lambda t: -t["u"] if math.isfinite(t["u"]) else -1e18)
        ratio, rblock, ok, oc, note = _span_outcome(names[2], allit, tol, "shear utilisation")
        oneway = max([x["u"] for x in it if x["mat"] and x["n"] >= MIN_GOVERN_CELLS and math.isfinite(x["u"])]
                     + [0.0])
        pmax = max([p[0] for p in punch] or [0.0])
        score = (okV / pa) * ((npass + 1) / (len(punch) + 1)) if pa > 0 else 1.0
        d = (note + f"Worst robust utilisation {ratio:.2f}" + shear_txt.format(rtxt(rblock)) + ". "
             f"One-way shear of slabs without shear reinforcement (EN 1992-1-1 6.2.2, rho 0.5%) under "
             f"{_combo_text(cfg)}: {okV / max(pa, 1e-9):.1%} of the plate area within capacity, worst robust "
             + listing(it, 3)
             + (f". Punching at {len(punch)} column heads (EN 1992-1-1 6.4, control perimeter at 2d): "
                f"{npass} pass; worst " + "; ".join(f"{c}: V {V:.0f} kN, v {v:.2f} MPa vs {vr:.2f}, {ub:.2f} of the "
                                                     f"largest resistance with shear reinforcement"
                                                     for _, c, V, v, vr, ub, *_ in punch[:3])
                if punch else ". No column heads under slabs."))
        # punching beyond what shear reinforcement can reach (k_max 1.5) or one-way shear failure needs a thicker
        # slab, a drop panel or a beam; punching between 1 and k_max needs shear reinforcement the drawings show
        sev = "life-safety" if (oneway > tol or pmax > kmax) else "code"
        d += f". Punching up to {kmax:g} x v_Rd,c can be met with shear reinforcement (a condition); beyond it fails."
        out.append(Check(names[2], GROUP, score, d, 1.0, value=ratio, source="regulations A", passed=ok,
                         severity=sev, outcome=oc, ratio=rblock))
    out.append(_check_backspan(td, rows, cfg))
    return out


def _free_tip(td: Takedown, r, usex, cant):
    """For each cantilever cell: is the edge past its tip free? Not free when a wall, column, beam, slab, roof,
    footing, stair, ramp or site item of another element occupies the cell beyond the tip at the element's height
    (the far edge is framed into something the bearing search did not count as a support)."""
    M = td.model
    sp = r["sp"]
    k = r["k"]
    inside, support = sp["inside"], sp["support"]
    jx, ix = sp["jx"][cant], sp["ix"][cant]
    i0, j0 = sp["i0"], sp["j0"]
    res = np.ones(len(jx), bool)
    zlo, zhi = float(np.min(M.cz0[k])), float(np.max(M.cz1[k]))
    for d, use, T in ((sp["dx"], usex[cant], False), (sp["dy"], ~usex[cant], True)):
        if not use.any():
            continue
        ins, sup = (inside.T, support.T) if T else (inside, support)
        _, _, el_, er_, _ = _scan(ins, sup)
        rr, cc = (ix, jx) if T else (jx, ix)
        hasL = d["_lsup"][cant] >= 0
        tip = np.where(hasL, er_[rr, cc] + 1, el_[rr, cc] - 1)
        gj, gi = (tip + j0, rr + i0) if T else (rr + j0, tip + i0)
        okc = (gi >= 0) & (gi < M.nx) & (gj >= 0) & (gj < M.ny)
        cells = np.where(okc, gj * M.nx + gi, 0)
        q, kk = M.pairs(cells)
        B = M.IE[kk]
        occ = ((B != k) & np.isin(M.types[B], list(SIDE_HOSTS | {"site"})) & (M.Z0[kk] <= zhi + 0.1)
               & (M.Z1[kk] >= zlo - 0.1) & okc[q])
        blocked = np.zeros(len(cells), bool)
        blocked[q[occ]] = True
        res[use] = ~blocked[use]
    return res


def _check_backspan(td: Takedown, rows, cfg) -> Check:
    need = cfg.get("cantilever_backspan")
    name = "Cantilevers backed by the floor behind them"
    if not need:
        return _na(name, "no backspan rule in this task's regulations", "regulations B")
    need = float(need)
    M = td.model
    step = M.step
    area, good, worst = 0.0, 0.0, []
    fail_a, band_a = 0.0, 0.0
    for r in rows:
        el = M.els[r["k"]]
        if el.type != "slab" or r.get("role") == "roof":   # the rule is about floors
            continue
        sp = r["sp"]
        dx, dy = sp["dx"], sp["dy"]
        cant = ((dx["kind"] == 3) | (dy["kind"] == 3)) & (dx["kind"] != 2) & (dy["kind"] != 2) & \
               (dx["kind"] != 1) & (dy["kind"] != 1)
        if not cant.any():
            continue
        usex = (dx["kind"] == 3) & ((dy["kind"] != 3) | (dx["L"] <= dy["L"]))
        free = _free_tip(td, r, usex, cant)
        cant = cant.copy()
        cant[np.nonzero(cant)[0][~free]] = False
        if not cant.any():
            continue
        c = np.where(usex, dx["L"], dy["L"])[cant]
        b = np.where(usex, dx["back"], dy["back"])[cant]
        b = _extend_backspan(td, r, usex, cant, b, c, need)
        s = np.clip((b / np.maximum(c, 1e-6) - need / 2) / (need / 2), 0.0, 1.0)
        area += len(c) * M.cell_area
        good += float(s.sum()) * M.cell_area
        short = b < need * c
        hard = b + step < need * np.maximum(c - step, 0.0)     # short by more than one raster step on each length
        fail_a += float(np.count_nonzero(hard)) * M.cell_area
        band_a += float(np.count_nonzero(short & ~hard)) * M.cell_area
        i = int(np.argmax(c))
        worst.append((float(b[i] / max(c[i], 1e-6)), el.id, float(c[i]), float(b[i])))
    if area <= 0:
        return Check(name, GROUP, 1.0, "no cantilevered floors with a free edge", 1.0, source="regulations B",
                     passed=True)
    worst.sort()
    min_a = 0.25
    d = (f"{good / area:.1%} of {area:.1f} m2 of cantilevered floor (free edge past the tip) is backed by at least "
         f"{need:g} x its length of the same floor; short by more than one raster step over {fail_a:.2f} m2 "
         f"(fails from {min_a:g} m2). Lowest: "
         + "; ".join(f"{i}: {c:.2f} m out, {b:.2f} m back" for _, i, c, b in worst[:4]))
    if fail_a >= min_a:
        return Check(name, GROUP, good / area, d, 1.0, value=good / area, source="regulations B", passed=False)
    if fail_a + band_a >= min_a:
        return Check(name, GROUP, good / area, "not verified: the shortfall is within one raster step of the "
                     "rule. " + d, 1.0, value=good / area, source="regulations B", passed=None,
                     outcome="NOT_VERIFIED")
    return Check(name, GROUP, good / area, d, 1.0, value=good / area, source="regulations B", passed=True)


def _extend_backspan(td: Takedown, r, usex, cant, b, c, need):
    """Where the element itself is too short behind the support, count adjoining floor at the same level."""
    short = b < need * c
    if not short.any():
        return b
    M = td.model
    sp = r["sp"]
    k = r["k"]
    ztop = float(np.median(M.cz1[k]))
    margin = int(min(12.0, need * float(np.max(c[short])) + 1.0) / M.step) + 2
    i0, j0, H, W = sp["i0"] - margin, sp["j0"] - margin, sp["H"] + 2 * margin, sp["W"] + 2 * margin
    I, J = np.meshgrid(np.arange(max(i0, 0), min(i0 + W, M.nx)), np.arange(max(j0, 0), min(j0 + H, M.ny)))
    cells = (J * M.nx + I).ravel().astype(np.int64)
    q, kk = M.pairs(cells)
    ok = np.isin(M.types[M.IE[kk]], ["slab"]) & (np.abs(M.Z1[kk] - ztop) <= 0.15)   # floors at the same level
    plate = np.zeros((H, W), bool)
    cc = cells[q[ok]]
    plate[cc // M.nx - j0, cc % M.nx - i0] = True
    plate[sp["j0"] - j0 + np.nonzero(sp["inside"] | sp["support"])[0],
          sp["i0"] - i0 + np.nonzero(sp["inside"] | sp["support"])[1]] = True
    jx, ix = sp["jx"][cant], sp["ix"][cant]
    out = b.copy()
    for d, use in ((sp["dx"], usex[cant]), (sp["dy"], ~usex[cant])):
        sel = short & use
        if not sel.any():
            continue
        Ls, Rs = d["_lsup"][cant][sel], d["_rsup"][cant][sel]
        hasL = Ls >= 0
        if d is sp["dx"]:
            row = jx[sel] + sp["j0"] - j0
            pos = np.where(hasL, Ls, Rs) + sp["i0"] - i0
            line = plate[row]
        else:
            row = ix[sel] + sp["i0"] - i0
            pos = np.where(hasL, Ls, Rs) + sp["j0"] - j0
            line = plate.T[row]
        res = np.zeros(len(row))
        for n_ in range(len(row)):
            ln = line[n_]
            p = int(np.clip(pos[n_], 0, len(ln) - 1))
            if hasL[n_]:
                seg = ln[:p + 1][::-1]
            else:
                seg = ln[p:]
            stop = np.argmin(seg) if not seg.all() else len(seg)
            res[n_] = (stop - 0.5) * M.step
        out[np.nonzero(sel)[0]] = np.maximum(out[np.nonzero(sel)[0]], res)
    return out


# ---------------------------------------------------------------- 3b compression
def _check_compression(td: Takedown, sub, site, cfg) -> list:
    """Columns and walls in compression (crushing, and Euler buckling of columns) and, separately and for
    information, wall slenderness."""
    M = td.model
    cc = cfg["compression"]
    tol = 1.0 + float(cfg.get("util_tolerance", 0.02))
    name = "Columns and walls in compression"
    tot, good, rows, undet = 0.0, 0.0, [], []
    storey = float(cc.get("storey_height_m", 3.5))
    ftf = [_num(lv.get("floor_to_floor"), 0.0) for lv in sub.levels.values()]
    if any(v > 0 for v in ftf):
        storey = max(v for v in ftf if v > 0)
    n_cw = 0
    slender = []
    info = {}
    Nc_all = _certain_loads(td)["carried"]
    for k in range(M.n):
        el = M.els[k]
        if el.type not in ("column", "wall") or M.frame[k] or not len(M.cells[k]):
            continue
        n_cw += 1
        N = float(td.elements[el.id]["carried_kN"])
        if N <= 0:
            continue
        iv = M.ivals(k)
        z0e, z1e, ce = M.Z0[iv], M.Z1[iv], M.IC[iv]
        lo, hi = float(z0e.min()), float(z1e.max())
        h = hi - lo
        if h <= 0.05:
            continue
        # raster section areas corrected by the element's exact underside area over its raster footprint
        scale = 1.0
        if el.solid and M.base_area[k] > 0:
            scale = float(np.clip(M.base_area[k] / (len(M.cells[k]) * M.cell_area), 0.5, 2.0))
        zs = np.linspace(lo + 0.1 * h, hi - 0.1 * h, 7)
        areas = [float(np.count_nonzero((z0e <= z) & (z1e >= z))) * M.cell_area * scale for z in zs]
        A = min(a for a in areas if a > 0) if any(a > 0 for a in areas) else 0.0
        if A <= 0:
            continue
        sigma = N / A / 1000.0  # MPa
        mat = el.smat
        allow = float(cc["allow_MPa"].get(mat or "masonry", 1.5))
        allow_up = max(allow, float((cc.get("allow_upper_MPa") or {}).get(mat or "masonry", allow)))
        u = sigma / allow
        u_up = sigma / allow_up
        zm = (lo + hi) / 2
        cm = ce[(z0e <= zm) & (z1e >= zm)]
        if el.type == "column" and len(cm) >= 1:
            x, y = M.xy(cm)
            pts = np.column_stack([x, y])
            cov = np.cov(pts.T) if len(pts) > 2 else np.eye(2) * M.step ** 2 / 12
            lam = float(np.linalg.eigvalsh(cov).min()) + M.step ** 2 / 12.0
            I = lam * len(cm) * M.cell_area * scale
            Ncr = math.pi ** 2 * _E_kPa(mat, cfg) * I / max(min(h, 2 * storey), 0.1) ** 2
            u = max(u, float(cc["buckling_fs"]) * N / Ncr)
            u_up = max(u_up, N / Ncr)
        if mat is None:
            if u > 1.0:
                undet.append((u, el.id))
            continue
        s = ramp_score(u, 1.0, 2.0)
        tot += N
        good += s * N
        # both crushing and buckling are linear in the axial load: the same utilisation under the certain demand
        rows.append((u, el.id, sigma, mat, u * min(1.0, max(0.0, float(Nc_all[k])) / N)))
        info[el.id] = {"k": k, "N": N, "A": A, "u": u, "u_up": u_up, "allow": allow, "lo": lo, "hi": hi,
                       "cert": min(1.0, max(0.0, float(Nc_all[k])) / N)}
        if el.type == "wall":
            slender.append((k, N, h))
    sl = _check_wall_slenderness(td, cfg, slender, storey)
    if tot <= 0:
        why = ("no columns or walls in the model" if n_cw == 0 else
               "no loaded columns or walls with a structural material" + (
                   f" ({_fmt_ids([i for _, i in undet], 4)} carry load but have none)" if undet else ""))
        c = Check(name, GROUP, 1.0, f"not verified: {why}; the load cannot be traced through them", 1.0,
                  source="regulations A", passed=None, outcome="NOT_VERIFIED")
        return [c, sl]
    rows.sort(reverse=True)
    ratio = rows[0][0]
    fav = _compression_favourable(td, info, {i for u, i, *_ in rows if u > tol})
    sure = [i for u, i, *_ in rows if u > tol and fav[i][0] > tol]
    rblock = max([fav[i][1] for i in sure] + [0.0]) / tol
    d = (f"Worst utilisation {ratio:.2f} (pass at 1.0)"
         + (f"; for gross failure {rblock:.2f}: under the demand the grader knows for certain (not what reaches them "
            f"through side connections or treads resting on treads), in the most favourable credible reading of how "
            f"the load shares (each member above spreading its load evenly over its length; pieces of one pier at "
            f"the same level together; a wall under a beam that rests on columns on both sides of it as infill), "
            f"against the largest allowable stress the design codes give for the "
            f"material (its grade is not drawn) and the Euler load itself, as the lower end of its {tol - 1:.0%} "
            f"measurement band" if sure else "")
         + f". {good / tot:.1%} of the load in columns and walls is within "
         f"crushing (allowable stress per material) and Euler buckling (FS {cc['buckling_fs']:g}) limits. Highest: "
         + "; ".join(f"{i} ({m}) {s:.2f} MPa, utilisation {u:.2f}" + (f" ({uc:.2f} certain)" if uc < u - 0.005 else "")
                     + (f", {fav[i][0]:.2f} {fav[i][2]}" if i in fav and fav[i][0] < u - 0.005 else "")
                     for u, i, s, m, uc in rows[:4]))
    if undet:
        d += f". Without a structural material (not checked): {_fmt_ids([i for _, i in undet], 4)}"
    if sure:
        c = Check(name, GROUP, good / tot, d, 1.0, value=ratio, source="regulations A", passed=False,
                  severity="life-safety", ratio=rblock)
    elif ratio > tol:
        why = [f"{i} {u:.2f} as drawn, {fav[i][0]:.2f} {fav[i][2]}" for u, i, *_ in rows if u > tol][:4]
        c = Check(name, GROUP, good / tot, "not verified: the failure depends on a reading of what the model was "
                  "not told: " + "; ".join(why) + ". " + d, 1.0, value=ratio, source="regulations A", passed=None,
                  outcome="NOT_VERIFIED")
    elif ratio > 1.0:
        c = Check(name, GROUP, good / tot, f"not verified: worst utilisation {ratio:.3f} is within the "
                  f"{tol - 1:.0%} tolerance of 1.0. " + d, 1.0, value=ratio, source="regulations A", passed=None,
                  outcome="NOT_VERIFIED", ratio=ratio)
    elif undet:
        c = Check(name, GROUP, good / tot, f"not verified: {_fmt_ids([i for _, i in undet], 4)} carry load without a "
                  f"structural material and would govern. " + d, 1.0, value=ratio, source="regulations A",
                  passed=None, outcome="NOT_VERIFIED", ratio=ratio)
    else:
        c = Check(name, GROUP, good / tot, d, 1.0, value=ratio, source="regulations A", passed=True,
                  severity="life-safety", ratio=ratio)
    return [c, sl]


def _compression_favourable(td: Takedown, info: dict, failing: set) -> dict:
    """{id: (favourable utilisation, block utilisation, text)} for the columns and walls failing as drawn. How the
    load shares between supports is not drawn (the takedown routes each cell to its nearest support cell, so a load
    arriving near one end of a lintel goes wholly to the pier there). Two readings: each member resting on it spreads
    the load it sends down evenly over its own cells (its supports then share it by the cells nearest to each), and
    pieces of one pier (walls of the same material touching at the same level, bottoms and tops within 0.1 m) take
    their load together. The favourable value is the smallest; the block value is that under the certain demand
    against the largest allowable stress (and the Euler load itself)."""
    from scipy.spatial import cKDTree

    M, S = td.model, td.supports
    edges = getattr(td, "_edges", None) or [dict() for _ in range(M.n)]
    out = {}
    for i in failing:
        f = info[i]
        out[i] = (f["u"], f["u_up"] * f["cert"], "as drawn")
    if not failing:
        return out
    kf = {info[i]["k"]: i for i in failing}
    # even spread over each member above
    share = {k: float(np.asarray(td.applied[k]).sum()) for k in kf}
    loaders = {}
    for j in range(M.n):
        for t in edges[j]:
            if t in kf:
                loaders.setdefault(j, set()).add(t)
    for j, ts in loaders.items():
        sc, st = S.cell[j], S.target[j]
        if not len(sc) or not len(M.cells[j]):
            continue
        T = float(sum(v for t, v in edges[j].items()))
        sx, sy = M.xy(sc)
        cx, cy = M.xy(M.cells[j])
        _, nn = cKDTree(np.column_stack([sx, sy])).query(np.column_stack([cx, cy]))
        tg = st[nn]
        for t in ts:
            share[t] += T * float(np.mean(tg == t))
    for k, i in kf.items():
        f = info[i]
        r = min(1.0, share[k] / max(f["N"], 1e-9))
        if f["u"] * r < out[i][0] - 1e-9:
            out[i] = (f["u"] * r, min(out[i][1], f["u_up"] * f["cert"] * r),
                      "with each member above spreading its load evenly")
    # pieces of one pier
    walls = {i: f for i, f in info.items() if M.types[f["k"]] == "wall"}
    for i in failing:
        f = info[i]
        if i not in walls:
            continue
        k = f["k"]
        grp, todo = {i}, [i]
        while todo:
            a = todo.pop()
            ka = info[a]["k"]
            ring = np.unique((M.cells[ka][:, None] + np.array([-M.nx - 1, -M.nx, -M.nx + 1, -1, 1, M.nx - 1, M.nx,
                                                              M.nx + 1])[None, :]).ravel())
            for b, fb in walls.items():
                if b in grp or M.els[fb["k"]].smat != M.els[k].smat:
                    continue
                if abs(fb["lo"] - f["lo"]) > 0.1 or abs(fb["hi"] - f["hi"]) > 0.1:
                    continue
                if np.isin(M.cells[fb["k"]], ring).any():
                    grp.add(b)
                    todo.append(b)
        if len(grp) < 2:
            continue
        Ng, Ag = sum(info[b]["N"] for b in grp), sum(info[b]["A"] for b in grp)
        r = (Ng / Ag) / (f["N"] / f["A"])
        if r < 1.0 and f["u"] * r < out[i][0] - 1e-9:
            out[i] = (f["u"] * r, min(out[i][1], f["u_up"] * f["cert"] * r),
                      "with " + ", ".join(sorted(grp - {i})[:3]) + " as pieces of one pier")
    # infill of a frame: a beam over the wall resting on columns on both sides of it carries its load to them
    bounds = {eid: sub_el.mesh.bounds for eid, sub_el in td._sub.elements.items()
              if eid in td.elements and getattr(sub_el, "mesh", None) is not None and len(sub_el.mesh.faces)}
    memo: dict = {}
    for i in failing:
        f = info[i]
        if M.types[f["k"]] != "wall" or i not in bounds:
            continue
        n_inf = _infill_load(td, i, bounds, memo)
        if n_inf is None:
            continue
        r = min(1.0, n_inf / max(f["N"], 1e-9))
        nf, nb = f["u"] * r, f["u_up"] * min(f["cert"], r)
        if nf < out[i][0] - 1e-9 or nb < out[i][1] - 1e-9:
            beams = ", ".join(sorted(_frame_beams_over(td, i, bounds))[:3])
            out[i] = (min(out[i][0], nf), min(out[i][1], nb),
                      f"as infill under {beams}, which rests on columns on both sides of it" if nf < out[i][0] - 1e-9
                      else out[i][2])
    return out


def _frame_beams_over(td: Takedown, i: str, bounds: dict) -> list:
    """Beams over wall i (plans overlapping, the wall's top within the beam's depth or at its soffit) that rest on
    columns on both sides of it along their length: a frame beam, with the wall as its infill."""
    E, bi, out = td.elements, bounds[i], []
    for b, f in E.items():
        bb = bounds.get(b)
        if f["type"] != "beam" or bb is None:
            continue
        if (bb[0, 0] > bi[1, 0] + 0.02 or bb[1, 0] < bi[0, 0] - 0.02 or bb[0, 1] > bi[1, 1] + 0.02
                or bb[1, 1] < bi[0, 1] - 0.02 or not bb[0, 2] - 0.05 <= bi[1, 2] <= bb[1, 2] + 0.05):
            continue
        ax = 0 if bb[1, 0] - bb[0, 0] >= bb[1, 1] - bb[0, 1] else 1
        cs = [(bounds[c][0, ax] + bounds[c][1, ax]) / 2 for c in f["supports"]
              if c in E and E[c]["type"] == "column" and c in bounds]
        if any(v <= bi[0, ax] for v in cs) and any(v >= bi[1, ax] for v in cs):
            out.append(b)
    return out


def _infill_load(td: Takedown, i: str, bounds: dict, memo: dict, depth: int = 0):
    """The load (kN) wall i carries read as infill under the frame beams over it (None when there are none): its own
    load and what rests on it, less what those beams carry to their columns: the beams' own shares, the shares of
    members that also rest on one of them, and, for a wall resting on it that is infill too, the load that wall sheds."""
    if i in memo:
        return memo[i]
    memo[i] = None   # a cycle reads as no frame
    fb = set(_frame_beams_over(td, i, bounds))
    if not fb:
        return None
    E = td.elements
    n = float(sum(E[i]["applied_kN"]))
    for j, f in E.items():
        s = float(f["supports"].get(i, 0.0))
        if s <= 0 or j in fb or fb & set(f["supports"]):
            continue
        if f["type"] == "wall" and j in bounds and depth < 3:
            nj = _infill_load(td, j, bounds, memo, depth + 1)
            if nj is not None and f["carried_kN"] > 0:
                s *= min(1.0, nj / f["carried_kN"])
        n += s
    memo[i] = n
    return n


def _check_wall_slenderness(td: Takedown, cfg, walls, storey) -> Check:
    """Load-bearing masonry and stone walls: storey height / thickness <= the limit (EN 1996-1-1 5.5.1.4).
    Thickness from the mesh (2 x volume / area of its vertical faces) times the structural share of its layers.
    Informative: the limit is a masonry rule the documents do not state."""
    M = td.model
    cc = cfg["compression"]
    lim = float(cc.get("wall_slenderness_max", 27.0))
    name = "Wall slenderness"
    tot, good, rows, skipped = 0.0, 0.0, [], []
    for k, N, h in walls:
        el = M.els[k]
        if el.smat not in ("masonry", "stone"):
            skipped.append(el.id)
            continue
        t = M.t_mesh[k] * el.struct_frac if M.t_mesh[k] > 0 else 0.0
        if t <= 0:
            continue
        u = (min(h, storey) / t) / lim
        tot += N
        good += ramp_score(u, 1.0, 2.0) * N
        rows.append((u, el.id, t))
    if tot <= 0:
        return Check(name, GROUP, 1.0, "not applicable: no load-bearing masonry or stone walls"
                     + (f" ({len(skipped)} concrete, timber or steel walls: the masonry limit does not apply)"
                        if skipped else ""), 0.0, source="regulations A")
    rows.sort(reverse=True)
    u = rows[0][0]
    d = (f"storey height / thickness of load-bearing masonry and stone walls against {lim:g} (EN 1996-1-1 5.5.1.4; "
         f"thickness from the mesh): worst {u * lim:.1f} ({u:.2f} of the limit). Highest: "
         + "; ".join(f"{i} t {t:.3f} m, {uu * lim:.1f}" for uu, i, t in rows[:4]))
    return Check(name, GROUP, good / tot, d, 0.0, value=u, source="regulations A", passed=bool(u <= 1.0),
                 severity="code")


# ---------------------------------------------------------------- 4 foundations
def _bearing_favourable(td: Takedown, site, cfg, failing: dict, cert: dict):
    """For the footings failing as drawn ({id: foundation row}): (fav {id: (ratio, certain ratio, text)}, nv {id: why
    not measured or decided}, notes). The favourable reading is the band takedown (_fav_takedown: supports within the
    build-up band, a column on its own footing up to `pad_gap_m` under it), the ratio the smaller of the two. Not
    decided: a footing drawn as an open mesh (its contact is the raster's trace of a sheet, not an area), or one
    touching a floor or paving that bears on the ground itself (cast together, the slab may share the load; the share
    is not drawn)."""
    M, S = td.model, td.supports
    fav = {i: (f["ratio"], cert.get(i, f["ratio"]), "as drawn") for i, f in failing.items()}
    nv, notes = {}, []
    if not failing:
        return fav, nv, notes
    try:
        tdb = _fav_takedown(td, cfg)
        if not getattr(tdb, "_found_done", False):
            _foundations(tdb, site, cfg)
            tdb._found_done = True
        Fb = tdb.foundations
        gb = _certain_loads(tdb)["ground"]
    except Exception as exc:
        Fb, gb = {}, None
        notes.append(f"favourable reading failed ({type(exc).__name__})")
    tol_c = float(M.cfg["contact_tol_m"])
    rr = max(1, int(math.ceil(float(M.cfg["side_tol_m"]) / M.step - 1e-9))) + 1
    disk = np.argwhere(_disk(rr)) - rr
    offs = disk[:, 0] * M.nx + disk[:, 1]
    ground_slab = {j for j in range(M.n) if M.types[j] in ("slab", "site") and len(S.ground_mask[j])
                   and bool(np.any(S.ground_mask[j]))}
    for i, f in failing.items():
        k = f["k"]
        fb = Fb.get(i)
        if Fb and (fb is None or fb.get("load_kN", 0.0) <= 1e-6):
            fav[i] = (0.0, 0.0, "bearing on another element within the build-up band or on its own footing under it")
        elif fb is not None and fb.get("ratio") is not None:
            cb = fb["ratio"]
            if gb is not None:
                cb *= min(1.0, max(0.0, float(gb[k])) / max(fb["load_kN"], 1e-9))
            if fb["ratio"] < fav[i][0] - 1e-9:
                fav[i] = (fb["ratio"], min(fav[i][1], cb), "with supports within the build-up band or on its own "
                          "footing under it")
            else:
                fav[i] = (fav[i][0], min(fav[i][1], cb), fav[i][2])
        if not M.els[k].solid:
            nv[i] = "drawn as an open mesh: its contact is the raster's trace of a sheet, not a measured area"
            continue
        c = M.cells[k]
        if not len(c) or not ground_slab:
            continue
        q = (c[:, None] + offs[None, :]).ravel()
        qz0, qz1 = np.repeat(M.cz0[k], len(offs)), np.repeat(M.cz1[k], len(offs))
        qq, kk = M.pairs(q)
        B = M.IE[kk]
        hit = (np.isin(B, list(ground_slab)) & (B != k) & (M.Z0[kk] <= qz1[qq] + tol_c)
               & (M.Z1[kk] >= qz0[qq] - tol_c))
        if hit.any():
            j = int(B[hit][0])
            nv[i] = (f"touches {M.ids[j]}, a floor bearing on the ground: cast together, the slab may share its load "
                     f"(the share is not drawn)")
    for i, w in nv.items():
        notes.append(f"{i} not decided: {w}")
    return fav, nv, notes


def _check_bearing(td: Takedown, sub, site, cfg) -> Check:
    """Each footing's load over its contact area against the allowable pressure of what it bears on (capacity-
    weighted over its 0.25 m blocks). A footing in a surface layer with no allowable pressure (topsoil, fill) is
    taken on the layer below, which the site report has it bear on once that layer is removed; footing depth is
    checked separately."""
    name = "Bearing pressure on the ground"
    F = td.foundations
    fc = cfg["foundations"]
    tol = 1.0 + float(cfg.get("util_tolerance", 0.02))
    zero_at = float(fc.get("overload_zero_at", 2.0))
    scored = {i: f for i, f in F.items() if _is_footing(f)}
    skipped = [i for i in F if i not in scored]
    if not scored:
        if not F:
            return Check(name, GROUP, 0.0, "not verified: nothing bears on the ground", 2.0, source="site",
                         passed=None, outcome="NOT_VERIFIED")
        return Check(name, GROUP, 1.0, "no footings: only floors, paving, stairs or fittings carrying themselves bear "
                     "on the ground: " + _fmt_ids(skipped), 2.0, source="site", passed=True, ratio=0.0)
    # a contact of under 4 raster cells, or smaller than the post's own section, is a raster artifact (a post whose
    # base just misses the terrain at most cells): its pressure is not measured
    min_cells = int(fc.get("min_contact_cells", 4))
    tiny = {i for i, f in scored.items() if f.get("n_contact", min_cells) < min_cells
            or (f.get("section_m2") and f["base_area_m2"] < 0.95 * f["section_m2"])}
    known = {i: f for i, f in scored.items() if f.get("ratio") is not None and f["unknown_kN"] <= 0.10 * f["load_kN"]
             and i not in tiny}
    unknown = [i for i in scored if i not in known and i not in tiny]
    tiny_bad = sorted(((f["ratio"], i) for i, f in scored.items() if i in tiny and f.get("ratio") is not None
                       and f["ratio"] > 1.0), reverse=True)
    tot = sum(f["load_kN"] for f in known.values())
    sc = (sum(ramp_score(f["ratio"], 1.0, zero_at) * f["load_kN"] for f in known.values()) / tot) if tot > 0 else 1.0
    rows = sorted(known.items(), key=lambda kv: -kv[1]["ratio"])
    gc = _certain_loads(td)["ground"]
    cert = {i: f["ratio"] * min(1.0, max(0.0, float(gc[f["k"]])) / max(f["load_kN"], 1e-9)) for i, f in known.items()}
    # the most favourable credible reading of what the model was not told, for the footings failing as drawn
    fav, fnv, fnote = _bearing_favourable(td, site, cfg, {i: f for i, f in known.items() if f["ratio"] > tol}, cert)
    show = [i for i, _ in rows[:5]]
    if cert and max(cert, key=cert.get) not in show:
        show = show[:4] + [max(cert, key=cert.get)]
    parts = []
    for i in show:
        f = known[i]
        parts.append(f"{i}: {f['mean_kPa']:.0f} kPa mean on {f['base_area_m2']:.2f} m2 (peak {f['peak_kPa']:.0f} "
                     f"spread) on {f['layer']}, ratio {f['ratio']:.2f}"
                     + (f" ({cert[i]:.2f} under the load known for certain)" if cert[i] < f["ratio"] - 0.005 else ""))
    ratio = rows[0][1]["ratio"] if rows else 0.0
    sure = [i for i, f in known.items() if f["ratio"] > tol and fav[i][0] > tol and i not in fnv]
    rblock = max([fav[i][1] for i in sure] + [0.0]) / tol
    d = (f"worst footing mean pressure / allowable {ratio:.2f}; "
         + (f"for gross failure {rblock:.2f}: under the load known for certain (not what reaches it through side "
            f"connections or treads resting on treads), in the most favourable credible reading (supports within the "
            f"build-up band, a column on its own footing up to {float(td.model.cfg.get('pad_gap_m', 0.5)):g} m under "
            f"it), as the lower end of its {tol - 1:.0%} measurement band; " if sure else "")
         + f"load-weighted {sc:.1%} of {tot:.0f} kN on footings "
         f"within the allowable (linear to 0 at {zero_at:g}x). " + "; ".join(parts))
    if fnote:
        d += ". " + "; ".join(fnote[:4])
    if tiny:
        d += (". Contact a raster artifact (under " + str(min_cells) + " cells or smaller than the post's section; not "
              "measured): " + ", ".join(f"{i} ({F[i]['base_area_m2']:.3f} m2"
                                        + (f" under a {F[i]['section_m2']:.3f} m2 post" if F[i].get("section_m2") else "")
                                        + (f", ratio {F[i]['ratio']:.2f} as measured" if F[i].get("ratio") else "") + ")"
                                        for i in sorted(tiny, key=lambda i: -(F[i].get("ratio") or 0))[:4]))
    if any(f.get("replaced") for f in known.values()):
        d += (". Footings in topsoil or fill taken on the layer below (the site report has that layer removed under "
              "foundations)")
    if unknown:
        d += f". No allowable pressure given where these bear (not checked): {_fmt_ids(unknown, 4)}"
    if skipped:
        d += f". Not footings (floors, paving, stairs, fittings carrying themselves): {_fmt_ids(skipped, 4)}"
    if sure:
        return Check(name, GROUP, sc, d, 2.0, value=ratio, source="site", passed=False, ratio=rblock)
    if ratio > tol:
        why = [f"{i} {known[i]['ratio']:.2f} as drawn, " + (fnv[i] if i in fnv else f"{fav[i][0]:.2f} {fav[i][2]}")
               for i, _ in rows if known[i]["ratio"] > tol][:4]
        return Check(name, GROUP, sc, "not verified: the failure depends on a reading of what the model was not "
                     "told: " + "; ".join(why) + ". " + d, 2.0, value=ratio, source="site", passed=None,
                     outcome="NOT_VERIFIED")
    if ratio > 1.0:
        return Check(name, GROUP, sc, f"not verified: worst ratio {ratio:.3f} is within {tol - 1:.0%} of 1.0. " + d,
                     2.0, value=ratio, source="site", passed=None, outcome="NOT_VERIFIED", ratio=ratio)
    if tiny_bad:
        return Check(name, GROUP, sc, f"not verified: the contact under {_fmt_ids([i for _, i in tiny_bad], 4)} is a "
                     f"raster artifact and would govern. " + d, 2.0, value=ratio, source="site", passed=None,
                     outcome="NOT_VERIFIED", ratio=ratio)
    if unknown and sum(scored[i]["load_kN"] for i in unknown) > 0.10 * sum(f["load_kN"] for f in scored.values()):
        return Check(name, GROUP, sc, "not verified: the site gives no allowable pressure where "
                     f"{_fmt_ids(unknown, 4)} bear. " + d, 2.0, value=ratio, source="site", passed=None,
                     outcome="NOT_VERIFIED", ratio=ratio)
    return Check(name, GROUP, sc, d, 2.0, value=ratio, source="site", passed=True, ratio=ratio)


def _check_depth(td: Takedown, sub, site, cfg) -> Check:
    name = "Footing depth"
    F = {i: f for i, f in td.foundations.items() if _is_footing(f)}
    dtol = float(cfg.get("depth_tol_m", 0.05))
    if not F:
        if not td.foundations:
            return Check(name, GROUP, 0.0, "not verified: nothing bears on the ground", 1.0,
                         source="regulations A", passed=None, outcome="NOT_VERIFIED")
        return Check(name, GROUP, 1.0, "no footings bear on the ground (only floors, paving and fittings carrying "
                     "themselves)", 1.0, source="regulations A", passed=True)
    checked = {i: f for i, f in F.items() if f["depth_checked"] and f.get("min_depth_m") is not None
               and f.get("check_depth_m") is not None}
    if not checked:
        return Check(name, GROUP, 1.0, "every footing bears on rock or where the site sets no minimum depth", 1.0,
                     source="regulations A", passed=True)
    tot = sum(f["load_kN"] for f in checked.values())
    sc = sum(f["depth_score"] * f["load_kN"] for f in checked.values()) / max(tot, 1e-9)
    short = {i: f["min_depth_m"] - f["check_depth_m"] for i, f in checked.items()}
    rows = sorted(checked.items(), key=lambda kv: -short[kv[0]])
    d = (f"load-weighted {sc:.1%} of footings reach the minimum depth below the ground (median over each footing; "
         f"{dtol:g} m tolerance for slope and finished grade; 0 at {cfg['foundations']['depth_zero_at_fraction']:g} "
         f"of it; rock exempt where the site says so). "
         + "; ".join(f"{i}: {f['check_depth_m']:.2f} m deep, needs {f['min_depth_m']:g}" for i, f in rows[:5]))
    worst = max(short.values())
    if worst > dtol:
        return Check(name, GROUP, sc, d, 1.0, value=sc, source="regulations A", passed=False)
    if worst > 0:
        return Check(name, GROUP, sc, f"not verified: the shallowest footing is within {dtol:g} m of the minimum "
                     f"depth. " + d, 1.0, value=sc, source="regulations A", passed=None, outcome="NOT_VERIFIED")
    return Check(name, GROUP, sc, d, 1.0, value=sc, source="regulations A", passed=True)


def _check_differential(td: Takedown, sub, site, cfg) -> Check:
    fc = cfg["foundations"]
    name = "Differential settlement"
    F = {i: f for i, f in td.foundations.items() if _bearing_scored(f)}
    groups: dict = {}
    for f in F.values():
        for lay, ld in f["layers"].items():
            key = (lay, "pile" if f["pile"] else "shallow")
            groups[key] = groups.get(key, 0.0) + ld
    tot = sum(groups.values())
    if tot <= 0:
        return Check(name, GROUP, 1.0, "nothing bears on the ground", 0.0, source="site")
    frac = {k: v / tot for k, v in groups.items()}
    desc = "; ".join(f"{k[1]} on {k[0]}: {v:.0%}" for k, v in sorted(frac.items(), key=lambda kv: -kv[1]))
    soft = [w.lower() for w in fc.get("soft_words", [])]
    fmin = 1.0 - max(frac.values())
    pen = min(1.0, fmin / 0.25)
    piles = sum(v for k, v in frac.items() if k[1] == "pile")
    soft_shallow = sum(v for k, v in frac.items() if k[1] == "shallow" and any(w in k[0].lower() for w in soft))
    if fmin < 0.05:
        s, why = 1.0, "one bearing stratum and one kind of foundation"
    elif piles > 0.05 and soft_shallow > 0.05:
        s, why = 1.0 - 0.8 * pen, "piles mixed with shallow footings on soft clay: they will settle differently"
    else:
        s, why = 1.0 - 0.4 * pen, "warning: foundations bear on different strata or mix piles and footings"
    if not fc.get("differential"):
        return Check(name + " (informative)", GROUP, s, f"{why}. {desc}", 0.0, source="site")
    return Check(name, GROUP, s, f"{why}. {desc}", 1.0, value=s, source="site")


def _check_cliff(td: Takedown, sub, site, cfg) -> Check | None:
    cl = cfg.get("cliff")
    name = "Nothing heavy near the cliff edge"
    if not cl:
        return None
    from shapely.geometry import LineString
    import shapely

    lines = [LineString(l["points"]) for l in (getattr(site, "lines", []) or [])
             if l.get("kind") == cl.get("line_kind", "cliff_top") and len(l.get("points", [])) >= 2]
    if not lines:
        return _na(name, "no cliff line in the site file", "site")
    dist = float(cl.get("distance_m", 3.0))
    heavy = float(cl.get("heavy_kPa", 25.0))
    worst, load_near = 0.0, 0.0
    who = []
    for i, f in td.foundations.items():
        x, y = f["_bx"], f["_by"]
        near = np.zeros(len(x), bool)
        for ln in lines:
            near |= shapely.distance(ln, shapely.points(x, y)) <= dist
        if not near.any():
            continue
        soil = np.array([(site.ground_zone(a, b) or {}).get("surface") != "rock" for a, b in zip(x, y)]) & near
        if not soil.any():
            continue
        p = f["_bp"][soil]
        load_near += float(f["_bl"][soil].sum())
        worst = max(worst, float(p.max()))
        if float(p.max()) > heavy:
            who.append(f"{i} ({float(p.max()):.0f} kPa)")
    s = ramp_score(worst, heavy, 2 * heavy) if worst > 0 else 1.0
    d = (f"within {dist:g} m of the cliff top: {load_near:.0f} kN on the slope wash, peak {worst:.0f} kPa "
         f"(heavy above {heavy:g} kPa)" + (": " + ", ".join(who[:5]) if who else ""))
    return Check(name, GROUP, s, d, 0.5, value=worst, source="site")


# ---------------------------------------------------------------- 5 floods
FLOOR_TYPES = ("slab", "site", "roof", "stair", "ramp")   # what a room's floor is made of
NOT_ROOMS = ("stair", "ramp")                             # stairs and ramps are not floors of rooms


def _space_floors(M: _Model, sub, sp) -> dict:
    """The floors under a space, measured: sample points over its plan polygon (0.25 m, 0.1 m inset), the floor
    element whose top is closest below the level elevation at each (slabs, paving, roofs, stairs, ramps; a footing or
    beam top only where nothing else is found, i.e. a raft used as the floor), grouped by element. Points inside a
    wall or column standing on the floor are left out (a polygon drawn to wall centrelines would otherwise find the
    footing under the wall). An element counts when it covers at least 10% of the rest or 1 m2 of it; its level is the
    median of its top under the space. `open_sky`: under half of the rest has a slab, roof or glazing over it at
    `cover_min_m` or more above the floor (with a paving floor: an outdoor path or yard drawn as a room).
    Returns {"z": lowest counted level or the level elevation, "measured": bool, "pts", "parts": [(k, level, mask)],
    "note", "open_sky"}."""
    elev = sub.elevation(sp.level)
    if sp.polygon is None or not math.isfinite(elev):
        return {"z": elev if math.isfinite(elev) else None, "measured": False, "pts": None, "parts": [],
                "note": "no plan polygon: level elevation used"}
    pts = sample_polygon(sp.polygon, step=0.25, inset=0.1)
    if len(pts) == 0:
        return {"z": elev, "measured": False, "pts": None, "parts": [], "note": "polygon too small: level elevation used"}
    cells = M.cell_of(pts[:, 0], pts[:, 1])
    cq = np.where(cells >= 0, cells, 0)
    q, kk = M.pairs(cq)
    B = M.IE[kk]
    in_wall = np.zeros(len(cq), bool)
    w = np.isin(M.types[B], ["wall", "column"]) & (M.Z0[kk] <= elev + 0.3) & (M.Z1[kk] >= elev + 1.0)
    in_wall[q[w]] = True
    covered = np.zeros(len(cq), bool)
    c = np.isin(M.types[B], ["slab", "roof", "glazing"]) & (M.Z0[kk] >= elev + float(M.cfg.get("cover_min_m", 1.8)))
    covered[q[c]] = True
    use = (cells >= 0) & ~in_wall
    open_sky = bool(use.any() and covered[use].mean() < 0.5)
    el, zt = _floor_at(M, cq, elev, -1.5, 0.3, types=FLOOR_TYPES)
    miss = el < 0
    if miss.any():
        e2, z2 = _floor_at(M, cq[miss], elev, -1.5, 0.3, types=("foundation", "beam"))
        el[miss], zt[miss] = e2, z2
    el = np.where(use, el, -1)
    parts = []
    a_pt = 0.25 * 0.25
    n_use = max(int(use.sum()), 1)
    for k in np.unique(el[el >= 0]):
        m = el == k
        if m.sum() / n_use >= 0.10 or m.sum() * a_pt >= 1.0:
            parts.append((int(k), float(np.median(zt[m])), m))
    if not parts:
        return {"z": elev, "measured": False, "pts": pts, "parts": [], "note": "no floor found under it: level "
                "elevation used", "open_sky": open_sky}
    return {"z": min(p[1] for p in parts), "measured": True, "pts": pts, "parts": parts, "note": "",
            "open_sky": open_sky}


_PARKING_NAME = re.compile(r"(?<![a-z])(bicycles?|bikes?|cycles?|cars?|carports?|garages?|parking)(?![a-z])")


def _is_parking(sp) -> bool:
    """Parking takes the parking floor level (city flood rule): a space typed garage or carport, or named for
    bicycles, bikes or cars (a bike store, a bicycle closet)."""
    return sp.type in PARKING or bool(_PARKING_NAME.search(str(sp.name or "").lower()))


NO_FLOOR_TYPES = ("foundation", "beam")   # found under a room only where no floor is drawn: the floor is not drawn


def _space_floor(M: _Model, sub, sp):
    """(lowest measured floor z or the level elevation, sample points, None, note): see _space_floors."""
    r = _space_floors(M, sub, sp)
    return r["z"], r["pts"], None, r["note"]


def _check_flood(td: Takedown, sub, site, cfg) -> list:
    fl = cfg.get("flood") or {}
    mode = fl.get("mode", "none")
    name = "Floors above the flood"
    if mode == "none":
        return [_na(name, fl.get("reason", "no flood risk on this site (site report)"), "site")]
    M = td.model
    ftol = float(cfg.get("floor_tol_m", 0.02))
    rows, tot, acc = [], 0.0, 0.0
    fail, band, unmeasured, buildup = [], [], [], []
    src = "regulations B"
    if mode == "stream":
        fb = float(fl["freeboard_m"])
        rules = fl.get("levels_by_x", [])
        skip = set(OPEN_TYPES) | set(fl.get("not_enclosed", ["carport"])) | set(NOT_ROOMS)
    else:
        fb = float(fl.get("zero_below_m", 0.15))
        skip = set(OPEN_TYPES) | set(NOT_ROOMS)
    open_sky = []
    for sp in sub.spaces.values():
        if sp.type in skip:
            continue
        r = _space_floors(M, sub, sp)
        if r.get("open_sky") and r["parts"] and all(M.types[k] == "site" for k, _, _ in r["parts"]):
            # paving with nothing over it: an outdoor path or yard drawn as a room, not an enclosed space
            open_sky.append(sp.id)
            continue
        if r["z"] is None:
            unmeasured.append((sp.id, "no level elevation"))
            continue
        pts = r["pts"]
        if mode == "stream":
            def req_at(mask):
                if pts is None:
                    return max([float(rr["flood_z"]) + fb for rr in rules] or [-np.inf])
                p = pts[mask]
                req = np.full(len(p), -np.inf)
                for rr in rules:
                    inx = (p[:, 0] >= float(rr.get("x_min", -1e9))) & (p[:, 0] < float(rr.get("x_max", 1e9)))
                    req = np.where(inx, np.maximum(req, float(rr["flood_z"]) + fb), req)
                if site is not None:
                    fz = np.array([_num(site.flood_z(a, b), np.nan) for a, b in p])
                    req = np.fmax(req, fz + fb)
                return float(np.max(req)) if len(req) and np.isfinite(req).any() else -np.inf
            cand_all = [(lv - req_at(m), lv, req_at(m), k) for k, lv, m in r["parts"]]
        else:
            rq_c = float(fl["parking_min_z"] if _is_parking(sp) else fl["room_min_z"])
            cand_all = [(lv - rq_c, lv, rq_c, k) for k, lv, m in r["parts"]]
        # where only a footing or beam top is found, no floor is drawn: that part is not measured
        cand = [c for c in cand_all if M.types[c[3]] not in NO_FLOOR_TYPES]
        nodraw = [c for c in cand_all if M.types[c[3]] in NO_FLOOR_TYPES and c[0] < -ftol]
        measured = r["measured"] and bool(cand)
        if not cand:
            if mode == "stream":
                allm = np.ones(len(pts), bool) if pts is not None else None
                rq = req_at(allm)
            else:
                rq = rq_c
            cand = [(r["z"] - rq, r["z"], rq, -1)] if not cand_all else [min(cand_all)]
        margin, zf, req, kk = min(cand)
        zero = -fb
        if not math.isfinite(margin):
            margin = 1.0
        s = ramp_score(margin, 0.0, zero)
        a = max(sp.num("area_m2"), sp.polygon.area if sp.polygon is not None else 1.0)
        tot += a
        acc += s * a
        who = M.ids[kk] if kk >= 0 else "level elevation"
        note = r["note"] or ("no floor drawn under it: only " + ", ".join(
            f"{M.ids[c[3]]} ({M.types[c[3]]}) top at {c[1]:+.2f}" for c in nodraw[:2]))
        rows.append((margin, sp.id, zf, req, who if measured else note))
        elev = sub.elevation(sp.level)
        if not measured:
            if margin < 0:
                unmeasured.append((sp.id, note))
        elif (margin < -ftol and math.isfinite(elev) and elev - req >= -ftol
              and elev - zf <= float(cfg.get("build_up_m", 0.15)) + 1e-6):
            # the declared level meets the requirement and the drawn slab top lies within the floor build-up band
            # below it: screed and finishes the model may leave out close the gap, so the failure is not certain
            buildup.append((sp.id, zf, elev))
        elif margin < -ftol:
            fail.append(sp.id)
        elif margin < 0:
            band.append(sp.id)
        elif nodraw:
            unmeasured.append((sp.id, "part of it has no floor drawn: only " + ", ".join(
                f"{M.ids[c[3]]} ({M.types[c[3]]}) top at {c[1]:+.2f}" for c in nodraw[:2])))
    if tot <= 0:
        sky = f" (paving open to the sky, not enclosed: {_fmt_ids(open_sky, 4)})" if open_sky else ""
        return [Check(name, GROUP, 0.0, "not verified: no enclosed spaces with a level to check" + sky, 2.0,
                      source=src, passed=None, outcome="NOT_VERIFIED")]
    rows.sort()
    d = (f"area-weighted {acc / tot:.1%} of enclosed spaces have their lowest floor (measured from the floor elements "
         f"under each room; stairs and ramps excluded) at or above the required level. Lowest per space: "
         + "; ".join(f"{i} {z:+.3f} on {w} (needs {r:+.2f})" for _, i, z, r, w in rows[:8]))
    if open_sky:
        d += f"; paving open to the sky (not enclosed): {_fmt_ids(open_sky, 4)}"
    if fail:
        return [Check(name, GROUP, acc / tot, d, 2.0, value=acc / tot, source=src, passed=False)]
    if band or unmeasured or buildup:
        why = []
        if buildup:
            bu = float(cfg.get("build_up_m", 0.15))
            why.append("; ".join(f"{i} slab top {z:+.2f} is below the required level but its declared level {e:+.2f} "
                                 f"meets it and lies within the {bu:g} m floor build-up band above the slab"
                                 for i, z, e in buildup[:4]))
        if band:
            why.append(f"{_fmt_ids(band, 4)} within {ftol:g} m of the required level")
        if unmeasured:
            why.append(f"{_fmt_ids([i for i, _ in unmeasured], 4)} not measured ({unmeasured[0][1]})")
        return [Check(name, GROUP, acc / tot, "not verified: " + "; ".join(why) + ". " + d, 2.0, value=acc / tot,
                      source=src, passed=None, outcome="NOT_VERIFIED")]
    return [Check(name, GROUP, acc / tot, d, 2.0, value=acc / tot, source=src, passed=True)]


def _check_floodway(td: Takedown, sub, site, cfg) -> Check:
    fw = cfg.get("floodway")
    name = "Floodway kept clear"
    if not fw:
        return None
    M = td.model
    import shapely
    from shapely.geometry import Polygon

    zones = [(Polygon(f["polygon"]), float(f["z_100yr"])) for f in (getattr(site, "flood", []) or [])
             if f.get("kind", "floodway") in fw.get("kinds", ["floodway"])]
    if not zones:
        return _na(name, "no floodway in the site file", "regulations B")
    allowed = set(fw.get("allowed_types", ["column", "foundation"]))
    x, y = M.xy(M.IC)
    fz = np.full(len(M.IC), -np.inf)
    for poly, z in zones:
        fz = np.where(shapely.contains_xy(poly, x, y), np.maximum(fz, z), fz)
    # what stands in the flood path: material below the flood level that rises above the terrain there (an
    # excavation below the ground, a pool or a rock-cut stair, holds no flood water back). Above the terrain by more
    # than `ground_tol_m` as drawn; for certain also by more than the terrain grid's relief there (the contract does
    # not say how the grid is interpolated between its nodes)
    gz = np.nan_to_num(M.ground_top(x, y), nan=-np.inf)
    tg = float(cfg.get("ground_tol_m", 0.10))
    rel = _terrain_relief_at(M, x, y)
    base = (M.Z0 < fz) & np.isfinite(fz) & ~np.isin(M.types[M.IE], ["glazing", "door"]) & (np.maximum(M.Z0, gz) < fz)
    amin = float(fw.get("min_area_m2", 0.05))
    mx = float(fw.get("max_pier_area_m2", 10.0))

    def measure(below):
        pier = below & np.isin(M.types[M.IE], list(allowed))
        other = below & ~pier
        a_pier = len(np.unique(M.IC[pier])) * M.cell_area
        a_other = len(np.unique(M.IC[other])) * M.cell_area
        by_el = {}
        for k in np.unique(M.IE[other]):
            by_el[M.ids[int(k)]] = len(np.unique(M.IC[other & (M.IE == k)])) * M.cell_area
        # areas under `min_area_m2` (20 raster cells) are tessellation and raster slivers, not construction
        a_eff = a_other if a_other >= amin else 0.0
        return a_pier, a_other, a_eff, by_el, a_pier <= mx and a_eff <= 0.0
    a_pier, a_other, a_eff, by_el, ok = measure(base & (M.Z1 > gz + tg))
    _, a_oth2, _, _, ok2 = measure(base & (M.Z1 > gz + tg + rel))
    # for certain also below the flood level by more than the precision the site gives it (`level_precision_m`: half
    # its last digit; the stream's report gives z = -1.2 and -7.0, to 0.1 m)
    prec = float(fw.get("level_precision_m", 0.0))
    deep = (M.Z0 < fz - prec) & (np.maximum(M.Z0, gz) < fz - prec)
    _, a_oth3, _, _, ok3 = measure(base & deep & (M.Z1 > gz + tg + rel))
    who = sorted(by_el, key=lambda i: -by_el[i])
    s = ramp_score(a_pier, mx, 2 * mx) * ramp_score(a_eff, 0.0, float(fw.get("other_zero_at_m2", 4.0)))
    d = (f"below the 100-year flood in the flood path and standing above the terrain: piers/columns {a_pier:.2f} m2 "
         f"(at most {mx:g}), other construction {a_other:.2f} m2 (ignored under {amin:g} m2)"
         + (": " + ", ".join(f"{i} {by_el[i]:.2f} m2" for i in who[:6]) if who else ""))
    if not ok and ok2:
        return Check(name, GROUP, s, "not verified: what stands in the flood path rises above the terrain by less "
                     f"than the terrain grid's relief there ({a_oth2:.2f} m2 of other construction beyond it). " + d,
                     1.0, value=a_pier, source="regulations B", passed=None, outcome="NOT_VERIFIED")
    if not ok and ok3:
        return Check(name, GROUP, s, "not verified: what stands in the flood path is below the 100-year level by less "
                     f"than the precision the site gives that level ({2 * prec:g} m; {a_oth3:.2f} m2 of other "
                     f"construction more than {prec:g} m below it). " + d,
                     1.0, value=a_pier, source="regulations B", passed=None, outcome="NOT_VERIFIED")
    return Check(name, GROUP, s, d, 1.0, value=a_pier, source="regulations B", passed=ok)


def _check_ground_floor(td: Takedown, sub, site, cfg) -> Check:
    gf = cfg.get("ground_floor")
    if not gf:
        return None
    name = "Ground floor level"
    M = td.model
    rooms = [sp for sp in sub.spaces.values() if sp.type not in OPEN_TYPES and sp.type not in PARKING
             and sp.type not in NOT_ROOMS]
    if not rooms:
        return Check(name, GROUP, 0.0, "not verified: no rooms", 1.0, source="regulations A", passed=None,
                     outcome="NOT_VERIFIED")
    lowest_level = min(rooms, key=lambda s: sub.elevation(s.level) if math.isfinite(sub.elevation(s.level)) else 1e9).level
    zs = [z for z in (_space_floor(M, sub, sp)[0] for sp in rooms if sp.level == lowest_level) if z is not None]
    if not zs:
        return Check(name, GROUP, 0.0, "not verified: ground floor not found", 1.0, source="regulations A",
                     passed=None, outcome="NOT_VERIFIED")
    z = float(min(zs))
    crown = float(gf.get("street_crown_z", 0.0))
    if site is not None and getattr(site, "street", None) and site.street.get("crown_z") is not None:
        crown = float(site.street["crown_z"])
    yard = float(gf.get("yard_z", 0.15))
    lot = getattr(site, "lot", None)
    if lot is not None:
        pts = sample_polygon(lot, step=1.0)
        g = site.ground_z(pts[:, 0], pts[:, 1])
        if np.isfinite(g).any():
            yard = float(np.nanmean(g))
    lo = crown + float(gf["min_above_crown_m"])
    hi = yard + float(gf["max_above_yard_m"])
    s = min(ramp_score(z, lo, lo - 0.15), ramp_score(z, hi, hi + 0.30) if z > hi else 1.0)
    d = (f"ground floor at z {z:+.2f}: needs >= street crown {crown:+.2f} + {gf['min_above_crown_m']} = {lo:+.2f} "
         f"and <= average yard {yard:+.2f} + {gf['max_above_yard_m']} = {hi:+.2f}")
    return Check(name, GROUP, s, d, 1.0, value=z, source="regulations A")


# ---------------------------------------------------------------- 6 lateral system
def _main_axis(sub, M: _Model) -> float:
    ang, wts = [], []
    for k in range(M.n):
        if M.els[k].type != "wall":
            continue
        m = sub.elements[M.ids[k]].mesh
        n = m.face_normals
        vert = np.abs(n[:, 2]) < 0.1
        if vert.any():
            ang.append(np.arctan2(n[vert, 1], n[vert, 0]))
            wts.append(m.area_faces[vert])
    if not ang:
        return 0.0
    a, w = np.concatenate(ang), np.concatenate(wts)
    return float(np.arctan2(np.sum(w * np.sin(4 * a)), np.sum(w * np.cos(4 * a))) / 4.0)


def _storeys(sub, M: _Model):
    levs = [(lid, float(lv.get("elevation", 0.0)), _num(lv.get("floor_to_floor"), 0.0))
            for lid, lv in sub.levels.items()]
    levs.sort(key=lambda t: t[1])
    out = []
    for i, (lid, e, ftf) in enumerate(levs):
        top = levs[i + 1][1] if i + 1 < len(levs) else (e + ftf if ftf > 0 else e + 3.0)
        if top - e < 1.8:
            continue
        out.append((lid, e, top))
    return out


def _wall_pieces(M: _Model, k: int, z: float, theta: float, tol_deg: float):
    """Area (m2), length and thickness credited to the x and y main directions for wall k cut at z."""
    from scipy import ndimage

    iv = M.ivals(k)
    cells = np.unique(M.IC[iv][(M.Z0[iv] <= z) & (M.Z1[iv] >= z)])
    res = {"x": [], "y": []}
    if len(cells) == 0:
        return res
    i0, j0, H, W, jj, ii = M.local(cells, 1)
    mk = np.zeros((H, W), bool)
    mk[jj, ii] = True
    lab, nl = ndimage.label(mk, structure=np.ones((3, 3)))
    c, s = math.cos(-theta), math.sin(-theta)
    for li in range(1, nl + 1):
        pj, pi = np.nonzero(lab == li)
        x, y = pi * M.step, pj * M.step
        u, v = c * x - s * y, s * x + c * y
        A = len(pj) * M.cell_area
        if len(pj) < 3:
            continue
        cov = np.cov(np.vstack([u, v]))
        ev, evec = np.linalg.eigh(cov)
        if ev[1] >= 9 * max(ev[0], 1e-12):
            ang = math.degrees(math.atan2(evec[1, 1], evec[0, 1])) % 180.0
            dx = min(ang, 180 - ang)
            dy = abs(ang - 90)
            Lp = math.sqrt(12 * ev[1]) + M.step
            if dx <= tol_deg:
                res["x"].append((A, Lp, A / Lp))
            elif dy <= tol_deg:
                res["y"].append((A, Lp, A / Lp))
            continue
        iu = np.round(u / M.step).astype(int)
        iv = np.round(v / M.step).astype(int)
        iu -= iu.min()
        iv -= iv.min()
        g = np.zeros((iv.max() + 1, iu.max() + 1), bool)
        g[iv, iu] = True

        def runs(a):
            out = np.zeros(a.shape)
            for r in range(a.shape[0]):
                row = a[r]
                if not row.any():
                    continue
                d = np.diff(np.r_[0, row.astype(int), 0])
                st, en = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
                for s0, e0 in zip(st, en):
                    out[r, s0:e0] = e0 - s0
            return out

        ru = runs(g)[iv, iu]
        rv = runs(g.T).T[iv, iu]
        for key, m in (("x", ru >= 2 * rv), ("y", rv >= 2 * ru)):
            if m.any():
                Ap = m.sum() * M.cell_area
                Lp = (ru if key == "x" else rv)[m].max() * M.step
                res[key].append((Ap, Lp, Ap / max(Lp, M.step)))
    return res


def _wall_lines(M: _Model, k: int, z: float, theta: float):
    """Longest straight run (m) of wall k cut at z along each main direction: a piece at an angle a to the x axis
    counts L |cos a| for x and L |sin a| for y; an L or T piece counts its longest run in each direction."""
    from scipy import ndimage

    iv = M.ivals(k)
    cells = np.unique(M.IC[iv][(M.Z0[iv] <= z) & (M.Z1[iv] >= z)])
    if len(cells) < 3:
        return 0.0, 0.0
    i0, j0, H, W, jj, ii = M.local(cells, 1)
    mk = np.zeros((H, W), bool)
    mk[jj, ii] = True
    lab, nl = ndimage.label(mk, structure=np.ones((3, 3)))
    c, s = math.cos(-theta), math.sin(-theta)
    best = [0.0, 0.0]
    for li in range(1, nl + 1):
        pj, pi = np.nonzero(lab == li)
        if len(pj) < 3:
            continue
        x, y = pi * M.step, pj * M.step
        u, v = c * x - s * y, s * x + c * y
        ev, evec = np.linalg.eigh(np.cov(np.vstack([u, v])))
        if ev[1] >= 9 * max(ev[0], 1e-12):
            Lp = math.sqrt(12 * ev[1]) + M.step
            a = math.atan2(evec[1, 1], evec[0, 1])
            best[0] = max(best[0], Lp * abs(math.cos(a)))
            best[1] = max(best[1], Lp * abs(math.sin(a)))
            continue
        iu = np.round((u - u.min()) / M.step).astype(int)
        iv_ = np.round((v - v.min()) / M.step).astype(int)
        g = np.zeros((iv_.max() + 1, iu.max() + 1), bool)
        g[iv_, iu] = True
        for axis, key in ((1, 0), (0, 1)):
            a_ = g if axis == 1 else g.T
            for row in a_:
                if row.any():
                    d = np.diff(np.r_[0, row.astype(int), 0])
                    best[key] = max(best[key], float(np.max(np.nonzero(d == -1)[0] - np.nonzero(d == 1)[0])) * M.step)
    return best[0], best[1]


def _check_lateral(td: Takedown, sub, site, cfg) -> list:
    lc = cfg.get("lateral") or {}
    names = ("Lateral system in both directions", "Lateral wall area", "No soft storey", "Floor diaphragms")
    if not lc.get("enabled"):
        why = lc.get("reason", "no seismic design required here")
        wind = " The whole-house wind check below covers lateral stability."
        return [_na(n, why + wind, lc.get("source", "regulations A")) for n in names]
    M = td.model
    theta = _main_axis(sub, M)
    tol = float(lc.get("axis_tol_deg", 20.0))
    mats = set(lc.get("wall_materials", ["concrete", "masonry", "stone"]))
    min_line = float(lc.get("min_wall_line_m", 1.0))
    storeys = _storeys(sub, M)
    if not storeys:
        return [Check(names[0], GROUP, 0.0, "not verified: no storeys (levels) to check", 2.0,
                      source="regulations A", passed=None, outcome="NOT_VERIFIED")]
    S = td.supports
    beams_on = {}
    for k in range(M.n):
        if M.els[k].type == "beam" and not M.frame[k]:
            for t in np.unique(S.target[k]):
                if t >= 0 and M.els[int(t)].type == "column" and not M.frame[int(t)]:
                    beams_on.setdefault(k, set()).add(int(t))
    # a storey needs bracing when it has walls or columns, or enclosed rooms; an open roof garden or terrace with
    # nothing standing on it sits on the diaphragm below
    occupied_levels = {sp.level for sp in sub.spaces.values() if sp.type not in OPEN_TYPES}
    rows = []
    for lid, e, top in storeys:
        h = top - e
        zc = e + min(1.2, 0.4 * h)
        area = {"x": 0.0, "y": 0.0}
        stiff = {"x": 0.0, "y": 0.0}
        line = {"x": (0.0, ""), "y": (0.0, "")}
        line_unknown = {"x": (0.0, ""), "y": (0.0, "")}
        crossing = False
        drawn = False    # anything that encloses or holds up a storey (walls, columns, glazing, doors, untyped) drawn across it
        for k in range(M.n):
            el = M.els[k]
            if M.frame[k]:
                continue
            if not drawn and el.type in ("wall", "column", "other", "glazing", "door"):
                ivd = M.ivals(k)
                drawn = bool(np.any((M.Z0[ivd] <= zc) & (M.Z1[ivd] >= zc)))
            if el.type in ("wall", "other"):
                iv = M.ivals(k)
                if not np.any((M.Z0[iv] <= zc) & (M.Z1[iv] >= zc)):
                    continue
                Lx, Ly = _wall_lines(M, k, zc, theta)
                if el.type == "other":
                    # the contract allows the type "other": a wall-shaped piece of it may be a wall (undecidable)
                    for key, L in (("x", Lx), ("y", Ly)):
                        if L > line_unknown[key][0]:
                            line_unknown[key] = (L, f"{el.id}, typed other")
                    continue
                crossing = True
                tgt = line if el.smat in STRUCT_MAT else line_unknown
                for key, L in (("x", Lx), ("y", Ly)):
                    if L > tgt[key][0]:
                        tgt[key] = (L, el.id if tgt is line else f"{el.id}, {_no_smat(el.material)}")
                if el.smat in mats or el.material in mats:
                    E = _E_kPa(el.smat or el.material, cfg)
                    for key, pieces in _wall_pieces(M, k, zc, theta, tol).items():
                        for A, Lp, t in pieces:
                            area[key] += A
                            I = t * Lp ** 3 / 12.0
                            stiff[key] += 1.0 / (h ** 3 / (3 * E * I) + 1.2 * h / (0.4 * E * A))
            elif el.type == "column":
                iv = M.ivals(k)
                sel = (M.Z0[iv] <= zc) & (M.Z1[iv] >= zc)
                if not sel.any():
                    continue
                crossing = True
                cx, cy = M.xy(np.unique(M.IC[iv][sel]))
                c, s = math.cos(-theta), math.sin(-theta)
                u, v = c * cx - s * cy, s * cx + c * cy
                A = len(cx) * M.cell_area
                Iu = (np.var(v) + M.step ** 2 / 12) * A
                Iv = (np.var(u) + M.step ** 2 / 12) * A
                framed = any(k in cols for cols in beams_on.values())
                f = 12.0 if framed else 3.0
                E = _E_kPa(el.smat or "concrete", cfg)
                stiff["x"] += f * E * Iu / h ** 3
                stiff["y"] += f * E * Iv / h ** 3
        frames = {"x": 0, "y": 0}
        frame_ids = {"x": "", "y": ""}
        for b, cols in beams_on.items():
            if len(cols) < 2:
                continue
            bz = float(np.median(M.cz0[b]))
            if not (e < bz <= top + 0.5):
                continue
            cx, cy = M.xy(M.cells[b])
            c, s = math.cos(-theta), math.sin(-theta)
            u, v = c * cx - s * cy, s * cx + c * cy
            key = "x" if np.ptp(u) >= np.ptp(v) else "y"
            frames[key] += 1
            frame_ids[key] = frame_ids[key] or M.ids[b]
        fa = _storey_floor_area(sub, M, lid, e, top)
        rows.append({"level": lid, "e": e, "h": h, "area": area, "stiff": stiff, "frames": frames, "floor": fa,
                     "line": line, "line_unknown": line_unknown, "frame_ids": frame_ids, "drawn": drawn,
                     "occupied": lid in occupied_levels or crossing})
    # 1. existence: at least one lateral line (a structural wall run of min_line or a beam framed into two columns)
    # in each main direction on every storey that has rooms or walls or columns
    missing, unknown, parts0 = [], [], []
    for r in rows:
        if not r["occupied"]:
            continue
        ev = []
        for key in ("x", "y"):
            L, wid = r["line"][key]
            if L >= min_line:
                ev.append(f"{key}: wall {wid} {L:.1f} m")
            elif r["frames"][key] >= 1:
                ev.append(f"{key}: frame {r['frame_ids'][key]}")
            elif r["line_unknown"][key][0] >= min_line:
                unknown.append(f"{r['level']} {key} (only {r['line_unknown'][key][1]})")
                ev.append(f"{key}: no wall with a structural material")
            elif not r["drawn"]:
                # rooms are declared on this storey but no wall, column, window, door or untyped element is drawn
                # across it: the model does not show the storey, so its bracing cannot be judged
                unknown.append(f"{r['level']} {key} (rooms declared, nothing drawn across the storey)")
                ev.append(f"{key}: nothing drawn across the storey")
            else:
                missing.append(f"{r['level']} {key}")
                ev.append(f"{key}: no wall run of {min_line:g} m and no frame (longest wall {L:.2f} m)")
        parts0.append(f"{r['level']}: " + ", ".join(ev))
    d0 = (f"main axis {math.degrees(theta):.0f} deg; a lateral line is a structural wall run of at least {min_line:g} m "
          f"along the direction (diagonal walls count their projection) or a beam framed into two columns: "
          + "; ".join(parts0))
    if missing:
        c0 = Check(names[0], GROUP, 1.0 - len(missing) / max(1, 2 * len(parts0)), "no lateral system on "
                   + ", ".join(missing) + ". " + d0, 2.0, source="regulations A", passed=False)
    elif unknown:
        c0 = Check(names[0], GROUP, 1.0, "not verified: " + ", ".join(unknown) + ". " + d0, 2.0,
                   source="regulations A", passed=None, outcome="NOT_VERIFIED")
    elif not parts0:
        c0 = Check(names[0], GROUP, 1.0, "not verified: no storey with rooms, walls or columns", 2.0,
                   source="regulations A", passed=None, outcome="NOT_VERIFIED")
    else:
        c0 = Check(names[0], GROUP, 1.0, d0, 2.0, source="regulations A", passed=True)
    out = [c0]
    # 2. wall-area proxy (score)
    rows = [r for r in rows if r["area"]["x"] + r["area"]["y"] > 0 or r["frames"]["x"] + r["frames"]["y"] > 0
            or r is rows[0]]
    mn = float(lc.get("min_wall_ratio", 0.015))
    sc, parts = [], []
    for r in rows:
        for key in ("x", "y"):
            ratio = r["area"][key] / max(r["floor"], 1e-6)
            fs = 1.0 if r["frames"][key] >= 2 else (0.5 if r["frames"][key] == 1 else 0.0)
            sc.append(max(ramp_score(ratio, mn, 0.0), fs))
        parts.append(f"{r['level']}: walls {r['area']['x'] / max(r['floor'], 1e-6):.2%} / "
                     f"{r['area']['y'] / max(r['floor'], 1e-6):.2%} of {r['floor']:.0f} m2, "
                     f"frames {r['frames']['x']}/{r['frames']['y']}")
    s1 = float(np.mean(sc)) if sc else 0.0
    d1 = (f"concrete/masonry wall plan area cut at 1.2 m, per main direction (axis {math.degrees(theta):.0f} deg, "
          f"+-{tol:g} deg) against {mn:.1%} of the storey's floor, or two portal frames: " + "; ".join(parts))
    out.append(Check(names[1], GROUP, s1, d1, 2.0, value=s1, source="regulations A", passed=s1 >= 0.999))
    soft = float(lc.get("soft_storey_ratio", 0.7))
    sc2, parts2 = [], []
    for lo_r, hi_r in zip(rows[:-1], rows[1:]):
        for key in ("x", "y"):
            kl, kh = lo_r["stiff"][key], hi_r["stiff"][key]
            if kh <= 0:
                continue
            q = kl / kh
            sc2.append(ramp_score(q, soft, soft / 2))
            parts2.append(f"{lo_r['level']}/{hi_r['level']} {key}: {q:.2f}")
    s2 = float(np.mean(sc2)) if sc2 else 1.0
    d2 = (f"lateral stiffness proxy (cantilever walls in shear and bending, columns 12EI/h3 in frames) of each "
          f"storey against {soft:.0%} of the storey above: " + ("; ".join(parts2) if parts2 else "one storey"))
    out.append(Check(names[2], GROUP, s2, d2, 1.0, value=s2, source="regulations B"))
    out.append(_diaphragms(sub, M, storeys, lc))
    return out


def _storey_floor_area(sub, M: _Model, lid, e, top) -> float:
    """The larger of the storey's floor (rooms or floor plates at its base) and the floor or roof it carries."""
    a_sp = sum(sp.polygon.area for sp in sub.spaces.values() if sp.level == lid and sp.polygon is not None)
    best = a_sp
    for z in (e, top):
        cells = []
        for k in range(M.n):
            if M.els[k].type in ("slab", "roof", "stair", "ramp", "foundation"):
                cells.append(M.cells[k][np.abs(M.cz1[k] - z) <= 0.35])
        if cells:
            best = max(best, len(np.unique(np.concatenate(cells))) * M.cell_area)
    return max(best, 1.0)


def _diaphragms(sub, M: _Model, storeys, lc) -> Check:
    from scipy import ndimage

    mx = float(lc.get("max_opening_ratio", 0.5))
    sc, parts = [], []
    for lid, e, top in storeys[1:]:
        cells = []
        for k in range(M.n):
            if M.els[k].type in ("slab", "roof"):
                cells.append(M.cells[k][np.abs(M.cz1[k] - e) <= 0.35])
        cells = np.unique(np.concatenate(cells)) if cells else np.zeros(0, np.int64)
        if len(cells) < 10:
            continue
        i0, j0, H, W, jj, ii = M.local(cells, 2)
        mk = np.zeros((H, W), bool)
        mk[jj, ii] = True
        filled = ndimage.binary_fill_holes(mk)
        holes = filled & ~mk
        ratio = holes.sum() / max(filled.sum(), 1)
        lab, nl = ndimage.label(holes)
        big = sorted((np.bincount(lab.ravel())[1:] * M.cell_area).tolist(), reverse=True) if nl else []
        _, npieces = ndimage.label(mk, structure=np.ones((3, 3)))
        sc.append(ramp_score(ratio, mx, mx + 0.25))
        parts.append(f"{lid}: openings {ratio:.0%} of the floor" + (f" (largest {', '.join(f'{b:.1f}' for b in big[:3])} m2)"
                                                                   if big else "") +
                     (f", floor in {npieces} separate pieces" if npieces > 1 else ""))
    if not sc:
        return Check("Floor diaphragms", GROUP, 1.0, "no suspended floors", 0.5, source="regulations B")
    s = float(np.mean(sc))
    return Check("Floor diaphragms", GROUP, s, f"openings inside each floor against {mx:.0%} (SNI 1726 Table 13, "
                 f"diaphragm discontinuity): " + "; ".join(parts), 0.5, value=s, source="regulations B")


# ---------------------------------------------------------------- 7 wind
def _check_wind(td: Takedown, sub, site, cfg) -> Check:
    from scipy.spatial import ConvexHull

    wc = cfg["wind"]
    name = "Wind overturning and sliding"
    M = td.model
    gc = td.ground_load[0]
    pts = [M.xy(c) for c in gc if len(c)]
    if not pts:
        return Check(name, GROUP, 0.0, "nothing bears on the ground", 1.0, source="site")
    px = np.concatenate([p[0] for p in pts])
    py = np.concatenate([p[1] for p in pts])
    P = np.column_stack([px, py])
    try:
        hull = P[ConvexHull(P).vertices] if len(P) >= 3 else P
    except Exception:
        hull = P
    Wd = sum(el.weight for el in M.els)
    gx = sum(el.weight * el.centroid[0] for el in M.els) / max(Wd, 1e-9)
    gy = sum(el.weight * el.centroid[1] for el in M.els) / max(Wd, 1e-9)
    zbase = float(np.median(M.ground_top(px[::50], py[::50])))
    q = 0.613 * float(wc["V_m_s"]) ** 2 * float(wc.get("exposure_factor", 1.0)) / 1000.0  # kPa
    rs = float(wc.get("raster_m", 0.25))
    tris = [sub.elements[M.ids[k]].mesh.triangles for k in range(M.n) if M.els[k].type not in ("foundation", "site")]
    if not tris:
        return Check(name, GROUP, 1.0, "nothing above the ground", 1.0, source="site")
    T = np.concatenate(tris)
    fs_min, worst = np.inf, None
    for a in range(8):
        phi = a * math.pi / 4
        d = np.array([math.cos(phi), math.sin(phi)])
        u = -math.sin(phi) * T[:, :, 0] + math.cos(phi) * T[:, :, 1]
        tri2 = np.stack([u, T[:, :, 2], np.zeros_like(u)], axis=2)
        u0, z0 = float(u.min()) - 1 + 0.0031, min(float(T[:, :, 2].min()), zbase) - 1 + 0.0017
        nx = int((float(u.max()) - u0) / rs) + 3
        ny = int((float(T[:, :, 2].max()) - z0) / rs) + 3
        c, _, _ = _crossings(tri2, u0, z0, rs, nx, ny)
        c = np.unique(c)
        zc = z0 + (c // nx + 0.5) * rs
        c = c[zc > zbase]
        zc = zc[zc > zbase]
        A = len(c) * rs * rs
        if A <= 0:
            continue
        F = q * float(wc["Cp"]) * A
        lever_z = float(zc.mean()) - zbase
        lever_r = float(np.max(hull @ d)) - (gx * d[0] + gy * d[1])
        fs_ot = max(0.0, (Wd * lever_r) / max(F * lever_z, 1e-9))   # weight outside the contacts: no restoring moment
        fs_sl = float(wc["friction"]) * Wd / max(F, 1e-9)
        fs = min(fs_ot, fs_sl)
        if fs < fs_min:
            fs_min, worst = fs, (math.degrees(phi), A, F, fs_ot, fs_sl, lever_r)
    if worst is None:
        return Check(name, GROUP, 1.0, "no area exposed to wind", 1.0, source="site")
    s = ramp_score(fs_min, float(wc["fs_required"]), float(wc.get("fs_zero", 1.0)))
    ang, A, F, fo, fsl, lr = worst
    d = (f"q = 0.613 V2 x {wc.get('exposure_factor', 1.0)} = {q:.2f} kPa (V {wc['V_m_s']} m/s), Cp {wc['Cp']}: "
         f"worst wind towards {ang:.0f} deg on {A:.0f} m2 gives {F:.0f} kN against {Wd:.0f} kN of self-weight; "
         f"overturning FS {fo:.2f} (weight {lr:.2f} m inside the leeward edge of the ground contacts), sliding FS "
         f"{fsl:.2f} (friction {wc['friction']}); need {wc['fs_required']}")
    return Check(name, GROUP, s, d, 1.0, value=fs_min, source="site")
