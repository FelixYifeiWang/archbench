"""The task site for grader v2: terrain, ground zones and bearing, water and flood levels, trees, neighbours.

    from .site import Site                      # inside grader2 (never `import site`: that is the stdlib module)
    site = Site.load("/tests/site.json")
    site.ground_z(x, y)                         # bilinear on the terrain grid; nan outside it
    site.bearing_at(x, y, z_underside)          # (allowable kPa or None, what it bears on)
    site.flood_z(x, y)                          # 100-year flood level, or None

Coordinates are the site grid of site.json: metres, x east, y north, z up, the task's own z datum.
The schema is documented with the site files in tasks-v2 (see tasks-v2/check_sites.py).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import Point, Polygon

TOL = 0.05      # m: how far a footing underside may sit from the bearing surface and still bear on it
_EPS = 1e-6     # m: a footing exactly on a layer boundary bears on the layer below


def _poly(pts, what: str) -> Polygon:
    p = Polygon(pts)
    if p.is_empty or not p.is_valid or p.area <= 0:
        raise ValueError(f"site.json: {what} is not a valid polygon")
    shapely.prepare(p)
    return p


class Site:
    """A loaded site.json. `raw` keeps the file as read; the attributes below are views of it."""

    def __init__(self, raw: dict):
        self.raw = raw
        self.survey_area: Polygon = _poly(raw["survey_area"], "survey_area")
        self.lot: Polygon | None = _poly(raw["lot"], "lot") if raw.get("lot") else None

        t = raw["terrain"]
        self._x0, self._y0 = (float(v) for v in t["origin"])
        self._s = float(t["spacing"])
        self._z = np.asarray(t["z"], dtype=float)
        if self._z.ndim != 2 or self._z.shape != (int(t["ny"]), int(t["nx"])):
            raise ValueError(f"site.json: terrain z has shape {self._z.shape}, expected (ny, nx) = "
                             f"({t['ny']}, {t['nx']})")
        if min(self._z.shape) < 2 or self._s <= 0:
            raise ValueError("site.json: terrain needs at least 2 x 2 nodes and a positive spacing")
        self._ny, self._nx = self._z.shape

        self.ground: list[dict] = list(raw["ground"])
        self._zones = [(_poly(g["polygon"], f"ground zone {g['id']}"), g) for g in self.ground]
        self.water: list[dict] = list(raw.get("water", []))
        self._water = [(_poly(w["polygon"], f"water {w['id']}"), w) for w in self.water]
        self.flood: list[dict] = list(raw.get("flood", []))
        self._flood = [(_poly(f["polygon"], f"flood {f['id']}"), f) for f in self.flood]
        self.features: list[dict] = list(raw.get("features", []))
        self._bearing_features = [(_poly(f["polygon"], f"feature {f['id']}"), f) for f in self.features
                                  if f.get("allowable_kPa") is not None and f.get("top_z") is not None]

        self.trees: list[dict] = list(raw.get("trees", []))
        self.access: list[dict] = list(raw.get("access", []))
        self.neighbours: list[dict] = list(raw.get("neighbours", []))
        self.street: dict | None = raw.get("street")
        self.views: list[dict] = list(raw.get("views", []))
        self.lines: list[dict] = list(raw.get("lines", []))
        self.services: list[dict] = list(raw.get("services", []))
        self.boreholes: list[dict] = list(raw.get("boreholes", []))
        self._meshes: dict = {}

    @classmethod
    def load(cls, path) -> "Site":
        return cls(json.loads(Path(path).read_text()))

    # ---------------------------------------------------------------- terrain
    def ground_z(self, x, y) -> np.ndarray:
        """Ground level at (x, y), bilinear on the terrain grid; nan outside it. Broadcasts over arrays."""
        x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        fx = (x - self._x0) / self._s
        fy = (y - self._y0) / self._s
        ok = (fx >= -1e-9) & (fx <= self._nx - 1 + 1e-9) & (fy >= -1e-9) & (fy <= self._ny - 1 + 1e-9)
        fx = np.where(ok, fx, 0.0)
        fy = np.where(ok, fy, 0.0)
        i = np.clip(np.floor(fx).astype(int), 0, self._nx - 2)
        j = np.clip(np.floor(fy).astype(int), 0, self._ny - 2)
        tx = np.clip(fx - i, 0.0, 1.0)
        ty = np.clip(fy - j, 0.0, 1.0)
        z = self._z
        zz = ((1 - ty) * ((1 - tx) * z[j, i] + tx * z[j, i + 1])
              + ty * ((1 - tx) * z[j + 1, i] + tx * z[j + 1, i + 1]))
        return np.where(ok, zz, np.nan)

    def terrain_extent(self) -> Polygon:
        """The rectangle the terrain grid covers (where ground levels are known)."""
        from shapely.geometry import box

        return box(self._x0, self._y0, self._x0 + (self._nx - 1) * self._s, self._y0 + (self._ny - 1) * self._s)

    def terrain_mesh(self, pad: float = 0.0):
        """The terrain grid as a triangulated surface (z up, normals up), two triangles per cell.

        pad > 0 adds a flat apron of that width around the grid at the edge levels, so that rays
        leaving the grid near the ground still meet the ground. Returns a fresh copy each call.
        """
        import trimesh

        pad = float(pad)
        if pad not in self._meshes:
            xs = self._x0 + self._s * np.arange(self._nx)
            ys = self._y0 + self._s * np.arange(self._ny)
            Z = self._z
            if pad > 0:
                xs = np.concatenate([[xs[0] - pad], xs, [xs[-1] + pad]])
                ys = np.concatenate([[ys[0] - pad], ys, [ys[-1] + pad]])
                Z = np.pad(Z, 1, mode="edge")
            X, Y = np.meshgrid(xs, ys)
            verts = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
            idx = np.arange(X.size).reshape(X.shape)
            a, b = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel()
            c, d = idx[1:, 1:].ravel(), idx[1:, :-1].ravel()
            faces = np.vstack([np.column_stack([a, b, c]), np.column_stack([a, c, d])])
            self._meshes[pad] = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        return self._meshes[pad].copy()

    # ---------------------------------------------------------------- ground
    def ground_zone(self, x, y) -> dict | None:
        """The first ground zone whose polygon contains (x, y) (boundary included), or None."""
        p = Point(float(x), float(y))
        for poly, zone in self._zones:
            if poly.covers(p):
                return zone
        return None

    @staticmethod
    def _layer(zone: dict, depth: float) -> dict | None:
        """The layer at `depth` below the ground. In a rock zone, cover above the rock counts as the rock
        (footings sit on the cleaned rock surface)."""
        layers = zone["layers"]
        if zone.get("surface") == "rock":
            rock = next((la for la in layers if la.get("allowable_kPa") is not None), None)
            if rock is not None and (rock["to_depth"] is None or depth + _EPS < rock["to_depth"]):
                return rock
        for la in layers:
            hi = math.inf if la["to_depth"] is None else la["to_depth"]
            if la["from_depth"] <= depth + _EPS < hi:
                return la
        return None

    def allowable_kPa(self, x, y, depth) -> float | None:
        """Allowable bearing pressure of the layer at `depth` m below the ground at (x, y).
        None where the layer gives none (topsoil, fill), outside every zone, or above the ground."""
        depth = float(depth)
        if depth < -TOL:
            return None
        zone = self.ground_zone(x, y)
        if zone is None:
            return None
        la = self._layer(zone, max(depth, 0.0))
        if la is None or la.get("allowable_kPa") is None:
            return None
        return float(la["allowable_kPa"])

    def min_footing_depth(self, x, y) -> float | None:
        zone = self.ground_zone(x, y)
        if zone is None or zone.get("min_footing_depth") is None:
            return None
        return float(zone["min_footing_depth"])

    def bearing_at(self, x, y, z, tol: float = TOL, near_m: float = 0.0) -> tuple[float | None, str]:
        """What a footing whose underside is at absolute level z bears on at (x, y).

        A feature with an allowable pressure (the boulder, the rock shelves) counts when (x, y) is
        inside it and z is within TOL of its top; above that the footing bears on nothing. Otherwise
        the ground at (x, y): the layer at depth ground_z - z. Returns (allowable kPa or None, name):
        the feature id, the layer name, or why there is no bearing ("above the ground", ...).
        """
        x, y, z = float(x), float(y), float(z)
        p = Point(x, y)
        inside = None
        for poly, f in self._bearing_features:
            if poly.covers(p):
                top = float(f["top_z"])
                if z > top + TOL:
                    return None, f"above {f['id']} (top z {top:g})"
                if z >= top - TOL:
                    return float(f["allowable_kPa"]), str(f["id"])
                inside = inside or f
        g = float(self.ground_z(x, y))
        if math.isnan(g):
            return None, "outside the terrain grid"
        depth = g - z
        if depth < -tol:
            if inside is not None:
                return None, f"inside {inside['id']} (below its top z {float(inside['top_z']):g})"
            return None, f"above the ground (ground z {g:.2f})"
        zone = self.ground_zone(x, y)
        if zone is None and near_m > 0:   # just past the surveyed zones: the nearest zone's ground
            d, zone = min(((poly.distance(p), zn) for poly, zn in self._zones), key=lambda t: t[0], default=(math.inf, None))
            zone = zone if d <= near_m else None
        if zone is None:
            return None, "outside the ground zones"
        la = self._layer(zone, max(depth, 0.0))
        if la is None:
            return None, f"no layer at depth {depth:.2f} in zone {zone['id']}"
        kpa = la.get("allowable_kPa")
        return (None if kpa is None else float(kpa)), str(la["name"])

    # ---------------------------------------------------------------- water
    def flood_z(self, x, y) -> float | None:
        """The 100-year flood level at (x, y): the highest over the flood and water polygons containing it."""
        p = Point(float(x), float(y))
        levels = [float(f["z_100yr"]) for poly, f in self._flood if poly.covers(p)]
        levels += [float(w["flood_100yr_z"]) for poly, w in self._water if poly.covers(p)]
        return max(levels) if levels else None

    def in_water(self, x, y) -> bool:
        p = Point(float(x), float(y))
        return any(poly.covers(p) for poly, _ in self._water)
