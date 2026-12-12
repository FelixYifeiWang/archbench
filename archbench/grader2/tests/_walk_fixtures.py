"""Synthetic submissions for test_walk.py: boxes written to model.glb, design.json and A-ROOM plans."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh

from archbench.grader2.model import load_submission
from archbench.grader2.site import Site


def flat_site(x0=-15.0, y0=0.0, x1=30.0, y1=45.0, access=(2.5, 15.0), z=0.0) -> Site:
    """Flat ground. The survey area starts at y0 + 2 so that a glTF Y-up reading of the houses falls off it."""
    nx, ny = int(x1 - x0) + 1, int(y1 - y0) + 1
    raw = {"survey_area": [[x0 + 2, y0 + 2], [x1 - 2, y0 + 2], [x1 - 2, y1 - 2], [x0 + 2, y1 - 2]],
           "terrain": {"origin": [x0, y0], "spacing": 1.0, "nx": nx, "ny": ny, "z": np.full((ny, nx), z).tolist()},
           "ground": [], "access": [{"id": "gate", "kind": "gate", "point": list(access), "z": z, "width": 3.0}]}
    return Site(raw)


def box(x0, y0, z0, x1, y1, z1):
    return trimesh.creation.box(bounds=[[x0, y0, z0], [x1, y1, z1]])


def wall(x0, y0, x1, y1, z0, z1, openings=()):
    """A wall box with door openings (a, b, head) measured along its long axis."""
    along_x = (x1 - x0) >= (y1 - y0)
    lo, hi = (x0, x1) if along_x else (y0, y1)
    parts, cur = [], lo
    for a, b, head in sorted(openings):
        if a > cur:
            parts.append((cur, a, z0, z1))
        parts.append((a, b, head, z1))
        cur = b
    if cur < hi:
        parts.append((cur, hi, z0, z1))
    out = [box(a, y0, za, b, y1, zb) if along_x else box(x0, a, za, x1, b, zb) for a, b, za, zb in parts if zb > za]
    return trimesh.util.concatenate(out)


class House:
    """Elements, levels and rectangular spaces; written shifted north by `dy` (houses are drawn near y = 0)."""

    def __init__(self, dy=20.0, dx=0.0, dz=0.0):
        self.els, self.levels, self.spaces, self.meta = {}, [], [], {}
        self.dx, self.dy, self.dz = dx, dy, dz

    def add(self, eid, etype, *meshes, **meta):
        """An element; meta (name, openable, ...) goes into its design.json entry."""
        self.els[eid] = (etype, trimesh.util.concatenate(list(meshes)))
        if meta:
            self.meta[eid] = meta

    def level(self, lid, elev):
        self.levels.append({"id": lid, "name": lid, "elevation": elev, "floor_to_floor": 3.0})

    def space(self, sid, stype, level, rect, user="shared", name=None):
        self.spaces.append({"id": sid, "name": name or stype, "type": stype, "level": level, "user": user,
                            "rect": rect})

    def write(self, out: Path) -> Path:
        import ezdxf

        out = Path(out)
        (out / "plans").mkdir(parents=True, exist_ok=True)
        scene = trimesh.Scene()
        for eid, (_, m) in self.els.items():
            m = m.copy()
            m.apply_translation([self.dx, self.dy, self.dz])
            scene.add_geometry(m, node_name=eid, geom_name=eid)
        scene.export(out / "model.glb")
        design = {"levels": [dict(lv, elevation=lv["elevation"] + self.dz) for lv in self.levels],
                  "spaces": [{k: v for k, v in s.items() if k != "rect"} for s in self.spaces],
                  "elements": [{"id": k, "type": t, "material": "concrete", **self.meta.get(k, {})}
                               for k, (t, _) in self.els.items()]}
        (out / "design.json").write_text(json.dumps(design))
        for lv in self.levels:
            doc = ezdxf.new()
            doc.header["$INSUNITS"] = 6
            msp = doc.modelspace()
            for s in self.spaces:
                if s["level"] != lv["id"]:
                    continue
                x0, y0, x1, y1 = s["rect"]
                x0, x1, y0, y1 = x0 + self.dx, x1 + self.dx, y0 + self.dy, y1 + self.dy
                msp.add_lwpolyline([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], close=True,
                                   dxfattribs={"layer": "A-ROOM"})
                msp.add_text(s["id"], dxfattribs={"layer": "A-ROOM", "insert": ((x0 + x1) / 2, (y0 + y1) / 2)})
            doc.saveas(out / "plans" / f"{lv['id']}.dxf")
        return out

    def load(self, out: Path, site: Site):
        return load_submission(self.write(out), site)


# ---------------------------------------------------------------- the test houses
def two_rooms(door_width=0.9, opening=True) -> House:
    """One storey, 10 x 5 m: entrance door in the south wall of S01, a door from S01 to S02."""
    h = House()
    h.level("L0", 0.15)
    h.add("SL0", "slab", box(0, 0, -0.15, 10, 5, 0.15))
    h.add("RF", "roof", box(-0.3, -0.3, 3.0, 10.3, 5.3, 3.2))
    h.add("W_S", "wall", wall(0, 0, 10, 0.2, 0.15, 3.0, [(2.0, 3.0, 2.3)]))
    h.add("W_N", "wall", wall(0, 4.8, 10, 5.0, 0.15, 3.0))
    h.add("W_W", "wall", wall(0, 0.2, 0.2, 4.8, 0.15, 3.0))
    h.add("W_E", "wall", wall(9.8, 0.2, 10, 4.8, 0.15, 3.0))
    ops = [(2.0, 2.0 + door_width, 2.3)] if opening else []
    h.add("W_I", "wall", wall(4.9, 0.2, 5.1, 4.8, 0.15, 3.0, ops))
    h.space("S01", "living", "L0", (0.2, 0.2, 4.9, 4.8), user="family")
    h.space("S02", "bedroom", "L0", (5.1, 0.2, 9.8, 4.8), user="family")
    return h


def two_levels(riser=0.175, n_risers=17, going=0.27, terrace=False, terrace_guard=None) -> House:
    """Two storeys 12 x 6 m with a straight stair against the north wall (x from 6, y 4.8-5.8)."""
    h = House()
    z0, z1 = 0.15, 0.15 + n_risers * riser
    run_end = 6.0 + (n_risers - 1) * going
    h.level("L0", z0)
    h.level("L1", z1)
    h.add("SL0", "slab", box(0, 0, -0.15, 12, 6, z0))
    ys = -3.0 if terrace else 0.0
    h.add("SL1", "slab", box(0, ys, z1 - 0.2, 6, 6, z1), box(6, ys, z1 - 0.2, run_end, 4.8, z1),
          box(run_end, ys, z1 - 0.2, 12, 6, z1))
    h.add("RF", "roof", box(-0.3, -0.3, z1 + 2.8, 12.3, 6.3, z1 + 3.0))
    steps = [box(6.0 + (k - 1) * going, 4.8, z0, 6.0 + k * going, 5.8, z0 + k * riser) for k in range(1, n_risers)]
    h.add("ST1", "stair", *steps)
    hd = z1 - 0.2
    h.add("W0_S", "wall", wall(0, 0, 12, 0.2, z0, hd, [(2.0, 3.0, z0 + 2.2)]))
    h.add("W0_N", "wall", wall(0, 5.8, 12, 6.0, z0, hd))
    h.add("W0_W", "wall", wall(0, 0.2, 0.2, 5.8, z0, hd))
    h.add("W0_E", "wall", wall(11.8, 0.2, 12, 5.8, z0, hd))
    h.add("W_STAIR", "wall", box(6.0, 4.6, z0, run_end, 4.8, z1 + 1.0))   # stair side wall, a guard to the void above
    h.add("G_VOID", "guard", box(5.95, 4.8, z1, 6.0, 5.8, z1 + 1.0))
    top = z1 + 2.8
    h.add("W1_S", "wall", wall(0, 0, 12, 0.2, z1, top, [(2.0, 3.0, z1 + 2.2)] if terrace else []))
    h.add("W1_N", "wall", wall(0, 5.8, 12, 6.0, z1, top))
    h.add("W1_W", "wall", wall(0, 0.2, 0.2, 5.8, z1, top))
    h.add("W1_E", "wall", wall(11.8, 0.2, 12, 5.8, z1, top))
    if terrace and terrace_guard:
        g = terrace_guard
        h.add("G_T", "guard", box(0, -3.0, z1, 12, -2.95, z1 + g), box(0, -2.95, z1, 0.05, 0, z1 + g),
              box(11.95, -2.95, z1, 12, 0, z1 + g))
    h.space("S01", "living", "L0", (0.2, 0.2, 11.8, 5.8))
    h.space("S03", "stair", "L0", (6.0, 4.8, run_end, 5.8))
    h.space("S02", "bedroom", "L1", (0.2, 0.2, 11.8, 5.8))
    if terrace:
        h.space("S04", "terrace", "L1", (0.0, -3.0, 12.0, 0.0))
    return h


def three_rooms(kitchen_door=False) -> House:
    """One storey in a row: S01 entrance, S02 living, S03 kitchen; optional outside door to the kitchen."""
    h = House()
    h.level("L0", 0.15)
    h.add("SL0", "slab", box(0, 0, -0.15, 15, 5, 0.15))
    h.add("RF", "roof", box(-0.3, -0.3, 3.0, 15.3, 5.3, 3.2))
    ops = [(2.0, 3.0, 2.3)] + ([(12.0, 13.0, 2.3)] if kitchen_door else [])
    h.add("W_S", "wall", wall(0, 0, 15, 0.2, 0.15, 3.0, ops))
    h.add("W_N", "wall", wall(0, 4.8, 15, 5.0, 0.15, 3.0))
    h.add("W_W", "wall", wall(0, 0.2, 0.2, 4.8, 0.15, 3.0))
    h.add("W_E", "wall", wall(14.8, 0.2, 15, 4.8, 0.15, 3.0))
    h.add("W_I1", "wall", wall(4.9, 0.2, 5.1, 4.8, 0.15, 3.0, [(2.0, 2.9, 2.3)]))
    h.add("W_I2", "wall", wall(9.9, 0.2, 10.1, 4.8, 0.15, 3.0, [(2.0, 2.9, 2.3)]))
    h.space("S01", "entrance", "L0", (0.2, 0.2, 4.9, 4.8))
    h.space("S02", "living", "L0", (5.1, 0.2, 9.9, 4.8), user="family")
    h.space("S03", "kitchen", "L0", (10.1, 0.2, 14.8, 4.8), user="staff")
    return h


def big_house(levels=3, ox=60.0, oy=80.0) -> House:
    """A 24 x 16 m house of `levels` storeys: 8 rooms per floor off a 2.2 m corridor, a stair per floor."""
    h = House(dy=0.0)
    R, N, G = 0.175, 18, 0.27
    zs = [0.15 + k * N * R for k in range(levels)]
    for k, z in enumerate(zs):
        h.level(f"L{k}", round(z, 3))
    X = lambda v: ox + v  # noqa: E731
    Y = lambda v: oy + v  # noqa: E731
    stair_x = [2.0 + 7.0 * k for k in range(levels - 1)]
    run = (N - 1) * G
    for k, z in enumerate(zs):
        sl = [box(X(0), Y(0), z - 0.3, X(24), Y(16), z)]
        if k > 0:   # the hole for the stair arriving from below
            sx = stair_x[k - 1]
            sl = [box(X(0), Y(0), z - 0.3, X(24), Y(14.8), z), box(X(0), Y(14.8), z - 0.3, X(sx), Y(16), z),
                  box(X(sx + run), Y(14.8), z - 0.3, X(24), Y(16), z)]
        h.add(f"SL{k}", "slab", *sl)
        top = z + N * R - 0.3 if k < levels - 1 else z + 2.9
        door_h = z + 2.1
        h.add(f"W{k}_S", "wall", wall(X(0), Y(0), X(24), Y(0.2), z, top, [(X(3), X(4), door_h)] if k == 0 else []))
        h.add(f"W{k}_N", "wall", wall(X(0), Y(15.8), X(24), Y(16), z, top))
        h.add(f"W{k}_W", "wall", wall(X(0), Y(0.2), X(0.2), Y(15.8), z, top))
        h.add(f"W{k}_E", "wall", wall(X(23.8), Y(0.2), X(24), Y(15.8), z, top))
        h.add(f"W{k}_M", "wall", wall(X(0.2), Y(7.0), X(23.8), Y(7.2), z, top,
                                      [(X(2 + 6 * i), X(2.9 + 6 * i), door_h) for i in range(4)]))
        h.add(f"W{k}_C", "wall", wall(X(0.2), Y(13.4), X(23.8), Y(13.6), z, top,
                                      [(X(4 + 6 * i), X(4.9 + 6 * i), door_h) for i in range(4)]))
        for i in range(1, 4):
            h.add(f"W{k}_X{i}", "wall", wall(X(6 * i - 0.1), Y(0.2), X(6 * i + 0.1), Y(13.4), z, top,
                                             [(Y(3), Y(3.9), door_h), (Y(9), Y(9.9), door_h)]))
        for i in range(4):
            h.space(f"S{k}{i}a", "bedroom" if k else "living", f"L{k}", (X(6 * i + 0.2 * (i == 0) + 0.1 * (i > 0)),
                    Y(0.2), X(6 * i + 5.9 + 0.0 * i), Y(7.0)))
            h.space(f"S{k}{i}b", "study", f"L{k}", (X(6 * i + 0.2 * (i == 0) + 0.1 * (i > 0)), Y(7.2),
                    X(6 * i + 5.9), Y(13.4)))
        h.space(f"S{k}C", "circulation", f"L{k}", (X(0.2), Y(13.6), X(23.8), Y(15.8)))
        if k < levels - 1:
            sx = stair_x[k]
            steps = [box(X(sx + (j - 1) * G), Y(14.8), z, X(sx + j * G), Y(15.8), z + j * R) for j in range(1, N)]
            h.add(f"ST{k}", "stair", *steps)
            h.add(f"WST{k}", "wall", box(X(sx), Y(14.6), z, X(sx + run), Y(14.8), zs[k + 1] + 1.0))
            h.add(f"GV{k}", "guard", box(X(sx - 0.05), Y(14.8), zs[k + 1], X(sx), Y(15.8), zs[k + 1] + 1.0))
            h.space(f"S{k}ST", "stair", f"L{k}", (X(sx), Y(14.8), X(sx + run), Y(15.8)))
    zt = zs[-1] + 2.9
    h.add("RF", "roof", box(X(-0.3), Y(-0.3), zt, X(24.3), Y(16.3), zt + 0.2))
    return h
