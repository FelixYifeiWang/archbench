"""Stress test: submissions that follow the file contract but are plainly bad buildings.

v1 grades every one of these near 1.0 (see docs/infra-design.md, "Known blind spots").
A v2 grader should push each of them well below the reference.

    python -m archbench.stress <repo> <workdir>
"""
import copy
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml

repo, work = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(repo))
from archbench import refgen  # noqa: E402
from archbench.grader.grade import grade, model_cut_points  # noqa: E402

TASKS = ("stream-house", "pilotis-villa", "courtyard-house")


def openings_report(out: Path, layout: dict) -> str:
    """How many enclosed rooms have a >=0.7 m gap in the model walls at +1.2 m (i.e. a real door)."""
    import trimesh
    from scipy.spatial import cKDTree
    from shapely.geometry import box, Polygon

    mesh = trimesh.load(out / "model.glb", force="mesh", process=False)
    levels = {lv["id"]: lv for lv in layout["levels"]}
    n = with_gap = 0
    for sp in layout["spaces"]:
        if sp["type"] in refgen.OPEN_TYPES or sp["type"] in ("ramp", "stair"):
            continue
        n += 1
        p = box(*sp["rect"]) if "rect" in sp else Polygon(sp["poly"])
        cut = model_cut_points(mesh, levels[sp["level"]]["elevation"] + 1.2)
        ring = np.asarray(p.exterior.coords)
        pts = np.vstack([a + (b - a) * t for a, b in zip(ring[:-1], ring[1:]) for t in np.linspace(0, 1, 50)[:-1][:, None]])
        d, _ = cKDTree(cut).query(pts)
        free = d > 0.35
        # longest run of free boundary samples, in metres
        step = p.exterior.length / len(pts)
        run = best = 0
        for f in np.concatenate([free, free]):
            run = run + 1 if f else 0
            best = max(best, run)
        with_gap += best * step >= 0.7
    return f"{with_gap}/{n} enclosed rooms have a door-sized opening in the model walls"


def stair_surface(out: Path) -> float:
    """m2 of 25-45 deg upward surface or horizontal tread-sized faces stacked as steps: crude, report sloped only."""
    import trimesh

    mesh = trimesh.load(out / "model.glb", force="mesh", process=False)
    nz = mesh.face_normals[:, 2]
    ang = np.degrees(np.arccos(np.clip(np.abs(nz), 0, 1)))
    return float(mesh.area_faces[(ang >= 3) & (ang <= 45) & (nz > 0)].sum())


def pitched_plate(x0, y0, x1, y1, z0, deg):
    import trimesh

    dz = (y1 - y0) * np.tan(np.radians(deg))
    top = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0 + dz), (x0, y1, z0 + dz)]
    pts = np.array(top + [(x, y, z - 0.1) for x, y, z in top])
    return trimesh.convex.convex_hull(pts)


def rebuild_model(out: Path, layout: dict, extra=()):
    import trimesh

    mesh = refgen.build_model(layout)
    parts = [mesh] + list(extra)
    trimesh.Scene([trimesh.util.concatenate(parts)]).export(out / "model.glb")


def variants(task: str, layout: dict):
    """yield (name, what it shows, builder(out))"""
    yield "reference", "positive control as shipped", lambda out: (refgen.write_outputs(layout, out), layout)[1]

    def low_ceilings(out):
        lay = copy.deepcopy(layout)
        lv = sorted(lay["levels"], key=lambda l: l["elevation"])
        # keep the first elevation (task checks pin it), squash every storey to 1.9 m
        el = lv[0]["elevation"]
        if task == "pilotis-villa":  # main floor must stay at 3.0-4.2 m
            lv[0]["floor_to_floor"] = 3.5
        for i, l in enumerate(lv):
            l["elevation"] = round(el, 3)
            if not (task == "pilotis-villa" and i == 0):
                l["floor_to_floor"] = 1.9
            el += l["floor_to_floor"]
        if task == "pilotis-villa":
            e = {l["id"]: l["elevation"] for l in lv}
            mid = (e["L1"] + e["L2"]) / 2
            for r in lay["ramps"][3:]:
                r["z"] = [e["L1"] if z == 3.5 else mid if z == 5.1 else e["L2"] for z in r["z"]]
        refgen.write_outputs(lay, out)
        return lay
    yield "1.9 m storeys", "rooms 1.6 m high inside (nobody can stand)", low_ceilings

    if task == "pilotis-villa":
        def no_columns(out):
            lay = copy.deepcopy(layout)
            lay["columns"] = []
            refgen.write_outputs(lay, out)
            return lay
        yield "no columns", "main floor floats over the open ground floor", no_columns

        def roof_ramp(out):
            lay = copy.deepcopy(layout)
            lay["ramps"] = []  # no ramp at all in the model
            refgen.write_outputs(lay, out)
            # a 6-degree pitched canopy on the roof, 6 x 5 m, instead of a ramp
            rebuild_model(out, lay, [pitched_plate(42, 42, 48, 47.5, 9.75, 6)])
            return lay
        yield "ramp -> pitched canopy", "no ramp in the model; a sloped roof plate satisfies the ramp check", roof_ramp

    if task == "stream-house":
        def terraces_not_built(out):
            refgen.write_outputs(layout, out)
            lay = copy.deepcopy(layout)
            lay["spaces"] = [s for s in lay["spaces"] if s["type"] != "terrace"]
            rebuild_model(out, lay)
            return layout
        yield "terraces only drawn", "terraces in plans/design.json, no terrace slab in the model", terraces_not_built

    if task != "pilotis-villa":
        yield "stair is a sealed box", "stairs are walled boxes with a flat floor, no treads (as reference)", lambda out: (refgen.write_outputs(layout, out), layout)[1]


def main():
    rows = []
    for task in TASKS:
        tdir = repo / "tasks" / task
        spec = yaml.safe_load((tdir / "spec.yaml").read_text())
        site = json.loads((tdir / "site.json").read_text())
        layout = json.loads((tdir / "reference_layout.json").read_text())
        for name, why, build in variants(task, layout):
            out = work / task / name.replace(" ", "_").replace(">", "")
            shutil.rmtree(out, ignore_errors=True)
            out.mkdir(parents=True)
            used = build(out)
            rep = grade(spec, site, out)
            fails = [f"{c['name']}={c['score']:.2f}" for c in rep["checks"] if c["score"] < 0.999]
            rows.append({"task": task, "variant": name, "why": why, "score": rep["score"],
                         "openings": openings_report(out, used), "sloped_m2": round(stair_surface(out), 1),
                         "below_1": fails})
            print(f"{task:16} {rep['score']:.3f}  {name:24} | {rows[-1]['openings']} | sloped {rows[-1]['sloped_m2']} m2 | lost on: {', '.join(fails) or '-'}")
    (work / "adversarial.json").write_text(json.dumps(rows, indent=2))


main()
