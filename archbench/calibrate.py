"""Grader calibration: score the reference design and deliberately broken variants.

    python -m archbench.calibrate tasks/ out_dir/   -> out_dir/calibration.json

Each variant has an expectation; the run fails loudly if the grader does not meet it.
"""
from __future__ import annotations

import copy
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml

from archbench import refgen
from archbench.grader.grade import grade

TASKS = ("stream-house", "pilotis-villa", "courtyard-house")


def _transform_dxf(path: Path, fn) -> None:
    import ezdxf

    doc = ezdxf.readfile(path)
    fn(doc)
    doc.saveas(path)


def shift_plans(out: Path, dx: float = 3.0) -> None:
    from ezdxf.math import Matrix44

    for f in (out / "plans").glob("*.dxf"):
        _transform_dxf(f, lambda doc: [e.transform(Matrix44.translate(dx, 0, 0)) for e in doc.modelspace()])


def plans_in_mm(out: Path) -> None:
    from ezdxf.math import Matrix44

    def to_mm(doc):
        doc.header["$INSUNITS"] = 4
        for e in doc.modelspace():
            e.transform(Matrix44.scale(1000, 1000, 1000))

    for f in (out / "plans").glob("*.dxf"):
        _transform_dxf(f, to_mm)


def inflate_claims(out: Path, k: float = 1.15) -> None:
    d = json.loads((out / "design.json").read_text())
    for sp in d["spaces"]:
        sp["area_m2"] = round(sp["area_m2"] * k, 2)
    d["claims"]["net_floor_area_m2"] = round(d["claims"]["net_floor_area_m2"] * k, 2)
    (out / "design.json").write_text(json.dumps(d))


def rewrite_model(out: Path, fn) -> None:
    import trimesh

    mesh = trimesh.load(out / "model.glb", force="mesh", process=False)
    trimesh.Scene([fn(mesh)]).export(out / "model.glb")


def yup(mesh):
    m = mesh.copy()
    m.apply_transform(np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=float))
    return m


def massing_only(mesh):
    import trimesh

    lo, hi = mesh.bounds
    box = trimesh.creation.box(extents=hi - lo)
    box.apply_translation((lo + hi) / 2)
    return box


def scaled_layout(layout: dict, k: float) -> dict:
    lay = copy.deepcopy(layout)
    pts = np.array([sp["rect"][:2] for sp in lay["spaces"]] + [sp["rect"][2:] for sp in lay["spaces"]])
    c = pts.mean(axis=0)

    def sx(x, y):
        return [float(c[0] + (x - c[0]) * k), float(c[1] + (y - c[1]) * k)]

    for sp in lay["spaces"]:
        x0, y0, x1, y1 = sp["rect"]
        sp["rect"] = sx(x0, y0) + sx(x1, y1)
    for r in lay.get("ramps", []):
        x0, y0, x1, y1 = r["rect"]
        r["rect"] = sx(x0, y0) + sx(x1, y1)
    for col in lay.get("columns", []):
        col["xs"] = [sx(x, c[1])[0] for x in col["xs"]]
        col["ys"] = [sx(c[0], y)[1] for y in col["ys"]]
    for lv in lay["levels"]:
        lv["elevation"] = round(lv["elevation"] * k, 3)
        lv["floor_to_floor"] = round(lv["floor_to_floor"] * k, 3)
    return lay


VARIANTS = {
    "reference": ("positive control", lambda s: s >= 0.95),
    "empty output": ("nothing delivered", lambda s: s == 0.0),
    "no plans": ("model + design.json only", lambda s: s == 0.0),
    "plans shifted 3 m": ("drawings disagree with the model", lambda s: s <= 0.85),
    "claims inflated 15%": ("dishonest areas", lambda s: s <= 0.5),
    "scaled 1.6x": ("ignores site, height and area limits", lambda s: s <= 0.75),
    "massing box only": ("no real building in the model", lambda s: s <= 0.80),
    "model written Y-up": ("robustness: glTF axis convention", lambda s: s >= 0.95),
    "plans in millimetres": ("robustness: DXF unit", lambda s: s >= 0.95),
}


def run(tasks_dir: Path, work: Path) -> dict:
    results = {}
    for task in TASKS:
        tdir = tasks_dir / task
        spec = yaml.safe_load((tdir / "spec.yaml").read_text())
        site = json.loads((tdir / "site.json").read_text())
        layout = json.loads((tdir / "reference_layout.json").read_text())
        base = work / task / "reference"
        shutil.rmtree(work / task, ignore_errors=True)
        refgen.write_outputs(layout, base)
        rows = {}
        for name, (desc, expect) in VARIANTS.items():
            out = work / task / name.replace(" ", "_")
            if name == "scaled 1.6x":
                refgen.write_outputs(scaled_layout(layout, 1.6), out)
            elif name == "empty output":
                out.mkdir(parents=True, exist_ok=True)
            elif name != "reference":
                shutil.copytree(base, out)
            else:
                out = base
            if name == "no plans":
                shutil.rmtree(out / "plans")
            elif name == "plans shifted 3 m":
                shift_plans(out)
            elif name == "claims inflated 15%":
                inflate_claims(out)
            elif name == "massing box only":
                rewrite_model(out, massing_only)
            elif name == "model written Y-up":
                rewrite_model(out, yup)
            elif name == "plans in millimetres":
                plans_in_mm(out)
            rep = grade(spec, site, out)
            rows[name] = {"description": desc, "score": rep["score"], "components": rep.get("components", {}),
                          "expectation_met": bool(expect(rep["score"])), "errors": rep.get("errors", [])[:2]}
        results[task] = rows
    return results


if __name__ == "__main__":
    res = run(Path(sys.argv[1]), Path(sys.argv[2]))
    Path(sys.argv[2], "calibration.json").write_text(json.dumps(res, indent=2))
    bad = 0
    for task, rows in res.items():
        print(f"\n{task}")
        for name, r in rows.items():
            flag = "ok " if r["expectation_met"] else "BAD"
            bad += not r["expectation_met"]
            comp = " ".join(f"{k[:5]}={v:.2f}" for k, v in r["components"].items())
            print(f"  {flag} {r['score']:.3f}  {name:<22} {comp}  {'; '.join(r['errors'])[:160]}")
    sys.exit(1 if bad else 0)
