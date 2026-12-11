"""Negative controls for grader v2: break one thing in a good submission and see the right score fall.

    python3 -I archbench/stress2.py <base_output_dir> <site.json> <dest_root>

Runs in the task image (trimesh, ezdxf). Reads the base submission with grader2's own loader, then writes
one folder per variant under <dest_root>, each a complete submission (model.glb, design.json, plans/,
sections/) with a single defect. VARIANTS says which score component each defect should pull down;
calibrate2.py grades them and checks it.
"""
from __future__ import annotations

import copy
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grader2.model import load_submission  # noqa: E402
from grader2.site import Site  # noqa: E402

# name -> (what it breaks, components expected to fall)
VARIANTS = {
    "no_stairs": ("stairs and ramps removed: upper levels cannot be reached", ["walk"]),
    "no_supports": ("columns, beams and foundations removed: loads have no path to the ground", ["structure"]),
    "no_roof": ("roofs removed", ["light"]),
    "glass_to_wall": ("every window and glazed panel made opaque concrete", ["light"]),
    "scaled_1_6": ("the 3D model scaled 1.6x about its centre; drawings and claims unchanged", ["drawings", "rules"]),
    "plans_shifted": ("every floor plan moved 3 m east", ["drawings"]),
    "no_rooms": ("design.json lists no spaces", ["program"]),
    "empty": ("nothing delivered", ["gate"]),
}


def _export(elements: dict, path: Path) -> None:
    import trimesh

    scene = trimesh.Scene()
    for eid, el in elements.items():
        scene.add_geometry(el.mesh, node_name=eid, geom_name=eid)
    path.write_bytes(scene.export(file_type="glb"))


def _copy_drawings(base: Path, dest: Path) -> None:
    for sub in ("plans", "sections"):
        if (base / sub).is_dir():
            shutil.copytree(base / sub, dest / sub, dirs_exist_ok=True)


def _write(dest: Path, base: Path, design: dict, elements: dict) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    _copy_drawings(base, dest)
    (dest / "design.json").write_text(json.dumps(design, indent=1))
    _export(elements, dest / "model.glb")


def _drop(sub, design: dict, types: set) -> tuple[dict, dict]:
    keep = {k: e for k, e in sub.elements.items() if e.type not in types}
    d = copy.deepcopy(design)
    d["elements"] = [e for e in d.get("elements", []) if str(e.get("id")) in keep or str(e.get("id")) not in sub.elements]
    return d, keep


def _shift_dxf(path: Path, dx: float) -> None:
    import ezdxf

    doc = ezdxf.readfile(path)
    for ent in doc.modelspace():
        try:
            ent.translate(dx, 0, 0)
        except (AttributeError, TypeError, NotImplementedError):
            pass
    doc.saveas(path)


def make_variants(base: Path, site_path: Path, root: Path) -> dict:
    site = Site.load(site_path)
    sub = load_submission(base, site)
    if not sub.elements or sub.design is None:
        raise SystemExit(f"base submission does not load: {sub.errors}")
    design = sub.design
    made = {}

    for name, types in (("no_stairs", {"stair", "ramp"}), ("no_supports", {"column", "beam", "foundation"}),
                        ("no_roof", {"roof"})):
        d, keep = _drop(sub, design, types)
        if len(keep) == len(sub.elements):
            continue  # nothing of that type to remove: the control would say nothing
        _write(root / name, base, d, keep)
        made[name] = len(sub.elements) - len(keep)

    glazed = [k for k, e in sub.elements.items() if e.type == "glazing"]
    if glazed:
        els = {k: copy.copy(e) for k, e in sub.elements.items()}
        d = copy.deepcopy(design)
        for e in d.get("elements", []):
            if str(e.get("id")) in glazed:
                e.update(type="wall", material="concrete", layers=[{"material": "concrete", "thickness": 0.2}])
                e.pop("glass", None)
                e.pop("openable", None)
        for k in glazed:
            els[k].type, els[k].material = "wall", "concrete"
        _write(root / "glass_to_wall", base, d, els)
        made["glass_to_wall"] = len(glazed)

    pts = np.vstack([np.asarray(e.mesh.vertices) for e in sub.elements.values()])
    centre = (pts.min(0) + pts.max(0)) / 2
    centre[2] = pts[:, 2].min()  # scale up from the lowest point, so the house still stands on the ground
    els = {}
    for k, e in sub.elements.items():
        e2 = copy.copy(e)
        m = e.mesh.copy()
        m.vertices = (np.asarray(m.vertices) - centre) * 1.6 + centre
        e2.mesh = m
        els[k] = e2
    _write(root / "scaled_1_6", base, design, els)
    made["scaled_1_6"] = len(els)

    _write(root / "plans_shifted", base, design, sub.elements)
    for f in (root / "plans_shifted" / "plans").glob("*.dxf"):
        _shift_dxf(f, 3.0)
    made["plans_shifted"] = len(list((root / "plans_shifted" / "plans").glob("*.dxf")))

    d = copy.deepcopy(design)
    d["spaces"] = []
    _write(root / "no_rooms", base, d, sub.elements)
    made["no_rooms"] = len(design.get("spaces", []))

    (root / "empty").mkdir(parents=True, exist_ok=True)
    made["empty"] = 0
    (root / "variants.json").write_text(json.dumps(
        {k: {"breaks": VARIANTS[k][0], "expect_drop": VARIANTS[k][1], "changed": n} for k, n in made.items()},
        indent=1))
    return made


if __name__ == "__main__":
    print(json.dumps(make_variants(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))))
