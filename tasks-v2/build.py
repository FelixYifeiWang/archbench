"""Assemble Harbor task directories (v2) from tasks-v2/<id>/ sources.

    python3 tasks-v2/build.py <out_dir>        (needs numpy, ezdxf, contourpy (ships with matplotlib), pyyaml)

Per task: instruction.md (brief + contract), environment/ (Dockerfile, input/ with the three documents,
site.json and site.dxf), tests/ (site.json, spec/, the grader2 package, test.sh), solution/.
"""
import json
import math
import shutil
import sys
import tomllib
from pathlib import Path

import contourpy
import ezdxf
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
GRADER = ROOT / "archbench" / "grader2"
BASE_IMAGE = "archbench-env:0.2"
INPUT_DOCS = ("brief.md", "site_report.md", "regulations.md")
META = {
    "meadow-villa": {"difficulty": "hard", "derived_from": "Villa Savoye (Le Corbusier, 1931) - hidden from the agent"},
    "stream-retreat": {"difficulty": "hard", "derived_from": "Fallingwater (F. L. Wright, 1937) - hidden from the agent"},
    "city-lot-house": {"difficulty": "medium", "derived_from": "Villa Patio (Enzyme APD, 2017) - hidden from the agent"},
}

TASK_TOML = """schema_version = "1.4"
artifacts = ["/app/output"]

[task]
name = "archbench/{tid}"
version = "0.2.0"
description = "{title}"
authors = []
keywords = ["architecture", "design", "3d-model", "cad-drawings"]

[metadata]
difficulty = "{difficulty}"
category = "architecture-design"
derived_from = "{derived_from}"

[verifier]
timeout_sec = 1800.0
environment_mode = "shared"

[agent]
timeout_sec = 7200.0

[environment]
network_mode = "no-network"
build_timeout_sec = 1200.0
cpus = 1
memory_mb = 4096
"""

TEST_SH = """#!/bin/bash
# Grader v2: measurement and simulation of the submission; writes reward.json and the full report.json.
mkdir -p /logs/verifier; cd /tests && python3 -I /tests/grader2/run.py --spec /tests/spec --site /tests/site.json --output /app/output --report /logs/verifier/report.json --reward /logs/verifier/reward.json; test -s /logs/verifier/reward.json || echo '{"reward": 0.0}' > /logs/verifier/reward.json
"""

SOLVE_SH = """#!/bin/bash
# Reference design (positive control).
set -e
mkdir -p /app/output
python3 /solution/reference/design.py /app/output
"""

NO_SOLVE_SH = """#!/bin/bash
echo "no reference design for this task yet" >&2
exit 1
"""

PLACEHOLDER_SPEC = """# Placeholder: tasks-v2/{tid}/spec/ did not exist when this task was built.
task: {tid}
placeholder: true
"""

COLORS = {"SITE-SURVEY": 7, "SITE-LOT": 2, "SITE-CONTOUR": 8, "SITE-WATER": 5, "SITE-FLOOD": 4, "SITE-FEATURE": 30,
          "SITE-TREE": 3, "SITE-ACCESS": 1, "SITE-STREET": 9, "SITE-NEIGHBOUR": 6, "SITE-BOREHOLE": 40,
          "SITE-SERVICE": 210}


# ---------------------------------------------------------------- site.dxf
class Dxf:
    def __init__(self, text_h: float):
        self.doc = ezdxf.new("R2010")
        self.doc.header["$INSUNITS"] = 6
        self.msp = self.doc.modelspace()
        self.h = text_h

    def layer(self, name: str) -> str:
        if name not in self.doc.layers:
            self.doc.layers.add(name, color=COLORS.get(name, 7 if name.startswith("SITE-LINE") else 34))
        return name

    def poly(self, pts, layer, closed=True, elevation=None):
        attrs = {"layer": self.layer(layer)}
        if elevation is not None:
            attrs["elevation"] = float(elevation)
        self.msp.add_lwpolyline([(float(x), float(y)) for x, y in pts], close=closed, dxfattribs=attrs)

    def text(self, s, xy, layer, scale=1.0):
        self.msp.add_text(str(s), height=self.h * scale,
                          dxfattribs={"layer": self.layer(layer), "insert": (float(xy[0]), float(xy[1]))})

    def lines_of_text(self, rows, xy, layer, scale=1.0):
        for k, row in enumerate(rows):
            self.text(row, (xy[0], xy[1] - k * 1.5 * self.h * scale), layer, scale)

    def circle(self, xy, r, layer):
        self.msp.add_circle((float(xy[0]), float(xy[1])), float(r), dxfattribs={"layer": self.layer(layer)})

    def line(self, a, b, layer):
        self.msp.add_line((float(a[0]), float(a[1])), (float(b[0]), float(b[1])), dxfattribs={"layer": self.layer(layer)})


def _inside_point(pts):
    from shapely.geometry import Polygon
    p = Polygon(pts).representative_point()
    return p.x, p.y


def _fmt(v):
    return "-" if v is None else f"{v:g}"


def _layer_rows(zone):
    rows = [f"{zone['id']} ({zone['surface']}), min footing depth {_fmt(zone.get('min_footing_depth'))} m"]
    for la in zone["layers"]:
        kpa = "no bearing" if la["allowable_kPa"] is None else f"{la['allowable_kPa']:g} kPa"
        rows.append(f"{la['from_depth']:g}-{_fmt(la['to_depth'])} m: {la['name']}, {kpa}")
    return rows


def _edge_direction(ring, pt):
    """Unit direction of the ring edge nearest to pt."""
    best = None
    n = len(ring)
    for k in range(n):
        a, b = np.asarray(ring[k], float), np.asarray(ring[(k + 1) % n], float)
        ab = b - a
        t = np.clip(np.dot(np.asarray(pt, float) - a, ab) / max(np.dot(ab, ab), 1e-12), 0, 1)
        d = np.linalg.norm(a + t * ab - pt)
        if best is None or d < best[0]:
            best = (d, ab / max(np.linalg.norm(ab), 1e-12))
    return best[1]


def contours(site: dict, interval: float = 0.5):
    """(level, polyline) pairs: contours of the terrain grid every `interval` metres."""
    t = site["terrain"]
    x0, y0 = t["origin"]
    xs = x0 + t["spacing"] * np.arange(t["nx"])
    ys = y0 + t["spacing"] * np.arange(t["ny"])
    z = np.asarray(t["z"], float)
    gen = contourpy.contour_generator(xs, ys, z, line_type=contourpy.LineType.Separate)
    out = []
    lo = math.ceil(z.min() / interval - 1e-9) * interval
    for lev in np.arange(lo, z.max() + 1e-9, interval):
        lev = round(float(lev), 3)
        for seg in gen.lines(lev):
            if len(seg) >= 2:
                out.append((lev, seg))
    return out


def site_dxf(site: dict, path: Path) -> None:
    sa = site["survey_area"]
    ext = max(max(p[0] for p in sa) - min(p[0] for p in sa), max(p[1] for p in sa) - min(p[1] for p in sa))
    d = Dxf(text_h=min(2.0, max(0.2, ext / 120)))
    h = d.h

    d.poly(sa, "SITE-SURVEY")
    d.text("survey area", (sa[0][0] + h, sa[0][1] + h), "SITE-SURVEY")
    if "lot" in site:
        d.poly(site["lot"], "SITE-LOT")
        d.text("lot", (site["lot"][0][0] + h, site["lot"][0][1] + 3 * h), "SITE-LOT")

    for lev, seg in contours(site):
        closed = len(seg) > 2 and np.allclose(seg[0], seg[-1])
        d.poly(seg[:-1] if closed else seg, "SITE-CONTOUR", closed=closed, elevation=lev)
        length = float(np.linalg.norm(np.diff(seg, axis=0), axis=1).sum())
        if abs(lev - round(lev)) < 1e-9 and length > 20 * h:
            mid = seg[len(seg) // 2]
            d.text(f"{lev:+g}", mid, "SITE-CONTOUR", 0.6)

    for zone in site["ground"]:
        layer = f"SITE-GROUND-{zone['id'].upper()}"
        d.poly(zone["polygon"], layer)
        d.lines_of_text(_layer_rows(zone), _inside_point(zone["polygon"]), layer, 0.5)

    for w in site.get("water", []):
        d.poly(w["polygon"], "SITE-WATER")
        d.text(f"{w['id']}: normal z {w['normal_z']:+g}, 100-yr flood z {w['flood_100yr_z']:+g}",
               _inside_point(w["polygon"]), "SITE-WATER", 0.6)
    for f in site.get("flood", []):
        d.poly(f["polygon"], "SITE-FLOOD")
        x0, y0 = min(p[0] for p in f["polygon"]), min(p[1] for p in f["polygon"])
        d.text(f"{f['id']} ({f['kind']}): 100-yr z {f['z_100yr']:+g}", (x0 + h, y0 + 0.3 * h), "SITE-FLOOD", 0.6)

    for ln in site.get("lines", []):
        layer = f"SITE-LINE-{ln['kind'].upper()}"
        d.poly(ln["points"], layer, closed=False)
        label = ln["id"] + ("" if ln.get("z") is None else f" z {ln['z']:+g}")
        a = ln["points"][0]
        d.text(label, (a[0] + h, a[1] + 0.3 * h), layer, 0.6)

    for f in site.get("features", []):
        d.poly(f["polygon"], "SITE-FEATURE")
        rows = [f"{f['id']} ({f['kind']})"]
        if f.get("top_z") is not None:
            rows.append(f"top z {f['top_z']:+g}")
        if f.get("allowable_kPa") is not None:
            rows.append(f"{f['allowable_kPa']:g} kPa")
        d.lines_of_text(rows, _inside_point(f["polygon"]), "SITE-FEATURE", 0.6)

    for t in site.get("trees", []):
        c = (t["x"], t["y"])
        d.circle(c, t["trunk_d"] / 2, "SITE-TREE")
        d.circle(c, t["crown_r"], "SITE-TREE")
        d.text(t["id"], (t["x"] + t["trunk_d"], t["y"] + t["trunk_d"]), "SITE-TREE", 0.5)

    for a in site.get("access", []):
        p = np.asarray(a["point"], float)
        u = _edge_direction(sa, p)
        d.line(p - u * a["width"] / 2, p + u * a["width"] / 2, "SITE-ACCESS")
        d.circle(p, 0.5 * h, "SITE-ACCESS")
        d.text(f"{a['id']} ({a['kind']}): z {a['z']:+g}, width {a['width']:g} m", p + np.array([h, h]), "SITE-ACCESS")

    st = site.get("street")
    if st:
        d.poly(st["polygon"], "SITE-STREET")
        d.text(f"street: crown z {st['crown_z']:+g}, floods to z {st['flood_z']:+g}, right-of-way {st['right_of_way']:g} m",
               _inside_point(st["polygon"]), "SITE-STREET", 0.8)

    for nb in site.get("neighbours", []):
        d.poly(nb["polygon"], "SITE-NEIGHBOUR")
        d.lines_of_text([nb["id"], f"height {nb['height']:g} m on z {nb['base_z']:+g}"],
                        _inside_point(nb["polygon"]), "SITE-NEIGHBOUR", 0.8)
        for w in nb.get("windows", []):
            c = np.asarray(w["center"][:2], float)
            n = np.asarray(w["normal"][:2], float)
            u = np.array([-n[1], n[0]])
            d.line(c - u * w["width"] / 2, c + u * w["width"] / 2, "SITE-NEIGHBOUR")
            d.line(c, c + n * 0.6, "SITE-NEIGHBOUR")
            d.text(f"{w['id']} {w['room']} z {w['center'][2]:g}", c + n * 0.8, "SITE-NEIGHBOUR", 0.5)

    for b in site.get("boreholes", []):
        d.circle((b["x"], b["y"]), 0.4 * h, "SITE-BOREHOLE")
        d.text(b["id"], (b["x"] + 0.6 * h, b["y"]), "SITE-BOREHOLE", 0.6)
    for k, sv in enumerate(site.get("services", [])):
        d.circle(sv["point"], 0.2 * h, "SITE-SERVICE")
        d.text(sv["id"], (sv["point"][0] + 0.4 * h, sv["point"][1] - (1 + k) * 0.8 * h), "SITE-SERVICE", 0.5)

    d.doc.saveas(path)


# ---------------------------------------------------------------- tasks
def _toml_str(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"')


def build_task(tid: str, meta: dict, out: Path, contract: str) -> Path:
    src, dst = HERE / tid, out / tid
    shutil.rmtree(dst, ignore_errors=True)
    env_in = dst / "environment" / "input"
    env_in.mkdir(parents=True)
    (dst / "tests").mkdir()
    (dst / "solution").mkdir()

    brief = (src / "brief.md").read_text()
    title = brief.splitlines()[0].lstrip("# ").strip()
    (dst / "instruction.md").write_text(brief.rstrip() + "\n\n" + contract)
    toml = TASK_TOML.format(tid=tid, title=_toml_str(title), difficulty=meta["difficulty"],
                            derived_from=_toml_str(meta["derived_from"]))
    tomllib.loads(toml)
    (dst / "task.toml").write_text(toml)

    for f in INPUT_DOCS:
        shutil.copy(src / f, env_in / f)
    site = json.loads((src / "site.json").read_text())
    shutil.copy(src / "site.json", env_in / "site.json")
    site_dxf(site, env_in / "site.dxf")
    (dst / "environment" / "Dockerfile").write_text(
        f"FROM {BASE_IMAGE}\nWORKDIR /app\nCOPY input/ /app/input/\nRUN mkdir -p /app/output\n")

    tests = dst / "tests"
    shutil.copy(src / "site.json", tests / "site.json")
    if (src / "spec").is_dir():
        shutil.copytree(src / "spec", tests / "spec")
    else:
        (tests / "spec").mkdir()
        (tests / "spec" / "_placeholder.yaml").write_text(PLACEHOLDER_SPEC.format(tid=tid))
        print(f"  warning: {tid}: no spec/ directory, wrote a placeholder spec")
    for f in sorted((tests / "spec").glob("*.yaml")):
        yaml.safe_load(f.read_text())
    shutil.copytree(GRADER, tests / "grader2",
                    ignore=shutil.ignore_patterns("tests", "__pycache__", "*.pyc", ".pytest_cache"))
    (tests / "test.sh").write_text(TEST_SH)

    sol = dst / "solution"
    if (src / "reference").is_dir():
        shutil.copytree(src / "reference", sol / "reference",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        (sol / "solve.sh").write_text(SOLVE_SH)
    else:
        (sol / "solve.sh").write_text(NO_SOLVE_SH)
        print(f"  warning: {tid}: no reference/ directory, solve.sh exits 1")
    for sh in (tests / "test.sh", sol / "solve.sh"):
        sh.chmod(0o755)
    return dst


def build(out: Path) -> None:
    if not (GRADER / "run.py").exists():
        print(f"  warning: {GRADER / 'run.py'} is missing; test.sh will always give reward 0")
    contract = (HERE / "_shared" / "contract.md").read_text()
    out.mkdir(parents=True, exist_ok=True)
    for tid, meta in META.items():
        print("built", build_task(tid, meta, out, contract))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    build(Path(sys.argv[1]))
