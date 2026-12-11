"""Assemble Harbor task directories from tasks/<id>/ sources.

    python tasks/build.py <out_dir>        (run where ezdxf is installed)
"""
import json
import shutil
import sys
from pathlib import Path

import ezdxf
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE_IMAGE = "archbench-env:0.1"
META = {
    "stream-house": {"difficulty": "hard", "derived_from": "Fallingwater (F. L. Wright, 1937) - hidden from the agent"},
    "pilotis-villa": {"difficulty": "hard", "derived_from": "Villa Savoye (Le Corbusier, 1931) - hidden from the agent"},
    "courtyard-house": {"difficulty": "medium", "derived_from": "Villa Patio (Enzyme APD, 2017) - hidden from the agent"},
}

TASK_TOML = """schema_version = "1.4"
artifacts = ["/app/output"]

[task]
name = "archbench/{tid}"
version = "0.1.0"
description = "{title}"
authors = []
keywords = ["architecture", "design", "3d-model", "cad-drawings"]

[metadata]
difficulty = "{difficulty}"
category = "architecture-design"
derived_from = "{derived_from}"

[verifier]
timeout_sec = 900.0
environment_mode = "shared"

[agent]
timeout_sec = 3600.0

[environment]
network_mode = "no-network"
build_timeout_sec = 1200.0
cpus = 1
memory_mb = 4096
"""

TEST_SH = """#!/bin/bash
# Deterministic geometric grader; writes reward.json (+ full report.json).
mkdir -p /logs/verifier
python3 -I /tests/grade.py --spec /tests/spec.yaml --site /tests/site.json --output /app/output \\
  --report /logs/verifier/report.json --reward /logs/verifier/reward.json
test -s /logs/verifier/reward.json || echo '{"reward": 0.0}' > /logs/verifier/reward.json
"""

SOLVE_SH = """#!/bin/bash
# Reference design (positive control): rule-following rooms, walls, slabs, ramps; drawings cut from the model.
set -e
python3 /solution/refgen.py /solution/reference_layout.json /app/output
"""


def site_dxf(site: dict, path: Path) -> None:
    doc = ezdxf.new("R2010")
    doc.header["$INSUNITS"] = 6
    msp = doc.modelspace()
    doc.layers.add("SITE-BOUNDARY", color=7)
    msp.add_lwpolyline(site["boundary"], close=True, dxfattribs={"layer": "SITE-BOUNDARY"})
    for i, (name, poly) in enumerate(site.get("zones", {}).items()):
        layer = f"ZONE-{name.upper()}"
        doc.layers.add(layer, color=3 + i)
        msp.add_lwpolyline(poly, close=True, dxfattribs={"layer": layer})
        x = sum(p[0] for p in poly) / len(poly)
        y = sum(p[1] for p in poly) / len(poly)
        msp.add_text(name, height=1.0, dxfattribs={"layer": layer, "insert": (x, y)})
    ax, ay = site["access"]["point"]
    doc.layers.add("SITE-ACCESS", color=1)
    msp.add_circle((ax, ay), 1.0, dxfattribs={"layer": "SITE-ACCESS"})
    msp.add_text("access", height=1.0, dxfattribs={"layer": "SITE-ACCESS", "insert": (ax + 1.5, ay)})
    doc.saveas(path)


def build(out: Path) -> None:
    contract = (HERE / "_shared" / "contract.md").read_text()
    for tid, meta in META.items():
        src, dst = HERE / tid, out / tid
        shutil.rmtree(dst, ignore_errors=True)
        (dst / "environment" / "input").mkdir(parents=True)
        (dst / "tests").mkdir()
        (dst / "solution").mkdir()
        brief = (src / "brief.md").read_text()
        title = brief.splitlines()[0].lstrip("# ").replace("Design brief: ", "")
        (dst / "instruction.md").write_text(brief.rstrip() + "\n\n" + contract)
        (dst / "task.toml").write_text(TASK_TOML.format(tid=tid, title=title, **meta))
        site = json.loads((src / "site.json").read_text())
        shutil.copy(src / "site.json", dst / "environment" / "input" / "site.json")
        site_dxf(site, dst / "environment" / "input" / "site.dxf")
        (dst / "environment" / "Dockerfile").write_text(
            f"FROM {BASE_IMAGE}\nWORKDIR /app\nCOPY input/ /app/input/\nRUN mkdir -p /app/output\n")
        for f in ("spec.yaml", "site.json"):
            shutil.copy(src / f, dst / "tests" / f)
        shutil.copy(ROOT / "archbench" / "grader" / "grade.py", dst / "tests" / "grade.py")
        (dst / "tests" / "test.sh").write_text(TEST_SH)
        shutil.copy(ROOT / "archbench" / "refgen.py", dst / "solution" / "refgen.py")
        shutil.copy(src / "reference_layout.json", dst / "solution" / "reference_layout.json")
        (dst / "solution" / "solve.sh").write_text(SOLVE_SH)
        for sh in (dst / "tests" / "test.sh", dst / "solution" / "solve.sh"):
            sh.chmod(0o755)
        yaml.safe_load((dst / "tests" / "spec.yaml").read_text())
        print("built", dst)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
