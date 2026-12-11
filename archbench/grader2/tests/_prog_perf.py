"""Timing on the real meadow site: a drive-through garage 100 m from the gate, a covered entrance. Not a test.

    infra/gtest.sh python3 archbench/grader2/tests/_prog_perf.py
"""
import sys
import tempfile
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent))
from _prog_helpers import Build, box  # noqa: E402
from archbench.grader2 import program, vehicle  # noqa: E402
from archbench.grader2.site import Site  # noqa: E402

T = Path(__file__).resolve().parents[3] / "tasks-v2" / "meadow-villa"
site = Site.load(T / "site.json")
spec = {}
for f in ("program.yaml", "vehicle.yaml"):
    spec.update(yaml.safe_load((T / "spec" / f).read_text()))
g = float(site.ground_z(80, 100))
b = Build([{"id": "L0", "name": "Ground", "elevation": round(g + 0.1, 2), "floor_to_floor": 3.0}])
e = g + 0.1
b.el("slab", box(70.0, 100.0, g - 0.2, 80.0, 107.0, e), material="concrete")
for x0, x1 in ((69.8, 70.0), (80.0, 80.2)):
    b.el("wall", box(x0, 100.0, e, x1, 107.0, e + 2.8), material="masonry")
b.el("roof", box(69.8, 95.0, e + 2.8, 90.0, 107.0, e + 3.0), material="concrete")
b.space("G1", "garage", [(70.0, 100.0), (80.0, 100.0), (80.0, 107.0), (70.0, 107.0)], level="L0", cars=3)
b.el("slab", box(82.0, 100.0, g - 0.2, 88.0, 106.0, e), material="concrete")
b.walled_room(82.0, 100.0, 88.0, 106.0, level="L0")
b.space("H1", "entrance", [(82.0, 100.0), (88.0, 100.0), (88.0, 106.0), (82.0, 106.0)], level="L0", user="shared")
b.door((84.5, 99.9), (85.5, 99.9))
out = Path(tempfile.mkdtemp())
sub = b.load(out / "m", site)
for mod in (vehicle, program):
    t = time.time()
    checks = mod.run(sub, site, spec)
    print(f"--- {mod.__name__}: {time.time() - t:.1f} s")
    for c in checks:
        print(f"{c.group:12s} {c.score:.2f} {c.name}: {c.detail[:300]}")

# ---- city: a carport for two at the front of the lot, the other car parked
T = Path(__file__).resolve().parents[3] / "tasks-v2" / "city-lot-house"
site = Site.load(T / "site.json")
spec = yaml.safe_load((T / "spec" / "vehicle.yaml").read_text())
b = Build([{"id": "L0", "name": "Ground", "elevation": 0.35, "floor_to_floor": 3.2}])
b.el("site", box(0.2, 0.0, 0.0, 12.0, 7.0, 0.15), material="concrete")
b.el("wall", box(0.0, 7.0, 0.0, 12.2, 7.2, 3.0), material="masonry")
for x in (0.2, 11.8):
    b.el("column", box(x - 0.1, 0.5, 0.15, x + 0.1, 0.7, 2.8), material="concrete")
b.el("roof", box(0.0, 0.0, 2.8, 12.2, 7.2, 3.0), material="concrete")
b.space("P1", "carport", [(0.4, 0.2), (11.6, 0.2), (11.6, 7.0), (0.4, 7.0)], level="L0", cars=2)
sub = b.load(out / "c", site)
t = time.time()
for c in vehicle.run(sub, site, spec):
    print(f"{c.group:12s} {c.score:.2f} {c.name}: {c.detail[:500]}")
print(f"--- city vehicle {time.time() - t:.1f} s")
