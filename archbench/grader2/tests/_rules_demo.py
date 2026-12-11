"""Print every rules check on a small two-storey box house per task (manual inspection, not a test)."""
import sys
import tempfile
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _rules_helpers import ROOT, box, make_site, sloped_slab, write_submission  # noqa: E402

from archbench.grader2 import rules  # noqa: E402

LAY = [{"material": "render", "thickness": 0.015}, {"material": "masonry", "thickness": 0.20},
       {"material": "mineral_wool", "thickness": 0.16}, {"material": "render", "thickness": 0.015}]

from archbench.grader2.site import Site  # noqa: E402

REAL = "--real" in sys.argv   # use the tasks' own site.json
for task, site, (x0, y0) in (("meadow-villa", make_site(160, 160), (70, 70)), ("stream-retreat", make_site(80, 70), (20, 36)),
                             ("city-lot-house", make_site(12.2, 25.0, lot=True, street=True, z=0.15), (0, 4))):
    if REAL:
        site = Site.load(ROOT / "tasks-v2" / task / "site.json")
    spec = yaml.safe_load((ROOT / "tasks-v2" / task / "spec" / "rules.yaml").read_text())
    t = 0.39
    x1, y1 = x0 + 12.2 if task.startswith("city") else x0 + 12, y0 + 10
    els = []
    for k, z in enumerate((0.15, 3.35)):
        h = 3.0
        els += [{"id": f"W{k}a", "type": "wall", "material": "masonry", "layers": LAY, "mesh": box(x0, y0, z + 0.2, x1, y0 + t, z + h)},
                {"id": f"W{k}b", "type": "wall", "material": "masonry", "layers": LAY, "mesh": box(x0, y1 - t, z + 0.2, x1, y1, z + h)},
                {"id": f"W{k}c", "type": "wall", "material": "masonry", "layers": LAY, "mesh": box(x0, y0 + t, z + 0.2, x0 + t, y1 - t, z + h)},
                {"id": f"W{k}d", "type": "wall", "material": "masonry", "layers": LAY, "mesh": box(x1 - t, y0 + t, z + 0.2, x1, y1 - t, z + h)},
                {"id": f"S{k}", "type": "slab", "material": "concrete", "mesh": box(x0, y0, z, x1, y1, z + 0.2)}]
    els += [{"id": "R1", "type": "roof", "material": "concrete", "mesh": sloped_slab(x0, y0, x1, y1, 6.35, 0.3, -0.03)},
            {"id": "F1", "type": "foundation", "material": "concrete", "mesh": box(x0, y0, -1.0, x1, y1, 0.15)},
            {"id": "P1", "type": "site", "material": "stone", "what": "terrace", "mesh": box(x0, y0 - 3, 0.0, x1, y0, 0.15)},
            {"id": "T1", "type": "fixture", "what": "water tank", "capacity_l": 2000, "material": "steel",
             "mesh": box(x0 + 2, y0 + 2, 6.9, x0 + 3.5, y0 + 3.5, 8.0)},
            {"id": "SR1", "type": "fixture", "what": "sumur resapan", "capacity_l": 3000, "material": "concrete",
             "mesh": box(x1 - 2, y1 + 3, -2.0, x1 - 0.8, y1 + 4.2, 0.1)}]
    sp = [{"id": f"S0{k}", "type": "living", "level": f"L{k}", "polygon": [[x0 + t, y0 + t], [x1 - t, y0 + t], [x1 - t, y1 - t], [x0 + t, y1 - t]]}
          for k in range(2)]
    levels = [{"id": "L0", "elevation": 0.35}, {"id": "L1", "elevation": 3.55}]
    sub = write_submission(Path(tempfile.mkdtemp()), els, sp, levels=levels, site=site)
    t0 = time.time()
    cs = rules.run(sub, site, spec)
    print(f"== {task} ({time.time() - t0:.2f} s), building_height = {rules.building_height(sub, site, spec):.2f}")
    for c in cs:
        print(f"  {c.score:.2f} w{c.weight:g} {c.name}: {c.detail[:330]}")
