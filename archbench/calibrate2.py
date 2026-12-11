"""Calibrate grader v2 on one task: grade a base submission and its stress variants, check each defect
pulls down the component it should.

    python3 -I archbench/calibrate2.py --base <output_dir> --site site.json --spec spec_dir \
        --work <scratch_dir> --out calibration.json [--label "reference"]

Runs in the task image. A variant passes when every expected component falls by at least MIN_DROP below
the base (the gate variant passes when its score is 0), and its overall score is below the base's.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grader2.run import grade, load_spec  # noqa: E402
from grader2.site import Site  # noqa: E402
from stress2 import make_variants  # noqa: E402

MIN_DROP = 0.05


def _summary(rep: dict) -> dict:
    return {"score": rep.get("score", 0.0), "measured": rep.get("score_measured", rep.get("score", 0.0)),
            "components": rep.get("components", {}), "gate": (rep.get("gate") or {}).get("passed", False),
            "seconds": (rep.get("timings_s") or {}).get("total")}


def calibrate(base: Path, site_path: Path, spec_dir: Path, work: Path, label: str) -> dict:
    site = Site.load(site_path)
    spec = load_spec(spec_dir)
    base_rep = _summary(grade(spec, site, base))
    made = make_variants(base, site_path, work)
    info = json.loads((work / "variants.json").read_text())
    out = {"base": {"label": label, **base_rep}, "variants": {}}
    for name in made:
        rep = _summary(grade(spec, site, work / name))
        expect = info[name]["expect_drop"]
        if expect == ["gate"]:
            ok = rep["score"] == 0.0
            drops = {}
        else:
            drops = {c: round(base_rep["components"].get(c, 0.0) - rep["components"].get(c, 0.0), 4) for c in expect}
            ok = all(d >= MIN_DROP for d in drops.values()) and rep["score"] < base_rep["score"]
        out["variants"][name] = {"breaks": info[name]["breaks"], "expect_drop": expect, "drops": drops,
                                 "ok": ok, **rep}
    out["passed"] = sum(v["ok"] for v in out["variants"].values())
    out["total"] = len(out["variants"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, type=Path)
    ap.add_argument("--site", required=True, type=Path)
    ap.add_argument("--spec", required=True, type=Path)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--label", default="base")
    a = ap.parse_args()
    res = calibrate(a.base, a.site, a.spec, a.work, a.label)
    a.out.write_text(json.dumps(res, indent=1))
    print(f"{a.label}: base {res['base']['score']:.3f}; {res['passed']}/{res['total']} variants fall as expected")
    for k, v in res["variants"].items():
        print(f"  {'ok ' if v['ok'] else 'BAD'} {k:<14} {v['score']:.3f} drops={v['drops']}")


if __name__ == "__main__":
    main()
