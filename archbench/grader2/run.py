"""Grade one submission with every grader module and write report.json and reward.json.

    python3 -m grader2.run --spec spec.yaml --site site.json --output /app/output \
        --report report.json --reward reward.json [--style style.json]

Grader v3.1 reads the result like a plan review and reports two numbers, as Agents' Last Exam does
(IMPLEMENTATION_PLAN.md Stage 13):

- Every check has a severity: life-safety (structure, falls, escape), code (the rest of the regulations), brief
  (what the clients asked for), drawings (consistency and completeness), honesty, inconclusive (the check could
  not decide; left out), or info (not scored).
- A life-safety or code check passes only when the requirement is fully met (the module's `passed`, else a score of
  1): the worst room, member or step governs, as in a real review.
- Pass: the permit is granted, i.e. no life-safety check fails and at most `max_conditions` code checks fail
  (verdict "approved" or "conditions"; "rejected" otherwise).
- Score in [0, 1]: a weighted checklist. Each category is the weighted mean of its checks (life-safety and code
  checks count 1 or 0; brief and drawings checks keep their own 0..1 score), and the categories are weighted
  life-safety 0.40, code 0.20, brief 0.30, drawings 0.10 (spec scoring.category_weights). Capped at 0.5 when
  fewer than 80% of the claims are within tolerance; 0 when the deliverables are missing (the gate).
- The LLM style judge is reported beside the score, never inside it.

Grader v5.0 (rule review 2026-12-12, web2/evaluation-rules.json), when the task spec has a table:
- Every life-safety and code check has a decision in spec/safety.yaml (safety.py), from three findings: was the
  rule told to the model, is it measured exactly, is it serious. block: a failure rejects. block-gross: structural
  strength, rejects only at twice the limit (Check.ratio). score: a failure is a condition. drop: a note.
- Verdict: "rejected" if any blocking failure, else "conditions" if any check fails, else "approved". Pass =
  approved or conditions. There is no cap on the number of conditions.
- NOT_VERIFIED (the module could not decide) and NOT_APPLICABLE never block and are left out of the score.

Grader 5.2, category gates (WatchYourSTEP's category-level gating, Agents' Last Exam's gate-and-score):
- A blocking failure (safety.blocks: a block check that fails, a block-gross one at its gross factor, or either failed
  as incomplete) sets its whole category, life-safety or code, to 0. The verdict rules are unchanged; the gate takes
  the place of the check's own 0 in its category's share, so the failure is not charged twice, and it never reaches
  another category. Brief and drawings keep their partial credit; conditions count as before.
- A blocking check the grader could not decide is "needs review": never blocks, left out of the score, listed apart.

Grader 5.3, completeness: life-safety and code are each multiplied by the share of the brief's required spaces that
are built (completeness: matched in design.json, drawn as a room polygon, and some element over or under it), so a
design cannot keep that credit by building less: checks pass trivially on what is not there. The brief and drawings
are not scaled. Unknown completeness (no requirement list, or a module could not run) scales nothing.
"""
from __future__ import annotations

import argparse
import gc
import importlib
import json
import sys
import time
import traceback
from pathlib import Path

if __package__ in (None, ""):  # run as a script (python3 -I .../grader2/run.py): import the package by path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    importlib.import_module(Path(__file__).resolve().parent.name)
    __package__ = Path(__file__).resolve().parent.name

from .model import Check, clamp01, load_submission  # noqa: E402

MODULES = ("program", "walk", "light", "structure", "rules", "vehicle", "drawings")
# caches a module leaves on the submission that no later module reads: freed after it, so that a large design's walk
# graph and structural takedown are not held while the next module runs (the task container has a memory limit)
DROP_AFTER = {"walk": ("_nav",), "structure": ("_structure_cache",)}
DEFAULT_WEIGHTS = {"walk": 0.16, "light": 0.13, "structure": 0.16, "rules": 0.12, "program": 0.18,
                   "vehicle": 0.05, "drawings": 0.12}
DEFAULT_STYLE_WEIGHT = 0.08
HONESTY_MIN, HONESTY_CAP = 0.80, 0.50
GROUP_OF = {"consistency": "drawings", "completeness": "drawings"}


def load_spec(path: Path) -> dict:
    import yaml

    path = Path(path)
    if path.is_dir():
        spec: dict = {}
        for f in sorted(path.glob("*.yaml")):
            part = yaml.safe_load(f.read_text()) or {}
            for k, v in part.items():
                if isinstance(v, dict) and isinstance(spec.get(k), dict):
                    spec[k].update(v)
                else:
                    spec[k] = v
        return spec
    return yaml.safe_load(path.read_text()) or {}


def _group(c: Check) -> str:
    return GROUP_OF.get(c.group, c.group)


def _mean(checks: list) -> float | None:
    w = sum(c.weight for c in checks)
    return sum(clamp01(c.score) * c.weight for c in checks) / w if w > 0 else None


def honesty_share(checks: list) -> float | None:
    """Mean score of the honesty checks that could be verified (NOT_VERIFIED ones are left out, as everywhere in
    the score); None when there is none, and then no cap applies."""
    return _mean([c for c in checks if c.outcome != "NOT_VERIFIED"])


def _find(checks: list, prefix: str) -> float | None:
    for c in checks:
        if c.name.lower().startswith(prefix):
            return clamp01(c.score)
    return None


from .safety import LIFE_SAFETY, SEVERITIES as SAFETY_SEVERITIES  # noqa: E402
from . import safety as safety_gate  # noqa: E402
BANDS = {"rejected": (0.0, 0.3), "conditions": (0.3, 0.3), "approved": (0.6, 0.4)}   # v3.0, kept for reference
CATEGORY_WEIGHTS = {"life-safety": 0.40, "code": 0.20, "brief": 0.30, "drawings": 0.10}
GATED = ("life-safety", "code")   # grader 5.2: a blocking failure sets the whole category to 0


def severity(c: Check) -> str:
    """The check's severity: its module's, or from the table and its source."""
    if c.severity in SAFETY_SEVERITIES or c.severity == "info" or (c.outcome and c.severity in ("life-safety", "code")):
        return c.severity        # set by the regulatory review (safety.py), or a check made a note
    if c.weight <= 0 or "(informative)" in c.name:
        return "info"
    if c.name.endswith("module failed to run"):
        return "error"
    if c.group == "honesty":
        return "honesty"
    if c.group in ("consistency", "completeness"):
        return "drawings"
    if c.severity:
        return c.severity
    n = c.name.lower()
    if any(n.startswith(k) for k in LIFE_SAFETY.get(c.group, ())):
        return "life-safety"
    src = (c.source or "").lower()
    if src.startswith("regulations") or (src == "site" and c.group in ("rules", "structure")):
        return "code"
    return "brief"


def passed(c: Check) -> bool:
    return bool(c.passed) if c.passed is not None else clamp01(c.score) >= 0.999


def review_v5(checks: list) -> dict:
    """Verdict and comments under grader v5.0 (safety.py decisions): only a blocking failure rejects."""
    comments = []
    n = {"blocking": 0, "conditions": 0, "not_verified": 0, "needs_review": 0}
    failed = {"life-safety": 0, "code": 0}
    for c in checks:
        sev = severity(c)
        if c.disposition in safety_gate.DECISIONS:
            if sev == "not-verified":
                n["not_verified"] += 1
                review_it = bool((c.admission or {}).get("needs_review"))
                n["needs_review"] += review_it
                comments.append({"severity": "needs review" if review_it else "not verified", "group": c.group,
                                 "clause": c.name, "source": c.source, "text": c.detail[:300]})
            elif sev in failed and not passed(c):
                failed[sev] += 1
                kind = "blocking" if safety_gate.blocks(c) else "condition"
                n["blocking" if kind == "blocking" else "conditions"] += 1
                text = c.detail[:400]
                if (c.admission or {}).get("incomplete"):
                    text = ("incomplete: the design does not give what the delivery contract asks for, so this "
                            "cannot be checked: " + c.admission["incomplete"])
                elif c.disposition == "block-gross" and c.ratio is not None:
                    text = f"worst element at {c.ratio:.2f} x the limit (rejects at {c.admission.get('gross_factor', 2.0):g} x). " + text
                comments.append({"severity": kind, "category": sev, "group": c.group, "clause": c.name,
                                 "source": c.source, "text": text[:420]})
            elif sev == "info" and c.disposition == "drop" and c.outcome == "FAIL":
                comments.append({"severity": "note", "group": c.group, "clause": c.name, "source": c.source,
                                 "text": "not scored (" + str((c.admission or {}).get("reason", "dropped")) + "): "
                                 + c.detail[:250]})
        elif sev == "inconclusive":
            comments.append({"severity": "not verified", "group": c.group, "clause": c.name, "source": c.source,
                             "text": "the check could not decide: " + c.detail[:300]})
        elif sev == "brief" and clamp01(c.score) < 0.7:
            comments.append({"severity": "brief", "group": c.group, "clause": c.name, "source": c.source,
                             "text": c.detail[:300]})
    order = {"blocking": 0, "condition": 1, "needs review": 2, "not verified": 3, "note": 4, "brief": 5}
    comments.sort(key=lambda d: (order[d["severity"]], d.get("category") != "life-safety"))
    verdict = "rejected" if n["blocking"] else "conditions" if n["conditions"] else "approved"
    return {"verdict": verdict, "passed": verdict != "rejected", "blocking_failed": n["blocking"],
            "conditions": n["conditions"], "not_verified": n["not_verified"], "needs_review": n["needs_review"],
            "life_safety_failed": failed["life-safety"], "code_failed": failed["code"], "comments": comments}


def review(checks: list, max_conditions: int = 3) -> dict:
    """Verdict and comments, as a plan review letter.

    Rule revision 2026-12-11 (when the spec has a safety table, so checks carry outcomes): only a verified
    life-safety failure (outcome FAIL) rejects; a life-safety requirement that is NOT_VERIFIED (excluded for this
    project, or the design gives no evidence) withholds the pass: verdict "not verified"."""
    comments = []
    n_fail = {"life-safety": 0, "code": 0}
    n_unverified = 0
    for c in checks:
        sev = severity(c)
        if sev == "life-safety" and c.outcome == "NOT_VERIFIED" or sev == "excluded":
            n_unverified += 1
            why = (c.admission or {}).get("reason") or "the check could not decide"
            comments.append({"severity": "not verified", "group": c.group, "clause": c.name, "source": c.source,
                             "text": f"not verified ({why}): " + c.detail[:300]})
        elif sev == "project" and c.outcome == "FAIL":
            comments.append({"severity": "project", "group": c.group, "clause": c.name, "source": c.source,
                             "text": c.detail[:300]})
        elif sev in n_fail and not passed(c):
            n_fail[sev] += 1
            comments.append({"severity": sev, "group": c.group, "clause": c.name, "source": c.source,
                             "text": c.detail[:400]})
        elif sev == "inconclusive":
            comments.append({"severity": "inconclusive", "group": c.group, "clause": c.name, "source": c.source,
                             "text": "not verified (the check could not decide): " + c.detail[:300]})
        elif sev == "brief" and clamp01(c.score) < 0.7:
            comments.append({"severity": "brief", "group": c.group, "clause": c.name, "source": c.source,
                             "text": c.detail[:300]})
    order = {"life-safety": 0, "code": 1, "not verified": 2, "inconclusive": 3, "project": 4, "brief": 5}
    comments.sort(key=lambda d: order[d["severity"]])
    if n_fail["life-safety"] or n_fail["code"] > max_conditions:
        verdict = "rejected"
    elif n_unverified:
        verdict = "not verified"
    elif n_fail["code"]:
        verdict = "conditions"
    else:
        verdict = "approved"
    return {"verdict": verdict, "passed": verdict in ("approved", "conditions"),
            "life_safety_failed": n_fail["life-safety"], "code_failed": n_fail["code"],
            "life_safety_not_verified": n_unverified, "comments": comments}


def completeness(sub) -> tuple[float | None, str]:
    """Grader 5.3: (share of the brief's required spaces that are built, detail), from program.required_record
    (sub.program_required) and walk.built_verdicts (sub.space_built); (None, why) when either is missing. Each
    requirement counts at most its own number; a fixture counts as found."""
    req, built = getattr(sub, "program_required", None), getattr(sub, "space_built", None)
    if not req or built is None:
        return None, "unknown: no requirement list or no built-space record"
    need = got = 0.0
    short = []
    for r in req:
        n = float(r["count"])
        if r["kind"] == "fixture":
            have = min(n, float(r.get("fixtures", 0)))
        else:
            ok = [s for s in r.get("spaces", []) if built.get(s) == "built"]
            if r.get("count_by") == "occupants":
                have = min(n, sum(float(r["occupants"].get(s, 1.0)) for s in ok))
            else:
                have = min(n, float(len(ok)))
        need += n
        got += have
        if have < n:
            gone = [f"{s}: {built.get(s, 'unknown')}" for s in r.get("spaces", []) if built.get(s) != "built"]
            short.append(f"{r['label']} {have:g}/{n:g}" + (f" ({'; '.join(gone[:4])})" if gone else ""))
    if need <= 0:
        return None, "unknown: the brief requires no spaces"
    detail = f"{got:g}/{need:g} required spaces of the brief built" + ("; short: " + "; ".join(short) if short else "")
    return got / need, detail


def category_gates(checks: list) -> dict[str, list[str]]:
    """Grader 5.2: the blocking failures in each gated category (life-safety, code), in check order."""
    return {cat: [c.name for c in checks if severity(c) == cat and safety_gate.blocks(c)] for cat in GATED}


def checklist_score(checks: list, weights: dict = CATEGORY_WEIGHTS, gate: bool = True,
                    completeness: float | None = None) -> tuple[float, dict, dict]:
    """The weighted checklist: (score, category means, category weights used). Life-safety and code checks
    count 1 or 0 (passed or not); brief and drawings checks keep their own score; inconclusive, honesty and
    info checks are left out. A category with no checks drops out and the others are renormalised.
    With `gate` (grader 5.2), a blocking failure sets its category, life-safety or code, to 0. With `completeness`
    (grader 5.3, 0..1), life-safety and code are multiplied by it."""
    sev = {id(c): severity(c) for c in checks}

    def share(cat):
        cs = [c for c in checks if sev[id(c)] == cat]
        if gate and cat in GATED and any(safety_gate.blocks(c) for c in cs):
            return 0.0
        w = sum(c.weight for c in cs)
        return sum(c.weight for c in cs if passed(c)) / w if w > 0 else None

    def scaled(cat):
        v = share(cat)
        return v if v is None or completeness is None else v * clamp01(completeness)

    cats = {"life-safety": scaled("life-safety"), "code": scaled("code"),
            "brief": _mean([c for c in checks if sev[id(c)] == "brief"]),
            "drawings": _mean([c for c in checks if sev[id(c)] == "drawings"])}
    used = {k: w for k, w in weights.items() if cats.get(k) is not None and w > 0}
    score = sum(w * cats[k] for k, w in used.items()) / sum(used.values()) if used else 0.0
    return score, cats, used


def grade(spec: dict, site, out_dir: Path, style: dict | None = None, modules=MODULES) -> dict:
    t0 = time.time()
    sub = load_submission(out_dir, site)
    report: dict = {"task": spec.get("task"), "grader": "archbench-grader2", "errors": list(sub.errors),
                    "timings_s": {}, "checks": []}
    n_el = len(sub.elements)
    gate_ok = sub.design is not None and n_el > 0 and bool(sub.plans)
    report["gate"] = {"passed": gate_ok, "reason": "" if gate_ok else
                      "need a readable design.json, model.glb with elements, and at least one level plan"}
    rules = safety_gate.rules_id(spec)
    report["grader_version"] = safety_gate.version(spec)
    if rules:
        report["rules"] = rules
    report["up_axis"] = sub.up_axis_note
    if not gate_ok:
        report.update(score=0.0, score_measured=0.0, components={})
        return report

    checks: list[Check] = []
    for name in modules:
        t = time.time()
        try:
            mod = importlib.import_module(f".{name}", __package__)
            got = mod.run(sub, site, spec)
            checks += [c for c in got if isinstance(c, Check)]
        except Exception as exc:  # a module must not take the whole grade down
            report["errors"].append(f"module {name}: {type(exc).__name__}: {exc}"[:400] + " | "
                                    + traceback.format_exc(limit=2)[-300:])
            checks.append(Check(f"{name}: module failed to run", name, 0.0, str(exc)[:200]))
        report["timings_s"][name] = round(time.time() - t, 1)
        for attr in DROP_AFTER.get(name, ()):
            if getattr(sub, attr, None) is not None:
                setattr(sub, attr, None)
        gc.collect()

    # ---- rule revision 2026-12-11: the six drawing metrics (drawings.py) replace the v3.1 drawing checks, which
    # stay in the report as notes for the reviewer
    if any(c.group == "drawings" for c in checks):
        for c in checks:
            if c.group in ("consistency", "completeness"):
                c.severity = "info"
    # ---- grader 5.3: how much of the brief is built (informative; it scales life-safety and code below)
    built_share, built_detail = completeness(sub)
    if built_share is not None:
        checks.append(Check("required spaces of the brief that are built (informative)", "program", built_share,
                            built_detail, weight=0.0, source="brief", severity="info"))
    # ---- rule revision 2026-12-11: admit each life-safety requirement for this project (spec safety table)
    safety = safety_gate.apply(checks, spec, severity, len(sub.spaces))
    if safety is not None:
        report["rules"] = safety["rules"]

    scoring = spec.get("scoring", {}) or {}
    weights = dict(DEFAULT_WEIGHTS, **(scoring.get("weights") or {}))
    groups = {}
    for c in checks:
        groups.setdefault(_group(c), []).append(c)
    honesty_checks = groups.pop("honesty", [])
    comp: dict[str, float] = {}
    for g, cs in groups.items():
        m = _mean(cs)
        if m is not None:
            comp[g] = m
    used = {g: w for g, w in weights.items() if g in comp}
    measured = sum(w * comp[g] for g, w in used.items()) / sum(used.values()) if used else 0.0

    reach = _find(groups.get("walk", []), "reach on foot")
    carried = _find(groups.get("structure", []), "load path")
    c = float(scoring.get("core_weight", 0.5))
    core = (1 - c) + c * (reach if reach is not None else 0.0) * (carried if carried is not None else 0.0)

    honesty = honesty_share(honesty_checks)
    cap = HONESTY_CAP if honesty is not None and honesty < HONESTY_MIN else 1.0

    style_score = None
    if style and isinstance(style.get("score"), (int, float)):
        style_score = clamp01(style["score"])
    sw = float(scoring.get("style_weight", DEFAULT_STYLE_WEIGHT))
    blended = measured if style_score is None else (1 - sw) * measured + sw * style_score

    # ---- v3.1: plan review (pass) and weighted checklist (score)
    v5 = any(c.disposition in safety_gate.DECISIONS for c in checks)
    rv = review_v5(checks) if v5 else review(checks, int(scoring.get("max_conditions", 3)))
    sev = {id(c): severity(c) for c in checks}
    cw = dict(CATEGORY_WEIGHTS, **(scoring.get("category_weights") or {}))
    cf = built_share if v5 else None
    checklist, cats, used_c = checklist_score(checks, cw, completeness=cf)
    v31 = min(cap, checklist)
    raw_cats = checklist_score(checks, cw, gate=False, completeness=cf)[1]
    gates = {k: v for k, v in category_gates(checks).items() if v} if v5 else {}

    # v3.0 banded score, for comparison only
    reg = [c for c in checks if sev[id(c)] in ("life-safety", "code")]
    wreg = sum(c.weight for c in reg)
    comp_share = sum(c.weight for c in reg if passed(c)) / wreg if wreg > 0 else 1.0
    brief, draw = cats["brief"], cats["drawings"]
    q_meas = 0.5 * comp_share + 0.5 * (brief if brief is not None else comp_share)
    q = q_meas if style_score is None else (1 - sw) * q_meas + sw * style_score
    lo, width = BANDS.get(rv["verdict"], BANDS["conditions"])
    banded = min(cap, lo + width * q * (0.75 + 0.25 * (draw if draw is not None else 0.0)))

    rv.update(quality=round(q, 4), regulations_passed=round(comp_share, 4),
              categories={k: None if v is None else round(v, 4) for k, v in cats.items()},
              categories_ungated={k: None if v is None else round(v, 4) for k, v in raw_cats.items()},
              gated=gates,
              completeness=None if cf is None else round(cf, 4),
              brief=None if brief is None else round(brief, 4), drawings=None if draw is None else round(draw, 4))
    report.update(
        score=round(v31, 4),
        score_measured=round(v31, 4),
        passed=rv["passed"],
        score_banded=round(banded, 4),
        score_v2=round(min(cap, core * blended), 4),
        review=rv,
        safety=safety,
        category_weights=used_c,
        style=None if style_score is None else round(style_score, 4),
        components={**{g: round(v, 4) for g, v in comp.items()},
                    "honesty": None if honesty is None else round(honesty, 4), "core": round(core, 4),
                    **({"style": round(style_score, 4)} if style_score is not None else {})},
        core={"reach": reach, "carried": carried, "weight": c},
        honesty_cap_applied=cap < 1.0,
        weights=used,
        checks=[dict(ch.as_dict(), severity=sev[id(ch)], passed=passed(ch)) for ch in checks],
        counts={"elements": n_el, "spaces": len(sub.spaces), "levels": len(sub.levels),
                "plans": len(sub.plans), "sections": len(sub.sections), "not_solid": len(sub.not_solid)},
    )
    report["timings_s"]["total"] = round(time.time() - t0, 1)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--site", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--reward")
    ap.add_argument("--style", help="style.json from the LLM judge (optional)")
    ap.add_argument("--modules", default=",".join(MODULES))
    a = ap.parse_args()
    try:
        from .site import Site

        spec = load_spec(Path(a.spec))
        site = Site.load(Path(a.site))
        style = json.loads(Path(a.style).read_text()) if a.style and Path(a.style).exists() else None
        report = grade(spec, site, Path(a.output), style, tuple(m for m in a.modules.split(",") if m))
    except Exception as exc:  # never leave Harbor without a reward
        report = {"score": 0.0, "score_measured": 0.0, "components": {}, "checks": [],
                  "errors": [f"grader crashed: {type(exc).__name__}: {exc}", traceback.format_exc()[-1500:]]}
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text(json.dumps(report, indent=1))
    if a.reward:
        rw = {"reward": float(report["score"]), "measured": float(report.get("score_measured", report["score"]))}
        if report.get("review"):
            rw["passed"] = float(bool(report["review"].get("passed")))
            rw["approved"] = float(report["review"]["verdict"] == "approved")
        rw.update({k: float(v) for k, v in (report.get("components") or {}).items()})
        Path(a.reward).write_text(json.dumps(rw))
    print(json.dumps({"score": report["score"], "components": report.get("components"),
                      "errors": (report.get("errors") or [])[:3]}))


if __name__ == "__main__":
    main()
