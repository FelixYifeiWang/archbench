"""Write the permit-review rule tables into the results page and the machine-readable rules.

The tables live in tasks-v2/<project>/spec/safety.yaml (grader v5.0). This copies them, unchanged, into
web2/evaluation-rules.json ("regulatory_review.projects") and into web2/index.html between the
<!-- rules-table:start --> and <!-- rules-table:end --> markers, so the page states exactly what the grader applies.

    python3 web2/rules_table.py web2 tasks-v2
"""
import html
import json
import sys
from pathlib import Path

import yaml

PROJECTS = {"city-lot-house": "City lot · Bandung", "meadow-villa": "Meadow · Poissy", "stream-retreat": "Stream · Pennsylvania"}
DECISION = {"block": "Blocks", "block-gross": "Blocks if gross", "score": "Condition", "drop": "Note"}
COUNT = {"block": "block", "block-gross": "block if gross", "score": "conditions", "drop": "notes"}
START, END = "<!-- rules-table:start -->", "<!-- rules-table:end -->"
FIELDS = ("check", "group", "decision", "category", "told", "measured", "serious", "threshold", "gross_factor", "reason")


def load(tasks: Path) -> dict:
    out = {}
    for slug in PROJECTS:
        spec = yaml.safe_load((tasks / slug / "spec" / "safety.yaml").read_text())["safety"]
        rows = [{k: r[k] for k in FIELDS if k in r} for r in spec["requirements"]]
        bad = [r["check"] for r in rows if r.get("decision") not in DECISION]
        if bad:
            raise ValueError(f"{slug}: rows without a v5 decision: {bad}")
        out[slug] = {"id": spec["id"], "basis": spec.get("basis", ""), "requirements": rows}
    return out


def table_html(tables: dict) -> str:
    e = lambda s: html.escape(str(s if s is not None else ""))
    parts = [START]
    for slug, t in tables.items():
        rows = t["requirements"]
        n = {d: sum(r["decision"] == d for r in rows) for d in DECISION}
        counts = ", ".join(f"{n[d]} {COUNT[d]}" for d in DECISION if n[d])
        body = "".join(
            f'<tr><td>{e(r["check"])} <span class="mute">({e(r.get("group", ""))})</span></td><td><b>{e(DECISION[r["decision"]])}</b>'
            f'{" at " + e(r["gross_factor"]) + " × the limit" if r.get("gross_factor") else ""}</td><td>{e(r.get("told"))}</td>'
            f'<td>{e(r.get("measured"))}</td><td>{e(r.get("serious"))}</td><td>{e(r.get("threshold"))}</td><td>{e(r.get("reason"))}</td></tr>'
            for r in rows)
        parts.append(
            f'<details class="more-cmts"><summary>{e(PROJECTS[slug])}: {len(rows)} checks ({counts})</summary>'
            f'<p class="mute">{e(t["basis"])}</p><div class="scroll"><table class="stack"><thead><tr><th>Check</th><th>Decision</th>'
            f'<th>Told</th><th>Measured</th><th>Serious</th><th>Limit</th><th>Why</th></tr></thead><tbody>{body}</tbody></table></div></details>')
    parts.append(END)
    return "\n  ".join(parts)


def main(web: Path, tasks: Path) -> None:
    tables = load(tasks)
    page = (web / "index.html").read_text()
    a, b = page.find(START), page.find(END)
    if a < 0 or b < a:
        raise ValueError(f"{web / 'index.html'}: rules-table markers not found")
    (web / "index.html").write_text(page[:a] + table_html(tables) + page[b + len(END):])
    path = web / "evaluation-rules.json"
    rules = json.loads(path.read_text())
    ids = {t["id"] for t in tables.values()}
    if len(ids) != 1:
        raise ValueError(f"the project tables carry different review ids: {sorted(ids)}")
    rules.setdefault("regulatory_review", {})["id"] = ids.pop()
    rules["regulatory_review"]["projects"] = tables
    path.write_text(json.dumps(rules, indent=1, ensure_ascii=False) + "\n")
    print(f"rule tables: {', '.join(f'{k} {len(v['requirements'])}' for k, v in tables.items())}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
