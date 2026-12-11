"""LLM style judge: does the design look like the house the clients asked for?

The only LLM step in archbench. Two judges from two providers see the same renders (four
axonometric views and the floor plans) and the brief's own words on style, and score four
criteria from 0 to 10. They never see which model made the design. The style score is the mean
over criteria and judges, divided by 10. Beauty itself is not scored.

    python3 -m archbench.style.judge --views <dir with view-*.png, plan-*.png> --brief brief.md --out style.json

Runs on the host (network, API keys from the environment).
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import sys
import time
from pathlib import Path

JUDGES = ("anthropic/claude-opus-5-5", "openai/gpt-6.2-sol")
CRITERIA = {
    "character": "Does the house have the character the clients ask for in 'The kind of house we want'?",
    "avoids": "Does it avoid the styles and looks the clients say they do not want?",
    "materials": "Are the materials and colours, as far as the renders show them, the ones the clients ask for?",
    "coherence": "Does it read as one deliberate design rather than a collection of unrelated parts?",
}
PROMPT = """You are on a panel judging architecture students' house designs for one thing only: \
whether each design matches the style its clients asked for. Do not judge beauty, function, \
structure or cost; other judges do that.

The clients wrote this about the house they want:

<clients>
{style}
</clients>

The images show the design: {n_views} axonometric views (glass is shown pale blue and \
semi-transparent, the ground pale green) and {n_plans} floor plans. Renders are schematic, so \
judge form, massing, openings, roofs and materials, not rendering quality.

Score each criterion from 0 (not at all) to 10 (fully):
{criteria}

Reply with only a JSON object, no other text:
{{"character": n, "avoids": n, "materials": n, "coherence": n, "note": "one sentence"}}"""


def style_text(brief: str) -> str:
    """The brief's sections about the look of the house."""
    keep, out = False, []
    for line in brief.splitlines():
        if line.startswith("## "):
            title = line[3:].strip().lower()
            keep = title.startswith("the kind of house") or title.startswith("things we do not want")
        if keep:
            out.append(line)
    return "\n".join(out).strip()


def _images(views: Path) -> list:
    files = sorted(views.glob("view-*.png")) + sorted(views.glob("plan-*.png"))[:4]
    return [(f.name, base64.b64encode(f.read_bytes()).decode()) for f in files]


def _parse(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"no JSON in reply: {text[:200]}")
    d = json.loads(m.group(0))
    return {k: max(0.0, min(10.0, float(d[k]))) for k in CRITERIA} | {"note": str(d.get("note", ""))[:300]}


def ask_anthropic(model: str, prompt: str, images: list) -> dict:
    import anthropic

    client = anthropic.Anthropic(max_retries=4, timeout=600)
    content = [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b}} for _, b in images]
    content.append({"type": "text", "text": prompt})
    msg = client.messages.create(model=model, max_tokens=4000, messages=[{"role": "user", "content": content}])
    if msg.stop_reason == "refusal":
        raise RuntimeError("judge refused")
    text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
    return _parse(text) | {"usage": {"input": msg.usage.input_tokens, "output": msg.usage.output_tokens}}


def ask_openai(model: str, prompt: str, images: list) -> dict:
    import openai

    client = openai.OpenAI(max_retries=4, timeout=600)
    content = [{"type": "input_image", "image_url": f"data:image/png;base64,{b}"} for _, b in images]
    content.append({"type": "input_text", "text": prompt})
    resp = client.responses.create(model=model, input=[{"role": "user", "content": content}], max_output_tokens=4000)
    u = resp.usage
    return _parse(resp.output_text) | {"usage": {"input": u.input_tokens if u else None, "output": u.output_tokens if u else None}}


def judge(views: Path, brief: str) -> dict:
    images = _images(views)
    if not any(n.startswith("view-") for n, _ in images):
        return {"score": 0.0, "error": "no renders", "judges": {}}
    n_views = sum(n.startswith("view-") for n, _ in images)
    prompt = PROMPT.format(style=style_text(brief), n_views=n_views, n_plans=len(images) - n_views,
                           criteria="\n".join(f"- {k}: {v}" for k, v in CRITERIA.items()))
    results, errors = {}, {}
    for j in JUDGES:
        provider, model = j.split("/", 1)
        for attempt in range(3):
            try:
                results[j] = (ask_anthropic if provider == "anthropic" else ask_openai)(model, prompt, images)
                break
            except Exception as exc:
                errors[j] = f"{type(exc).__name__}: {exc}"[:300]
                time.sleep(5 * (attempt + 1))
    per_judge = {j: round(sum(r[k] for k in CRITERIA) / (10 * len(CRITERIA)), 4) for j, r in results.items()}
    scores = list(per_judge.values())
    # Agreement between the two judges: 1 - |difference| of their 0..1 scores (None with fewer than two).
    agreement = round(1 - abs(scores[0] - scores[1]), 4) if len(scores) == 2 else None
    return {"score": round(sum(scores) / len(scores), 4) if scores else None,
            "per_judge": per_judge, "agreement": agreement,
            "judges": results, "errors": errors, "criteria": CRITERIA}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", required=True)
    ap.add_argument("--brief", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = judge(Path(a.views), Path(a.brief).read_text())
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({"score": res.get("score"), "errors": res.get("errors")}))
    sys.exit(0)


if __name__ == "__main__":
    main()
