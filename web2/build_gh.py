"""Build the GitHub Pages copy of the results page.

GitHub Pages serves .glb files, so the 3D models go out as plain binaries (the artifact copy carries them
as base64 JSON, see glb2json.py; the page reads either). Only the models of trials that are in
data/results.json are copied, so a provider left out of the results is left out of the models too.

    python3 web2/build_gh.py web2 <out_dir>
"""
import json
import shutil
import sys
from pathlib import Path


def build(web: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "data" / "glb").mkdir(parents=True, exist_ok=True)
    shutil.copy2(web / "index.html", out / "index.html")
    shutil.copy2(web / "evaluation-rules.json", out / "evaluation-rules.json")
    results = json.loads((web / "data" / "results.json").read_text())
    shutil.copy2(web / "data" / "results.json", out / "data" / "results.json")
    for pack in sorted((web / "data").glob("img-*.json")):
        shutil.copy2(pack, out / "data" / pack.name)

    keep = {t["id"] for t in results["trials"]}
    src = web / "data" / "glb"
    ix = json.loads((src / "index.json").read_text())
    ix["trials"] = {k: v for k, v in ix["trials"].items() if k in keep}
    for group in ("sites", "trials"):
        for v in ix[group].values():
            glb = src / (Path(v["file"]).stem + ".glb")
            if not glb.exists():
                raise SystemExit(f"missing model {glb}")
            shutil.copy2(glb, out / "data" / "glb" / glb.name)
            v["file"], v["bytes"] = glb.name, glb.stat().st_size
    (out / "data" / "glb" / "index.json").write_text(json.dumps(ix))
    (out / ".nojekyll").write_text("")
    print(f"{len(ix['trials'])} trial models, {len(ix['sites'])} sites -> {out}")


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
