"""The artifact host serves no .glb files, so the page gets each model as a JSON string of its base64
bytes (data/glb/<name>.json) and decodes it before handing it to GLTFLoader. Rewrites index.json's
file names and byte counts to match.

    python3 web2/glb2json.py web2/data/glb
"""
import base64
import json
import sys
from pathlib import Path


def main(d: Path) -> None:
    ix = json.loads((d / "index.json").read_text())
    for group in ("sites", "trials"):
        for v in ix[group].values():
            src = d / v["file"]
            if src.suffix != ".glb":
                continue
            out = src.with_suffix(".json")
            out.write_text(json.dumps(base64.b64encode(src.read_bytes()).decode()))
            v["file"], v["bytes"] = out.name, out.stat().st_size
    (d / "index.json").write_text(json.dumps(ix))
    print(sum(1 for _ in d.glob("*__*.json")) + sum(1 for _ in d.glob("site-*.json")), "models written")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
