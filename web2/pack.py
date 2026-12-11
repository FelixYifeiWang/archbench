"""Pack the page's renders into one JSON per brief (data/img-<task>.json, WebP data URIs), so the
published page is a handful of files instead of hundreds. The page loads a brief's pack when its
tab opens and falls back to the loose files under data/ when there is no pack (local preview).

    python3 web2/pack.py web2/data
"""
import base64
import io
import json
import sys
from pathlib import Path

from PIL import Image

MAX_W = 1000  # px; the gallery shows ~400 px, the sheet ~900 px
POSTER_W = 1440  # the 3D poster (posters.py) fills the sheet's 3D stage, up to ~1160 px wide
QUALITY = 80


def data_uri(path: Path, max_w: int = MAX_W) -> str:
    im = Image.open(path)
    im = im.convert("RGBA" if im.mode in ("RGBA", "LA", "P") else "RGB")
    if im.width > max_w:
        im = im.resize((max_w, round(im.height * max_w / im.width)), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "WEBP", quality=QUALITY, method=6)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode()


def main(data_dir: Path) -> None:
    res = json.loads((data_dir / "results.json").read_text())
    packs: dict[str, dict[str, str]] = {}
    for t in res["trials"]:
        for f in t.get("renders") or []:
            src = data_dir / t["task"] / t["model"].replace("/", "__") / t["id"] / f
            if src.exists():
                packs.setdefault(t["task"], {})[f"{t['id']}/{f}"] = data_uri(src, POSTER_W if f == "view-3d.png" else MAX_W)
            else:
                print(f"missing {src}", file=sys.stderr)
    for task, pack in packs.items():
        out = data_dir / f"img-{task}.json"
        out.write_text(json.dumps(pack))
        print(f"{out.name}: {len(pack)} images, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
