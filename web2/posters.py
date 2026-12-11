"""Posters for the results page: a still of each model's opening view, taken by the page's own 3D viewer, so
the picture on a design's card and sheet is what "Explore in 3D" opens (same colours, site and camera).

    python3 web2/posters.py serve web2 [port]   # serves the page; open http://localhost:<port>/?posters
                                                # in a browser: it opens every model and posts its still here
    python3 web2/posters.py index web2          # lists view-3d.png first in each trial's renders
    python3 web2/pack.py web2/data              # then pack the renders as usual

The stills are written next to the trial's other renders (data/<task>/<model>/<trial>/view-3d.png). Re-run
both steps after collect2.py, which rewrites results.json without them.
"""
import base64
import json
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

NAME = "view-3d.png"
PNG = b"\x89PNG\r\n\x1a\n"
MAX_BYTES = 20_000_000


def trial_dir(web: Path, t: dict) -> Path:
    return web / "data" / t["task"] / t["model"].replace("/", "__") / t["id"]


def save(web: Path, trials: dict, body: bytes) -> str:
    """Write one posted still; returns the path written. Raises ValueError on anything unexpected."""
    msg = json.loads(body)
    t = trials.get(msg.get("id"))
    if t is None or t["task"] != msg.get("task") or t["model"] != msg.get("model"):
        raise ValueError(f"unknown trial {msg.get('id')!r}")
    head, _, data = str(msg.get("png", "")).partition(",")
    if head != "data:image/png;base64":
        raise ValueError("expected a PNG data URL")
    png = base64.b64decode(data, validate=True)
    if not png.startswith(PNG):
        raise ValueError("not a PNG")
    out = trial_dir(web, t)
    out.mkdir(parents=True, exist_ok=True)
    (out / NAME).write_bytes(png)
    return str((out / NAME).relative_to(web))


def serve(web: Path, port: int) -> None:
    trials = {t["id"]: t for t in json.loads((web / "data" / "results.json").read_text())["trials"]}

    class Handler(SimpleHTTPRequestHandler):
        def do_POST(self):
            if self.path.rstrip("/").split("?")[0] != "/__poster":
                self.send_error(404)
                return
            n = int(self.headers.get("Content-Length") or 0)
            if not 0 < n <= MAX_BYTES:
                self.send_error(413)
                return
            try:
                where = save(web, trials, self.rfile.read(n))
            except (ValueError, json.JSONDecodeError) as exc:
                self.send_error(400, str(exc)[:200])
                return
            self.send_response(204)
            self.end_headers()
            print(f"saved {where}", flush=True)

    httpd = ThreadingHTTPServer(("127.0.0.1", port), partial(Handler, directory=str(web)))
    print(f"serving {web} on http://localhost:{port}/?posters", flush=True)
    httpd.serve_forever()


def index(web: Path) -> None:
    path = web / "data" / "results.json"
    res = json.loads(path.read_text())
    n = 0
    for t in res["trials"]:
        renders = [f for f in (t.get("renders") or []) if f != NAME]
        if (trial_dir(web, t) / NAME).exists():
            renders.insert(0, NAME)
            n += 1
        t["renders"] = renders
    path.write_text(json.dumps(res, indent=1))
    print(f"{n} of {len(res['trials'])} trials have a 3D poster")


if __name__ == "__main__":
    cmd, web = sys.argv[1], Path(sys.argv[2])
    if cmd == "serve":
        serve(web, int(sys.argv[3]) if len(sys.argv) > 3 else 8766)
    elif cmd == "index":
        index(web)
    else:
        raise SystemExit(__doc__)
