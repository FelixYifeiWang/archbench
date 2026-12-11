"""Ingest a raw, messy source folder into corpus/<building_id>/ with a manifest.

Original names (spaces, em-dashes, nested archives) are kept only in the manifest;
everything on disk below corpus/ uses ASCII slugs.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import unicodedata
from pathlib import Path

from .convert import convert
from .detect import detect

MAX_DEPTH = 3


def slugify(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    s = re.sub(r"[^A-Za-z0-9._-]+", "-", s).strip("-._").lower()
    return s or "x"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rel(p: Path, root: Path) -> str:
    try:
        return str(p.relative_to(root))
    except ValueError:
        return str(p)


def ingest(raw_dir: str | Path, corpus_root: str | Path, building_id: str) -> dict:
    raw_dir, out_root = Path(raw_dir), Path(corpus_root) / building_id
    out_root.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    seen_hash: dict[str, str] = {}

    def visit(path: Path, origin: str, depth: int) -> None:
        digest = sha256(path)
        det = detect(path)
        rec = {
            "original_path": origin,
            "size": path.stat().st_size,
            "sha256": digest,
            "format": det.format,
            "format_version": det.version,
            "extension": path.suffix.lower(),
            "extension_mismatch": _ext_mismatch(path.suffix.lower(), det.format),
        }
        if digest in seen_hash:
            rec["duplicate_of"] = seen_hash[digest]
            records.append(rec)
            return
        seen_hash[digest] = origin
        out_dir = out_root / "converted" / slugify(origin.replace("/", "__"))
        res = convert(path, out_dir)
        rec["conversion"] = res.to_dict()
        rec["conversion"]["outputs"] = [_rel(Path(o), out_root) for o in res.outputs]
        records.append(rec)
        if det.format in ("zip", "rar", "7z") and res.status in ("ok", "partial") and depth < MAX_DEPTH:
            for child in sorted(res.outputs):
                cp = Path(child)
                visit(cp, f"{origin}!/{cp.relative_to(out_dir)}", depth + 1)

    for f in sorted(p for p in raw_dir.rglob("*") if p.is_file() and p.name != ".DS_Store"):
        visit(f, str(f.relative_to(raw_dir)), 0)

    manifest = {
        "building_id": building_id,
        "source_dir_name": raw_dir.name,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "summary": _summary(records),
        "files": records,
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


_EXT = {
    "dwg": {".dwg"}, "dxf": {".dxf"}, "pdf": {".pdf"}, "zip": {".zip"}, "rar": {".rar"}, "7z": {".7z"},
    "png": {".png"}, "jpeg": {".jpg", ".jpeg"}, "tiff": {".tif", ".tiff"}, "glb": {".glb"}, "gltf": {".gltf"},
    "fbx": {".fbx"}, "dae": {".dae"}, "obj": {".obj"}, "stl": {".stl"}, "ifc": {".ifc"}, "3dm": {".3dm"},
    "skp": {".skp"}, "archicad": {".pla", ".pln", ".tpl"}, "rvt": {".rvt", ".rfa"},
}


def _ext_mismatch(ext: str, fmt: str) -> bool:
    return fmt in _EXT and ext not in _EXT[fmt]


def _summary(records: list[dict]) -> dict:
    by_status: dict[str, int] = {}
    by_format: dict[str, int] = {}
    for r in records:
        st = r.get("conversion", {}).get("status", "duplicate")
        by_status[st] = by_status.get(st, 0) + 1
        by_format[r["format"]] = by_format.get(r["format"], 0) + 1
    return {"files": len(records), "by_status": by_status, "by_format": by_format}


if __name__ == "__main__":
    import sys

    m = ingest(sys.argv[1], sys.argv[2], sys.argv[3])
    print(json.dumps(m["summary"], indent=2))
