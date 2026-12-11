"""Content-based format detection. Never trusts the file extension."""
from __future__ import annotations

import re
import struct
from dataclasses import dataclass
from pathlib import Path

DWG_VERSIONS = {
    "AC1009": "R11/12", "AC1012": "R13", "AC1014": "R14", "AC1015": "2000",
    "AC1018": "2004", "AC1021": "2007", "AC1024": "2010", "AC1027": "2013",
    "AC1032": "2018",
}

# (magic prefix, format id)
_BINARY_MAGIC: list[tuple[bytes, str]] = [
    (b"%PDF-", "pdf"),
    (b"PK\x03\x04", "zip"),
    (b"PK\x05\x06", "zip"),  # empty zip
    (b"Rar!\x1a\x07\x01\x00", "rar"),
    (b"Rar!\x1a\x07\x00", "rar"),
    (b"7z\xbc\xaf\x27\x1c", "7z"),
    (b"\x89PNG\r\n\x1a\n", "png"),
    (b"\xff\xd8\xff", "jpeg"),
    (b"II*\x00", "tiff"),
    (b"MM\x00*", "tiff"),
    (b"glTF", "glb"),
    (b"Kaydara FBX Binary", "fbx"),
    (b"3D Geometry File Format", "3dm"),
    (b"ROF FDB ", "archicad"),  # Graphisoft Archicad .pla/.pln container
    (b"\xff\xfe\xff\x0eS\x00k\x00e\x00t\x00c\x00h\x00U\x00p\x00", "skp"),
    (b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1", "ole"),  # refined below (Revit, ...)
    (b"AutoCAD Binary DXF", "dxf"),
]

_DXF_START = re.compile(r"^\s*(999\s*\r?\n[^\n]*\r?\n\s*)?0\s*\r?\n\s*SECTION", re.S)


@dataclass(frozen=True)
class Detection:
    format: str
    version: str | None = None
    note: str | None = None


def detect(path: str | Path) -> Detection:
    p = Path(path)
    with p.open("rb") as f:
        head = f.read(8192)
    size = p.stat().st_size
    if not head:
        return Detection("empty")

    if head[:4] == b"AC10" and head[4:6].isdigit():
        code = head[:6].decode("ascii")
        return Detection("dwg", DWG_VERSIONS.get(code, code), note=code)

    for magic, fmt in _BINARY_MAGIC:
        if head.startswith(magic):
            if fmt == "ole":
                return Detection("rvt") if "Revit".encode("utf-16-le") in head or b"Revit" in head else Detection("ole")
            if fmt == "fbx":
                return Detection("fbx", str(struct.unpack("<I", head[23:27])[0]))
            return Detection(fmt)

    text = head.decode("latin-1")
    if text.startswith("; FBX"):
        return Detection("fbx", note="ascii")
    if _DXF_START.match(text):
        return Detection("dxf", note="ascii")
    if text.lstrip().startswith("ISO-10303-21"):
        m = re.search(r"FILE_SCHEMA\s*\(\s*\(\s*'([^']+)'", text)
        schema = m.group(1) if m else None
        return Detection("ifc" if schema and schema.upper().startswith("IFC") else "step", schema)
    if "<COLLADA" in text:
        m = re.search(r'<COLLADA[^>]*version="([^"]+)"', text)
        return Detection("dae", m.group(1) if m else None)
    if text.lstrip().startswith("{") and '"asset"' in text and '"version"' in text:
        return Detection("gltf")
    if text.startswith("solid") and "facet" in text:
        return Detection("stl", note="ascii")
    if size >= 84 and (size - 84) % 50 == 0 and size == 84 + 50 * struct.unpack("<I", head[80:84])[0]:
        return Detection("stl", note="binary")
    lines = [ln.split(maxsplit=1)[0] for ln in text.splitlines()[:200] if ln.strip() and not ln.startswith("#")]
    if lines and sum(t in {"v", "vt", "vn", "f", "o", "g", "usemtl", "mtllib", "s"} for t in lines) / len(lines) > 0.8:
        return Detection("obj")
    if text.startswith("newmtl") or "\nnewmtl " in text:
        return Detection("mtl")
    if text.lstrip()[:1] in ("{", "["):
        return Detection("json")
    return Detection("unknown")
