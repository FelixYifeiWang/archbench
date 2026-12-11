"""Format adapters: convert any supported input into canonical forms.

Canonical forms: 2D vector -> DXF (+ PNG preview); 2D raster -> PNG; 3D -> GLB in metres, Z-up;
documents -> page PNGs + text + embedded images. Every conversion reports what it detected and lost.
"""
from __future__ import annotations

import dataclasses
import json
import re
import shutil
import subprocess
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Callable

import numpy as np

from .detect import Detection, detect

MAX_ARCHIVE_BYTES = 2 * 1024**3
MAX_ARCHIVE_ENTRIES = 20_000
TOOL_TIMEOUT_S = 600

Z_UP_FROM_Y_UP = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=float)
UNIT_SCALES = {"m": 1.0, "cm": 0.01, "mm": 0.001, "in": 0.0254, "ft": 0.3048}
DXF_INSUNITS = {0: None, 1: "in", 2: "ft", 4: "mm", 5: "cm", 6: "m"}


@dataclass
class ConversionResult:
    source: str
    format: str
    adapter: str
    status: str  # ok | partial | unsupported | skipped | failed
    outputs: list[str] = field(default_factory=list)
    units: str | None = None
    unit_source: str | None = None  # declared | inferred
    up_axis: str | None = None
    bbox_m: list[list[float]] | None = None
    core_bbox_m: list[list[float]] | None = None  # 2nd-98th percentile of vertices: ignores backdrop planes
    stats: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    lost_features: list[str] = field(default_factory=list)
    tool: str | None = None
    duration_s: float = 0.0

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=TOOL_TIMEOUT_S)


# ---------------------------------------------------------------- units / axes
def infer_unit(extent_xyz: np.ndarray) -> tuple[str, bool]:
    """Pick the unit that makes the object building-sized. Returns (unit, confident).

    Several units can fit (a house in inches also reads as a small house in cm),
    so all plausible units are ranked by distance to a typical house (25 m wide,
    8 m tall). The answer is "confident" when only one unit fits or the best fit
    beats the runner-up by a clear margin.
    """
    horiz, height = float(max(extent_xyz[0], extent_xyz[1])), float(extent_xyz[2])

    def distance(unit: str) -> float:
        s = UNIT_SCALES[unit]
        h, z = max(horiz * s, 1e-9), max(height * s, 1e-9)
        return float(np.log(h / 25.0) ** 2 + np.log(z / 8.0) ** 2)

    fits = [u for u in UNIT_SCALES
            if 5 <= horiz * UNIT_SCALES[u] <= 250 and 2.0 <= height * UNIT_SCALES[u] <= 80]
    if fits:
        ranked = sorted(fits, key=distance)
        clear = len(ranked) == 1 or distance(ranked[1]) - distance(ranked[0]) > 1.0
        return ranked[0], clear
    return min(UNIT_SCALES, key=distance), False


def _collada_header(path: Path) -> tuple[float | None, str | None]:
    head = path.read_bytes()[:20000].decode("utf-8", "ignore")
    m = re.search(r'<unit[^>]*meter="([0-9.eE+-]+)"', head)
    a = re.search(r"<up_axis>\s*([XYZ])_UP\s*</up_axis>", head)
    return (float(m.group(1)) if m else None), (a.group(1) if a else None)


def _world_vertices(scene) -> np.ndarray:
    import trimesh

    parts = []
    for node in scene.graph.nodes_geometry:
        transform, geom = scene.graph[node]
        verts = getattr(scene.geometry[geom], "vertices", None)
        if verts is not None and len(verts):
            parts.append(trimesh.transform_points(np.asarray(verts), transform))
    return np.vstack(parts) if parts else np.zeros((0, 3))


def _core_bounds(scene) -> np.ndarray:
    """Bounds of the bulk of the geometry, robust to a few huge backdrop/site planes."""
    v = _world_vertices(scene)
    if len(v) < 50:
        return scene.bounds
    return np.percentile(v, [2, 98], axis=0)


def _yz_swap(ext: np.ndarray) -> np.ndarray:
    return np.array([ext[0], ext[2], ext[1]])


def _scene_to_glb(scene, out: Path, scale: float, y_up: bool) -> tuple[np.ndarray, np.ndarray]:
    """Write a Z-up, metre-scaled GLB; return (full bounds, core bounds) in metres."""
    import trimesh

    assert isinstance(scene, trimesh.Scene)
    if y_up:
        scene.apply_transform(Z_UP_FROM_Y_UP)
    if scale != 1.0:
        scene.apply_scale(scale)
    out.parent.mkdir(parents=True, exist_ok=True)
    scene.export(out, file_type="glb")
    return scene.bounds, _core_bounds(scene)


def _record_bounds(r: "ConversionResult", bounds: tuple[np.ndarray, np.ndarray]) -> None:
    full, core = bounds
    r.bbox_m = np.round(full, 4).tolist()
    r.core_bbox_m = np.round(core, 4).tolist()
    full_ext, core_ext = full[1] - full[0], core[1] - core[0]
    if np.any(full_ext > 3 * np.maximum(core_ext, 1e-6)):
        r.warnings.append("a few outlying objects (backdrop/site planes?) inflate the bounding box; see core_bbox_m")


def _mesh_stats(scene) -> dict:
    geoms = list(scene.geometry.values())
    return {
        "geometries": len(geoms),
        "vertices": int(sum(len(getattr(g, "vertices", [])) for g in geoms)),
        "faces": int(sum(len(getattr(g, "faces", [])) for g in geoms)),
    }


# ---------------------------------------------------------------- 3D
def convert_mesh_trimesh(src: Path, out_dir: Path, det: Detection) -> ConversionResult:
    import trimesh

    r = ConversionResult(str(src), det.format, "mesh.trimesh", "ok", tool=f"trimesh {trimesh.__version__}")
    scene = trimesh.load(src, force="scene", process=False)
    if not scene.geometry:
        r.status, r.warnings = "failed", ["no geometry"]
        return r
    r.stats = _mesh_stats(scene)
    declared_scale, up = None, None
    if det.format == "dae":
        declared_scale, up = _collada_header(src)
    elif det.format in ("glb", "gltf"):
        declared_scale, up = 1.0, "Y"
    y_up = up == "Y"
    r.up_axis = f"{up or 'Z'}-up (declared)" if up else "Z-up (assumed)"
    core = _core_bounds(scene)
    ext = core[1] - core[0]
    if y_up:
        ext = _yz_swap(ext)
    if declared_scale:
        scale = declared_scale
        r.units = next((u for u, s in UNIT_SCALES.items() if abs(s - scale) < 1e-9), f"{scale} m")
        r.unit_source = "declared"
        inferred, confident = infer_unit(ext)
        if confident and UNIT_SCALES[inferred] != scale:
            r.warnings.append(f"declared unit {r.units} disagrees with building-size inference ({inferred})")
    else:
        r.units, confident = infer_unit(ext)
        scale = UNIT_SCALES[r.units]
        r.unit_source = "inferred" if confident else "inferred (low confidence)"
        if not confident:
            r.warnings.append("unit could not be inferred confidently")
    out = out_dir / (src.stem + ".glb")
    _record_bounds(r, _scene_to_glb(scene, out, scale, y_up))
    r.outputs.append(str(out))
    missing = [g for g, m in scene.geometry.items() if getattr(getattr(m, "visual", None), "kind", None) is None]
    if missing:
        r.lost_features.append(f"{len(missing)} geometries without material/texture")
    return r


def convert_fbx_assimp(src: Path, out_dir: Path, det: Detection) -> ConversionResult:
    import trimesh

    r = ConversionResult(str(src), "fbx", "fbx.assimp", "ok", tool="assimp")
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / (src.stem + ".assimp.glb")
    p = _run(["assimp", "export", str(src), str(tmp), "-fglb2"])
    if p.returncode != 0 or not tmp.exists():
        r.status, r.warnings = "failed", [f"assimp: {p.stderr.strip()[-300:] or p.stdout.strip()[-300:]}"]
        return r
    if "texture" in (p.stdout + p.stderr).lower():
        r.warnings.append("assimp reported texture issues")
    scene = trimesh.load(tmp, force="scene", process=False)
    r.stats = _mesh_stats(scene)
    core = _core_bounds(scene)
    ext = _yz_swap(core[1] - core[0])  # glTF is Y-up
    r.up_axis = "Y-up (glTF via assimp)"
    r.units, confident = infer_unit(ext)
    r.unit_source = "inferred" if confident else "inferred (low confidence)"
    r.lost_features.append("FBX unit scale not read; unit inferred from building size")
    out = out_dir / (src.stem + ".glb")
    _record_bounds(r, _scene_to_glb(scene, out, UNIT_SCALES[r.units], True))
    tmp.unlink(missing_ok=True)
    r.outputs.append(str(out))
    return r


_FBX_MODEL = re.compile(r'Model:\s*"Model::([^"]*)",\s*"([A-Za-z]+)"\s*\{')
_FBX_CONNECT = re.compile(r'Connect:\s*"OO",\s*"Model::([^"]*)",\s*"Model::([^"]*)"')
_FBX_NUMS = r"([-+0-9.eE,\s]+)"


def _fbx_vec(block: str, prop: str, default: tuple[float, float, float]) -> np.ndarray:
    m = re.search(rf'Property:\s*"{prop}"[^\n]*?,\s*"A\+?",\s*([-0-9.eE]+),([-0-9.eE]+),([-0-9.eE]+)', block)
    return np.array([float(v) for v in m.groups()]) if m else np.array(default, dtype=float)


def _fbx_array(block: str, key: str) -> np.ndarray | None:
    m = re.search(rf"\b{key}:\s*{_FBX_NUMS}", block)
    if not m:
        return None
    return np.array([float(v) for v in m.group(1).replace("\n", "").split(",") if v.strip()])


def _fbx_polygons_to_triangles(index: np.ndarray) -> np.ndarray:
    """FBX marks the last corner of each polygon as -(i+1); fan-triangulate every polygon."""
    tris, poly = [], []
    for raw in index.astype(np.int64):
        if raw < 0:
            poly.append(-raw - 1)
            tris.extend([poly[0], poly[k], poly[k + 1]] for k in range(1, len(poly) - 1))
            poly = []
        else:
            poly.append(raw)
    return np.array(tris, dtype=np.int64).reshape(-1, 3)


def _fbx_local_transform(block: str) -> np.ndarray:
    from trimesh.transformations import euler_matrix

    t = _fbx_vec(block, "Lcl Translation", (0, 0, 0))
    rot = _fbx_vec(block, "Lcl Rotation", (0, 0, 0))
    sc = _fbx_vec(block, "Lcl Scaling", (1, 1, 1))
    m = euler_matrix(*np.radians(rot), axes="sxyz")  # FBX default order XYZ: R = Rz Ry Rx
    m[:3, :3] = m[:3, :3] @ np.diag(sc)
    m[:3, 3] = t
    return m


def convert_fbx_ascii6(src: Path, out_dir: Path, det: Detection) -> ConversionResult:
    """FBX 6.x ASCII (e.g. SketchUp/LightUp exports) that assimp and Blender refuse.

    Reads every Model node, composes world transforms along the "OO" Model->Model
    connections, and keeps the Mesh nodes' polygons (fan-triangulated).
    """
    import trimesh

    r = ConversionResult(str(src), "fbx", "fbx.ascii6", "ok", tool="archbench fbx6 parser")
    text = src.read_text("utf-8", "ignore")
    version = re.search(r"FBXVersion:\s*(\d+)", text[:4000])
    if not version or int(version.group(1)) >= 7000:
        r.status, r.warnings = "failed", ["not an FBX 6.x ASCII file"]
        return r
    if re.search(r'Property:\s*"(RotationPivot|ScalingPivot|PreRotation|RotationOffset)"', text):
        r.lost_features.append("pivot / pre-rotation properties ignored")

    starts = list(_FBX_MODEL.finditer(text))
    local: dict[str, np.ndarray] = {}
    meshes: dict[str, trimesh.Trimesh] = {}
    for i, m in enumerate(starts):
        end = starts[i + 1].start() if i + 1 < len(starts) else len(text)
        block = text[m.end():end]
        name = m.group(1)
        local[name] = _fbx_local_transform(block)
        if m.group(2) != "Mesh":
            continue
        verts, index = _fbx_array(block, "Vertices"), _fbx_array(block, "PolygonVertexIndex")
        if verts is None or index is None or len(verts) < 9:
            continue
        meshes[name] = trimesh.Trimesh(verts.reshape(-1, 3), _fbx_polygons_to_triangles(index), process=False)
    if not meshes:
        r.status, r.warnings = "failed", ["no mesh models found"]
        return r

    parent = {child: par for child, par in _FBX_CONNECT.findall(text)}

    def world(name: str, depth: int = 0) -> np.ndarray:
        if name not in local or depth > 64:
            return np.eye(4)
        return world(parent.get(name, ""), depth + 1) @ local[name]

    scene = trimesh.Scene()
    for name, mesh in meshes.items():
        scene.add_geometry(mesh, node_name=name, geom_name=name, transform=world(name))

    r.stats = _mesh_stats(scene) | {"fbx_version": int(version.group(1)), "model_nodes": len(local)}
    up = re.search(r'Property:\s*"UpAxis",\s*"int",\s*"",\s*(\d)', text)
    y_up = up is None or up.group(1) == "1"
    r.up_axis = f"{'Y' if y_up else 'Z'}-up ({'declared' if up else 'FBX default'})"
    core = _core_bounds(scene)
    ext = core[1] - core[0]
    if y_up:
        ext = _yz_swap(ext)
    factor = re.search(r'Property:\s*"UnitScaleFactor",\s*"double",\s*"",\s*([-0-9.eE]+)', text)
    if factor:
        scale = float(factor.group(1)) * 0.01  # FBX: UnitScaleFactor is centimetres per unit
        r.units = next((u for u, v in UNIT_SCALES.items() if abs(v - scale) < 1e-9), f"{scale} m")
        r.unit_source = "declared"
        inferred, confident = infer_unit(ext)
        if confident and UNIT_SCALES[inferred] != scale:
            r.warnings.append(f"declared unit {r.units} disagrees with building-size inference ({inferred})")
    else:
        r.units, confident = infer_unit(ext)
        scale = UNIT_SCALES[r.units]
        r.unit_source = "inferred" if confident else "inferred (low confidence)"
    r.lost_features += ["materials and textures not carried over", "model hierarchy flattened"]
    out = out_dir / (src.stem + ".glb")
    _record_bounds(r, _scene_to_glb(scene, out, scale, y_up))
    r.outputs.append(str(out))
    return r

# ---------------------------------------------------------------- 2D CAD
def convert_dxf_ezdxf(src: Path, out_dir: Path, det: Detection, render: bool = True) -> ConversionResult:
    import ezdxf
    from ezdxf import recover

    r = ConversionResult(str(src), "dxf", "dxf.ezdxf", "ok", tool=f"ezdxf {ezdxf.__version__}")
    doc, auditor = recover.readfile(str(src))
    if auditor.has_errors:
        r.status = "partial"
        r.warnings.append(f"{len(auditor.errors)} DXF structure errors (recovered)")
    msp = doc.modelspace()
    counts: dict[str, int] = {}
    for e in msp:
        counts[e.dxftype()] = counts.get(e.dxftype(), 0) + 1
    ins = doc.header.get("$INSUNITS", 0)
    r.units, r.unit_source = DXF_INSUNITS.get(ins), "declared" if DXF_INSUNITS.get(ins) else None
    if r.units is None:
        r.warnings.append(f"$INSUNITS={ins} (unitless)")
    try:
        from ezdxf import bbox as ezbbox

        ext = ezbbox.extents(msp, fast=True)
        if ext.has_data:
            s = UNIT_SCALES.get(r.units or "", 1.0)
            r.bbox_m = [[round(v * s, 3) for v in ext.extmin], [round(v * s, 3) for v in ext.extmax]]
            span = float(max(ext.size.x, ext.size.y))
            if not 3.0 <= span * s <= 5000.0:
                likely = [u for u, k in UNIT_SCALES.items() if 3.0 <= span * k <= 5000.0]
                r.unit_source = "declared (implausible)"
                r.warnings.append(
                    f"declared unit {r.units or 'none'} gives a {span * s:.3g} m drawing; "
                    f"plausible units: {', '.join(likely) or 'none'}"
                )
    except Exception as exc:  # extents are informative only
        r.warnings.append(f"extents failed: {exc}")
    r.stats = {
        "dxfversion": doc.dxfversion,
        "layers": len(doc.layers),
        "blocks": len(doc.blocks),
        "layouts": len(doc.layouts),
        "modelspace_entities": sum(counts.values()),
        "entity_types": dict(sorted(counts.items(), key=lambda kv: -kv[1])),
    }
    for kind in ("ACAD_PROXY_ENTITY", "IMAGE", "OLE2FRAME"):
        if counts.get(kind):
            r.lost_features.append(f"{counts[kind]} {kind} entities not representable")
    xrefs = [b.name for b in doc.blocks if b.block_record.is_xref]
    if xrefs:
        r.lost_features.append(f"external references not resolved: {xrefs[:5]}")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / (src.stem + ".dxf")
    if src.resolve() != out.resolve():
        shutil.copyfile(src, out)
    r.outputs.append(str(out))
    if render:
        try:
            from ezdxf.addons.drawing import matplotlib as ezmpl

            png = out_dir / (src.stem + ".preview.png")
            ezmpl.qsave(msp, str(png), bg="#FFFFFF", dpi=150)
            r.outputs.append(str(png))
        except Exception as exc:
            r.warnings.append(f"preview render failed: {exc}")
    return r


def convert_dwg_libredwg(src: Path, out_dir: Path, det: Detection) -> ConversionResult:
    out_dir.mkdir(parents=True, exist_ok=True)
    dxf = out_dir / (src.stem + ".dxf")
    p = _run(["dwg2dxf", "-y", "-o", str(dxf), str(src)])
    if not dxf.exists():
        return ConversionResult(str(src), "dwg", "dwg.libredwg", "failed", tool="libredwg dwg2dxf",
                                warnings=[f"dwg2dxf: {(p.stderr or p.stdout).strip()[-400:]}"])
    r = convert_dxf_ezdxf(dxf, out_dir, Detection("dxf"))
    r.source, r.format, r.adapter, r.tool = str(src), "dwg", "dwg.libredwg+ezdxf", f"libredwg dwg2dxf; {r.tool}"
    r.stats["dwg_version"] = det.version
    if p.returncode != 0:
        r.status = "partial"
        r.warnings.append(f"dwg2dxf exit {p.returncode}")
    errs = [ln for ln in (p.stderr or "").splitlines() if "ERROR" in ln]
    if errs:
        r.warnings.append(f"dwg2dxf reported {len(errs)} errors, e.g. {errs[0][:160]}")
    return r


# ---------------------------------------------------------------- documents / images
def convert_pdf_pymupdf(src: Path, out_dir: Path, det: Detection) -> ConversionResult:
    import fitz

    r = ConversionResult(str(src), "pdf", "pdf.pymupdf", "ok", tool=f"pymupdf {fitz.VersionBind}")
    doc = fitz.open(src)
    out_dir.mkdir(parents=True, exist_ok=True)
    seen, n_vec, text_chars = set(), 0, 0
    for i, page in enumerate(doc, start=1):
        pix = page.get_pixmap(dpi=110)
        png = out_dir / f"page-{i:02d}.png"
        pix.save(png)
        r.outputs.append(str(png))
        txt = page.get_text()
        text_chars += len(txt)
        (out_dir / f"page-{i:02d}.txt").write_text(txt, encoding="utf-8")
        n_vec += len(page.get_drawings())
        for img in page.get_images(full=True):
            xref = img[0]
            if xref in seen:
                continue
            seen.add(xref)
            info = doc.extract_image(xref)
            if info and info.get("width", 0) >= 400:
                f = out_dir / f"page-{i:02d}-img-{xref}.{info['ext']}"
                f.write_bytes(info["image"])
                r.outputs.append(str(f))
    r.stats = {"pages": doc.page_count, "text_chars": text_chars, "embedded_images": len(seen), "vector_paths": n_vec}
    if n_vec < 50 and seen:
        r.warnings.append("drawings are raster images inside the PDF (no vector geometry)")
    return r


def convert_image_pillow(src: Path, out_dir: Path, det: Detection) -> ConversionResult:
    from PIL import Image

    r = ConversionResult(str(src), det.format, "image.pillow", "ok", tool="pillow")
    with Image.open(src) as im:
        im.load()
        r.stats = {"width": im.width, "height": im.height, "mode": im.mode}
        if det.format == "tiff":
            out_dir.mkdir(parents=True, exist_ok=True)
            out = out_dir / (src.stem + ".png")
            im.convert("RGB").save(out)
            r.outputs.append(str(out))
    return r


# ---------------------------------------------------------------- archives
def _safe_member(name: str) -> bool:
    p = PurePosixPath(name.replace("\\", "/"))
    return not p.is_absolute() and ".." not in p.parts and not re.match(r"^[A-Za-z]:", name)


def convert_archive(src: Path, out_dir: Path, det: Detection) -> ConversionResult:
    r = ConversionResult(str(src), det.format, f"archive.{det.format}", "ok")
    out_dir.mkdir(parents=True, exist_ok=True)
    if det.format == "zip":
        r.tool = "python zipfile"
        with zipfile.ZipFile(src) as z:
            infos = z.infolist()
            bad = [i.filename for i in infos if not _safe_member(i.filename)]
            total = sum(i.file_size for i in infos)
            if bad or total > MAX_ARCHIVE_BYTES or len(infos) > MAX_ARCHIVE_ENTRIES:
                r.status = "failed"
                r.warnings.append(f"refused: unsafe={bad[:3]} total_bytes={total} entries={len(infos)}")
                return r
            z.extractall(out_dir)
            names = [i.filename for i in infos if not i.is_dir()]
    else:
        r.tool = "bsdtar (libarchive)"
        listing = _run(["bsdtar", "-tf", str(src)])
        if listing.returncode != 0:
            r.status, r.warnings = "failed", [f"bsdtar list: {listing.stderr.strip()[-300:]}"]
            return r
        names = [n for n in listing.stdout.splitlines() if n and not n.endswith("/")]
        bad = [n for n in names if not _safe_member(n)]
        if bad or len(names) > MAX_ARCHIVE_ENTRIES:
            r.status, r.warnings = "failed", [f"refused: unsafe={bad[:3]} entries={len(names)}"]
            return r
        x = _run(["bsdtar", "-xf", str(src), "-C", str(out_dir)])
        if x.returncode != 0:
            r.status, r.warnings = "partial", [f"bsdtar extract: {x.stderr.strip()[-300:]}"]
        total = sum(f.stat().st_size for f in out_dir.rglob("*") if f.is_file())
        if total > MAX_ARCHIVE_BYTES:
            shutil.rmtree(out_dir)
            r.status, r.warnings = "failed", [f"refused after extract: {total} bytes"]
            return r
    r.outputs = [str(out_dir / n) for n in names if (out_dir / n).is_file()]
    r.stats = {"entries": len(names)}
    return r


def unsupported(reason: str) -> Callable:
    def _conv(src: Path, out_dir: Path, det: Detection) -> ConversionResult:
        return ConversionResult(str(src), det.format, "unsupported", "unsupported", warnings=[reason])

    return _conv


def skipped(reason: str) -> Callable:
    def _conv(src: Path, out_dir: Path, det: Detection) -> ConversionResult:
        return ConversionResult(str(src), det.format, "skipped", "skipped", warnings=[reason])

    return _conv


TIER2 = "Tier 2 format: needs the vendor application; export IFC/DWG manually or via a conversion worker"

# format -> converters in priority order (first non-failed result wins)
REGISTRY: dict[str, list[Callable]] = {
    "dwg": [convert_dwg_libredwg],
    "dxf": [convert_dxf_ezdxf],
    "pdf": [convert_pdf_pymupdf],
    "dae": [convert_mesh_trimesh],
    "obj": [convert_mesh_trimesh],
    "stl": [convert_mesh_trimesh],
    "glb": [convert_mesh_trimesh],
    "gltf": [convert_mesh_trimesh],
    "fbx": [convert_fbx_assimp, convert_fbx_ascii6],
    "zip": [convert_archive],
    "rar": [convert_archive],
    "7z": [convert_archive],
    "png": [convert_image_pillow],
    "jpeg": [convert_image_pillow],
    "tiff": [convert_image_pillow],
    "mtl": [skipped("material library; consumed by its OBJ")],
    "json": [skipped("structured metadata; kept as-is, no conversion needed")],
    "archicad": [unsupported(TIER2 + " (Archicad .pla/.pln)")],
    "skp": [unsupported(TIER2 + " (SketchUp)")],
    "rvt": [unsupported(TIER2 + " (Revit)")],
}


def convert(src: str | Path, out_dir: str | Path) -> ConversionResult:
    src, out_dir = Path(src), Path(out_dir)
    det = detect(src)
    converters = REGISTRY.get(det.format)
    if not converters:
        return ConversionResult(str(src), det.format, "none", "unsupported", warnings=[f"no adapter for '{det.format}'"])
    attempts: list[str] = []
    for conv in converters:
        t0 = time.time()
        try:
            res = conv(src, out_dir, det)
        except Exception as exc:  # recorded, then the next adapter is tried
            attempts.append(f"{getattr(conv, '__name__', conv)}: {type(exc).__name__}: {exc}"[:400])
            continue
        res.duration_s = round(time.time() - t0, 2)
        if res.status != "failed":
            res.warnings = attempts + res.warnings
            return res
        attempts.append(f"{res.adapter}: {'; '.join(res.warnings)}"[:400])
    return ConversionResult(str(src), det.format, "all-failed", "failed", warnings=attempts)


if __name__ == "__main__":
    import sys

    print(json.dumps(convert(sys.argv[1], sys.argv[2]).to_dict(), indent=2))
