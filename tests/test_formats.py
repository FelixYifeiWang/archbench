"""Format layer tests. Synthetic tests always run; corpus tests need ARCHBENCH_RAW."""
import os
import zipfile
from pathlib import Path

import numpy as np
import pytest

from archbench.formats import convert, detect
from archbench.formats.convert import infer_unit
from archbench.formats.ingest import ingest, slugify

RAW = Path(os.environ.get("ARCHBENCH_RAW", "/nonexistent"))
corpus = pytest.mark.skipif(not RAW.exists(), reason="ARCHBENCH_RAW not set")

FW = RAW / "fallingwater"
SAV = RAW / "Villa Savoye — Le Corbusier"
PAT = RAW / "Villa Patio — Enzyme, Indonesia"


# ---------------------------------------------------------------- synthetic
def test_detect_ignores_wrong_extension(tmp_path):
    f = tmp_path / "drawing.png"
    f.write_bytes(b"%PDF-1.7\n%...")
    assert detect(f).format == "pdf"


def test_detect_dwg_version(tmp_path):
    f = tmp_path / "x.bin"
    f.write_bytes(b"AC1015" + b"\x00" * 100)
    d = detect(f)
    assert (d.format, d.version) == ("dwg", "2000")


def test_detect_archicad_container(tmp_path):
    f = tmp_path / "model.dat"
    f.write_bytes(b"ROF FDB \x10\x00\x02" + b"\x00" * 64)
    assert detect(f).format == "archicad"


def test_archicad_is_reported_unsupported_not_crashing(tmp_path):
    f = tmp_path / "model.pla"
    f.write_bytes(b"ROF FDB " + b"\x00" * 64)
    r = convert(f, tmp_path / "out")
    assert r.status == "unsupported" and "Tier 2" in r.warnings[0]


def test_zip_with_path_traversal_is_refused(tmp_path):
    z = tmp_path / "evil.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("../../escape.txt", "x")
    r = convert(z, tmp_path / "out")
    assert r.status == "failed"
    assert not (tmp_path.parent / "escape.txt").exists()


def test_unit_inference_inches_house():
    # a 20 m x 15 m x 8 m house modelled in inches
    unit, confident = infer_unit(np.array([20, 15, 8]) / 0.0254)
    assert (unit, confident) == ("in", True)


def test_unit_inference_unclear_when_nothing_fits():
    # a 0.5 m object is not a building in any unit
    assert infer_unit(np.array([0.5, 0.5, 0.5]))[1] is False


def test_unit_inference_metres_house():
    assert infer_unit(np.array([20.0, 15.0, 8.0])) == ("m", True)


def test_fbx6_ascii_quad_is_triangulated_and_rotated(tmp_path):
    # a 10 x 10 x 3 m box drawn Z-up, exported with the usual -90 deg X rotation to Y-up
    v = [0, 0, 0, 10, 0, 0, 10, 10, 0, 0, 10, 0, 0, 0, 3, 10, 0, 3, 10, 10, 3, 0, 10, 3]
    idx = [0, 1, 2, -4, 4, 5, 6, -8]
    f = tmp_path / "box.fbx"
    f.write_text(
        "; FBX 6.1.0 project file\nFBXHeaderExtension:  {\n\tFBXVersion: 6100\n}\nObjects: {\n"
        'Model: "Model::Box", "Mesh" {\n\tProperties60:  {\n'
        '\t\tProperty: "Lcl Rotation", "Lcl Rotation", "A+", -90.0,0.0,0.0\n\t}\n'
        f"\tVertices: {','.join(map(str, v))}\n\tPolygonVertexIndex: {','.join(map(str, idx))}\n}}\n}}\n"
    )
    r = convert(f, tmp_path / "out")
    assert r.adapter == "fbx.ascii6" and r.stats["faces"] == 4
    ext = np.array(r.bbox_m[1]) - np.array(r.bbox_m[0])
    assert np.allclose(ext, [10, 10, 3], atol=1e-6), ext


def test_dxf_flags_implausible_declared_units(tmp_path):
    import ezdxf

    doc = ezdxf.new()
    doc.header["$INSUNITS"] = 4  # says mm, but the 30 x 20 plan is drawn in metres
    doc.modelspace().add_lwpolyline([(0, 0), (30, 0), (30, 20), (0, 20)], close=True)
    f = tmp_path / "plan.dxf"
    doc.saveas(f)
    r = convert(f, tmp_path / "out")
    assert r.unit_source == "declared (implausible)"


def test_json_metadata_is_recognised(tmp_path):
    f = tmp_path / "meta.json"
    f.write_text('{"project": "x", "levels": 2}')
    assert detect(f).format == "json"


def test_slugify_handles_em_dash_and_spaces():
    assert slugify("Villa Savoye — Le Corbusier") == "villa-savoye-le-corbusier"


# ---------------------------------------------------------------- corpus (golden)
@corpus
def test_pdf_page_count_despite_bad_metadata():
    r = convert(PAT / "2d and brief.pdf", Path("/tmp/ab-test/pdf"))
    assert r.status == "ok" and r.stats["pages"] == 11


@corpus
def test_pla_head_detected_as_archicad():
    heads = list(PAT.glob("*.pla.head64k"))
    assert heads and detect(heads[0]).format == "archicad"


@corpus
@pytest.mark.parametrize("dwg", [FW / "FLWfallingwaterdrawings.dwg", SAV / "floorplans.dwg"])
def test_dwg_converts_to_dxf_with_entities(dwg, tmp_path):
    r = convert(dwg, tmp_path)
    assert r.status in ("ok", "partial"), r.warnings
    assert r.stats["modelspace_entities"] > 0 and r.stats["layers"] > 0


@corpus
def test_fallingwater_dae_inches_to_metres(tmp_path):
    zr = convert(FW / "3Dfallingwater-house-frank-lloyd-wright/source/temp_export.zip", tmp_path / "zip")
    dae = next(Path(o) for o in zr.outputs if o.endswith(".dae"))
    r = convert(dae, tmp_path / "dae")
    assert r.status == "ok" and r.units == "in" and r.unit_source == "declared"
    ext = np.array(r.core_bbox_m[1]) - np.array(r.core_bbox_m[0])
    assert all(3 <= e <= 150 for e in ext), ext


@corpus
def test_savoye_fbx_from_rar(tmp_path):
    ar = convert(SAV / "3d/source/VILLA SAVOY 4.rar", tmp_path / "rar")
    assert ar.status == "ok"
    fbx = next(Path(o) for o in ar.outputs if o.lower().endswith(".fbx"))
    r = convert(fbx, tmp_path / "fbx")
    assert r.status == "ok", r.warnings
    ext = np.array(r.bbox_m[1]) - np.array(r.bbox_m[0])
    assert 5 <= max(ext[:2]) <= 250 and 2 <= ext[2] <= 80, ext


@corpus
def test_ingest_records_every_file(tmp_path):
    m = ingest(SAV, tmp_path, "savoye")
    n_raw = sum(1 for p in SAV.rglob("*") if p.is_file() and p.name != ".DS_Store")
    top_level = [f for f in m["files"] if "!/" not in f["original_path"]]
    assert len(top_level) == n_raw
    assert m["summary"]["by_status"].get("failed", 0) == 0
