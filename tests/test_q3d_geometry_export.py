"""Tests for the KiCad-to-Q3D STEP export validation helpers."""
import hashlib
from pathlib import Path

import pytest

from scripts.ci.export_q3d_geometry import inspect_step_file


def _write_step(path: Path, body: str = "") -> Path:
    path.write_text(
        "ISO-10303-21;\n"
        "HEADER;\n"
        "FILE_DESCRIPTION(('test'),'2;1');\n"
        "ENDSEC;\n"
        "DATA;\n"
        "#1=MANIFOLD_SOLID_BREP('board',#2);\n"
        "#2=CLOSED_SHELL('shell',());\n"
        "#3=ADVANCED_FACE('face',(),#2,.T.);\n"
        "#4=CARTESIAN_POINT('',(0.,0.,0.));\n"
        + body
        + "\nENDSEC;\nEND-ISO-10303-21;\n",
        encoding="utf-8",
    )
    # A realistic-size STEP exchange file should be more than a few bytes.
    with path.open("a", encoding="utf-8") as stream:
        stream.write("/*" + ("x" * 600) + "*/\n")
    return path


def test_inspect_step_file_records_digest_and_solid_entities(tmp_path):
    path = _write_step(tmp_path / "model.step")
    report = inspect_step_file(path)
    assert report["exchange_format"] == "STEP/ISO-10303-21"
    assert report["size_bytes"] == path.stat().st_size
    assert report["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert report["entity_counts"]["MANIFOLD_SOLID_BREP"] == 1
    assert report["entity_counts"]["CLOSED_SHELL"] == 1


def test_inspect_step_file_rejects_missing_exchange_markers(tmp_path):
    path = tmp_path / "bad.step"
    path.write_text("not a STEP file\n" + ("x" * 600), encoding="utf-8")
    with pytest.raises(ValueError, match="missing required exchange markers"):
        inspect_step_file(path)


def test_inspect_step_file_rejects_exchange_without_solid_geometry(tmp_path):
    path = tmp_path / "empty.step"
    path.write_text(
        "ISO-10303-21;\nHEADER;\nDATA;\n"
        + ("x" * 600)
        + "\nEND-ISO-10303-21;\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="no recognizable solid/shell geometry"):
        inspect_step_file(path)


def test_inspect_step_file_rejects_too_small_file(tmp_path):
    path = tmp_path / "tiny.step"
    path.write_text("ISO-10303-21;", encoding="utf-8")
    with pytest.raises(ValueError, match="unexpectedly small"):
        inspect_step_file(path)
