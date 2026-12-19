"""Tests for the KiCad-to-Q3D STEP export validation helpers."""
import hashlib
import importlib.util
from pathlib import Path

import pytest


def _load_ci_script(module_name, filename):
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "ci" / filename
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load CI helper script: {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_exporter = _load_ci_script("export_q3d_geometry", "export_q3d_geometry.py")
inspect_step_file = _exporter.inspect_step_file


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

def test_export_q3d_step_runs_kicad_with_all_copper_geometry_flags(tmp_path, monkeypatch):
    import json
    from subprocess import CompletedProcess

    exporter = _exporter

    board = tmp_path / "crossbar.kicad_pcb"
    board.write_text("(kicad_pcb (version 20250101))\n", encoding="utf-8")
    output = tmp_path / "q3d" / "crossbar.step"
    executable = tmp_path / "kicad-cli"
    executable.write_text("", encoding="utf-8")
    captured = {}

    def fake_run(command, check, capture_output, text):
        captured["command"] = command
        step_output = Path(command[command.index("--output") + 1])
        _write_step(step_output)
        return CompletedProcess(command, 0, stdout="STEP exported", stderr="")

    monkeypatch.setattr(exporter.subprocess, "run", fake_run)
    report = exporter.export_q3d_step(board, output, kicad_cli=str(executable))

    command = captured["command"]
    for flag in (
        "--board-only",
        "--include-tracks",
        "--include-pads",
        "--include-zones",
        "--include-inner-copper",
    ):
        assert flag in command
    assert report["board_sha256"] == hashlib.sha256(board.read_bytes()).hexdigest()
    assert report["solver_run_performed"] is False
    assert report["status"] == "step_geometry_exported_pending_q3d_import_inspection"
    saved = json.loads(output.with_suffix(".report.json").read_text(encoding="utf-8"))
    assert saved["sha256"] == report["sha256"]


def test_export_q3d_step_surfaces_kicad_cli_errors(tmp_path, monkeypatch):
    from subprocess import CompletedProcess

    from scripts.ci import export_q3d_geometry as exporter

    board = tmp_path / "crossbar.kicad_pcb"
    board.write_text("(kicad_pcb)\n", encoding="utf-8")
    executable = tmp_path / "kicad-cli"
    executable.write_text("", encoding="utf-8")

    def fake_run(command, check, capture_output, text):
        return CompletedProcess(command, 5, stdout="", stderr="export failed")

    monkeypatch.setattr(exporter.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="export failed"):
        exporter.export_q3d_step(board, tmp_path / "q3d" / "model.step", kicad_cli=str(executable))

