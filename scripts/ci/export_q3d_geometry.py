"""Export and validate a physical-copper STEP model for Ansys Q3D handoff."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any


_REQUIRED_STEP_MARKERS = (
    "ISO-10303-21;",
    "HEADER;",
    "DATA;",
    "END-ISO-10303-21;",
)
_SOLID_ENTITY_PATTERN = re.compile(
    r"\b(?:MANIFOLD_SOLID_BREP|BREP_WITH_VOIDS|CLOSED_SHELL|"
    r"ADVANCED_FACE|CYLINDRICAL_SURFACE|CARTESIAN_POINT)\b"
)


def inspect_step_file(path: str | Path) -> dict[str, Any]:
    """Perform basic STEP container/geometry checks, not CAD topology signoff."""
    step_path = Path(path)
    if not step_path.is_file():
        raise FileNotFoundError(f"STEP export was not created: {step_path}")
    raw = step_path.read_bytes()
    if len(raw) < 512:
        raise ValueError(f"STEP export is unexpectedly small ({len(raw)} bytes).")
    try:
        content = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("STEP export is not an ASCII STEP file.") from exc

    missing = [marker for marker in _REQUIRED_STEP_MARKERS if marker not in content]
    if missing:
        raise ValueError(f"STEP file is missing required exchange markers: {missing}")

    entity_counts = {
        name: len(re.findall(rf"\b{name}\b", content))
        for name in (
            "MANIFOLD_SOLID_BREP",
            "BREP_WITH_VOIDS",
            "CLOSED_SHELL",
            "ADVANCED_FACE",
            "CYLINDRICAL_SURFACE",
            "CARTESIAN_POINT",
        )
    }
    if not any(
        entity_counts[name] > 0
        for name in ("MANIFOLD_SOLID_BREP", "BREP_WITH_VOIDS", "CLOSED_SHELL")
    ):
        raise ValueError("STEP export contains no recognizable solid/shell geometry.")

    return {
        "file": step_path.name,
        "size_bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "exchange_format": "STEP/ISO-10303-21",
        "entity_counts": entity_counts,
        "geometry_validation": (
            "container and solid-entity presence checked; object inventory, "
            "layer assignment, finite copper thickness, via continuity and "
            "terminal mapping still require CAD/Q3D import inspection"
        ),
    }


def export_q3d_step(
    board_path: str | Path,
    output_path: str | Path,
    *,
    kicad_cli: str | None = None,
) -> dict[str, Any]:
    """Export tracks, pads, inner copper and zones from the geometry-only board."""
    board = Path(board_path)
    output = Path(output_path)
    if not board.is_file():
        raise FileNotFoundError(f"KiCad board file not found: {board}")
    executable = kicad_cli or shutil.which("kicad-cli")
    if not executable:
        raise FileNotFoundError("kicad-cli was not found on PATH.")

    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        executable,
        "pcb", "export", "step",
        "--output", str(output),
        "--force",
        "--board-only",
        "--include-tracks",
        "--include-pads",
        "--include-zones",
        "--include-inner-copper",
        str(board),
    ]
    completed = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "KiCad STEP export failed with exit code "
            f"{completed.returncode}.\nstdout:\n{completed.stdout}\n"
            f"stderr:\n{completed.stderr}"
        )

    report = inspect_step_file(output)
    report.update({
        "schema": "n2s.q3d-step-export-report/v1",
        "board_file": board.name,
        "board_sha256": hashlib.sha256(board.read_bytes()).hexdigest(),
        "export_options": {
            "board_only": True,
            "include_tracks_and_outer_vias": True,
            "include_pads": True,
            "include_zones": True,
            "include_inner_copper": True,
            "components_excluded": True,
        },
        "kicad_cli": executable,
        "command": command,
        "solver_run_performed": False,
        "status": "step_geometry_exported_pending_q3d_import_inspection",
        "warnings": [
            "STEP entity counts do not prove the expected copper-object inventory.",
            "Inspect all four copper layers, 64 endpoint pads/vias, 32 weight traces and bus continuity in CAD/Q3D.",
            "The KiCad geometry carrier has one logical net; preserve physical solids and do not collapse them to an ideal electrical net.",
            "The exported board is based on provisional stackup/material assumptions.",
        ],
    })
    report_path = output.with_suffix(".report.json")
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--board", required=True, help="Geometry-only KiCad .kicad_pcb")
    parser.add_argument("--output", required=True, help="Destination STEP file")
    parser.add_argument("--kicad-cli", help="Optional explicit kicad-cli executable")
    args = parser.parse_args()
    report = export_q3d_step(args.board, args.output, kicad_cli=args.kicad_cli)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
