"""Inspect exported STEP solids and report layer/Z extent inventory.

This is a conservative, dependency-free STEP inspection helper. It parses
MANIFOLD_SOLID_BREP references, their CLOSED_SHELL surface bounds where
available, and STEP representation-item labels. It does not replace CAD/Q3D
import inspection or prove electrical connectivity.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


def inspect_step_solids(path: str | Path) -> dict[str, Any]:
    step_path = Path(path)
    if not step_path.is_file():
        raise FileNotFoundError(step_path)
    raw = step_path.read_bytes()
    text = raw.decode("utf-8")
    if "ISO-10303-21;" not in text or "END-ISO-10303-21;" not in text:
        raise ValueError("Not a complete ISO-10303-21 STEP exchange file.")

    # STEP entities can span physical lines. Retain entity references and
    # their types; this lets the report distinguish solids from face/surface
    # counts without relying on raw token counts.
    entities: dict[int, tuple[str, str]] = {}
    for match in re.finditer(r"#(\d+)\s*=\s*([A-Z0-9_]+)\s*\((.*?)\)\s*;", text, re.S):
        entities[int(match.group(1))] = (match.group(2), match.group(3))

    points: dict[int, tuple[float, float, float]] = {}
    for entity_id, (kind, payload) in entities.items():
        if kind != "CARTESIAN_POINT":
            continue
        match = re.search(r"\(\s*([-+0-9.Ee]+)\s*,\s*([-+0-9.Ee]+)\s*,\s*([-+0-9.Ee]+)\s*\)", payload)
        if match:
            points[entity_id] = tuple(float(match.group(i)) for i in range(1, 4))

    solid_records = []
    surface_counts = Counter()
    for entity_id, (kind, payload) in entities.items():
        if kind != "MANIFOLD_SOLID_BREP":
            continue
        refs = [int(value) for value in re.findall(r"#(\d+)", payload)]
        shell_id = refs[-1] if refs else None
        shell = entities.get(shell_id, (None, ""))[1] if shell_id else ""
        face_ids = [int(value) for value in re.findall(r"#(\d+)", shell)]
        z_values: list[float] = []
        referenced_surface_types = Counter()
        for face_id in face_ids:
            face = entities.get(face_id)
            if not face:
                continue
            face_refs = [int(value) for value in re.findall(r"#(\d+)", face[1])]
            for ref_id in face_refs:
                target = entities.get(ref_id)
                if target and target[0] in {
                    "CYLINDRICAL_SURFACE", "PLANE", "CONICAL_SURFACE",
                    "SPHERICAL_SURFACE", "TOROIDAL_SURFACE"
                }:
                    referenced_surface_types[target[0]] += 1
                    # Analytic STEP surfaces reference an AXIS2_PLACEMENT_3D;
                    # its first reference is the origin CARTESIAN_POINT. Follow
                    # this bounded chain rather than treating the placement as a point.
                    surface_refs = [int(v) for v in re.findall(r"#(\\d+)", target[1])]
                    for surface_ref in surface_refs:
                        if surface_ref in points:
                            z_values.append(points[surface_ref][2])
                            continue
                        placement = entities.get(surface_ref)
                        if not placement or placement[0] != "AXIS2_PLACEMENT_3D":
                            continue
                        placement_refs = [
                            int(v) for v in re.findall(r"#(\\d+)", placement[1])
                        ]
                        for placement_ref in placement_refs:
                            if placement_ref in points:
                                z_values.append(points[placement_ref][2])
        surface_counts.update(referenced_surface_types)
        solid_records.append({
            "entity_id": entity_id,
            "shell_entity_id": shell_id,
            "face_reference_count": len(face_ids),
            "surface_reference_counts": dict(referenced_surface_types),
            "referenced_z_coordinates_mm": sorted(set(round(z, 9) for z in z_values)),
        })

    if not solid_records:
        raise ValueError("STEP file contains no MANIFOLD_SOLID_BREP entities.")

    # Count physical entities by the surface types actually referenced from
    # each solid. Report their union so consumers can inspect expected features.
    z_coordinates = sorted({
        z for record in solid_records for z in record["referenced_z_coordinates_mm"]
    })
    return {
        "schema": "n2s.q3d-step-solid-inspection/v1",
        "file": step_path.name,
        "size_bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "solid_count": len(solid_records),
        "entity_type_counts": dict(Counter(kind for kind, _ in entities.values())),
        "referenced_surface_type_counts": dict(surface_counts),
        "referenced_z_coordinate_values_mm": z_coordinates,
        "solid_records": solid_records,
        "inspection_scope": (
            "STEP entity-reference and surface-placement inspection only; "
            "not a verified copper-layer, conductor-continuity, terminal, "
            "material-assignment or Q3D solve result"
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", required=True, help="STEP model to inspect")
    parser.add_argument("--output", help="Optional JSON report destination")
    args = parser.parse_args()
    report = inspect_step_solids(args.step)
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
