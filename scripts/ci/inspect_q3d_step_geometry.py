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


def _parse_step_entities(step_text: str) -> dict[int, tuple[str, str]]:
    """Parse STEP DATA entities with balanced parentheses and quoted strings."""
    entities: dict[int, tuple[str, str]] = {}
    header = re.compile(r"#(\d+)\s*=\s*([A-Z0-9_]+)\s*\(")
    position = 0
    while True:
        match = header.search(step_text, position)
        if match is None:
            break
        entity_id = int(match.group(1))
        kind = match.group(2)
        payload_start = match.end()
        depth = 1
        in_string = False
        cursor = payload_start
        while cursor < len(step_text):
            char = step_text[cursor]
            if char == "'":
                if in_string and cursor + 1 < len(step_text) and step_text[cursor + 1] == "'":
                    cursor += 2
                    continue
                in_string = not in_string
            elif not in_string:
                if char == "(":
                    depth += 1
                elif char == ")":
                    depth -= 1
                    if depth == 0:
                        break
            cursor += 1
        if depth != 0:
            raise ValueError(f"Unterminated STEP entity #{entity_id} ({kind}).")
        payload = step_text[payload_start:cursor]
        terminator = cursor + 1
        while terminator < len(step_text) and step_text[terminator].isspace():
            terminator += 1
        if terminator >= len(step_text) or step_text[terminator] != ";":
            raise ValueError(f"Missing semicolon after STEP entity #{entity_id}.")
        if entity_id in entities:
            raise ValueError(f"Duplicate STEP entity identifier #{entity_id}.")
        entities[entity_id] = (kind, payload)
        position = terminator + 1
    return entities


def _step_string_arguments(payload: str) -> list[str]:
    """Return STEP single-quoted string arguments, preserving doubled quotes."""
    values: list[str] = []
    cursor = 0
    while cursor < len(payload):
        if payload[cursor] != "'":
            cursor += 1
            continue
        cursor += 1
        value: list[str] = []
        while cursor < len(payload):
            char = payload[cursor]
            if char == "'":
                if cursor + 1 < len(payload) and payload[cursor + 1] == "'":
                    value.append("'")
                    cursor += 2
                    continue
                cursor += 1
                values.append("".join(value))
                break
            value.append(char)
            cursor += 1
        else:
            raise ValueError("Unterminated STEP string literal.")
    return values


def _product_shape_inventory(
    entities: dict[int, tuple[str, str]],
) -> list[dict[str, Any]]:
    """Map STEP PRODUCT names through definitions to direct solid shape items."""
    products: dict[int, str] = {}
    for entity_id, (kind, payload) in entities.items():
        if kind == "PRODUCT":
            strings = _step_string_arguments(payload)
            products[entity_id] = strings[0] if strings else ""

    formations: dict[int, int] = {}
    for entity_id, (kind, payload) in entities.items():
        if kind == "PRODUCT_DEFINITION_FORMATION":
            refs = [int(v) for v in re.findall(r"#(\d+)", payload)]
            if refs:
                formations[entity_id] = refs[-1]

    definitions: dict[int, int] = {}
    for entity_id, (kind, payload) in entities.items():
        if kind == "PRODUCT_DEFINITION":
            refs = [int(v) for v in re.findall(r"#(\d+)", payload)]
            if refs:
                # PRODUCT_DEFINITION is (id, description, formation, frame).
                definitions[refs[0]] = entity_id

    definition_to_product = {
        definition_id: formations[product_formation_id]
        for product_formation_id, definition_ids in definitions.items()
        if product_formation_id in formations
        for definition_id in definition_ids
    }
    pds_to_product: dict[int, int] = {}
    for entity_id, (kind, payload) in entities.items():
        if kind == "PRODUCT_DEFINITION_SHAPE":
            refs = [int(v) for v in re.findall(r"#(\d+)", payload)]
            if refs and refs[-1] in definition_to_product:
                pds_to_product[entity_id] = definition_to_product[refs[-1]]

    inventory: list[dict[str, Any]] = []
    for _entity_id, (kind, payload) in entities.items():
        if kind != "SHAPE_DEFINITION_REPRESENTATION":
            continue
        refs = [int(v) for v in re.findall(r"#(\d+)", payload)]
        if len(refs) < 2 or refs[0] not in pds_to_product:
            continue
        product_id = pds_to_product[refs[0]]
        representation_id = refs[1]
        representation = entities.get(representation_id)
        if not representation:
            continue
        representation_type, representation_payload = representation
        if representation_type not in {
            "SHAPE_REPRESENTATION",
            "ADVANCED_BREP_SHAPE_REPRESENTATION",
        }:
            continue
        item_refs = [int(v) for v in re.findall(r"#(\d+)", representation_payload)]
        solid_ids = sorted({
            ref_id for ref_id in item_refs
            if entities.get(ref_id, (None, ""))[0] == "MANIFOLD_SOLID_BREP"
        })
        inventory.append({
            "product_entity_id": product_id,
            "product_name": products.get(product_id, ""),
            "representation_entity_id": representation_id,
            "representation_type": representation_type,
            "solid_count": len(solid_ids),
            "solid_entity_ids": solid_ids,
            "inventory_scope": (
                "Direct solid items listed by this STEP product representation; "
                "not a semantic classification of copper, pads, substrate or vias."
            ),
        })
    return sorted(inventory, key=lambda row: (row["product_name"], row["product_entity_id"]))


def _solid_reachable_point_envelope(
    shell_entity_id: int | None,
    entities: dict[int, tuple[str, str]],
    points: dict[int, tuple[float, float, float]],
) -> dict[str, Any] | None:
    """Collect vertex/placement points reachable from a solid shell and bound them."""
    if shell_entity_id is None:
        return None
    pending = [shell_entity_id]
    visited: set[int] = set()
    coordinate_points: list[tuple[float, float, float]] = []
    while pending:
        entity_id = pending.pop()
        if entity_id in visited:
            continue
        visited.add(entity_id)
        if entity_id in points:
            coordinate_points.append(points[entity_id])
            continue
        target = entities.get(entity_id)
        if not target:
            continue
        pending.extend(
            int(value) for value in re.findall(r"#(\d+)", target[1])
            if int(value) not in visited
        )
    if not coordinate_points:
        return None
    return {
        "x_min_mm": min(point[0] for point in coordinate_points),
        "x_max_mm": max(point[0] for point in coordinate_points),
        "y_min_mm": min(point[1] for point in coordinate_points),
        "y_max_mm": max(point[1] for point in coordinate_points),
        "z_min_mm": min(point[2] for point in coordinate_points),
        "z_max_mm": max(point[2] for point in coordinate_points),
        "reachable_point_count": len(coordinate_points),
        "envelope_scope": (
            "Bounds of reachable STEP Cartesian points, including surface placements; "
            "not a tessellated extrema proof or a board-coordinate transform check."
        ),
    }


def _attach_product_z_signatures(
    product_inventory: list[dict[str, Any]],
    solid_records: list[dict[str, Any]],
) -> None:
    """Attach placement-Z signature histograms to each product inventory row."""
    solid_by_id = {record["entity_id"]: record for record in solid_records}
    for product in product_inventory:
        signatures = Counter(
            tuple(solid_by_id[solid_id]["referenced_z_coordinates_mm"])
            for solid_id in product["solid_entity_ids"]
            if solid_id in solid_by_id
        )
        product["referenced_z_signature_counts"] = [
            {
                "z_coordinates_mm": list(signature),
                "solid_count": count,
            }
            for signature, count in sorted(signatures.items())
        ]


def _product_solid_coverage(
    product_inventory: list[dict[str, Any]],
    all_solid_ids: set[int],
) -> tuple[int, list[int]]:
    """Return unique product-mapped solid count and unmapped BREP entity IDs."""
    mapped_solid_ids = {
        solid_id
        for product in product_inventory
        for solid_id in product["solid_entity_ids"]
    }
    return len(mapped_solid_ids), sorted(all_solid_ids - mapped_solid_ids)


def inspect_step_solids(path: str | Path) -> dict[str, Any]:
    step_path = Path(path)
    if not step_path.is_file():
        raise FileNotFoundError(step_path)
    raw = step_path.read_bytes()
    text = raw.decode("utf-8")
    if "ISO-10303-21;" not in text or "END-ISO-10303-21;" not in text:
        raise ValueError("Not a complete ISO-10303-21 STEP exchange file.")

    entities = _parse_step_entities(text)
    product_shape_inventory = _product_shape_inventory(entities)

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
                    surface_refs = [int(v) for v in re.findall(r"#(\d+)", target[1])]
                    for surface_ref in surface_refs:
                        if surface_ref in points:
                            z_values.append(points[surface_ref][2])
                            continue
                        placement = entities.get(surface_ref)
                        if not placement or placement[0] != "AXIS2_PLACEMENT_3D":
                            continue
                        placement_refs = [
                            int(v) for v in re.findall(r"#(\d+)", placement[1])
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
            "reachable_cartesian_point_envelope_mm": _solid_reachable_point_envelope(shell_id, entities, points),
        })

    _attach_product_z_signatures(product_shape_inventory, solid_records)
    all_solid_ids = {record["entity_id"] for record in solid_records}
    product_representation_solid_count, unmapped_solid_ids = (
        _product_solid_coverage(product_shape_inventory, all_solid_ids)
    )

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
        "product_shape_inventory": product_shape_inventory,
        "product_representation_solid_count": product_representation_solid_count,
        "unmapped_solid_entity_ids": unmapped_solid_ids,
        "entity_type_counts": dict(Counter(kind for kind, _ in entities.values())),
        "referenced_surface_type_counts": dict(surface_counts),
        "referenced_z_coordinate_values_mm": z_coordinates,
        "solid_records": solid_records,
        "solid_z_coordinate_values_mm": sorted({
            round(point[2], 9) for point in points.values()
        }),
        "inspection_scope": (
            "STEP entity-reference and Cartesian-point inventory only; "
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
