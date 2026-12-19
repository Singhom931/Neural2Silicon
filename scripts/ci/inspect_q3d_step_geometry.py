"""Inspect exported STEP solids and report layer/Z extent inventory.

This is a conservative, dependency-free STEP inspection helper. It parses
MANIFOLD_SOLID_BREP references, their CLOSED_SHELL surface bounds where
available, and STEP representation-item labels. It does not replace CAD/Q3D
import inspection or prove electrical connectivity.
"""
from __future__ import annotations

import argparse
import hashlib
import math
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

    definition_to_product: dict[int, int] = {}
    for entity_id, (kind, payload) in entities.items():
        if kind != "PRODUCT_DEFINITION":
            continue
        refs = [int(v) for v in re.findall(r"#(\d+)", payload)]
        # PRODUCT_DEFINITION is (id, description, formation, frame).
        if refs and refs[0] in formations:
            definition_to_product[entity_id] = formations[refs[0]]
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



def _solid_topology_vertex_envelope(
    shell_entity_id: int | None,
    entities: dict[int, tuple[str, str]],
    points: dict[int, tuple[float, float, float]],
) -> dict[str, Any] | None:
    """Bound only topological VERTEX_POINT coordinates reachable from a shell."""
    if shell_entity_id is None:
        return None
    traversable = {
        "CLOSED_SHELL", "ADVANCED_FACE", "FACE_BOUND", "FACE_OUTER_BOUND",
        "EDGE_LOOP", "ORIENTED_EDGE", "EDGE_CURVE",
    }
    pending = [shell_entity_id]
    visited: set[int] = set()
    vertices: list[tuple[float, float, float]] = []
    while pending:
        entity_id = pending.pop()
        if entity_id in visited:
            continue
        visited.add(entity_id)
        target = entities.get(entity_id)
        if not target:
            continue
        kind, payload = target
        if kind == "VERTEX_POINT":
            refs = [int(v) for v in re.findall(r"#(\d+)", payload)]
            if refs and refs[-1] in points:
                vertices.append(points[refs[-1]])
        elif kind in traversable:
            pending.extend(
                int(v) for v in re.findall(r"#(\d+)", payload)
                if int(v) not in visited
            )
    if not vertices:
        return None
    return {
        "x_min_mm": min(point[0] for point in vertices),
        "x_max_mm": max(point[0] for point in vertices),
        "y_min_mm": min(point[1] for point in vertices),
        "y_max_mm": max(point[1] for point in vertices),
        "z_min_mm": min(point[2] for point in vertices),
        "z_max_mm": max(point[2] for point in vertices),
        "vertex_point_count": len(vertices),
        "vertex_points_mm": [list(point) for point in vertices],
        "envelope_scope": (
            "Bounds of reachable BREP VERTEX_POINT coordinates only; "
            "curved-edge extrema are not analytically expanded."
        ),
    }


def _match_front_copper_solids_to_routes(
    product_inventory: list[dict[str, Any]],
    solid_records: list[dict[str, Any]],
    route_manifest: dict[str, Any],
    route_manifest_sha256: str,
    *,
    maximum_bbox_l1_error_mm: float = 0.02,
    minimum_runner_up_margin_mm: float = 1.0,
) -> dict[str, Any]:
    """Match F.Cu resistor-route envelopes to named STEP copper solids."""
    if route_manifest.get("schema") != "n2s.pcb-copper-centerline-routes/v2":
        raise ValueError("Unsupported resistor route manifest schema.")
    routes = route_manifest.get("routes")
    if not isinstance(routes, list) or not routes:
        raise ValueError("Resistor route manifest has no routes.")

    copper_product_ids = {
        solid_id
        for product in product_inventory
        if product.get("product_name") == "crossbar_copper"
        for solid_id in product.get("solid_entity_ids", [])
    }
    candidates = [
        record for record in solid_records
        if record.get("entity_id") in copper_product_ids
        and record.get("referenced_z_coordinates_mm") == [1.53, 1.565]
        and record.get("topology_vertex_envelope_mm") is not None
    ]
    if not candidates:
        raise ValueError("No front-copper STEP solids with topological vertex bounds.")

    candidate_ids = [record["entity_id"] for record in candidates]
    if len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError("Duplicate candidate STEP solid identifiers.")

    matches: list[dict[str, Any]] = []
    assigned_solid_ids: set[int] = set()
    seen_route_ids: set[str] = set()
    for route in routes:
        route_id = route.get("route_id")
        points = route.get("points_mm")
        width = route.get("trace_width_mm")
        if not isinstance(route_id, str) or not route_id or route_id in seen_route_ids:
            raise ValueError("Route manifest contains a missing or duplicate route_id.")
        seen_route_ids.add(route_id)
        if route.get("layer") != "F.Cu":
            raise ValueError(f"Route {route_id} is not on F.Cu; cannot use front-copper matching.")
        if not isinstance(points, list) or len(points) < 2:
            raise ValueError(f"Route {route_id} has invalid centerline points.")
        if not isinstance(width, (int, float)) or not float(width) > 0:
            raise ValueError(f"Route {route_id} has invalid trace width.")
        try:
            xs = [float(point[0]) for point in points]
            ys = [float(point[1]) for point in points]
        except (TypeError, ValueError, IndexError) as exc:
            raise ValueError(f"Route {route_id} has malformed centerline points.") from exc
        half_width = float(width) / 2.0
        # KiCad STEP export uses the same X axis and reversed Y axis.
        expected = {
            "x_min_mm": min(xs) - half_width,
            "x_max_mm": max(xs) + half_width,
            "y_min_mm": -max(ys) - half_width,
            "y_max_mm": -min(ys) + half_width,
        }
        scored: list[tuple[float, dict[str, Any]]] = []
        for candidate in candidates:
            envelope = candidate["topology_vertex_envelope_mm"]
            score = sum(
                abs(float(envelope[key]) - expected[key])
                for key in ("x_min_mm", "x_max_mm", "y_min_mm", "y_max_mm")
            )
            scored.append((score, candidate))
        scored.sort(key=lambda item: (item[0], item[1]["entity_id"]))
        best_score, best = scored[0]
        runner_up_score = scored[1][0] if len(scored) > 1 else float("inf")
        margin = runner_up_score - best_score
        if best_score > maximum_bbox_l1_error_mm:
            raise ValueError(
                f"Route {route_id} has no STEP solid within the geometry tolerance "
                f"({best_score:.6f} mm > {maximum_bbox_l1_error_mm:.6f} mm)."
            )
        if margin < minimum_runner_up_margin_mm:
            raise ValueError(
                f"Route {route_id} STEP match is ambiguous: runner-up margin "
                f"{margin:.6f} mm < {minimum_runner_up_margin_mm:.6f} mm."
            )
        solid_id = best["entity_id"]
        if solid_id in assigned_solid_ids:
            raise ValueError(f"Multiple routes matched STEP solid #{solid_id}.")
        assigned_solid_ids.add(solid_id)
        matches.append({
            "route_id": route_id,
            "solid_entity_id": solid_id,
            "layer": route["layer"],
            "trace_width_mm": float(width),
            "centerline_length_mm": route.get("measured_centerline_length_mm"),
            "bbox_l1_error_mm": best_score,
            "runner_up_margin_mm": margin,
            "expected_step_bbox_mm": expected,
            "actual_step_bbox_mm": {
                key: best["topology_vertex_envelope_mm"][key]
                for key in ("x_min_mm", "x_max_mm", "y_min_mm", "y_max_mm")
            },
        })
    return {
        "schema": "n2s.q3d-resistor-route-step-solid-mapping/v1",
        "status": "unique_geometric_matches",
        "route_manifest_sha256": route_manifest_sha256,
        "coordinate_transform": {
            "step_x_mm": "board_x_mm",
            "step_y_mm": "-board_y_mm",
            "description": "KiCad STEP product-local coordinates to board-plan coordinates.",
        },
        "matching_method": (
            "L1 difference of X/Y BREP VERTEX_POINT bounding coordinates; "
            "expected bounds are route centerlines expanded by half trace width."
        ),
        "maximum_bbox_l1_error_mm": maximum_bbox_l1_error_mm,
        "minimum_runner_up_margin_mm": minimum_runner_up_margin_mm,
        "route_count": len(routes),
        "matched_route_count": len(matches),
        "candidate_front_copper_solid_count": len(candidates),
        "unique_solid_count": len(assigned_solid_ids),
        "maximum_observed_bbox_l1_error_mm": max(item["bbox_l1_error_mm"] for item in matches),
        "minimum_observed_runner_up_margin_mm": min(item["runner_up_margin_mm"] for item in matches),
        "matches": sorted(matches, key=lambda item: item["route_id"]),
        "scope": (
            "Unique geometric envelope correspondence only. Does not prove complete "
            "trace topology, copper continuity, terminal connectivity, electrical "
            "resistance, layer-stack correctness or Q3D solver validity."
        ),
    }



def _match_bus_net_groups_to_step_solids(
    product_inventory: list[dict[str, Any]],
    solid_records: list[dict[str, Any]],
    bus_manifest: dict[str, Any],
    bus_manifest_sha256: str,
    *,
    maximum_bbox_l1_error_mm: float = 0.20,
    minimum_runner_up_margin_mm: float = 1.0,
) -> dict[str, Any]:
    """Match each layer/net bus geometry group to one copper STEP solid."""
    if bus_manifest.get("schema") != "n2s.pcb-copper-bus-routes/v1":
        raise ValueError("Unsupported bus route manifest schema.")
    segments = bus_manifest.get("segments")
    if not isinstance(segments, list) or not segments:
        raise ValueError("Bus route manifest has no segments.")

    layer_signatures = {
        "B.Cu": [-0.035, 0.0],
        "In1.Cu": [1.295, 1.33],
        "In2.Cu": [0.2, 0.235],
    }
    copper_solid_ids = {
        solid_id
        for product in product_inventory
        if product.get("product_name") == "crossbar_copper"
        for solid_id in product.get("solid_entity_ids", [])
    }
    candidates_by_layer = {
        layer: [
            record for record in solid_records
            if record.get("entity_id") in copper_solid_ids
            and record.get("referenced_z_coordinates_mm") == signature
            and record.get("topology_vertex_envelope_mm") is not None
        ]
        for layer, signature in layer_signatures.items()
    }

    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for segment in segments:
        segment_id = segment.get("segment_id")
        layer = segment.get("layer")
        net = segment.get("net")
        if not isinstance(segment_id, str) or not segment_id:
            raise ValueError("Bus manifest contains a missing segment_id.")
        if layer not in layer_signatures:
            raise ValueError(f"Unsupported bus copper layer: {layer!r}.")
        if not isinstance(net, str) or not net:
            raise ValueError(f"Bus segment {segment_id} has no net name.")
        groups.setdefault((layer, net), []).append(segment)

    matches: list[dict[str, Any]] = []
    assigned_solids: set[int] = set()
    for (layer, net), group_segments in sorted(groups.items()):
        candidates = candidates_by_layer[layer]
        if len(candidates) < 2:
            raise ValueError(f"Insufficient STEP candidates for {layer}.")
        all_x: list[float] = []
        all_step_y: list[float] = []
        widths: set[float] = set()
        segment_ids: list[str] = []
        for segment in group_segments:
            width = segment.get("width_mm")
            start = segment.get("start_mm")
            end = segment.get("end_mm")
            if not isinstance(width, (int, float)) or not float(width) > 0:
                raise ValueError(f"Bus segment {segment['segment_id']} has invalid width.")
            if not isinstance(start, list) or not isinstance(end, list) or len(start) != 2 or len(end) != 2:
                raise ValueError(f"Bus segment {segment['segment_id']} has invalid endpoints.")
            try:
                x0, y0 = float(start[0]), float(start[1])
                x1, y1 = float(end[0]), float(end[1])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Bus segment {segment['segment_id']} has non-numeric endpoints.") from exc
            half_width = float(width) / 2.0
            all_x.extend((x0 - half_width, x0 + half_width, x1 - half_width, x1 + half_width))
            all_step_y.extend((-y0 - half_width, -y0 + half_width, -y1 - half_width, -y1 + half_width))
            widths.add(float(width))
            segment_ids.append(segment["segment_id"])
        expected = {
            "x_min_mm": min(all_x),
            "x_max_mm": max(all_x),
            "y_min_mm": min(all_step_y),
            "y_max_mm": max(all_step_y),
        }
        scored: list[tuple[float, dict[str, Any]]] = []
        for candidate in candidates:
            envelope = candidate["topology_vertex_envelope_mm"]
            score = sum(
                abs(float(envelope[key]) - expected[key])
                for key in ("x_min_mm", "x_max_mm", "y_min_mm", "y_max_mm")
            )
            scored.append((score, candidate))
        scored.sort(key=lambda item: (item[0], item[1]["entity_id"]))
        best_score, best = scored[0]
        runner_up_margin = scored[1][0] - best_score
        if best_score > maximum_bbox_l1_error_mm:
            raise ValueError(
                f"Bus group {layer}/{net} has no STEP solid within tolerance "
                f"({best_score:.6f} mm > {maximum_bbox_l1_error_mm:.6f} mm)."
            )
        if runner_up_margin < minimum_runner_up_margin_mm:
            raise ValueError(
                f"Bus group {layer}/{net} match is ambiguous: "
                f"runner-up margin {runner_up_margin:.6f} mm."
            )
        solid_id = best["entity_id"]
        if solid_id in assigned_solids:
            raise ValueError(f"Multiple bus groups matched STEP solid #{solid_id}.")
        assigned_solids.add(solid_id)
        envelope = best["topology_vertex_envelope_mm"]
        matches.append({
            "layer": layer,
            "net": net,
            "solid_entity_id": solid_id,
            "segment_count": len(group_segments),
            "segment_ids": sorted(segment_ids),
            "trace_widths_mm": sorted(widths),
            "bbox_l1_error_mm": best_score,
            "runner_up_margin_mm": runner_up_margin,
            "expected_step_bbox_mm": expected,
            "actual_step_bbox_mm": {
                key: envelope[key]
                for key in ("x_min_mm", "x_max_mm", "y_min_mm", "y_max_mm")
            },
        })

    if len(assigned_solids) != len(groups):
        raise ValueError("Bus net groups did not map one-to-one to STEP solids.")
    return {
        "schema": "n2s.q3d-bus-net-step-solid-mapping/v1",
        "status": "unique_net_group_geometric_matches",
        "bus_manifest_sha256": bus_manifest_sha256,
        "coordinate_transform": {
            "step_x_mm": "board_x_mm",
            "step_y_mm": "-board_y_mm",
        },
        "matching_method": (
            "Aggregate per-layer/net segment endpoints expanded by half width, "
            "compared with BREP VERTEX_POINT envelopes using four-bound L1 error."
        ),
        "maximum_bbox_l1_error_mm": maximum_bbox_l1_error_mm,
        "minimum_runner_up_margin_mm": minimum_runner_up_margin_mm,
        "net_group_count": len(groups),
        "matched_net_group_count": len(matches),
        "unique_solid_count": len(assigned_solids),
        "maximum_observed_bbox_l1_error_mm": max(item["bbox_l1_error_mm"] for item in matches),
        "minimum_observed_runner_up_margin_mm": min(item["runner_up_margin_mm"] for item in matches),
        "matches": sorted(matches, key=lambda item: (item["layer"], item["net"])),
        "scope": (
            "Layer/net aggregate geometric correspondence only. Does not prove "
            "individual segment topology, copper continuity, pad/via connectivity, "
            "electrical resistance, or Q3D solver validity."
        ),
    }




def _match_endpoint_centres_to_pad_product(
    product_inventory: list[dict[str, Any]],
    solid_records: list[dict[str, Any]],
    resistor_routes: dict[str, Any],
    bus_manifest: dict[str, Any],
    *,
    coordinate_tolerance_mm: float = 0.30,
    minimum_solids_per_endpoint: int = 5,
) -> dict[str, Any]:
    """Associate endpoint centres with the five-layer STEP pad-solid cluster."""
    if resistor_routes.get("schema") != "n2s.pcb-copper-centerline-routes/v2":
        raise ValueError("Unsupported resistor route manifest schema for endpoint check.")
    if bus_manifest.get("schema") != "n2s.pcb-copper-bus-routes/v1":
        raise ValueError("Unsupported bus manifest schema for endpoint check.")
    vias = bus_manifest.get("vias")
    if not isinstance(vias, list) or not vias:
        raise ValueError("Bus manifest has no endpoint vias.")

    pad_solid_ids = {
        solid_id
        for product in product_inventory
        if product.get("product_name") == "crossbar_pad"
        for solid_id in product.get("solid_entity_ids", [])
    }
    pad_solids = [
        record for record in solid_records
        if record.get("entity_id") in pad_solid_ids
        and record.get("topology_vertex_envelope_mm") is not None
    ]
    if len(pad_solids) != len(pad_solid_ids):
        raise ValueError("Not every pad-product solid has a topological vertex envelope.")

    terminals_by_pad: dict[str, dict[str, Any]] = {}
    for route in resistor_routes.get("routes", []):
        for terminal in route.get("terminals", []):
            pad_id = terminal.get("pad_id")
            if not isinstance(pad_id, str) or pad_id in terminals_by_pad:
                raise ValueError("Resistor terminal pad IDs are missing or duplicated.")
            terminals_by_pad[pad_id] = terminal

    results: list[dict[str, Any]] = []
    claimed_solids: set[int] = set()
    seen_pads: set[str] = set()
    for via in vias:
        pad_id = via.get("pad_id")
        via_id = via.get("via_id")
        center = via.get("center_mm")
        if not isinstance(pad_id, str) or not pad_id or pad_id in seen_pads:
            raise ValueError("Via manifest contains a missing or duplicate pad_id.")
        seen_pads.add(pad_id)
        if not isinstance(via_id, str) or not via_id:
            raise ValueError(f"Endpoint {pad_id} has no via_id.")
        if not isinstance(center, list) or len(center) != 2:
            raise ValueError(f"Endpoint {pad_id} has malformed centre coordinates.")
        terminal = terminals_by_pad.get(pad_id)
        if terminal is None:
            raise ValueError(f"Endpoint via {via_id} has no resistor terminal counterpart.")
        terminal_center = terminal.get("center_mm")
        if not isinstance(terminal_center, list) or any(
            abs(float(center[i]) - float(terminal_center[i])) > 1e-7 for i in range(2)
        ):
            raise ValueError(f"Via and resistor terminal coordinates disagree for {pad_id}.")

        expected = (float(center[0]), -float(center[1]))
        scored: list[tuple[float, dict[str, Any]]] = []
        for record in pad_solids:
            envelope = record["topology_vertex_envelope_mm"]
            # A STEP pad solid may have several disconnected boundary
            # components. Use the nearest actual BREP vertex to the known
            # hole centre; envelope midpoints are not pad centres.
            points = record.get("topology_vertex_points_mm", [])
            if not points:
                continue
            distance = min(
                math.hypot(float(point[0]) - expected[0], float(point[1]) - expected[1])
                for point in points
            )
            if distance <= coordinate_tolerance_mm:
                scored.append((distance, record))
        scored.sort(key=lambda item: (item[0], item[1]["entity_id"]))
        if len(scored) < minimum_solids_per_endpoint:
            raise ValueError(
                f"Endpoint {pad_id} has only {len(scored)} pad solids within "
                f"{coordinate_tolerance_mm:.3f} mm; expected at least {minimum_solids_per_endpoint}."
            )
        ids = [record["entity_id"] for _, record in scored]
        overlap = claimed_solids.intersection(ids)
        if overlap:
            raise ValueError(f"Pad solids are associated with multiple endpoint centres: {sorted(overlap)}.")
        claimed_solids.update(ids)
        z_hist = Counter(
            tuple(record.get("referenced_z_coordinates_mm", []))
            for _, record in scored
        )
        results.append({
            "pad_id": pad_id,
            "via_id": via_id,
            "route_id": via.get("route_id"),
            "net": via.get("net"),
            "expected_step_center_mm": list(expected),
            "matching_pad_solid_count": len(ids),
            "matching_pad_solid_entity_ids": sorted(ids),
            "minimum_vertex_distance_mm": scored[0][0],
            "maximum_vertex_distance_mm": max(distance for distance, _ in scored),
            "z_signature_counts": [
                {"z_coordinates_mm": list(z), "solid_count": count}
                for z, count in sorted(z_hist.items())
            ],
            "pad_diameter_mm": float(via.get("diameter_mm")),
            "drill_diameter_mm": float(via.get("drill_mm")),
        })

    if set(terminals_by_pad) != seen_pads:
        raise ValueError("Via manifest and resistor terminal pad-ID sets differ.")
    return {
        "schema": "n2s.q3d-endpoint-pad-step-cluster-mapping/v1",
        "status": "all_endpoint_centres_have_pad_product_clusters",
        "coordinate_transform": {"step_x_mm": "board_x_mm", "step_y_mm": "-board_y_mm"},
        "coordinate_tolerance_mm": coordinate_tolerance_mm,
        "minimum_solids_per_endpoint": minimum_solids_per_endpoint,
        "endpoint_count": len(results),
        "matched_endpoint_count": len(results),
        "unique_pad_id_count": len(seen_pads),
        "matched_pad_solid_count": len(claimed_solids),
        "pad_product_solid_count": len(pad_solid_ids),
        "unassociated_pad_solid_entity_ids": sorted(pad_solid_ids - claimed_solids),
        "maximum_observed_nearest_vertex_distance_mm": max(
            item["minimum_vertex_distance_mm"] for item in results
        ),
        "maximum_observed_cluster_vertex_distance_mm": max(
            item["maximum_vertex_distance_mm"] for item in results
        ),
        "endpoints": sorted(results, key=lambda item: item["pad_id"]),
        "scope": (
            "Endpoint-centre to nearby STEP pad-solid cluster association using "
            "topological vertices. Does not classify each sub-solid's physical role, "
            "prove plating continuity, electrical connectivity or resistance."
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


def inspect_step_solids(
    path: str | Path,
    resistor_routes_path: str | Path | None = None,
    bus_routes_path: str | Path | None = None,
) -> dict[str, Any]:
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
            "topology_vertex_envelope_mm": _solid_topology_vertex_envelope(shell_id, entities, points),
        })

    _attach_product_z_signatures(product_shape_inventory, solid_records)
    route_mapping = None
    route_manifest_sha256 = None
    if resistor_routes_path is not None:
        route_path = Path(resistor_routes_path)
        route_raw = route_path.read_bytes()
        route_manifest_sha256 = hashlib.sha256(route_raw).hexdigest()
        route_mapping = _match_front_copper_solids_to_routes(
            product_shape_inventory,
            solid_records,
            json.loads(route_raw.decode("utf-8")),
            route_manifest_sha256,
        )
    bus_mapping = None
    bus_manifest_sha256 = None
    if bus_routes_path is not None:
        bus_path = Path(bus_routes_path)
        bus_raw = bus_path.read_bytes()
        bus_manifest_sha256 = hashlib.sha256(bus_raw).hexdigest()
        bus_mapping = _match_bus_net_groups_to_step_solids(
            product_shape_inventory,
            solid_records,
            json.loads(bus_raw.decode("utf-8")),
            bus_manifest_sha256,
        )
        resistor_raw_for_pads = Path(resistor_routes_path).read_bytes() if resistor_routes_path else b""
        endpoint_pad_mapping = _match_endpoint_centres_to_pad_product(
            product_shape_inventory,
            solid_records,
            json.loads(resistor_raw_for_pads.decode("utf-8")),
            json.loads(bus_raw.decode("utf-8")),
        )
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
        "resistor_route_geometry_mapping": route_mapping,
        "bus_net_group_geometry_mapping": bus_mapping,
        "endpoint_pad_cluster_mapping": endpoint_pad_mapping if bus_mapping is not None else None,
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
    parser.add_argument(
        "--resistor-routes",
        help="Optional resistor_routes.json manifest for unique geometric mapping.",
    )
    parser.add_argument(
        "--bus-routes",
        help="Optional bus_routes.json manifest for layer/net group mapping.",
    )
    args = parser.parse_args()
    report = inspect_step_solids(args.step, args.resistor_routes, args.bus_routes)
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
