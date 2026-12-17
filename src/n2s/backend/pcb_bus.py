"""Layer-separated bus routing plan for the differential copper matrix.

The router connects every resistor endpoint pad to a logical row/column bus
using orthogonal centerlines and through-via records. It performs geometric
clearance checks but does not emit a KiCad board or replace PCB DRC.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any


def _point_segment_distance(point: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
    px, py = point
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    length2 = dx * dx + dy * dy
    if length2 == 0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / length2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _segments_intersect(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float], d: tuple[float, float]) -> bool:
    eps = 1e-9
    def orient(p: tuple[float, float], q: tuple[float, float], r: tuple[float, float]) -> float:
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    o1, o2 = orient(a, b, c), orient(a, b, d)
    o3, o4 = orient(c, d, a), orient(c, d, b)
    if abs(o1) < eps and _point_segment_distance(c, a, b) < eps:
        return True
    if abs(o2) < eps and _point_segment_distance(d, a, b) < eps:
        return True
    if abs(o3) < eps and _point_segment_distance(a, c, d) < eps:
        return True
    if abs(o4) < eps and _point_segment_distance(b, c, d) < eps:
        return True
    return (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0)


def _segment_distance(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float], d: tuple[float, float]) -> float:
    if _segments_intersect(a, b, c, d):
        return 0.0
    return min(
        _point_segment_distance(a, c, d),
        _point_segment_distance(b, c, d),
        _point_segment_distance(c, a, b),
        _point_segment_distance(d, a, b),
    )


def build_bus_routes(
    route_report: dict[str, Any],
    *,
    bus_track_width_mm: float = 0.30,
    via_diameter_mm: float = 1.00,
    via_drill_mm: float = 0.30,
    clearance_mm: float = 0.20,
    drill_clearance_mm: float = 0.25,
) -> dict[str, Any]:
    """Connect all endpoint pads to column/row buses on three distinct layers."""
    for name, value in {
        "bus_track_width_mm": bus_track_width_mm,
        "via_diameter_mm": via_diameter_mm,
        "via_drill_mm": via_drill_mm,
        "clearance_mm": clearance_mm,
        "drill_clearance_mm": drill_clearance_mm,
    }.items():
        if not math.isfinite(float(value)) or value <= 0:
            raise ValueError(f"{name} must be finite and positive.")
    if via_drill_mm >= via_diameter_mm:
        raise ValueError("Via drill must be smaller than via copper diameter.")

    board_width, board_height = map(float, route_report["board_size_mm"])
    cell_width, cell_height = map(float, route_report["cell_size_mm"])
    rows, columns = map(int, route_report["matrix_shape"])
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for route in route_report["routes"]:
        for pad in route["terminals"]:
            groups[pad["net"]].append({
                "pad": pad,
                "route_id": route["route_id"],
                "input_index": route["input_index"],
                "output_index": route["output_index"],
                "polarity": route["polarity"],
            })

    nets: list[dict[str, Any]] = []
    segments: list[dict[str, Any]] = []
    vias: list[dict[str, Any]] = []
    for col in range(columns):
        net = f"VIN_{col}"
        layer = "B.Cu"
        trunk_x = col * cell_width + cell_width / 2.0
        endpoints = sorted(groups[net], key=lambda item: (item["pad"]["center_mm"][1], item["pad"]["center_mm"][0]))
        ys = []
        for endpoint in endpoints:
            x, y = map(float, endpoint["pad"]["center_mm"])
            ys.append(y)
            segments.append({
                "segment_id": f"{net}_{endpoint['route_id']}_BRANCH",
                "net": net, "layer": layer, "role": "branch",
                "width_mm": bus_track_width_mm, "start_mm": [x, y], "end_mm": [trunk_x, y],
            })
            vias.append({
                "via_id": f"VIA_{endpoint['pad']['pad_id']}",
                "net": net, "route_id": endpoint["route_id"], "pad_id": endpoint["pad"]["pad_id"],
                "role": "input", "center_mm": [x, y], "diameter_mm": via_diameter_mm,
                "drill_mm": via_drill_mm, "span": ["F.Cu", "B.Cu"], "target_bus_layer": layer,
            })
        if ys:
            segments.append({
                "segment_id": f"{net}_TRUNK", "net": net, "layer": layer, "role": "trunk",
                "width_mm": bus_track_width_mm,
                "start_mm": [trunk_x, min(ys)], "end_mm": [trunk_x, max(ys)],
            })
        nets.append({"net": net, "layer": layer, "endpoint_count": len(endpoints), "trunk_axis": "vertical", "trunk_coordinate_mm": trunk_x})

    for row in range(rows):
        for polarity, layer in (("positive", "In1.Cu"), ("negative", "In2.Cu")):
            net = f"SUM_{'P' if polarity == 'positive' else 'N'}_{row}"
            endpoints = sorted(
                groups[net],
                key=lambda item: (
                    item["pad"]["center_mm"][0],
                    item["pad"]["center_mm"][1],
                ),
            )
            xs = [float(item["pad"]["center_mm"][0]) for item in endpoints]
            row_y_min = row * cell_height + clearance_mm + bus_track_width_mm / 2.0
            row_y_max = (row + 1) * cell_height - clearance_mm - bus_track_width_mm / 2.0

            # Search the available row for a trunk coordinate that maximizes
            # clearance from every foreign-net through-hole endpoint. The
            # endpoint pads span all copper layers, so checking only the target
            # routing layer would miss real annular-ring collisions.
            # The same clearance objective is evaluated over the same 0.05 mm
            # candidate grid, but use NumPy broadcasting rather than nested
            # Python point/segment loops. This keeps 16x16 routing practical
            # without weakening or sampling fewer clearance constraints.
            import numpy as np

            foreign_points = np.asarray(
                [
                    item["pad"]["center_mm"]
                    for other_net, items in groups.items() if other_net != net
                    for item in items
                ],
                dtype=np.float64,
            ).reshape((-1, 2))
            endpoint_x = np.asarray(
                [float(item["pad"]["center_mm"][0]) for item in endpoints],
                dtype=np.float64,
            )
            endpoint_y = np.asarray(
                [float(item["pad"]["center_mm"][1]) for item in endpoints],
                dtype=np.float64,
            )
            trunk_x_min = float(np.min(endpoint_x)) if endpoint_x.size else 0.0
            trunk_x_max = float(np.max(endpoint_x)) if endpoint_x.size else 0.0
            has_horizontal_trunk = trunk_x_max - trunk_x_min > 1e-9
            via_track_radius = via_diameter_mm / 2.0 + bus_track_width_mm / 2.0
            foreign_x = foreign_points[:, 0, None]
            foreign_y = foreign_points[:, 1, None]
            dx_to_branches = np.abs(foreign_x - endpoint_x[None, :])
            candidate_count = max(1, int(math.floor((row_y_max - row_y_min) / 0.05)))
            best_trunk_y = None
            best_clearance = -float("inf")
            for candidate_index in range(candidate_count + 1):
                candidate_y = min(row_y_max, row_y_min + candidate_index * 0.05)
                branch_y_min = np.minimum(endpoint_y, candidate_y)
                branch_y_max = np.maximum(endpoint_y, candidate_y)
                dy_to_branches = np.maximum(
                    np.maximum(branch_y_min[None, :] - foreign_y, 0.0),
                    foreign_y - branch_y_max[None, :],
                )
                branch_distances = np.hypot(dx_to_branches, dy_to_branches)
                zero_length_branches = np.abs(endpoint_y - candidate_y) <= 1e-9
                branch_distances[:, zero_length_branches] = np.inf
                candidate_min_distance = float(np.min(branch_distances))
                if has_horizontal_trunk:
                    dx_to_trunk = np.maximum(
                        np.maximum(trunk_x_min - foreign_points[:, 0], 0.0),
                        foreign_points[:, 0] - trunk_x_max,
                    )
                    trunk_distances = np.hypot(
                        dx_to_trunk, foreign_points[:, 1] - candidate_y
                    )
                    candidate_min_distance = min(
                        candidate_min_distance, float(np.min(trunk_distances))
                    )
                candidate_clearance = candidate_min_distance - via_track_radius
                if candidate_clearance > best_clearance:
                    best_clearance = candidate_clearance
                    best_trunk_y = candidate_y
            if best_trunk_y is None:
                raise ValueError(f"Unable to place output bus trunk for {net}.")
            trunk_y = best_trunk_y
            for endpoint in endpoints:
                x, y = map(float, endpoint["pad"]["center_mm"])
                xs.append(x)
                segments.append({
                    "segment_id": f"{net}_{endpoint['route_id']}_BRANCH",
                    "net": net, "layer": layer, "role": "branch",
                    "width_mm": bus_track_width_mm, "start_mm": [x, y], "end_mm": [x, trunk_y],
                })
                vias.append({
                    "via_id": f"VIA_{endpoint['pad']['pad_id']}",
                    "net": net, "route_id": endpoint["route_id"], "pad_id": endpoint["pad"]["pad_id"],
                    "role": "output", "center_mm": [x, y], "diameter_mm": via_diameter_mm,
                    "drill_mm": via_drill_mm, "span": ["F.Cu", "B.Cu"], "target_bus_layer": layer,
                })
            if xs:
                segments.append({
                    "segment_id": f"{net}_TRUNK", "net": net, "layer": layer, "role": "trunk",
                    "width_mm": bus_track_width_mm,
                    "start_mm": [min(xs), trunk_y], "end_mm": [max(xs), trunk_y],
                })
            nets.append({"net": net, "layer": layer, "endpoint_count": len(endpoints), "trunk_axis": "horizontal", "trunk_coordinate_mm": trunk_y})

    # Degenerate branches occur when an endpoint lies directly on its trunk;
    # a trunk can also collapse to a point when all endpoints share one axis
    # coordinate. These add no copper connectivity and are not legal KiCad
    # track segments, so omit them from the exported geometry.
    segments = [
        segment for segment in segments
        if math.dist(segment["start_mm"], segment["end_mm"]) > 1e-9
    ]

    bounds_ok = True
    for segment in segments:
        for x, y in (segment["start_mm"], segment["end_mm"]):
            half = segment["width_mm"] / 2.0
            if x < half + clearance_mm - 1e-8 or y < half + clearance_mm - 1e-8 or x > board_width - half - clearance_mm + 1e-8 or y > board_height - half - clearance_mm + 1e-8:
                bounds_ok = False

    via_board_edge_ok = True
    min_via_board_edge_clearance = float("inf")
    drill_board_edge_ok = True
    min_drill_board_edge_clearance = float("inf")
    for via in vias:
        x, y = map(float, via["center_mm"])
        via_radius = float(via["diameter_mm"]) / 2.0
        drill_radius = float(via["drill_mm"]) / 2.0
        copper_edge_gap = min(
            x - via_radius,
            y - via_radius,
            board_width - x - via_radius,
            board_height - y - via_radius,
        )
        drill_edge_gap = min(
            x - drill_radius,
            y - drill_radius,
            board_width - x - drill_radius,
            board_height - y - drill_radius,
        )
        min_via_board_edge_clearance = min(min_via_board_edge_clearance, copper_edge_gap)
        min_drill_board_edge_clearance = min(min_drill_board_edge_clearance, drill_edge_gap)
        if copper_edge_gap < clearance_mm - 1e-8:
            via_board_edge_ok = False
        if drill_edge_gap < drill_clearance_mm - 1e-8:
            drill_board_edge_ok = False

    same_layer_clearance_ok = True
    min_track_clearance = float("inf")
    for index, first in enumerate(segments):
        a = tuple(first["start_mm"])
        b = tuple(first["end_mm"])
        for second in segments[index + 1:]:
            if first["layer"] != second["layer"] or first["net"] == second["net"]:
                continue
            distance = _segment_distance(a, b, tuple(second["start_mm"]), tuple(second["end_mm"]))
            edge_gap = distance - (first["width_mm"] + second["width_mm"]) / 2.0
            min_track_clearance = min(min_track_clearance, edge_gap)
            if edge_gap < clearance_mm - 1e-8:
                same_layer_clearance_ok = False

    via_clearance_ok = True
    min_via_track_clearance = float("inf")
    closest_via_track_pair = None
    for segment in segments:
        a, b = tuple(segment["start_mm"]), tuple(segment["end_mm"])
        for via in vias:
            if via["net"] == segment["net"]:
                continue
            distance = _point_segment_distance(tuple(via["center_mm"]), a, b)
            edge_gap = distance - via["diameter_mm"] / 2.0 - segment["width_mm"] / 2.0
            if edge_gap < min_via_track_clearance:
                min_via_track_clearance = edge_gap
                closest_via_track_pair = {
                    "via_id": via["via_id"],
                    "via_net": via["net"],
                    "segment_id": segment["segment_id"],
                    "segment_net": segment["net"],
                    "segment_layer": segment["layer"],
                    "centerline_distance_mm": distance,
                    "edge_clearance_mm": edge_gap,
                }
            if edge_gap < clearance_mm - 1e-8:
                via_clearance_ok = False

    via_pair_clearance_ok = True
    min_via_via_clearance = float("inf")
    closest_via_pair = None
    for index, first in enumerate(vias):
        ax, ay = map(float, first["center_mm"])
        for second in vias[index + 1:]:
            if first["net"] == second["net"]:
                continue
            bx, by = map(float, second["center_mm"])
            center_distance = math.hypot(bx - ax, by - ay)
            edge_gap = center_distance - (
                float(first["diameter_mm"]) + float(second["diameter_mm"])
            ) / 2.0
            if edge_gap < min_via_via_clearance:
                min_via_via_clearance = edge_gap
                closest_via_pair = {
                    "via_a": first["via_id"],
                    "via_b": second["via_id"],
                    "net_a": first["net"],
                    "net_b": second["net"],
                    "center_distance_mm": center_distance,
                    "edge_clearance_mm": edge_gap,
                }
            if edge_gap < clearance_mm - 1e-8:
                via_pair_clearance_ok = False

    drill_pair_clearance_ok = True
    min_drill_drill_clearance = float("inf")
    closest_drill_pair = None
    for index, first in enumerate(vias):
        ax, ay = map(float, first["center_mm"])
        for second in vias[index + 1:]:
            if first["net"] == second["net"]:
                continue
            bx, by = map(float, second["center_mm"])
            center_distance = math.hypot(bx - ax, by - ay)
            edge_gap = center_distance - (
                float(first["drill_mm"]) + float(second["drill_mm"])
            ) / 2.0
            if edge_gap < min_drill_drill_clearance:
                min_drill_drill_clearance = edge_gap
                closest_drill_pair = {
                    "via_a": first["via_id"],
                    "via_b": second["via_id"],
                    "net_a": first["net"],
                    "net_b": second["net"],
                    "center_distance_mm": center_distance,
                    "edge_clearance_mm": edge_gap,
                }
            if edge_gap < drill_clearance_mm - 1e-8:
                drill_pair_clearance_ok = False

    if min_via_board_edge_clearance == float("inf"):
        min_via_board_edge_clearance = None
    if min_drill_board_edge_clearance == float("inf"):
        min_drill_board_edge_clearance = None
    if min_drill_drill_clearance == float("inf"):
        min_drill_drill_clearance = None
    if min_via_via_clearance == float("inf"):
        min_via_via_clearance = None
    if min_track_clearance == float("inf"):
        min_track_clearance = None
    if min_via_track_clearance == float("inf"):
        min_via_track_clearance = None
    endpoint_count = sum(net["endpoint_count"] for net in nets)
    return {
        "schema": "n2s.pcb-copper-bus-routes/v1",
        "board_size_mm": [board_width, board_height],
        "stackup": ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
        "routing_strategy": {
            "input_buses": "B.Cu_vertical_column_trunks",
            "positive_output_buses": "In1.Cu_horizontal_row_trunks",
            "negative_output_buses": "In2.Cu_horizontal_row_trunks",
            "resistor_paths": "F.Cu",
        },
        "bus_track_width_mm": bus_track_width_mm,
        "clearance_mm": clearance_mm,
        "drill_clearance_mm": drill_clearance_mm,
        "via": {"type": "through_hole", "diameter_mm": via_diameter_mm, "drill_mm": via_drill_mm},
        "net_count": len(nets),
        "endpoint_via_count": len(vias),
        "segment_count": len(segments),
        "nets": nets,
        "vias": vias,
        "segments": segments,
        "validation": {
            "all_bus_segments_inside_board_clearance": bounds_ok,
            "all_bus_vias_inside_board_copper_edge_clearance": via_board_edge_ok,
            "all_bus_drills_inside_board_edge_clearance": drill_board_edge_ok,
            "minimum_bus_via_copper_edge_to_board_mm": min_via_board_edge_clearance,
            "minimum_bus_drill_edge_to_board_mm": min_drill_board_edge_clearance,
            "different_nets_clear_on_same_copper_layer": same_layer_clearance_ok,
            "through_via_clearance_to_other_net_tracks": via_clearance_ok,
            "different_net_vias_have_minimum_clearance": via_pair_clearance_ok,
            "different_net_drills_have_minimum_clearance": drill_pair_clearance_ok,
            "minimum_same_layer_track_edge_clearance_mm": min_track_clearance,
            "minimum_via_to_other_net_track_edge_clearance_mm": min_via_track_clearance,
            "closest_via_to_other_net_track_pair": closest_via_track_pair,
            "minimum_different_net_via_edge_clearance_mm": min_via_via_clearance,
            "closest_different_net_via_pair": closest_via_pair,
            "minimum_different_net_drill_edge_clearance_mm": min_drill_drill_clearance,
            "closest_different_net_drill_pair": closest_drill_pair,
        },
        "connectivity_status": "logical_bus_centerlines_connect_each_endpoint_to_its_net_trunk",
        "manufacturing_status": "routing_centerlines_and_through_vias_only_not_kicad_drc",
        "limitations": [
            "All endpoint vias are modeled as through-hole vias; annular rings and drill clearances are simplified.",
            "Bus routes are orthogonal centerlines, not offset copper polygons.",
            "Via copper and drill edge distances to the board outline are checked geometrically; full copper pours, solder mask and fabrication tolerances remain outside this router.",
            "No KiCad board, DRC, Gerber or drill files are generated.",
        ],
    }
