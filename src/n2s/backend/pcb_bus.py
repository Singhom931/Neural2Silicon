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
                # A candidate trunk coordinate must not coincide with an
                # endpoint: that would create a zero-length branch which is
                # removed from the route list and would disconnect its via.
                zero_length_branches = np.abs(endpoint_y - candidate_y) <= 1e-9
                if np.any(zero_length_branches):
                    continue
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

    # The following checks are all-pairs geometric validations. Vectorize
    # their exact distance calculations while retaining pairwise net/layer
    # exclusions and the same minimum-clearance thresholds.
    import numpy as np

    segment_count = len(segments)
    seg_start = np.asarray([s["start_mm"] for s in segments], dtype=np.float64).reshape((-1, 2))
    seg_end = np.asarray([s["end_mm"] for s in segments], dtype=np.float64).reshape((-1, 2))
    seg_width = np.asarray([s["width_mm"] for s in segments], dtype=np.float64)
    seg_net = np.asarray([s["net"] for s in segments], dtype=object)
    seg_layer = np.asarray([s["layer"] for s in segments], dtype=object)
    same_layer_clearance_ok = True
    min_track_clearance = float("inf")
    if segment_count > 1:
        first_idx, second_idx = np.triu_indices(segment_count, k=1)
        eligible = (seg_layer[first_idx] == seg_layer[second_idx]) & (seg_net[first_idx] != seg_net[second_idx])
        first_idx, second_idx = first_idx[eligible], second_idx[eligible]
        if first_idx.size:
            # Segment distance: intersection test plus the four endpoint-to-
            # segment distances. Use vector arrays and retain the exact test
            # semantics of _segment_distance().
            a, b = seg_start[first_idx], seg_end[first_idx]
            c2, d2 = seg_start[second_idx], seg_end[second_idx]
            def point_segment_distances(points, starts, ends):
                delta = ends - starts
                length2 = np.einsum("ij,ij->i", delta, delta)
                rel = points - starts
                t = np.divide(
                    np.einsum("ij,ij->i", rel, delta), length2,
                    out=np.zeros_like(length2), where=length2 > 0,
                )
                t = np.clip(t, 0.0, 1.0)
                nearest = starts + t[:, None] * delta
                return np.hypot(*(points - nearest).T)
            # General intersection via orientation predicates and collinear
            # endpoint checks. Bounding-box overlap cheaply gates candidates.
            eps = 1e-9
            bbox_overlap = (
                (np.maximum(np.minimum(a[:,0], b[:,0]), np.minimum(c2[:,0], d2[:,0])) <= np.minimum(np.maximum(a[:,0], b[:,0]), np.maximum(c2[:,0], d2[:,0])) + eps)
                & (np.maximum(np.minimum(a[:,1], b[:,1]), np.minimum(c2[:,1], d2[:,1])) <= np.minimum(np.maximum(a[:,1], b[:,1]), np.maximum(c2[:,1], d2[:,1])) + eps)
            )
            def orient(p, q, r):
                return (q[:,0]-p[:,0])*(r[:,1]-p[:,1]) - (q[:,1]-p[:,1])*(r[:,0]-p[:,0])
            o1, o2 = orient(a,b,c2), orient(a,b,d2)
            o3, o4 = orient(c2,d2,a), orient(c2,d2,b)
            intersection = ((o1 > 0) != (o2 > 0)) & ((o3 > 0) != (o4 > 0)) & bbox_overlap
            collinear = (
                ((np.abs(o1) < eps) & (point_segment_distances(c2,a,b) < eps))
                | ((np.abs(o2) < eps) & (point_segment_distances(d2,a,b) < eps))
                | ((np.abs(o3) < eps) & (point_segment_distances(a,c2,d2) < eps))
                | ((np.abs(o4) < eps) & (point_segment_distances(b,c2,d2) < eps))
            )
            distances = np.minimum.reduce((
                point_segment_distances(a,c2,d2),
                point_segment_distances(b,c2,d2),
                point_segment_distances(c2,a,b),
                point_segment_distances(d2,a,b),
            ))
            distances[intersection | collinear] = 0.0
            gaps = distances - (seg_width[first_idx] + seg_width[second_idx]) / 2.0
            min_track_clearance = float(np.min(gaps))
            same_layer_clearance_ok = bool(np.all(gaps >= clearance_mm - 1e-8))

    via_clearance_ok = True
    min_via_track_clearance = float("inf")
    closest_via_track_pair = None
    via_count = len(vias)
    if segment_count and via_count:
        via_centers = np.asarray([v["center_mm"] for v in vias], dtype=np.float64)
        via_diameters = np.asarray([v["diameter_mm"] for v in vias], dtype=np.float64)
        via_nets = np.asarray([v["net"] for v in vias], dtype=object)
        sx0, sy0 = np.minimum(seg_start[:,0], seg_end[:,0]), np.minimum(seg_start[:,1], seg_end[:,1])
        sx1, sy1 = np.maximum(seg_start[:,0], seg_end[:,0]), np.maximum(seg_start[:,1], seg_end[:,1])
        px = via_centers[None,:,0]
        py = via_centers[None,:,1]
        dx = np.maximum(np.maximum(sx0[:,None]-px, 0.0), px-sx1[:,None])
        dy = np.maximum(np.maximum(sy0[:,None]-py, 0.0), py-sy1[:,None])
        # Refine bounding-box distance with exact projection onto each segment.
        vx = (seg_end-seg_start)[:,0,None]
        vy = (seg_end-seg_start)[:,1,None]
        denom = vx*vx + vy*vy
        t = np.divide(
            (px-seg_start[:,0,None])*vx + (py-seg_start[:,1,None])*vy,
            denom, out=np.zeros_like(denom + np.zeros_like(px)), where=denom > 0
        )
        t = np.clip(t,0.0,1.0)
        nearest_x = seg_start[:,0,None] + t*vx
        nearest_y = seg_start[:,1,None] + t*vy
        distances = np.hypot(px-nearest_x, py-nearest_y)
        gaps = distances - via_diameters[None,:]/2.0 - seg_width[:,None]/2.0
        eligible = seg_net[:,None] != via_nets[None,:]
        gaps[~eligible] = np.inf
        if np.any(eligible):
            flat = int(np.argmin(gaps))
            si, vi = np.unravel_index(flat, gaps.shape)
            min_via_track_clearance = float(gaps[si,vi])
            closest_via_track_pair = {
                "via_id": vias[vi]["via_id"], "via_net": vias[vi]["net"],
                "segment_id": segments[si]["segment_id"], "segment_net": segments[si]["net"],
                "segment_layer": segments[si]["layer"],
                "centerline_distance_mm": float(distances[si,vi]),
                "edge_clearance_mm": min_via_track_clearance,
            }
            via_clearance_ok = bool(np.all(gaps[eligible] >= clearance_mm - 1e-8))

    via_pair_clearance_ok = True
    min_via_via_clearance = float("inf")
    closest_via_pair = None
    drill_pair_clearance_ok = True
    min_drill_drill_clearance = float("inf")
    closest_drill_pair = None
    if via_count > 1:
        centers = np.asarray([v["center_mm"] for v in vias], dtype=np.float64)
        nets_array = np.asarray([v["net"] for v in vias], dtype=object)
        diameters = np.asarray([v["diameter_mm"] for v in vias], dtype=np.float64)
        drills = np.asarray([v["drill_mm"] for v in vias], dtype=np.float64)
        first_idx, second_idx = np.triu_indices(via_count, k=1)
        pair_mask = nets_array[first_idx] != nets_array[second_idx]
        first_idx, second_idx = first_idx[pair_mask], second_idx[pair_mask]
        if first_idx.size:
            center_distances = np.hypot(
                centers[first_idx,0]-centers[second_idx,0],
                centers[first_idx,1]-centers[second_idx,1],
            )
            via_gaps = center_distances-(diameters[first_idx]+diameters[second_idx])/2.0
            drill_gaps = center_distances-(drills[first_idx]+drills[second_idx])/2.0
            via_pos = int(np.argmin(via_gaps))
            drill_pos = int(np.argmin(drill_gaps))
            min_via_via_clearance = float(via_gaps[via_pos])
            min_drill_drill_clearance = float(drill_gaps[drill_pos])
            va, vb = int(first_idx[via_pos]), int(second_idx[via_pos])
            da, db = int(first_idx[drill_pos]), int(second_idx[drill_pos])
            closest_via_pair = {
                "via_a": vias[va]["via_id"], "via_b": vias[vb]["via_id"],
                "net_a": vias[va]["net"], "net_b": vias[vb]["net"],
                "center_distance_mm": float(center_distances[via_pos]),
                "edge_clearance_mm": min_via_via_clearance,
            }
            closest_drill_pair = {
                "via_a": vias[da]["via_id"], "via_b": vias[db]["via_id"],
                "net_a": vias[da]["net"], "net_b": vias[db]["net"],
                "center_distance_mm": float(center_distances[drill_pos]),
                "edge_clearance_mm": min_drill_drill_clearance,
            }
            via_pair_clearance_ok = bool(np.all(via_gaps >= clearance_mm - 1e-8))
            drill_pair_clearance_ok = bool(np.all(drill_gaps >= drill_clearance_mm - 1e-8))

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
