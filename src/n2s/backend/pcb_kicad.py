"""KiCad board exporter for the fixed-weight copper crossbar geometry.

The board is a physical copper-geometry model. KiCad's net model treats the
continuous resistive copper network as one connected net; the separate
resistance values and matrix behavior remain in the generated SPICE model.
"""
from __future__ import annotations

import json
import math
import uuid
from pathlib import Path
from typing import Any


_BOARD_VERSION = 20240108
_COPPER_LAYERS = ("F.Cu", "In1.Cu", "In2.Cu", "B.Cu")
_NET_NAME = "COPPER_MATRIX"


def _fmt(value: float) -> str:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("KiCad coordinates and dimensions must be finite.")
    return f"{value:.6f}".rstrip("0").rstrip(".") or "0"


def _uid() -> str:
    return str(uuid.uuid4())


def _effects(*, hidden: bool = True) -> str:
    suffix = " hide" if hidden else ""
    return f"(effects (font (size 0.6 0.6) (thickness 0.1)){suffix})"


def _track_segment(
    start: list[float],
    end: list[float],
    width: float,
    layer: str,
    net_code: int = 1,
) -> str:
    if len(start) != 2 or len(end) != 2:
        raise ValueError("Track endpoints must be two-dimensional.")
    if math.dist(start, end) <= 1e-9:
        raise ValueError("KiCad track segments cannot have zero length.")
    if width <= 0:
        raise ValueError("Track width must be positive.")
    if layer not in _COPPER_LAYERS:
        raise ValueError(f"Unsupported copper layer: {layer}")
    return (
        f'(segment (start {_fmt(start[0])} {_fmt(start[1])}) '
        f'(end {_fmt(end[0])} {_fmt(end[1])}) (width {_fmt(width)}) '
        f'(layer "{layer}") (net {int(net_code)}) (tstamp {_uid()}))'
    )


def _point_segment_distance(point, start, end) -> float:
    px, py = map(float, point)
    ax, ay = map(float, start)
    bx, by = map(float, end)
    dx, dy = bx - ax, by - ay
    length_squared = dx * dx + dy * dy
    if length_squared <= 1e-18:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / length_squared))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _segments_intersect(a, b, c, d) -> bool:
    def orient(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    def on_segment(p, q, r):
        return (
            min(p[0], r[0]) - 1e-9 <= q[0] <= max(p[0], r[0]) + 1e-9
            and min(p[1], r[1]) - 1e-9 <= q[1] <= max(p[1], r[1]) + 1e-9
        )

    o1, o2 = orient(a, b, c), orient(a, b, d)
    o3, o4 = orient(c, d, a), orient(c, d, b)
    if ((o1 > 1e-9 and o2 < -1e-9) or (o1 < -1e-9 and o2 > 1e-9)) and (
        (o3 > 1e-9 and o4 < -1e-9) or (o3 < -1e-9 and o4 > 1e-9)
    ):
        return True
    return (
        (abs(o1) <= 1e-9 and on_segment(a, c, b))
        or (abs(o2) <= 1e-9 and on_segment(a, d, b))
        or (abs(o3) <= 1e-9 and on_segment(c, a, d))
        or (abs(o4) <= 1e-9 and on_segment(c, b, d))
    )


def _segment_distance(a, b, c, d) -> float:
    if _segments_intersect(a, b, c, d):
        return 0.0
    return min(
        _point_segment_distance(a, c, d),
        _point_segment_distance(b, c, d),
        _point_segment_distance(c, a, b),
        _point_segment_distance(d, a, b),
    )


def _validate_resistor_copper_clearances(
    routes: list[dict[str, Any]],
    *,
    track_clearance_mm: float = 0.15,
    pad_clearance_mm: float = 0.20,
) -> dict[str, Any]:
    segments = []
    pads = []
    for route in routes:
        route_id = route["route_id"]
        width = float(route["trace_width_mm"])
        own_pad_ids = {pad["pad_id"] for pad in route["terminals"]}
        pads.extend((route_id, pad) for pad in route["terminals"])
        for start, end in zip(route["points_mm"], route["points_mm"][1:]):
            if math.dist(start, end) > 1e-9:
                segments.append((route_id, width, start, end, own_pad_ids))

    # Broad-phase spatial index: only segment bounding boxes that overlap
    # after the required clearance expansion can violate the rule. Exact
    # segment distance is still evaluated for every candidate pair.
    min_track_gap = math.inf
    closest_track_pair = None
    segment_cell_mm = 5.0
    segment_buckets: dict[tuple[int, int], list[int]] = {}
    segment_bounds = []
    for index, (route_id, width, a, b, _) in enumerate(segments):
        pad = track_clearance_mm + width
        bounds = (
            min(float(a[0]), float(b[0])) - pad,
            min(float(a[1]), float(b[1])) - pad,
            max(float(a[0]), float(b[0])) + pad,
            max(float(a[1]), float(b[1])) + pad,
        )
        segment_bounds.append(bounds)
        x0, y0, x1, y1 = bounds
        for gx in range(math.floor(x0 / segment_cell_mm), math.floor(x1 / segment_cell_mm) + 1):
            for gy in range(math.floor(y0 / segment_cell_mm), math.floor(y1 / segment_cell_mm) + 1):
                segment_buckets.setdefault((gx, gy), []).append(index)

    candidate_pairs: set[tuple[int, int]] = set()
    for indices in segment_buckets.values():
        unique = sorted(set(indices))
        for offset, first_index in enumerate(unique):
            for second_index in unique[offset + 1:]:
                if segments[first_index][0] != segments[second_index][0]:
                    candidate_pairs.add((first_index, second_index))

    for first_index, second_index in candidate_pairs:
        route_a, width_a, a, b, _ = segments[first_index]
        route_b, width_b, c, d, _ = segments[second_index]
        # Cell overlap is conservative; this exact AABB gate further removes
        # candidates that cannot reach the required edge clearance.
        bounds_a, bounds_b = segment_bounds[first_index], segment_bounds[second_index]
        if (bounds_a[2] < min(c[0], d[0]) - track_clearance_mm - width_b / 2
                or bounds_b[2] < min(a[0], b[0]) - track_clearance_mm - width_a / 2
                or bounds_a[3] < min(c[1], d[1]) - track_clearance_mm - width_b / 2
                or bounds_b[3] < min(a[1], b[1]) - track_clearance_mm - width_a / 2):
            continue
        edge_gap = _segment_distance(a, b, c, d) - (width_a + width_b) / 2.0
        if edge_gap < min_track_gap:
            min_track_gap = edge_gap
            closest_track_pair = {
                "route_a": route_a, "route_b": route_b,
                "start_a_mm": list(a), "end_a_mm": list(b),
                "start_b_mm": list(c), "end_b_mm": list(d),
            }

    # Pads are indexed separately. Segment/pad comparisons are limited to
    # cells intersecting the pad's radius plus the trace radius and clearance.
    min_pad_gap = math.inf
    closest_pad_pair = None
    pad_cell_mm = segment_cell_mm
    pad_buckets: dict[tuple[int, int], list[tuple[str, dict[str, Any]]]] = {}
    for pad_route_id, pad in pads:
        x, y = map(float, pad["center_mm"])
        key = (math.floor(x / pad_cell_mm), math.floor(y / pad_cell_mm))
        pad_buckets.setdefault(key, []).append((pad_route_id, pad))

    for route_id, width, start, end, own_pad_ids in segments:
        search_radius = pad_clearance_mm + width / 2.0 + max(
            (float(pad["diameter_mm"]) / 2.0 for _, pad in pads), default=0.0
        )
        bounds = (
            min(float(start[0]), float(end[0])) - search_radius,
            min(float(start[1]), float(end[1])) - search_radius,
            max(float(start[0]), float(end[0])) + search_radius,
            max(float(start[1]), float(end[1])) + search_radius,
        )
        nearby_pads = []
        for gx in range(math.floor(bounds[0] / pad_cell_mm), math.floor(bounds[2] / pad_cell_mm) + 1):
            for gy in range(math.floor(bounds[1] / pad_cell_mm), math.floor(bounds[3] / pad_cell_mm) + 1):
                nearby_pads.extend(pad_buckets.get((gx, gy), []))
        for pad_route_id, pad in nearby_pads:
            if pad_route_id == route_id or pad["pad_id"] in own_pad_ids:
                continue
            pad_radius = float(pad["diameter_mm"]) / 2.0
            # AABB distance is a safe rejection test, not a replacement for
            # exact point-to-segment distance.
            px, py = map(float, pad["center_mm"])
            dx = max(min(start[0], end[0]) - px, 0.0, px - max(start[0], end[0]))
            dy = max(min(start[1], end[1]) - py, 0.0, py - max(start[1], end[1]))
            if math.hypot(dx, dy) > pad_radius + width / 2.0 + pad_clearance_mm:
                continue
            edge_gap = _point_segment_distance(pad["center_mm"], start, end) - pad_radius - width / 2.0
            if edge_gap < min_pad_gap:
                min_pad_gap = edge_gap
                closest_pad_pair = {
                    "route": route_id, "foreign_pad": pad["pad_id"],
                    "start_mm": list(start), "end_mm": list(end),
                    "pad_center_mm": list(pad["center_mm"]),
                }

    if min_track_gap < track_clearance_mm - 1e-8:
        raise ValueError(
            f"Resistor tracks violate inter-route clearance: {min_track_gap:.6f} mm; "
            f"pair={closest_track_pair!r}"
        )
    if min_pad_gap < pad_clearance_mm - 1e-8:
        raise ValueError(
            f"Resistor tracks violate foreign endpoint-pad clearance: {min_pad_gap:.6f} mm; "
            f"pair={closest_pad_pair!r}"
        )
    return {
        "minimum_inter_route_resistor_track_edge_clearance_mm": min_track_gap,
        "minimum_resistor_track_to_foreign_pad_edge_clearance_mm": min_pad_gap,
        "closest_inter_route_track_pair": closest_track_pair,
        "closest_track_to_foreign_pad_pair": closest_pad_pair,
        "required_inter_route_track_clearance_mm": track_clearance_mm,
        "required_track_to_foreign_pad_clearance_mm": pad_clearance_mm,
    }


def _endpoint_footprint(
    pad: dict[str, Any],
    via: dict[str, Any],
    reference: str,
) -> str:
    x, y = map(float, pad["center_mm"])
    pad_diameter = float(pad["diameter_mm"])
    via_diameter = float(via["diameter_mm"])
    drill = float(via["drill_mm"])
    if not math.isclose(pad_diameter, via_diameter, abs_tol=1e-7):
        raise ValueError(
            f"Endpoint pad {pad['pad_id']} diameter does not match its "
            "through-hole interconnect diameter."
        )
    if not 0 < drill < pad_diameter:
        raise ValueError(f"Invalid plated-hole dimensions for {pad['pad_id']}.")
    if not math.isclose(x, float(via["center_mm"][0]), abs_tol=1e-7) or not math.isclose(
        y, float(via["center_mm"][1]), abs_tol=1e-7
    ):
        raise ValueError(f"Endpoint pad and through-hole position differ for {pad['pad_id']}.")

    footprint_uuid = _uid()
    pad_uuid = _uid()
    path_uuid = _uid()
    reference_text = (
        f'(property "Reference" "{reference}" (at 0 -1.2 0) (layer "F.SilkS") '
        f'{_effects()})'
    )
    value_text = (
        f'(property "Value" "Copper endpoint" (at 0 1.2 0) (layer "F.Fab") '
        f'{_effects()})'
    )
    fp_reference = (
        f'(fp_text reference "{reference}" (at 0 -1.2 0) (layer "F.SilkS") '
        f'{_effects()} (uuid "{_uid()}"))'
    )
    fp_value = (
        f'(fp_text value "Copper endpoint" (at 0 1.2 0) (layer "F.Fab") '
        f'{_effects()} (uuid "{_uid()}"))'
    )
    pad_text = (
        f'(pad "1" thru_hole circle (at 0 0) '
        f'(size {_fmt(pad_diameter)} {_fmt(pad_diameter)}) '
        f'(drill {_fmt(drill)}) (layers "*.Cu" "*.Mask") '
        f'(net 1 "{_NET_NAME}") (uuid "{pad_uuid}"))'
    )
    return "\n".join((
        f'(footprint "N2S:Endpoint_TH" (layer "F.Cu") '
        f'(at {_fmt(x)} {_fmt(y)} 0) (uuid "{footprint_uuid}")',
        f'  (path "/{path_uuid}")',
        f'  {reference_text}',
        f'  {value_text}',
        '  (attr through_hole board_only exclude_from_bom exclude_from_pos_files)',
        f'  {fp_reference}',
        f'  {fp_value}',
        f'  {pad_text}',
        ')',
    ))



def _polyline_copper_polygon(points: list[list[float]], width: float) -> list[list[float]]:
    """Return a mitered, closed copper outline for a Manhattan centerline."""
    if len(points) < 2 or width <= 0:
        raise ValueError("A copper polygon requires a nonzero polyline and positive width.")
    # Route generators can retain duplicate vertices where a serpentine
    # segment joins the next lane. Remove only consecutive duplicates: they
    # carry no geometry and otherwise create invalid zero-length edges.
    local = []
    for point in points:
        candidate = [float(point[0]), float(point[1])]
        if not local or math.dist(candidate, local[-1]) > 1e-9:
            local.append(candidate)
    if len(local) < 2:
        raise ValueError("A copper polygon requires at least one nonzero segment.")
    origin = local[0]
    local = [[point[0] - origin[0], point[1] - origin[1]] for point in local]
    half = float(width) / 2.0
    directions = []
    for a, b in zip(local, local[1:]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = math.hypot(dx, dy)
        # Consecutive duplicates were removed above; keep this guard as a
        # defensive check against non-finite or malformed input.
        if length <= 1e-9:
            raise ValueError("Copper centerline contains a zero-length segment.")
        directions.append((dx / length, dy / length))
    left = []
    right = []
    for index, point in enumerate(local):
        if index == 0:
            nx, ny = -directions[0][1], directions[0][0]
            ox, oy = nx * half, ny * half
        elif index == len(local) - 1:
            nx, ny = -directions[-1][1], directions[-1][0]
            ox, oy = nx * half, ny * half
        else:
            prev_u, next_u = directions[index - 1], directions[index]
            prev_n = (-prev_u[1], prev_u[0])
            next_n = (-next_u[1], next_u[0])
            denominator = 1.0 + prev_u[0] * next_u[0] + prev_u[1] * next_u[1]
            if denominator <= 1e-9:
                raise ValueError("A 180-degree reversal cannot be offset as a simple copper polygon.")
            ox = half * (prev_n[0] + next_n[0]) / denominator
            oy = half * (prev_n[1] + next_n[1]) / denominator
        left.append([point[0] + ox, point[1] + oy])
        right.append([point[0] - ox, point[1] - oy])
    polygon = left + list(reversed(right))
    # KiCad closes fp_poly outlines; remove consecutive duplicate vertices.
    cleaned = []
    for point in polygon:
        if not cleaned or math.dist(point, cleaned[-1]) > 1e-8:
            cleaned.append(point)
    if len(cleaned) < 4:
        raise ValueError("Copper polygon collapsed to fewer than four vertices.")
    return cleaned


def _fp_copper_polygon(points: list[list[float]], width: float) -> str:
    polygon = _polyline_copper_polygon(points, width)
    coordinates = " ".join(f"(xy {_fmt(x)} {_fmt(y)})" for x, y in polygon)
    return (
        f'(fp_poly (pts {coordinates}) (stroke (width 0) (type solid)) '
        f'(fill yes) (layer "F.Cu") (uuid "{_uid()}"))'
    )


def _resistor_net_tie_footprint(
    route: dict[str, Any],
    via_by_pad: dict[str, dict[str, Any]],
    net_codes: dict[str, int],
    reference: str,
    footprint_name: str,
) -> str:
    """Embed one routed copper resistor as a two-pad, intentional net tie."""
    points = route["points_mm"]
    if len(points) < 2:
        raise ValueError(f"Resistor route {route['route_id']} has fewer than two points.")
    start = [float(v) for v in points[0]]
    end = [float(v) for v in points[-1]]
    terminals = route["terminals"]
    if len(terminals) != 2:
        raise ValueError(f"Resistor route {route['route_id']} must have two terminals.")
    first, second = terminals
    for terminal, point in ((first, start), (second, end)):
        if not all(math.isclose(float(a), float(b), abs_tol=1e-7)
                   for a, b in zip(terminal["center_mm"], point)):
            raise ValueError(f"Route endpoint does not match terminal {terminal['pad_id']}.")
        via = via_by_pad.get(terminal["pad_id"])
        if via is None:
            raise ValueError(f"Missing through-hole interconnect for {terminal['pad_id']}.")
        if not all(math.isclose(float(a), float(b), abs_tol=1e-7)
                   for a, b in zip(via["center_mm"], point)):
            raise ValueError(f"Via position does not match terminal {terminal['pad_id']}.")
    if first["net"] not in net_codes or second["net"] not in net_codes:
        raise ValueError(f"Unmapped electrical net on route {route['route_id']}.")
    width = float(route["trace_width_mm"])
    if width <= 0:
        raise ValueError("Resistor copper width must be positive.")
    footprint_uuid = _uid()
    local_end = [end[0] - start[0], end[1] - start[1]]
    pads = []
    for number, terminal in (("1", first), ("2", second)):
        via = via_by_pad[terminal["pad_id"]]
        diameter, drill = float(via["diameter_mm"]), float(via["drill_mm"])
        if not 0 < drill < diameter:
            raise ValueError(f"Invalid plated-hole dimensions for {terminal['pad_id']}.")
        pads.append(
            f'(pad "{number}" thru_hole circle (at {_fmt(0 if number == "1" else local_end[0])} '
            f'{_fmt(0 if number == "1" else local_end[1])}) '
            f'(size {_fmt(diameter)} {_fmt(diameter)}) (drill {_fmt(drill)}) '
            f'(layers "*.Cu" "*.Mask") (net {net_codes[terminal["net"]]} "{terminal["net"]}") '
            f'(uuid "{_uid()}"))'
        )
    if not any(math.dist(a, b) > 1e-9 for a, b in zip(points, points[1:])):
        raise ValueError(f"Resistor route {route['route_id']} has no copper segments.")
    return "\n".join((
        f'(footprint "N2S:{footprint_name}" (layer "F.Cu") '
        f'(at {_fmt(start[0])} {_fmt(start[1])} 0) (uuid "{footprint_uuid}")',
        f'  (property "Reference" "{reference}" (at 0 -1.2 0) (layer "F.SilkS") {_effects()})',
        f'  (property "Value" "Copper resistor net tie" (at 0 1.2 0) (layer "F.Fab") {_effects()})',
        '  (attr through_hole board_only exclude_from_bom exclude_from_pos_files)',
        '  (net_tie_pad_groups "1,2")',
        f'  {_fp_copper_polygon(points, width)}',
        *pads, ')',
    ))


def build_kicad_pcb(
    route_report: dict[str, Any],
    bus_report: dict[str, Any],
    *,
    board_thickness_mm: float = 1.6,
    copper_thickness_um: float = 35.0,
    electrical_net_ties: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Build a native KiCad S-expression board from validated route reports."""
    if not math.isfinite(float(board_thickness_mm)) or board_thickness_mm <= 0:
        raise ValueError("board_thickness_mm must be finite and positive.")
    if not math.isfinite(float(copper_thickness_um)) or copper_thickness_um <= 0:
        raise ValueError("copper_thickness_um must be finite and positive.")
    copper_thickness_mm = float(copper_thickness_um) / 1000.0
    dielectric_total_mm = float(board_thickness_mm) - 4.0 * copper_thickness_mm
    outer_prepreg_mm = 0.20
    core_mm = dielectric_total_mm - 2.0 * outer_prepreg_mm
    if core_mm <= 0:
        raise ValueError("Board thickness leaves no positive core thickness for the selected copper stackup.")
    if route_report.get("schema") != "n2s.pcb-copper-centerline-routes/v2":
        raise ValueError("Unsupported resistor route report schema.")
    if bus_report.get("schema") != "n2s.pcb-copper-bus-routes/v1":
        raise ValueError("Unsupported bus route report schema.")
    route_validation = route_report.get("validation", {})
    bus_validation = bus_report.get("validation", {})
    required_route_checks = (
        "all_centerlines_within_assigned_lanes",
        "lengths_match_requested_quantized_lengths",
        "all_terminal_pads_inside_board_edge_clearance",
        "all_terminal_pads_have_minimum_0_20mm_clearance",
    )
    required_bus_checks = (
        "all_bus_segments_inside_board_clearance",
        "all_bus_vias_inside_board_copper_edge_clearance",
        "all_bus_drills_inside_board_edge_clearance",
        "different_nets_clear_on_same_copper_layer",
        "through_via_clearance_to_other_net_tracks",
        "different_net_vias_have_minimum_clearance",
        "different_net_drills_have_minimum_clearance",
    )
    if not all(route_validation.get(key) for key in required_route_checks):
        raise ValueError("Resistor route geometry has failed validation.")
    failed_bus_checks = [
        key for key in required_bus_checks if not bus_validation.get(key)
    ]
    if failed_bus_checks:
        via_track_diagnostic = bus_validation.get(
            "closest_via_to_other_net_track_pair"
        )
        via_track_clearance = bus_validation.get(
            "minimum_via_to_other_net_track_edge_clearance_mm"
        )
        raise ValueError(
            "Bus route geometry has failed validation: "
            + ", ".join(failed_bus_checks)
            + "; minimum_via_to_other_net_track_edge_clearance_mm="
            + repr(via_track_clearance)
            + "; closest_via_to_other_net_track_pair="
            + repr(via_track_diagnostic)
        )

    board_width, board_height = map(float, route_report["board_size_mm"])
    if not all(math.isclose(float(a), float(b), abs_tol=1e-7) for a, b in zip(
        route_report["board_size_mm"], bus_report["board_size_mm"]
    )):
        raise ValueError("Resistor and bus route reports disagree on board size.")

    resistor_clearance = _validate_resistor_copper_clearances(
        route_report["routes"], track_clearance_mm=0.15, pad_clearance_mm=0.20
    )
    via_by_pad = {via["pad_id"]: via for via in bus_report["vias"]}
    endpoint_pads = [
        pad for route in route_report["routes"] for pad in route["terminals"]
    ]
    if len(endpoint_pads) != int(bus_report["endpoint_via_count"]):
        raise ValueError("Every endpoint pad must have exactly one plated through-hole interconnect.")
    if len(via_by_pad) != len(bus_report["vias"]):
        raise ValueError("Duplicate endpoint through-hole identifiers were found.")

    net_names = [item["net"] for item in bus_report["nets"]]
    if len(net_names) != len(set(net_names)) or not net_names:
        raise ValueError("Bus report must contain unique logical net names.")
    net_codes = (
        {name: index + 1 for index, name in enumerate(net_names)}
        if electrical_net_ties else {name: 1 for name in net_names}
    )
    footprints = []
    if electrical_net_ties:
        for index, route in enumerate(route_report["routes"], start=1):
            footprints.append(_resistor_net_tie_footprint(
                route, via_by_pad, net_codes, f"R-CU{index:03d}",
                f"CopperResistor_NetTie_{index:03d}",
            ))
    else:
        for index, pad in enumerate(endpoint_pads, start=1):
            via = via_by_pad.get(pad["pad_id"])
            if via is None:
                raise ValueError(f"Missing through-hole interconnect for {pad['pad_id']}.")
            footprints.append(_endpoint_footprint(pad, via, f"TP{index:03d}"))

    tracks = []
    resistor_segment_count = 0
    if not electrical_net_ties:
        for route in route_report["routes"]:
            points = route["points_mm"]
            for start, end in zip(points, points[1:]):
                if math.dist(start, end) <= 1e-9:
                    continue
                tracks.append(_track_segment(
                    start, end, float(route["trace_width_mm"]), "F.Cu", 1,
                ))
                resistor_segment_count += 1

    for segment in bus_report["segments"]:
        net = segment["net"]
        if net not in net_codes:
            raise ValueError(f"Bus segment references unknown net {net}.")
        tracks.append(_track_segment(
            segment["start_mm"], segment["end_mm"],
            float(segment["width_mm"]), segment["layer"], net_codes[net],
        ))

    edge_lines = []
    corners = (
        (0.0, 0.0, board_width, 0.0),
        (board_width, 0.0, board_width, board_height),
        (board_width, board_height, 0.0, board_height),
        (0.0, board_height, 0.0, 0.0),
    )
    for x1, y1, x2, y2 in corners:
        edge_lines.append(
            f'(gr_line (start {_fmt(x1)} {_fmt(y1)}) '
            f'(end {_fmt(x2)} {_fmt(y2)}) '
            f'(stroke (width 0.05) (type default)) '
            f'(layer "Edge.Cuts") (uuid "{_uid()}"))'
        )

    layers = [
        '(0 "F.Cu" signal)',
        '(1 "In1.Cu" signal)',
        '(2 "In2.Cu" signal)',
        '(31 "B.Cu" signal)',
        '(32 "B.Adhes" user "b.adhesive")',
        '(33 "F.Adhes" user "f.adhesive")',
        '(34 "B.Paste" user "b.paste")',
        '(35 "F.Paste" user "f.paste")',
        '(36 "B.SilkS" user "b.silkscreen")',
        '(37 "F.SilkS" user "f.silkscreen")',
        '(38 "B.Mask" user "b.mask")',
        '(39 "F.Mask" user "f.mask")',
        '(40 "Dwgs.User" user)',
        '(41 "Cmts.User" user)',
        '(42 "Eco1.User" user)',
        '(43 "Eco2.User" user)',
        '(44 "Edge.Cuts" user)',
        '(45 "Margin" user)',
        '(46 "B.CrtYd" user "b.courtyard")',
        '(47 "F.CrtYd" user "f.courtyard")',
        '(48 "B.Fab" user)',
        '(49 "F.Fab" user)',
    ]
    setup = f"""(setup
    (stackup
      (layer "F.Cu" 0 (type "copper") (thickness {_fmt(copper_thickness_mm)}))
      (layer "dielectric 1" 1 (type "prepreg") (thickness {_fmt(outer_prepreg_mm)}) (material "FR4") (epsilon_r 4.5))
      (layer "In1.Cu" 2 (type "copper") (thickness {_fmt(copper_thickness_mm)}))
      (layer "dielectric 2" 3 (type "core") (thickness {_fmt(core_mm)}) (material "FR4") (epsilon_r 4.5))
      (layer "In2.Cu" 4 (type "copper") (thickness {_fmt(copper_thickness_mm)}))
      (layer "dielectric 3" 5 (type "prepreg") (thickness {_fmt(outer_prepreg_mm)}) (material "FR4") (epsilon_r 4.5))
      (layer "B.Cu" 6 (type "copper") (thickness {_fmt(copper_thickness_mm)}))
    )
    (last_trace_width 0.3)
    (trace_clearance 0.15)
    (zone_clearance 0.15)
    (trace_min 0.15)
    (segment_width 0.2)
    (edge_width 0.05)
    (via_size 1.0)
    (via_drill 0.3)
    (via_min_size 1.0)
    (via_min_drill 0.3)
    (uvias_allowed no)
    (pad_to_mask_clearance 0)
    (solder_mask_min_width 0.1)
    (aux_axis_origin 0 0)
    (grid_origin 0 0)
    (pcbplotparams
      (layerselection 0x00010fc)
      (disableapertmacros false)
      (usegerberextensions true)
      (usegerberattributes true)
      (usegerberadvancedattributes true)
      (creategerberjobfile false)
      (svguseinch false)
      (svgprecision 4)
      (excludeedgelayer true)
      (plotframeref false)
      (viasonmask false)
      (mode 1)
      (useauxorigin false)
      (hpglpennumber 1)
      (hpglpenspeed 20)
      (hpglpendiameter 15)
      (dxfpolygonmode true)
      (dxfimperialunits false)
      (dxfusepcbnewfont true)
      (psnegative false)
      (psa4output false)
      (plotreference true)
      (plotvalue true)
      (plotinvisibletext false)
      (sketchpadsonfab false)
      (subtractmaskfromsilk false)
      (outputformat 1)
      (mirror false)
      (drillshape 1)
      (scaleselection 1)
      (outputdirectory "")
    )
  )"""

    board_parts = [
        f'(kicad_pcb (version {_BOARD_VERSION}) (generator "n2s")',
        f'(general (thickness {_fmt(board_thickness_mm)}))',
        '(paper "A4")',
        '(title_block (title "Neural2Silicon fixed-weight copper matrix") '
        '(rev "prototype"))',
        '(layers ' + " ".join(layers) + ')',
        setup,
        f'(net 0 "")',
        *(
            [f'(net {code} "{name}")' for name, code in net_codes.items()]
            if electrical_net_ties else [f'(net 1 "{_NET_NAME}")']
        ),
        *footprints,
        *edge_lines,
        *tracks,
        ')',
    ]
    board_text = "\n".join(board_parts) + "\n"
    report = {
        "schema": "n2s.kicad-copper-board/v2" if electrical_net_ties else "n2s.kicad-copper-board/v1",
        "board_file_format_version": _BOARD_VERSION,
        "board_size_mm": [board_width, board_height],
        "board_thickness_mm": float(board_thickness_mm),
        "stackup": {
            "material": "FR-4",
            "copper_thickness_um": float(copper_thickness_um),
            "dielectric_layers_mm": [
                outer_prepreg_mm, core_mm, outer_prepreg_mm
            ],
            "dielectric_total_mm": dielectric_total_mm,
            "assumption": "generic 4-layer 1.6 mm stackup; confirm with board house before fabrication",
        },
        "copper_layers": list(_COPPER_LAYERS),
        "net_count": len(net_codes) if electrical_net_ties else 1,
        "net_names": net_names if electrical_net_ties else [_NET_NAME],
        "net_name": None if electrical_net_ties else _NET_NAME,
        "electrical_net_ties": bool(electrical_net_ties),
        "resistor_net_tie_count": len(route_report["routes"]) if electrical_net_ties else 0,
        "footprint_count": len(footprints),
        "plated_through_hole_endpoint_count": len(endpoint_pads),
        "separate_via_primitive_count": 0,
        "resistor_track_segment_count": resistor_segment_count,
        "resistor_copper_polygon_count": len(route_report["routes"]) if electrical_net_ties else 0,
        "bus_track_segment_count": len(bus_report["segments"]),
        "track_segment_count": len(tracks),
        "board_outline_segment_count": len(edge_lines),
        "connectivity_model": (
            "32 routed copper resistors represented as individual two-pad net-tie footprints; "
            "12 logical nets retained in KiCad; net-tie copper is still a zero-ohm short in "
            "KiCad connectivity and finite distributed resistance remains defined by SPICE"
            if electrical_net_ties else
            "single_continuous_copper_network; KiCad connectivity does not encode "
            "distributed trace resistance; use the paired SPICE model for electrical behavior"
        ),
        "resistor_copper_clearances": resistor_clearance,
        "validation": {
            "all_route_and_bus_geometry_checks_passed": True,
            "inter_route_resistor_track_clearance_passed": True,
            "resistor_track_to_foreign_endpoint_pad_clearance_passed": True,
            "all_endpoint_pads_have_matching_plated_through_hole_geometry": True,
            "all_tracks_assigned_to_logical_nets": bool(electrical_net_ties),
            "all_resistor_paths_are_copper_shapes_inside_net_tie_footprints": bool(electrical_net_ties),
            "all_tracks_assigned_to_copper_matrix_net": not electrical_net_ties,
            "board_outline_is_closed": True,
        },
        "limitations": [
            ("KiCad sees each resistor bridge as an intentional net tie between logical nets; "
             "the net tie itself is not a finite-resistance component.")
            if electrical_net_ties else
            "KiCad sees the connected copper matrix as one net; distributed trace resistance is modeled separately in SPICE.",
            "Endpoint interlayer connections are represented by plated through-hole endpoint pads rather than overlapping via-in-pad objects.",
            "This file has not yet been validated by KiCad DRC or a fabrication CAM tool.",
            "No analog front-end, connectors, mounting holes, silkscreen labeling or manufacturing panelization is included.",
        ],
    }
    return board_text, report


def write_kicad_pcb(
    route_report: dict[str, Any],
    bus_report: dict[str, Any],
    output_path: str | Path,
    *,
    board_thickness_mm: float = 1.6,
    copper_thickness_um: float = 35.0,
    electrical_net_ties: bool = False,
) -> dict[str, Any]:
    """Write a native KiCad PCB board and its machine-readable report."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    board_text, report = build_kicad_pcb(
        route_report, bus_report, board_thickness_mm=board_thickness_mm,
        copper_thickness_um=copper_thickness_um,
        electrical_net_ties=electrical_net_ties,
    )
    destination.write_text(board_text, encoding="utf-8")
    report["board_file"] = destination.name
    report["board_file_bytes"] = destination.stat().st_size
    library_dir = destination.parent / "N2S.pretty"
    library_dir.mkdir(parents=True, exist_ok=True)
    via_by_pad = {via["pad_id"]: via for via in bus_report["vias"]}
    library_footprint = """(footprint "Endpoint_TH"
  (version 20240108)
  (generator "n2s")
  (layer "F.Cu")
  (descr "Plated through-hole endpoint pad for the N2S copper matrix")
  (attr through_hole)
  (fp_text reference "REF**" (at 0 -1.2 0) (layer "F.SilkS")
    (effects (font (size 0.6 0.6) (thickness 0.1)) hide))
  (fp_text value "Copper endpoint" (at 0 1.2 0) (layer "F.Fab")
    (effects (font (size 0.6 0.6) (thickness 0.1)) hide))
  (pad "1" thru_hole circle (at 0 0) (size 1 1) (drill 0.3)
    (layers "*.Cu" "*.Mask"))
)
"""
    (library_dir / "Endpoint_TH.kicad_mod").write_text(
        library_footprint, encoding="utf-8"
    )
    for index, route in enumerate(route_report["routes"], start=1):
        points = route["points_mm"]
        start, end = points[0], points[-1]
        local_end = [float(end[0]) - float(start[0]), float(end[1]) - float(start[1])]
        first, second = route["terminals"]
        first_via = via_by_pad[first["pad_id"]]
        second_via = via_by_pad[second["pad_id"]]
        footprint_name = f"CopperResistor_NetTie_{index:03d}"
        footprint_library_text = f"""(footprint "{footprint_name}"
  (version 20240108)
  (generator "n2s")
  (layer "F.Cu")
  (descr "Two-terminal copper resistor path; SPICE defines finite resistance")
  (attr through_hole board_only exclude_from_bom exclude_from_pos_files)
  (property "Reference" "REF**" (at 0 -1.2 0) (layer "F.SilkS")
    (effects (font (size 0.6 0.6) (thickness 0.1)) hide))
  (property "Value" "Copper resistor net tie" (at 0 1.2 0) (layer "F.Fab")
    (effects (font (size 0.6 0.6) (thickness 0.1)) hide))
  (net_tie_pad_groups "1,2")
  {_fp_copper_polygon([[float(p[0]) - float(start[0]), float(p[1]) - float(start[1])] for p in points], float(route["trace_width_mm"]))}
  (pad "1" thru_hole circle (at 0 0)
    (size {_fmt(first_via["diameter_mm"])} {_fmt(first_via["diameter_mm"])})
    (drill {_fmt(first_via["drill_mm"])}) (layers "*.Cu" "*.Mask"))
  (pad "2" thru_hole circle (at {_fmt(local_end[0])} {_fmt(local_end[1])})
    (size {_fmt(second_via["diameter_mm"])} {_fmt(second_via["diameter_mm"])})
    (drill {_fmt(second_via["drill_mm"])}) (layers "*.Cu" "*.Mask"))
)
"""
        (library_dir / f"{footprint_name}.kicad_mod").write_text(
            footprint_library_text, encoding="utf-8"
        )
    library_uri = "$" + "{KIPRJMOD}/N2S.pretty"
    footprint_table = "\n".join((
        "(fp_lib_table",
        '  (lib (name "N2S") (type "KiCad")',
        f'    (uri "{library_uri}")',
        '    (options "") (descr "Neural2Silicon generated endpoint footprints"))',
        ")",
    ))
    (destination.parent / "fp-lib-table").write_text(
        footprint_table, encoding="utf-8"
    )
    project_file = destination.with_suffix(".kicad_pro")
    if not project_file.exists():
        project_file.write_text("{}\n", encoding="utf-8")
    report["footprint_library"] = "N2S.pretty/Endpoint_TH.kicad_mod"
    report["net_tie_footprint_library"] = "N2S.pretty/CopperResistor_NetTie_*.kicad_mod"
    report["net_tie_footprint_library_count"] = len(route_report["routes"])
    report["footprint_library_table"] = "fp-lib-table"
    report_path = destination.with_name("kicad_board_report.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
