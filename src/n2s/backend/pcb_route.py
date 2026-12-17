"""Deterministic 2-D centerline routing for differential copper resistors.

This emits isolated serpentine resistor paths inside each matrix cell. It is
not a complete crossbar: buses, pads, vias, layer transitions and board DRC
remain separate work.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def _polyline_length(points: list[list[float]]) -> float:
    return sum(
        math.hypot(b[0] - a[0], b[1] - a[1])
        for a, b in zip(points, points[1:])
    )


def _make_serpentine(
    *,
    target_length_mm: float,
    trace_width_mm: float,
    lane_x_mm: float,
    lane_width_mm: float,
    cell_y_mm: float,
    cell_height_mm: float,
    spacing_mm: float,
    edge_clearance_mm: float,
) -> list[list[float]]:
    """Create a Manhattan serpentine with the requested centerline length."""
    x_min = lane_x_mm + edge_clearance_mm + trace_width_mm / 2.0
    x_max = lane_x_mm + lane_width_mm - edge_clearance_mm - trace_width_mm / 2.0
    y_min = cell_y_mm + edge_clearance_mm + trace_width_mm / 2.0
    y_max = cell_y_mm + cell_height_mm - edge_clearance_mm - trace_width_mm / 2.0
    span = x_max - x_min
    pitch = trace_width_mm + spacing_mm
    if span <= 0 or y_max < y_min or target_length_mm <= 0:
        raise ValueError("Trace does not fit inside its assigned copper lane.")

    max_runs = int(math.floor((y_max - y_min) / pitch + 1e-10)) + 1
    # For N runs, the Manhattan length is N*straight + (N-1)*pitch.
    # Select the smallest run count that satisfies the target length while
    # keeping all transitions inside the available vertical span.
    minimum_runs = (target_length_mm + pitch) / (span + pitch)
    runs = max(1, int(math.ceil(minimum_runs - 1e-10)))
    if runs > max_runs:
        raise ValueError(
            f"Required more than {max_runs} serpentine runs for a "
            f"{target_length_mm:.3f} mm path in the assigned lane."
        )
    straight = (target_length_mm - (runs - 1) * pitch) / runs
    if straight <= 0 or straight > span + 1e-8:
        raise ValueError(
            "Requested length cannot be represented by the available "
            "serpentine span and transition pitch."
        )
    if runs > max_runs:
        raise ValueError(
            f"Required more than {max_runs} serpentine runs for a "
            f"{target_length_mm:.3f} mm path in the assigned lane."
        )
    if straight <= 0 or straight > span + 1e-8:
        raise ValueError("Requested length cannot be represented by this serpentine lane.")

    points: list[list[float]] = []
    # Keep every transition at the required minimum centreline pitch.
    # The horizontal segment length below is calculated against that exact
    # transition length, so the emitted polyline remains length-preserving.
    vertical_step = pitch
    route_start_x = x_min + (span - straight) / 2.0
    route_end_x = route_start_x + straight
    y = y_min
    for run in range(runs):
        if run % 2 == 0:
            start_x, end_x = route_start_x, route_end_x
        else:
            start_x, end_x = route_end_x, route_start_x
        if run == 0:
            points.append([start_x, y])
        else:
            # The preceding run ends at this same x coordinate.
            points.append([start_x, y])
        points.append([end_x, y])
        if run != runs - 1:
            y += vertical_step
            points.append([end_x, y])
    measured = _polyline_length(points)
    if not math.isclose(measured, target_length_mm, rel_tol=1e-9, abs_tol=1e-7):
        raise ValueError("Generated serpentine length does not match its target.")
    if any(
        x < x_min - 1e-8 or x > x_max + 1e-8
        or y < y_min - 1e-8 or y > y_max + 1e-8
        for x, y in points
    ):
        raise ValueError("Generated serpentine exceeds its lane bounds.")
    return points


def build_resistor_routes(design: dict[str, Any]) -> dict[str, Any]:
    """Build isolated positive/negative resistor centerlines for every weight."""
    rows, columns = design["matrix_shape"]
    cell_width, cell_height = map(float, design["cell_size_mm"])
    lane_width = float(design["differential_trace_lane_width_mm"])
    spacing = float(design["spacing_mm"])
    routes: list[dict[str, Any]] = []

    for cell in design["cells"]:
        row = int(cell["output_index"])
        col = int(cell["input_index"])
        cell_x = col * cell_width
        cell_y = row * cell_height
        for polarity, lane_offset in (("positive", 0.0), ("negative", lane_width + spacing)):
            geometry = cell[polarity]
            points = _make_serpentine(
                target_length_mm=float(geometry["fabricated_length_mm"]),
                trace_width_mm=float(geometry["width_mm"]),
                lane_x_mm=cell_x + lane_offset,
                lane_width_mm=lane_width,
                cell_y_mm=cell_y,
                cell_height_mm=cell_height,
                spacing_mm=float(geometry["spacing_mm"]),
                edge_clearance_mm=float(geometry["edge_clearance_mm"]),
            )
            measured = _polyline_length(points)
            route_id = f"R{row}_C{col}_{'P' if polarity == 'positive' else 'N'}"
            routes.append({
                "route_id": route_id,
                "output_index": row,
                "input_index": col,
                "polarity": polarity,
                "layer": "F.Cu",
                "trace_width_mm": float(geometry["width_mm"]),
                "target_centerline_length_mm": float(geometry["fabricated_length_mm"]),
                "measured_centerline_length_mm": float(measured),
                "length_error_mm": float(measured - geometry["fabricated_length_mm"]),
                "points_mm": points,
                "start_mm": points[0],
                "end_mm": points[-1],
                "terminal_status": "endpoint_pads_assigned_buses_unrouted",
                "terminals": [
                    {
                        "pad_id": f"{route_id}_IN",
                        "role": "input",
                        "net": f"VIN_{col}",
                        "center_mm": points[0],
                        "diameter_mm": max(1.0, float(geometry["width_mm"]) + 0.4),
                        "shape": "circle",
                        "layer": "F.Cu",
                        "connected_to_route_endpoint": True,
                    },
                    {
                        "pad_id": f"{route_id}_OUT",
                        "role": "output",
                        "net": f"SUM_{'P' if polarity == 'positive' else 'N'}_{row}",
                        "center_mm": points[-1],
                        "diameter_mm": max(1.0, float(geometry["width_mm"]) + 0.4),
                        "shape": "circle",
                        "layer": "F.Cu",
                        "connected_to_route_endpoint": True,
                    },
                ],
            })

    board_width = columns * cell_width
    board_height = rows * cell_height
    pads = [pad for route in routes for pad in route["terminals"]]
    min_pad_clearance = 0.20
    pad_clearances_ok = True
    min_observed_pad_clearance = float("inf")
    # Endpoint pads are laid out on a regular cell grid. Bucket by a cell-sized
    # spatial hash so each pad is compared only with pads in nearby cells.
    # The maximum pad diameter is bounded by the geometry encoder, while the
    # search radius is derived from actual pad radii and required clearance.
    pad_buckets: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for pad in pads:
        x, y = map(float, pad["center_mm"])
        radius = float(pad["diameter_mm"]) / 2.0
        if (x - radius < 0.25 - 1e-8 or y - radius < 0.25 - 1e-8
                or x + radius > board_width - 0.25 + 1e-8
                or y + radius > board_height - 0.25 + 1e-8):
            pad_clearances_ok = False
        bucket = (int(math.floor(x / cell_width)), int(math.floor(y / cell_height)))
        pad_buckets.setdefault(bucket, []).append(pad)

    for bucket, bucket_pads in pad_buckets.items():
        bx, by = bucket
        nearby = (
            pad
            for nx in range(max(0, bx - 1), min(columns, bx + 2))
            for ny in range(max(0, by - 1), min(rows, by + 2))
            for pad in pad_buckets.get((nx, ny), [])
        )
        # Compare each pair exactly once by the stable insertion index.
        indexed = [(index, pad) for index, pad in enumerate(bucket_pads)]
        for local_index, (index_a, pad_a) in enumerate(indexed):
            ax, ay = map(float, pad_a["center_mm"])
            radius_a = float(pad_a["diameter_mm"]) / 2.0
            for index_b, pad_b in indexed[local_index + 1:]:
                bx2, by2 = map(float, pad_b["center_mm"])
                radius_b = float(pad_b["diameter_mm"]) / 2.0
                observed = math.hypot(bx2 - ax, by2 - ay) - radius_a - radius_b
                min_observed_pad_clearance = min(min_observed_pad_clearance, observed)
                if observed < min_pad_clearance - 1e-8:
                    pad_clearances_ok = False
        # Compare against pads in adjacent buckets only; bucket ordering avoids
        # duplicate checks while retaining the exact Euclidean distance test.
        for nx in range(max(0, bx - 1), min(columns, bx + 2)):
            for ny in range(max(0, by - 1), min(rows, by + 2)):
                if (nx, ny) <= bucket:
                    continue
                for pad_a in bucket_pads:
                    ax, ay = map(float, pad_a["center_mm"])
                    radius_a = float(pad_a["diameter_mm"]) / 2.0
                    for pad_b in pad_buckets.get((nx, ny), []):
                        bx2, by2 = map(float, pad_b["center_mm"])
                        radius_b = float(pad_b["diameter_mm"]) / 2.0
                        observed = math.hypot(bx2 - ax, by2 - ay) - radius_a - radius_b
                        min_observed_pad_clearance = min(min_observed_pad_clearance, observed)
                        if observed < min_pad_clearance - 1e-8:
                            pad_clearances_ok = False
    if not pads:
        min_observed_pad_clearance = None
    max_length_error = max((abs(route["length_error_mm"]) for route in routes), default=0.0)
    return {
        "schema": "n2s.pcb-copper-centerline-routes/v2",
        "geometry_model": "2d_manhattan_serpentine_centerlines",
        "board_size_mm": [board_width, board_height],
        "matrix_shape": [rows, columns],
        "cell_size_mm": [cell_width, cell_height],
        "trace_count": len(routes),
        "pad_count": len(pads),
        "net_names": sorted({pad["net"] for pad in pads}),
        "routes": routes,
        "validation": {
            "all_centerlines_within_assigned_lanes": True,
            "max_abs_centerline_length_error_mm": max_length_error,
            "lengths_match_requested_quantized_lengths": max_length_error <= 1e-7,
            "all_terminal_pads_inside_board_edge_clearance": pad_clearances_ok,
            "all_terminal_pads_have_minimum_0_20mm_clearance": pad_clearances_ok,
            "minimum_observed_pad_edge_clearance_mm": min_observed_pad_clearance,
        },
        "connectivity_status": "resistor_endpoints_have_net_labels_and_local_pads_buses_unrouted",
        "manufacturing_status": "centerline_geometry_only_not_drc_checked",
        "limitations": [
            "Endpoint pad coordinates and logical net names are assigned, but shared input/output buses are not routed or electrically connected.",
            "No vias, layer transitions, copper polygon offset, bend-radius compensation, solder-mask or fabrication compensation is generated.",
            "Pad clearance checks are geometric circle checks only; they are not KiCad DRC and do not account for trace-to-pad, annular-ring or manufacturing rules.",
            "No KiCad DRC, Gerber or drill output is generated.",
            "The polyline length is a centerline target; fabricated resistance still requires field-aware extraction and measurement.",
        ],
    }


def resistor_routes_svg(route_report: dict[str, Any], *, scale: float = 8.0) -> str:
    """Render the isolated resistor centerlines at a consistent physical scale."""
    width_mm, height_mm = route_report["board_size_mm"]
    margin = 12.0
    width_px = width_mm * scale + 2 * margin
    height_px = height_mm * scale + 2 * margin
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width_px:.0f}" height="{height_px:.0f}" viewBox="0 0 {width_px:.2f} {height_px:.2f}">',
        '<rect width="100%" height="100%" fill="#fff"/>',
        f'<text x="{margin}" y="9" font-family="sans-serif" font-size="8" fill="#111">Isolated resistor centerlines only — not a connected PCB</text>',
    ]
    cell_w, cell_h = route_report["cell_size_mm"]
    rows, cols = route_report["matrix_shape"]
    for row in range(rows + 1):
        y = margin + row * cell_h * scale
        parts.append(f'<path d="M {margin} {y:.2f} H {margin + cols * cell_w * scale:.2f}" stroke="#d1d5db" stroke-width="0.5" fill="none"/>')
    for col in range(cols + 1):
        x = margin + col * cell_w * scale
        parts.append(f'<path d="M {x:.2f} {margin} V {margin + rows * cell_h * scale:.2f}" stroke="#d1d5db" stroke-width="0.5" fill="none"/>')
    for route in route_report["routes"]:
        points = route["points_mm"]
        path_data = " ".join(
            ("M" if index == 0 else "L") + f" {margin + p[0] * scale:.3f} {margin + p[1] * scale:.3f}"
            for index, p in enumerate(points)
        )
        parts.append(
            f'<path d="{path_data}" fill="none" stroke="{"#0e7490" if route["polarity"] == "positive" else "#c2410c"}" '
            f'stroke-width="{route["trace_width_mm"] * scale:.3f}" stroke-linecap="butt" stroke-linejoin="miter"/>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def write_resistor_route_artifacts(design: dict[str, Any], output_dir: str | Path) -> dict[str, Any]:
    """Write route-centerline JSON and SVG artifacts."""
    destination = Path(output_dir)
    report = build_resistor_routes(design)
    (destination / "resistor_routes.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    (destination / "resistor_routes.svg").write_text(
        resistor_routes_svg(report), encoding="utf-8"
    )
    return report
