import math

import numpy as np
import pytest

from n2s.backend.pcb_copper import encode_fixed_weight_matrix
from n2s.backend.pcb_route import build_resistor_routes


def test_route_builder_emits_two_real_centerlines_per_weight():
    weights = np.array(
        [[1.0, -0.5, 0.25, 0.0],
         [-0.25, 0.75, 0.0, -1.0],
         [0.5, 0.125, -0.75, 0.25],
         [0.0, -0.5, 1.0, -0.25]],
        dtype=np.float64,
    )
    design = encode_fixed_weight_matrix(weights)
    report = build_resistor_routes(design)

    assert report["trace_count"] == weights.size * 2
    assert report["board_size_mm"] == [100.0, 100.0]
    assert report["validation"]["all_centerlines_within_assigned_lanes"]
    assert report["validation"]["lengths_match_requested_quantized_lengths"]
    assert report["schema"] == "n2s.pcb-copper-centerline-routes/v2"
    assert report["pad_count"] == weights.size * 4
    assert report["connectivity_status"] == "resistor_endpoints_have_net_labels_and_local_pads_buses_unrouted"
    assert report["validation"]["all_terminal_pads_inside_board_edge_clearance"]
    assert report["validation"]["all_terminal_pads_have_minimum_0_20mm_clearance"

    routes_by_cell = {}
    for route in report["routes"]:
        routes_by_cell.setdefault((route["output_index"], route["input_index"]), []).append(route)
        assert len(route["terminals"]) == 2
        input_pad, output_pad = route["terminals"]
        assert input_pad["net"] == f"VIN_{route['input_index']}"
        expected_output_net = f"SUM_{'P' if route['polarity'] == 'positive' else 'N'}_{route['output_index']}"
        assert output_pad["net"] == expected_output_net
        assert input_pad["center_mm"] == route["start_mm"]
        assert output_pad["center_mm"] == route["end_mm"]
        assert input_pad["connected_to_route_endpoint"]
        assert output_pad["connected_to_route_endpoint"]

    for route in report["routes"]:
        points = route["points_mm"]
        measured = sum(
            math.hypot(b[0] - a[0], b[1] - a[1])
            for a, b in zip(points, points[1:])
        )
        assert measured == pytest.approx(route["target_centerline_length_mm"], abs=1e-7)
        assert route["length_error_mm"] == pytest.approx(0.0, abs=1e-7)
        assert all(
            math.isclose(a[0], b[0]) or math.isclose(a[1], b[1])
            for a, b in zip(points, points[1:])
        )
        assert all(0.0 <= x <= 100.0 and 0.0 <= y <= 100.0 for x, y in points)


def test_route_builder_rejects_missing_or_infeasible_geometry():
    design = encode_fixed_weight_matrix(np.eye(2, dtype=np.float64))
    design["cells"][0]["positive"]["fabricated_length_mm"] = 1e6
    with pytest.raises(ValueError, match="supports only"):
        build_resistor_routes(design)

